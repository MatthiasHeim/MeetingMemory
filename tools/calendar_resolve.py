#!/usr/bin/env python3
"""
calendar_resolve — Resolve meeting participants from Google Calendar.

Lifts the calendar-lookup logic that used to live in /meeting-actions Step
1b into pure Python. Called by the watcher's deterministic ingest phase so
that participant_details, calendar_event_id, and company are seeded BEFORE
the Claude session starts.

The forensic resolution log structure matches what /meeting-actions used to
write into `sources.participant_resolution_log`, so downstream consumers
(audit queries, future re-extraction) don't need to change.

Usage (library):
    from calendar_resolve import resolve
    result = resolve(transcript_path)
    # result = {
    #     "participant_details": [...],
    #     "participant_resolution_log": {...},
    #     "calendar_event_id": "...",
    #     "company": "...",
    # }

Usage (CLI):
    python calendar_resolve.py /path/to/transcript.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Path to the Brain repo's gws account wrapper.
GWS_WRAPPER = os.path.expanduser("~/.claude/scripts/gws-account.sh")

# Path to the auto-generated client index. Used to map email domains and
# attendee names to known clients. The Brain repo moved from ~/Desktop/Repos
# to ~/Repos (the old path silently broke company matching — only an empty
# stub .claude dir remains there).
CLIENT_INDEX = os.path.join(
    os.environ.get("BRAIN_REPO", os.path.expanduser("~/Repos/Brain")),
    "Areas/knowledge-mgmt/indexes/_INDEX_CLIENTS.md",
)

# How wide to search for matching calendar events around the recording start.
SEARCH_WINDOW_MIN = 15

SELF_EMAIL = "matthias@lailix.com"
SELF_NAME = "Matthias Heim"
LAILIX_DOMAINS = {"lailix.com", "lailix.ch"}
FIND_PERSON = Path("/Users/Matthias/Repos/Brain/.claude/scripts/find_person.py")


def _crm_by_email(email: str) -> Optional[dict]:
    """The CRM contact on this address (primary or contacts.alt_emails), or None.
    Used for lailix.com addresses that are not Matthias: mostly Lailix partners
    (external people) whose calendar name is often just "anna"; Bella resolves
    to her own contact at Lailix."""
    try:
        out = subprocess.run([sys.executable, str(FIND_PERSON), "--email", email, "--json"],
                             capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        rows = json.loads(out.splitlines()[-1]) if out else []
    except Exception as exc:   # CRM down must not block the seed
        logger.warning("CRM lookup for %s failed: %s", email, exc)
        return None
    hits = [r for r in rows if email.casefold() in {e.casefold() for e in (r.get("emails") or [r.get("email") or ""])}]
    return hits[0] if len(hits) == 1 else None


# ── Filename → start-time parsing ─────────────────────────────────────

def _parse_start_time(transcript_path: Path) -> Optional[datetime]:
    """Filenames are `YYYY-MM-DD_HH-MM-SS.{json,html}` in local time."""
    stem = transcript_path.stem
    try:
        date_part, time_part = stem.split("_")
        y, mo, d = (int(x) for x in date_part.split("-"))
        h, mi, s = (int(x) for x in time_part.split("-"))
        local_dt = datetime(y, mo, d, h, mi, s)
        return local_dt.astimezone(timezone.utc)
    except (ValueError, IndexError):
        return None


# ── Client index ──────────────────────────────────────────────────────

def _load_client_names() -> list[str]:
    """Return list of known client folder names from _INDEX_CLIENTS.md."""
    if not os.path.exists(CLIENT_INDEX):
        logger.warning(f"Client index not found at {CLIENT_INDEX}")
        return []
    names: list[str] = []
    try:
        with open(CLIENT_INDEX, "r", encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r"^\|\s*([A-Za-z][A-Za-z0-9_]+)\s*\|", line)
                if m:
                    names.append(m.group(1))
    except OSError as e:
        logger.warning(f"Failed to read client index: {e}")
    return names


def _company_from_email(email: str, client_names: list[str]) -> Optional[str]:
    """Best-effort: match the email's domain stem against known clients."""
    if not email or "@" not in email:
        return None
    domain = email.split("@", 1)[1].lower()
    # Strip common suffixes
    stem = domain.split(".")[0]
    if stem in {"gmail", "outlook", "hotmail", "yahoo", "icloud", "me", "lailix"}:
        return None
    for client in client_names:
        if client.lower() == stem or client.lower() in domain:
            return client
    return None


def _humanize_email_local(local: str) -> str:
    """Best-effort display name from an email local-part, used only when a
    calendar attendee has no displayName.

    External attendees (e.g. itesys) often arrive with just an email, so the
    raw local-part ("sascha.lioi") would otherwise leak verbatim into
    participant names, transcripts, insights, and the wiki. Convert the common
    firstname.lastname / first_last pattern into "Sascha Lioi". Leaves
    non-name-shaped locals (info, noreply, locals with digits, single tokens)
    unchanged so we never invent a name where the local-part isn't one.
    """
    parts = [p for p in re.split(r"[._\-]+", local) if p]
    if len(parts) >= 2 and all(p.isalpha() for p in parts):
        return " ".join(p.capitalize() for p in parts)
    return local


def _dedupe_attendees(attendees: list[dict]) -> list[dict]:
    """Collapse duplicate raw calendar attendee entries.

    Google Calendar can list the same person twice on one event (an
    organizer/attendee split, a delegated alias, ...). Left unhandled, a
    duplicate host entry survives into participant_details and is then
    misread by transcribe_watcher's namesake guard as a REMOTE participant
    sharing the host's first name — which disables speaker verification
    entirely (2026-08-10: a Stefan-Sieber meeting's raw attendee list was
    "Matthias Heim, Matthias Heim, Stefan Sieber"). Dedupe by email
    (case-insensitive) when present, else by exact displayName match
    (case-insensitive), keeping the first occurrence.
    """
    seen_emails: set[str] = set()
    seen_names: set[str] = set()
    deduped: list[dict] = []
    for att in attendees:
        email = (att.get("email") or "").strip().lower()
        name = (att.get("displayName") or "").strip().lower()
        if email:
            if email in seen_emails:
                continue
            seen_emails.add(email)
        elif name:
            if name in seen_names:
                continue
            seen_names.add(name)
        deduped.append(att)
    return deduped


# ── Calendar query ────────────────────────────────────────────────────

def _gws_calendar_events(
    time_min: datetime, time_max: datetime, *, timeout_seconds: float = 30.0
) -> list[dict]:
    """Query Matthias's work calendar for events in [time_min, time_max]."""
    params = {
        "calendarId": "primary",
        "timeMin": time_min.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timeMax": time_max.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "singleEvents": True,
        "orderBy": "startTime",
    }
    cmd = [GWS_WRAPPER, "work", "calendar", "events", "list",
           "--params", json.dumps(params)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        logger.warning("Calendar lookup timed out")
        return []
    if r.returncode != 0:
        logger.warning(f"gws calendar events list failed: {r.stderr[:200]}")
        return []
    try:
        body = json.loads(r.stdout)
    except json.JSONDecodeError as e:
        logger.warning(f"Calendar response not JSON: {e}")
        return []
    return body.get("items", []) if isinstance(body, dict) else []


def _is_all_day(ev: dict) -> bool:
    """True for all-day / multi-day events: a date-only start, no dateTime.

    Such an event cannot be the meeting that was recorded, only background
    (a holiday, a trip, an out-of-office block). Counting it as a candidate
    turned one real meeting into a false collision on 2026-11-12: an all-day
    event that began on 2026-11-06 and spanned the day gave match_count 3
    and put the whole transcript on hold.
    """
    start = ev.get("start") if isinstance(ev, dict) else None
    if not isinstance(start, dict):
        return False
    return bool(start.get("date")) and not start.get("dateTime")


def _bindable_events(events: list[dict]) -> list[dict]:
    """Events that may be a meeting bind candidate (timed events only)."""
    return [ev for ev in events if not _is_all_day(ev)]


def _pick_best_event(events: list[dict], target: datetime) -> Optional[dict]:
    """Choose the event whose start is closest to `target`.

    Prefers events that have a video conference link (Teams/Zoom/Meet),
    then falls back to absolute time delta.
    """
    if not events:
        return None

    def event_start(ev: dict) -> Optional[datetime]:
        start = ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date")
        if not start:
            return None
        try:
            dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        except ValueError:
            return None
        # All-day events carry a date only ("2026-06-30") and parse as a
        # NAIVE midnight, while `target` is timezone-aware (UTC). Subtracting
        # them below then raised "can't subtract offset-naive and offset-aware
        # datetimes" and crashed the whole resolution whenever an all-day
        # event fell inside the search window (silently losing all speaker
        # attribution). Normalize to aware UTC; an all-day event then scores
        # far from a timed recording and loses to the real meeting.
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def has_conference(ev: dict) -> bool:
        if ev.get("hangoutLink") or ev.get("conferenceData"):
            return True
        loc = (ev.get("location") or "").lower()
        desc = (ev.get("description") or "").lower()
        for needle in ("teams.microsoft.com", "zoom.us", "meet.google.com"):
            if needle in loc or needle in desc:
                return True
        return False

    scored: list[tuple[float, int, dict]] = []
    for ev in events:
        start = event_start(ev)
        if not start:
            continue
        delta = abs((start - target).total_seconds())
        # Lower score wins; conference events get a discount.
        score = delta - (300 if has_conference(ev) else 0)
        scored.append((score, scored.__len__(), ev))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2]


def _annotate_calendar_search(search: dict, match_count: int) -> dict:
    """Record whether the nearest event is identity or only a candidate roster.

    match_count == 1 is the only authoritative calendar bind. A collision
    (match_count > 1) keeps every event as a roster for later review and
    does not treat the nearest title as who was in the room.
    """
    search["match_count"] = match_count
    search["ambiguous"] = match_count > 1
    search["identity_authoritative"] = match_count == 1
    return search


def _self_detail() -> dict:
    return {
        "name": SELF_NAME, "email": SELF_EMAIL,
        "company": "Lailix", "role": "self",
    }


def _event_start_raw(ev: dict) -> Optional[str]:
    return ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date")


def _sidecar_attendance_facts(ev: dict) -> dict:
    """Return only the conservative roster facts used by the sidecar gate.

    Calendar display names are presentation data, not identity evidence.  In
    particular, a guest named "Matthias Heim" with an external email must not
    become the host.  A sidecar may call a meeting internal only when the
    single matched *timed* event contains an explicit roster and Matthias's
    exact account email is present in it.
    """
    start = ev.get("start")
    timed = isinstance(start, dict) and isinstance(start.get("dateTime"), str) and bool(start.get("dateTime").strip())
    raw_attendees = ev.get("attendees")
    roster_present = isinstance(raw_attendees, list) and bool(raw_attendees)
    facts: dict[str, object] = {
        "matched_timed_event": timed,
        "attendee_roster_present": roster_present,
        "self_email_verified": False,
        "synthetic_self": False,
        "attendance_classification": "unknown",
    }
    if not timed or not roster_present:
        facts["synthetic_self"] = True
        return facts

    self_seen = False
    external_seen = False
    malformed = False
    for attendee in raw_attendees:
        if not isinstance(attendee, dict):
            malformed = True
            continue
        email = attendee.get("email")
        if not isinstance(email, str) or not email.strip():
            malformed = True
            continue
        if email.strip().casefold() == SELF_EMAIL.casefold():
            self_seen = True
        else:
            external_seen = True

    facts["self_email_verified"] = self_seen
    facts["synthetic_self"] = not self_seen
    if malformed or not self_seen:
        return facts
    facts["attendance_classification"] = "external" if external_seen else "internal"
    return facts


def _details_from_event(ev: dict, client_names: list[str]) -> tuple[list[dict], list[dict], Optional[str]]:
    """Attendees of one event as participant_details + forensic resolutions."""
    pdetails: list[dict] = []
    resolutions: list[dict] = []
    derived_company: Optional[str] = None
    attendees = _dedupe_attendees(ev.get("attendees") or [])
    if not attendees:
        pdetails.append(_self_detail())
        resolutions.append({
            "name": SELF_NAME, "method": "self",
            "confidence": "high", "evidence": "calendar event with no attendees",
        })
        return pdetails, resolutions, None

    # The legacy speaker roster keeps a narrow duplicate-host collapse for an
    # organizer alias only after the real account email is present.  This is
    # presentation de-duplication, not identity evidence: the sidecar reads
    # `_sidecar_attendance_facts` and accepts self only by exact email.
    has_verified_self = any(
        isinstance(attendee.get("email"), str)
        and attendee["email"].strip().casefold() == SELF_EMAIL.casefold()
        for attendee in attendees
    )
    self_seen = False
    for att in attendees:
        email = (att.get("email") or "").lower()
        display = att.get("displayName")
        if not display and email:
            display = _humanize_email_local(email.split("@", 1)[0])
        if not display:
            continue
        verified_self = email.casefold() == SELF_EMAIL.casefold()
        is_self = verified_self or (
            has_verified_self and display.strip().casefold() == SELF_NAME.casefold()
        )
        if is_self:
            if self_seen:
                resolutions.append({
                    "name": SELF_NAME, "method": "self_duplicate",
                    "confidence": "high",
                    "evidence": (
                        f"duplicate calendar entry for the host "
                        f"({email or display!r}) — collapsed, not a "
                        f"second attendee"
                    ),
                })
                continue
            self_seen = True
            pdetails.append(_self_detail())
            resolutions.append({
                "name": SELF_NAME, "method": "self",
                "confidence": "high",
                "evidence": (
                    "verified calendar attendee email match (self)"
                    if verified_self
                    else "duplicate host display name after verified self email"
                ),
            })
            continue
        if email.rsplit("@", 1)[-1] in LAILIX_DOMAINS:
            # A Lailix partner, not staff: name and company come from the CRM.
            contact = _crm_by_email(email)
            company = contact.get("company") if contact else None   # CRM company as is (Bella: Lailix)
            row = {"name": contact["name"] if contact else display, "email": email,
                   "company": company, "role": "participant"}
            if contact:
                row["crm_contact_id"] = contact["id"]
            pdetails.append(row)
            resolutions.append({
                "name": row["name"], "method": "crm_email" if contact else "calendar",
                "confidence": "high" if contact else "medium",
                "evidence": ("Lailix partner address matched to CRM contact (email/alt_emails)"
                             if contact else "calendar attendee email (lailix.com partner, not in CRM)"),
            })
            continue
        company = _company_from_email(email, client_names)
        if company and not derived_company:
            derived_company = company
        pdetails.append({
            "name": display, "email": email,
            "company": company, "role": "participant",
        })
        resolutions.append({
            "name": display,
            "method": "calendar" if not company else "domain_lookup",
            "confidence": "high" if company else "medium",
            "evidence": (
                f"calendar attendee + domain match against client index"
                if company else "calendar attendee email"
            ),
        })
    if not any((p.get("role") or "").lower() == "self" for p in pdetails):
        pdetails.insert(0, _self_detail())
        resolutions.insert(0, {
            "name": SELF_NAME, "method": "self_synthesized",
            "confidence": "high", "evidence": "host not listed on event",
        })
    return pdetails, resolutions, derived_company


def _candidate_from_event(ev: dict, client_names: list[str]) -> dict:
    details, _, company = _details_from_event(ev, client_names)
    return {
        "event_id": ev.get("id"),
        "title": ev.get("summary"),
        "start": _event_start_raw(ev),
        "attendees": details,
        "company": company,
    }


# ── Resolution ────────────────────────────────────────────────────────

def resolve(transcript_path: str | Path, *, timeout_seconds: float = 30.0) -> dict:
    """Resolve participants for a transcript via Matthias's calendar.

    Returns a dict with keys participant_details, participant_resolution_log,
    calendar_event_id, company. All keys are always present; values may be
    empty/None if no match was found.
    """
    p = Path(transcript_path)
    started = _parse_start_time(p)
    log: dict = {
        "calendar_search": {
            "window": None,
            "match_count": 0,
            "chosen_event_id": None,
            "chosen_event_title": None,
            "identity_authoritative": False,
            "ambiguous": False,
            "matched_timed_event": False,
            "attendee_roster_present": False,
            "self_email_verified": False,
            "synthetic_self": True,
            "attendance_classification": "unknown",
        },
        "resolutions": [],
    }
    out = {
        "participant_details": [],
        "participant_resolution_log": log,
        "calendar_event_id": None,
        "company": None,
    }

    if not started:
        logger.info(f"Could not parse start time from {p.name}")
        out["participant_details"] = [{
            "name": SELF_NAME, "email": SELF_EMAIL,
            "company": "Lailix", "role": "self",
        }]
        log["resolutions"] = [{
            "name": SELF_NAME, "method": "self",
            "confidence": "high",
            "evidence": "no calendar match (filename unparseable)",
        }]
        return out

    time_min = started - timedelta(minutes=SEARCH_WINDOW_MIN)
    time_max = started + timedelta(minutes=SEARCH_WINDOW_MIN)
    log["calendar_search"]["window"] = (
        f"{2*SEARCH_WINDOW_MIN}min around {started.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    )

    events = _bindable_events(
        _gws_calendar_events(time_min, time_max, timeout_seconds=timeout_seconds)
    )
    _annotate_calendar_search(log["calendar_search"], len(events))
    client_names = _load_client_names()
    log["calendar_search"]["candidates"] = [
        _candidate_from_event(ev, client_names) for ev in events
    ]

    chosen = _pick_best_event(events, started)
    if chosen is None:
        logger.info(f"No calendar match for {p.name}")
        out["participant_details"] = [_self_detail()]
        log["resolutions"] = [{
            "name": SELF_NAME, "method": "self",
            "confidence": "high",
            "evidence": "Matthias's calendar (no event matched)",
        }]
        return out

    log["calendar_search"]["chosen_event_id"] = chosen.get("id")
    log["calendar_search"]["chosen_event_title"] = chosen.get("summary")
    log["calendar_search"].update(_sidecar_attendance_facts(chosen))

    if log["calendar_search"]["ambiguous"]:
        # Roster only — nearest title is forensic, not identity. Downstream
        # seeds generic labels and lets Claude pick event_id or unknown.
        out["participant_details"] = [_self_detail()]
        out["calendar_event_id"] = None
        out["company"] = None
        log["resolutions"] = [{
            "name": SELF_NAME, "method": "self",
            "confidence": "high",
            "evidence": (
                f"calendar collision ({len(events)} events) — host only; "
                f"candidates are a non-authoritative roster"
            ),
        }]
        return out

    pdetails, resolutions, derived_company = _details_from_event(
        chosen, client_names
    )
    out["calendar_event_id"] = chosen.get("id")
    out["participant_details"] = pdetails
    out["participant_resolution_log"] = {
        "calendar_search": log["calendar_search"],
        "resolutions": resolutions,
    }
    out["company"] = derived_company
    return out


# ── CLI ───────────────────────────────────────────────────────────────

def _main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve meeting participants from Google Calendar.")
    parser.add_argument("transcript", help="Path to transcript file (filename encodes timestamp).")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = resolve(args.transcript)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
