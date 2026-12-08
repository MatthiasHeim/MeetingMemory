"""Lailix partners on lailix.com addresses are external people, not staff (LAI-1166).

Source 1601 (30.11.2026): anna@lailix.com was dropped from the calendar
attendees as "self domain", so the CRM lookup never ran and the speaker
proposal became a new person "Anna" at company "Lailix".
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import calendar_resolve as cr  # noqa: E402
from speaker_review import (  # noqa: E402
    build_propose_prompt,
    calendar_attendees,
    participant_details_for,
    partner_company,
    resolve_new_to_crm,
)

CAL_1601 = {"candidates": [{"start": "2026-11-30T16:15:00+08:00", "title": "Matthias / Anna", "event_id": "e1",
                            "attendees": [{"name": "Matthias Heim", "role": "self", "email": "matthias@lailix.com"},
                                          {"name": "anna", "role": "participant", "email": "anna@lailix.com"}]}],
            "match_count": 1, "chosen_event_id": "e1", "identity_authoritative": True}
ANNA = {"id": 1300, "name": "Anna Korosadowicz", "company": "wabi-lab", "email": "anna.korosadowicz@gmail.com",
        "emails": ["anna.korosadowicz@gmail.com", "anna@lailix.com"]}


def test_partner_on_lailix_address_stays_an_attendee():
    attendees, authoritative = calendar_attendees(CAL_1601)
    assert authoritative
    assert [a["email"] for a in attendees] == ["anna@lailix.com"]


def test_matthias_own_addresses_are_still_dropped():
    cal = {"candidates": [{"event_id": "e1", "attendees": [
        {"name": "Matthias", "email": "matthias.heim@lailix.com"}, {"name": "M", "email": "4matthiasheim@gmail.com"}]}],
        "match_count": 1, "chosen_event_id": "e1"}
    assert calendar_attendees(cal)[0] == []


def test_new_anna_proposal_resolves_to_the_crm_partner():
    props = {"anna": {"kind": "new", "name": "Anna", "company": "Lailix", "confidence": "high"}}
    resolve_new_to_crm(props, lookup=lambda n: [], attendee_contacts=[ANNA], involved_companies=[],
                       company_people={})
    assert props["anna"]["kind"] == "crm" and props["anna"]["contact_id"] == 1300


def test_participant_is_never_company_lailix():
    assert partner_company("Lailix") is None and partner_company("Lailix GmbH") is None
    assert partner_company("wabi-lab") == "wabi-lab"
    rows = participant_details_for([
        {"kind": "self", "label": "Ich", "name": "Matthias Heim", "company": "Lailix", "email": "matthias@lailix.com"},
        {"kind": "new", "label": "anna", "name": "Anna", "company": "Lailix", "email": "anna@lailix.com"}])
    by = {r["name"]: r for r in rows}
    assert by["Matthias Heim"]["company"] == "Lailix" and by["Anna"]["company"] is None


def test_prompt_says_partners_are_not_staff():
    p = build_propose_prompt(title="Matthias / Anna", calendar=CAL_1601, labels=[], candidates={},
                             company_people={}, transcript="", attendee_contacts=[ANNA])
    assert "Lailix PARTNER" in p and "#1300 Anna Korosadowicz" in p


def test_calendar_seed_resolves_partner_from_crm(monkeypatch):
    monkeypatch.setattr(cr, "_crm_by_email", lambda e: ANNA if e == "anna@lailix.com" else None)
    details, resolutions, company = cr._details_from_event(CAL_1601["candidates"][0], client_names=[])
    anna = [d for d in details if d.get("email") == "anna@lailix.com"][0]
    assert anna["name"] == "Anna Korosadowicz" and anna["company"] == "wabi-lab" and anna["crm_contact_id"] == 1300
    assert company is None
    assert any(r["method"] == "crm_email" for r in resolutions)


def test_calendar_seed_partner_not_in_crm_keeps_name_without_lailix(monkeypatch):
    monkeypatch.setattr(cr, "_crm_by_email", lambda e: None)
    details, _, _ = cr._details_from_event(CAL_1601["candidates"][0], client_names=[])
    anna = [d for d in details if d.get("email") == "anna@lailix.com"][0]
    assert anna["name"] == "anna" and anna["company"] is None


def test_crm_contact_at_lailix_keeps_its_company():
    rows = participant_details_for([
        {"kind": "crm", "label": "Bella", "name": "Bella Heim", "company": "Lailix", "email": "bella@lailix.com",
         "contact_id": 280}])
    assert rows[0]["company"] == "Lailix"


def test_calendar_seed_bella_resolves_to_lailix(monkeypatch):
    bella = {"id": 280, "name": "Bella Heim", "company": "Lailix", "emails": ["bella@lailix.com"]}
    monkeypatch.setattr(cr, "_crm_by_email", lambda e: bella)
    ev = {"attendees": [{"email": "matthias@lailix.com"}, {"displayName": "bella", "email": "bella@lailix.com"}]}
    details, _, _ = cr._details_from_event(ev, client_names=[])
    assert [(d["name"], d["company"]) for d in details if d["role"] == "participant"] == [("Bella Heim", "Lailix")]
