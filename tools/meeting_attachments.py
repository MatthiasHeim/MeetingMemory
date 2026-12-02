"""Notes, links and screenshots taken during a recording, bundled with its transcript.

One folder per recording: ``~/Documents/MeetingRecorder/Attachments/<stem>/``
holds the screenshots and ``manifest.json``. Three ways in:

* the recorder window: a notes field (Enter saves; links are picked out) and a
  Screenshot button (``screencapture -i``, so a region or, with Space, a window);
* the menu bar: "Screenshot zur Aufnahme";
* ordinary macOS screenshots (Cmd+Shift+3/4/5) taken while the recording ran:
  the watcher copies them in from the screenshot folder when it transcribes.

The watcher adds a short description to each screenshot and stores the bundle
under ``attachments`` in the transcript JSON. ``transcript_text`` appends a
timestamped section to the transcript, and that text is what reaches
``sources.content_text``, so /meeting-actions, insights and search see it.

Deliberately free of sidecar imports: neon_insert, speaker_review and
apply_speaker_resolution all build content_text through ``transcript_text``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

SCHEMA_VERSION = 1
DEFAULT_ROOT = Path("~/Documents/MeetingRecorder").expanduser()
SECTION_HEADING = "## Notizen und Screenshots aus der Aufnahme"
URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
SCREENSHOT_PREFIXES = ("screenshot", "bildschirmfoto", "screen shot")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".heic", ".tiff"}
MAX_DESCRIBED = 20
# macOS writes the file a few seconds after the shot while the floating
# thumbnail is shown, so a shot just before Stop lands after the stop time.
SYSTEM_GRACE_SECONDS = 20.0

_LOCK = threading.Lock()


# ---- paths -------------------------------------------------------------------

def attachments_root(recordings_root: str | Path | None = None) -> Path:
    """Sibling of Recordings/, so the watcher and pruning never see it."""
    if recordings_root is None:
        return DEFAULT_ROOT / "Attachments"
    return Path(recordings_root).expanduser().parent / "Attachments"


def _safe_stem(stem: str) -> str:
    stem = Path(str(stem)).name
    if not stem or stem in {".", ".."} or not re.fullmatch(r"[\w.\-]+", stem):
        raise ValueError(f"unsafe recording stem: {stem!r}")
    return stem


def attachment_dir(stem: str, recordings_root: str | Path | None = None) -> Path:
    return attachments_root(recordings_root) / _safe_stem(stem)


def manifest_path(stem: str, recordings_root: str | Path | None = None) -> Path:
    return attachment_dir(stem, recordings_root) / "manifest.json"


# ---- manifest ------------------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    """Same shape as the transcript lines: MM:SS, or HH:MM:SS past an hour."""
    value = max(0, int(round(float(seconds))))
    hours, rest = divmod(value, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_manifest(stem: str, recordings_root: str | Path | None = None) -> dict:
    path = manifest_path(stem, recordings_root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        data = {"schema_version": SCHEMA_VERSION, "recording_stem": _safe_stem(stem), "items": []}
    return data


def _save_manifest(stem: str, manifest: dict, recordings_root: str | Path | None) -> None:
    folder = attachment_dir(stem, recordings_root)
    folder.mkdir(parents=True, exist_ok=True)
    manifest["items"].sort(key=lambda item: float(item.get("at_seconds") or 0.0))
    fd, tmp = tempfile.mkstemp(dir=str(folder), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, folder / "manifest.json")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _next_id(manifest: dict, prefix: str) -> str:
    taken = {str(item.get("id")) for item in manifest["items"]}
    n = 1
    while f"{prefix}{n}" in taken:
        n += 1
    return f"{prefix}{n}"


def add_note(stem: str, text: str, at_seconds: float, *,
             recordings_root: str | Path | None = None) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty note")
    with _LOCK:
        manifest = load_manifest(stem, recordings_root)
        item = {
            "id": _next_id(manifest, "n"),
            "kind": "note",
            "at_seconds": round(max(0.0, float(at_seconds)), 1),
            "created_at": _now(),
            "text": text,
            "urls": URL_RE.findall(text),
        }
        manifest["items"].append(item)
        _save_manifest(stem, manifest, recordings_root)
    return item


def add_screenshot(stem: str, file_name: str, at_seconds: float, *, origin: str,
                   original_name: str | None = None,
                   recordings_root: str | Path | None = None) -> dict:
    """Record a screenshot that is already inside the attachment folder."""
    with _LOCK:
        manifest = load_manifest(stem, recordings_root)
        item = {
            "id": _next_id(manifest, "s"),
            "kind": "screenshot",
            "at_seconds": round(max(0.0, float(at_seconds)), 1),
            "created_at": _now(),
            "file": Path(file_name).name,
            "origin": origin,
        }
        if original_name:
            item["original_name"] = original_name
        manifest["items"].append(item)
        _save_manifest(stem, manifest, recordings_root)
    return item


def counts(stem: str, recordings_root: str | Path | None = None) -> tuple[int, int]:
    """(notes, screenshots) saved so far for this recording."""
    items = load_manifest(stem, recordings_root)["items"]
    notes = sum(1 for item in items if item.get("kind") == "note")
    return notes, len(items) - notes


# ---- capture ---------------------------------------------------------------------

def capture_screenshot(stem: str, at_seconds: float, *, origin: str = "panel",
                       recordings_root: str | Path | None = None,
                       run: Callable = subprocess.run) -> Optional[dict]:
    """Interactive ``screencapture`` straight into the attachment folder.

    Blocks until the user picks a region or window (Esc cancels → None), so
    callers run it off the main thread. ``-x`` keeps it silent.
    """
    folder = attachment_dir(stem, recordings_root)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = format_timestamp(at_seconds).replace(":", "-")
    target = folder / f"shot-{stamp}.png"
    n = 2
    while target.exists():
        target = folder / f"shot-{stamp}-{n}.png"
        n += 1
    run(["/usr/sbin/screencapture", "-i", "-x", str(target)], check=False, timeout=600)
    if not target.exists() or target.stat().st_size == 0:
        return None
    return add_screenshot(stem, target.name, at_seconds, origin=origin, recordings_root=recordings_root)


def system_screenshot_folder(run: Callable = subprocess.run) -> Path:
    """Where Cmd+Shift+3/4/5 saves (``com.apple.screencapture location``), else the Desktop."""
    try:
        out = run(["/usr/bin/defaults", "read", "com.apple.screencapture", "location"],
                  capture_output=True, text=True, timeout=5)
        value = (out.stdout or "").strip()
        if out.returncode == 0 and value:
            path = Path(value).expanduser()
            if path.is_dir():
                return path
    except Exception:
        pass
    return Path("~/Desktop").expanduser()


def recording_window(stem: str, duration_seconds: float) -> tuple[float, float]:
    """Epoch start/end of a recording from its ``YYYY-MM-DD_HH-MM-SS`` stem (local time)."""
    start = datetime.strptime(_safe_stem(stem)[:19], "%Y-%m-%d_%H-%M-%S").timestamp()
    return start, start + max(0.0, float(duration_seconds or 0.0))


def _created(path: Path) -> float:
    st = path.stat()
    return float(getattr(st, "st_birthtime", st.st_mtime))


def _is_screenshot(path: Path) -> bool:
    name = path.name.lower()
    return (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            and name.startswith(SCREENSHOT_PREFIXES))


def collect_system_screenshots(stem: str, start_epoch: float, end_epoch: float, *,
                               folder: Path | None = None,
                               recordings_root: str | Path | None = None,
                               grace_seconds: float = SYSTEM_GRACE_SECONDS) -> list[dict]:
    """Copy (never move) macOS screenshots taken during the recording into its folder."""
    folder = folder or system_screenshot_folder()
    try:
        candidates = [p for p in folder.iterdir() if _is_screenshot(p)]
    except OSError:
        return []
    known = {str(item.get("original_name")) for item in load_manifest(stem, recordings_root)["items"]
             if item.get("original_name")}
    added = []
    for path in sorted(candidates, key=_created):
        created = _created(path)
        if not (start_epoch <= created <= end_epoch + grace_seconds) or path.name in known:
            continue
        at = created - start_epoch
        dest_dir = attachment_dir(stem, recordings_root)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"shot-{format_timestamp(at).replace(':', '-')}-system{path.suffix.lower()}"
        n = 2
        while dest.exists():
            dest = dest_dir / f"shot-{format_timestamp(at).replace(':', '-')}-system-{n}{path.suffix.lower()}"
            n += 1
        shutil.copy2(path, dest)
        added.append(add_screenshot(stem, dest.name, at, origin="system", original_name=path.name,
                                    recordings_root=recordings_root))
    return added


# ---- bundle and transcript text ----------------------------------------------------

def describe_screenshots(stem: str, describe: Callable[[Path], str], *,
                         recordings_root: str | Path | None = None,
                         limit: int = MAX_DESCRIBED) -> int:
    """Fill ``description`` for screenshots that lack one. A failure leaves it empty."""
    folder = attachment_dir(stem, recordings_root)
    pending = [item for item in load_manifest(stem, recordings_root)["items"]
               if item.get("kind") == "screenshot" and not item.get("description")]
    done: dict[str, str] = {}
    for item in pending[:limit]:
        try:
            text = (describe(folder / item["file"]) or "").strip()
        except Exception:
            text = ""
        if text:
            done[item["id"]] = " ".join(text.split())
    if done:
        with _LOCK:
            manifest = load_manifest(stem, recordings_root)
            for item in manifest["items"]:
                if item.get("id") in done:
                    item["description"] = done[item["id"]]
            _save_manifest(stem, manifest, recordings_root)
    return len(done)


def bundle(stem: str, recordings_root: str | Path | None = None) -> Optional[dict]:
    """What goes into the transcript JSON under ``attachments``; None when empty."""
    manifest = load_manifest(stem, recordings_root)
    if not manifest["items"]:
        return None
    return {
        "schema_version": SCHEMA_VERSION,
        "dir": str(attachment_dir(stem, recordings_root)),
        "items": manifest["items"],
    }


def render_section(attachments: dict | None) -> str:
    items = (attachments or {}).get("items") or []
    if not items:
        return ""
    folder = (attachments or {}).get("dir") or ""
    lines = [SECTION_HEADING]
    for item in sorted(items, key=lambda i: float(i.get("at_seconds") or 0.0)):
        stamp = format_timestamp(item.get("at_seconds") or 0.0)
        if item.get("kind") == "note":
            text = " ".join(str(item.get("text") or "").split())
            lines.append(f"[{stamp}] Notiz: {text}")
        else:
            desc = item.get("description") or "ohne Beschreibung"
            lines.append(f"[{stamp}] Screenshot {item.get('file')}: {desc}")
    if folder:
        lines.append(f"(Dateien: {folder})")
    return "\n".join(lines)


def transcript_text(data: dict) -> str:
    """The transcript plus the attachment section: the one content_text formatter."""
    text = str(data.get("transcript") or "")
    section = render_section(data.get("attachments"))
    if not section:
        return text
    return f"{text.rstrip()}\n\n{section}" if text.strip() else section
