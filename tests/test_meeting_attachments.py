"""Notes, links and screenshots bundled with the meeting transcript."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import meeting_attachments as ma  # noqa: E402
from neon_insert import _read_transcript  # noqa: E402
from sidecar.panel_layout import VIEWS, view_layout, visible_controls  # noqa: E402

STEM = "2026-12-02_16-29-32"


@pytest.fixture
def root(tmp_path):
    rec = tmp_path / "MeetingRecorder" / "Recordings"
    rec.mkdir(parents=True)
    return rec


def test_folder_is_a_sibling_of_recordings_and_stems_are_safe(root):
    assert ma.attachment_dir(STEM, root) == root.parent / "Attachments" / STEM
    for bad in ("", "..", "a b", "x/../../etc"):
        if bad == "x/../../etc":
            assert ma.attachment_dir(bad, root).parent == root.parent / "Attachments"
            continue
        with pytest.raises(ValueError):
            ma.attachment_dir(bad, root)


def test_note_keeps_time_text_and_links(root):
    item = ma.add_note(STEM, "  Deck: https://example.com/deck?x=1 und https://foo.ch/a).  ", 754.2,
                       recordings_root=root)
    assert item["kind"] == "note" and item["at_seconds"] == 754.2
    assert item["urls"] == ["https://example.com/deck?x=1", "https://foo.ch/a"]
    assert ma.counts(STEM, root) == (1, 0)
    with pytest.raises(ValueError):
        ma.add_note(STEM, "   ", 1, recordings_root=root)


def test_capture_screenshot_saves_into_folder_or_returns_none_on_cancel(root):
    calls = []

    def fake_run(cmd, **_kw):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"png")

    item = ma.capture_screenshot(STEM, 65, recordings_root=root, run=fake_run)
    assert calls[0][:3] == ["/usr/sbin/screencapture", "-i", "-x"]
    assert item["file"] == "shot-01-05.png" and (ma.attachment_dir(STEM, root) / item["file"]).is_file()
    second = ma.capture_screenshot(STEM, 65, recordings_root=root, run=fake_run)
    assert second["file"] == "shot-01-05-2.png" and second["id"] != item["id"]
    assert ma.capture_screenshot(STEM, 70, recordings_root=root, run=lambda *a, **k: None) is None  # Esc
    assert ma.counts(STEM, root) == (0, 2)


def test_system_screenshots_inside_the_window_are_copied_once(root, tmp_path):
    shots = tmp_path / "Downloads"
    shots.mkdir()
    start, end = ma.recording_window(STEM, 600)
    files = {
        "Screenshot 2026-12-02 at 16.31.00.png": start + 88,      # during
        "Bildschirmfoto 2026-12-02 um 16.39.40.png": end + 10,    # just after stop: thumbnail delay
        "Screenshot before.png": start - 60,                     # before the meeting
        "Screenshot long after.png": end + 300,
        "holiday.png": start + 100,                              # not a screenshot
    }
    for name, ts in files.items():
        p = shots / name
        p.write_bytes(b"img")
        os.utime(p, (ts, ts))
    # st_birthtime cannot be set; the test filesystem reports creation as now,
    # so read the window from mtime by patching the helper.
    orig = ma._created
    ma._created = lambda p: p.stat().st_mtime
    try:
        added = ma.collect_system_screenshots(STEM, start, end, folder=shots, recordings_root=root)
        again = ma.collect_system_screenshots(STEM, start, end, folder=shots, recordings_root=root)
    finally:
        ma._created = orig
    assert [a["original_name"] for a in added] == ["Screenshot 2026-12-02 at 16.31.00.png",
                                                   "Bildschirmfoto 2026-12-02 um 16.39.40.png"]
    assert added[0]["at_seconds"] == 88 and added[0]["origin"] == "system"
    assert again == []
    assert (shots / "Screenshot 2026-12-02 at 16.31.00.png").exists()  # copied, not moved


def test_descriptions_are_cached_and_failures_leave_them_empty(root):
    ma.add_screenshot(STEM, "a.png", 10, origin="panel", recordings_root=root)
    ma.add_screenshot(STEM, "b.png", 20, origin="panel", recordings_root=root)
    seen = []

    def describe(path):
        seen.append(path.name)
        if path.name == "b.png":
            raise RuntimeError("quota")
        return "Folie   «Roadmap 2027»\nmit drei Phasen"

    assert ma.describe_screenshots(STEM, describe, recordings_root=root) == 1
    assert ma.describe_screenshots(STEM, lambda p: seen.append(p.name) or "", recordings_root=root) == 0
    assert seen == ["a.png", "b.png", "b.png"]  # a.png is not described twice
    items = ma.load_manifest(STEM, root)["items"]
    assert items[0]["description"] == "Folie «Roadmap 2027» mit drei Phasen"
    assert "description" not in items[1]


def test_bundle_renders_a_timestamped_section_after_the_transcript(root, tmp_path):
    assert ma.bundle(STEM, root) is None
    ma.add_screenshot(STEM, "shot-01-05.png", 65, origin="panel", recordings_root=root)
    ma.add_note(STEM, "Link aus dem Chat https://x.ch", 3725, recordings_root=root)
    ma.add_note(STEM, "Offen:\nPreis klären", 12, recordings_root=root)
    data = {"transcript": "[00:01] Ich: Hallo\n[00:05] Anna: Hoi\n", "attachments": ma.bundle(STEM, root)}
    text = ma.transcript_text(data)
    assert text.startswith("[00:01] Ich: Hallo\n[00:05] Anna: Hoi\n\n" + ma.SECTION_HEADING)
    lines = text.split(ma.SECTION_HEADING)[1].strip().splitlines()
    assert lines[0] == "[00:12] Notiz: Offen: Preis klären"
    assert lines[1] == "[01:05] Screenshot shot-01-05.png: ohne Beschreibung"
    assert lines[2] == "[01:02:05] Notiz: Link aus dem Chat https://x.ch"
    assert lines[3].startswith("(Dateien: ")
    # Without attachments nothing changes.
    assert ma.transcript_text({"transcript": "abc"}) == "abc"
    # neon_insert builds content_text through the same formatter.
    path = tmp_path / f"{STEM}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _read_transcript(str(path)) == text


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("size", [(480, 760, False), (1000, 700, False), (1440, 900, True)])
def test_attachment_bar_sits_below_everything_in_every_view(view, size):
    width, height, fullscreen = size
    rects = view_layout(view, width, height, fullscreen=fullscreen)
    assert {"note", "shot"} <= visible_controls(view, fullscreen=fullscreen)
    note, shot = rects["note"], rects["shot"]
    assert note[0] + note[2] < shot[0] and shot[0] + shot[2] <= width
    bar_top = max(note[1] + note[3], shot[1] + shot[3])
    for name, (_x, y, _w, h) in rects.items():
        if name not in {"note", "shot", "help_body"} and h > 0:
            assert y >= bar_top, (name, y, bar_top)


class _Recorder:
    is_recording = True


def _app(root, stem=STEM):
    import meeting_recorder

    app = SimpleNamespace(recorder=_Recorder(), recordings_dir=root, _recording_stem=stem,
                          _recording_started_monotonic=time.monotonic() - 90, _recorder_panel=None)
    for name in ("_recording_offset", "_refresh_attachment_count", "_add_note"):
        setattr(app, name, getattr(meeting_recorder.MeetingRecorderApp, name).__get__(app))
    return app


def test_recorder_note_uses_the_live_offset_and_refuses_other_recordings(root):
    pytest.importorskip("rumps")
    app = _app(root)
    notice = app._add_note(STEM, "https://share.link/x")
    assert notice.startswith("Notiz mit Link bei 01:3")
    assert 89 <= ma.load_manifest(STEM, root)["items"][0]["at_seconds"] <= 92
    with pytest.raises(RuntimeError):
        app._add_note("2026-12-01_10-00-00", "old meeting")
    app.recorder.is_recording = False
    with pytest.raises(RuntimeError):
        app._add_note(STEM, "after stop")


# ---- clipboard screenshots -------------------------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64


class _Board:
    """Fake pasteboard: every copy bumps the change count like NSPasteboard."""

    def __init__(self, data=None):
        self.count, self.data, self.reads = 1, data, 0

    def copy(self, data):
        self.count += 1
        self.data = data

    def read(self, with_data):
        if with_data:
            self.reads += 1
            return self.count, self.data, ".png"
        return self.count, None, ""


def test_clipboard_image_saved_once_with_time_and_origin(root):
    item = ma.save_clipboard_image(STEM, PNG, 125.4, recordings_root=root)
    assert item["origin"] == "clipboard" and item["kind"] == "screenshot" and item["at_seconds"] == 125.4
    path = ma.attachment_dir(STEM, root) / item["file"]
    assert path.read_bytes() == PNG and item["file"] == "shot-02-05-clipboard.png"
    assert ma.save_clipboard_image(STEM, PNG, 130, recordings_root=root) is None  # same image again
    other = ma.save_clipboard_image(STEM, PNG + b"y", 125.2, recordings_root=root)
    assert other["file"] == "shot-02-05-clipboard-2.png"
    assert ma.counts(STEM, root) == (0, 2)
    assert ma.save_clipboard_image(STEM, b"", 1, recordings_root=root) is None
    assert not list(ma.attachment_dir(STEM, root).glob("*.part"))


def test_watcher_ignores_what_was_there_before_and_text_copies():
    board = _Board(PNG)
    watcher = ma.ClipboardImageWatcher(board.read)
    assert watcher.poll() is None  # not started
    watcher.start()
    assert watcher.poll() is None and board.reads == 0  # pre-existing image never reported
    board.copy(None)  # text copy: re-read a few times, then left alone
    assert [watcher.poll() for _ in range(5)] == [None] * 5
    assert board.reads == ma.ClipboardImageWatcher.RETRIES
    board.copy(PNG + b"new")
    assert watcher.poll() == (PNG + b"new", ".png")
    assert watcher.poll() is None  # unchanged clipboard is not re-read
    assert board.reads == ma.ClipboardImageWatcher.RETRIES + 1


def test_watcher_catches_an_image_that_arrives_after_the_change_count():
    board = _Board()
    watcher = ma.ClipboardImageWatcher(board.read)
    watcher.start()
    board.copy(None)  # count bumped, data not ready yet
    assert watcher.poll() is None
    board.data = PNG  # data lands without a further count change
    assert watcher.poll() == (PNG, ".png")
    assert watcher.poll() is None


class _Timer:
    def __init__(self, callback, interval):
        self.callback, self.interval, self.running = callback, interval, False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False


def _clip_app(root):
    import meeting_recorder

    app = _app(root)
    app._start_sidecar_worker = lambda name, target: target()
    for name in ("_start_clipboard_watch", "_stop_clipboard_watch", "_poll_clipboard"):
        setattr(app, name, getattr(meeting_recorder.MeetingRecorderApp, name).__get__(app))
    return app


def test_recorder_saves_clipboard_screenshots_only_while_recording(root):
    pytest.importorskip("rumps")
    board = _Board(PNG)
    app = _clip_app(root)
    app._start_clipboard_watch(reader=board.read, timer_factory=_Timer)
    timer = app._clipboard_timer
    assert timer.running and timer.interval == 1
    app._poll_clipboard()
    assert ma.counts(STEM, root) == (0, 0)  # image from before the recording
    board.copy(PNG + b"shot1")
    app._poll_clipboard()
    items = ma.load_manifest(STEM, root)["items"]
    assert len(items) == 1 and items[0]["origin"] == "clipboard" and 89 <= items[0]["at_seconds"] <= 92
    app._stop_clipboard_watch()
    assert not timer.running and app._clipboard_watcher is None
    board.copy(PNG + b"after")
    app._poll_clipboard()
    assert ma.counts(STEM, root) == (0, 1)


def test_recorder_clipboard_poll_does_nothing_after_recording_stopped(root):
    pytest.importorskip("rumps")
    board = _Board()
    app = _clip_app(root)
    app._start_clipboard_watch(reader=board.read, timer_factory=_Timer)
    app.recorder.is_recording = False
    board.copy(PNG)
    app._poll_clipboard()
    assert ma.counts(STEM, root) == (0, 0)


def test_recorder_survives_a_broken_clipboard_reader(root):
    pytest.importorskip("rumps")
    app = _clip_app(root)

    def broken(_with_data):
        raise RuntimeError("no pasteboard")

    app._start_clipboard_watch(reader=broken, timer_factory=_Timer)
    assert app._clipboard_watcher is None
    app._poll_clipboard()  # no exception
