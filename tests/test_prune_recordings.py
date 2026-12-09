import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prune_recordings

OLD = time.time() - 10 * 86400
BIG_MP3 = b"m" * (prune_recordings.MIN_MP3_BYTES + 1)


def _setup(tmp_path, stem="2026-09-01_10-00-00", mp3=True, js=True, hold=False, age=OLD):
    root = tmp_path
    for d in ("Recordings", "Transcripts", "CaptureArchive/" + stem, ".tmp"):
        (root / d).mkdir(parents=True, exist_ok=True)
    wav = root / "Recordings" / f"{stem}.wav"
    wav.write_bytes(b"w" * 2000)
    mic = root / "CaptureArchive" / stem / f"{stem}.mic.wav"
    mic.write_bytes(b"w" * 2000)
    (root / "CaptureArchive" / stem / "capture.json").write_text("{}")
    tmp = root / ".tmp" / f"{stem}.sys.wav"
    tmp.write_bytes(b"w")
    for p in (wav, mic, tmp):
        import os; os.utime(p, (age, age))
    if mp3:
        (root / "Transcripts" / f"{stem}.mp3").write_bytes(BIG_MP3)
    if js:
        (root / "Transcripts" / f"{stem}.json").write_text("{}")
    if hold:
        (root / "Recordings" / f"{stem}.wav.hold").write_text("")
    return root, wav, mic, tmp


def test_deletes_old_wav_and_archive_when_mp3_and_json_exist(tmp_path):
    root, wav, mic, tmp = _setup(tmp_path)
    recs = prune_recordings.prune(root, 7, dry_run=False)
    assert not wav.exists() and not mic.exists() and not mic.parent.exists()
    assert tmp.exists()  # .tmp leftovers never touched
    assert (root / "Transcripts").is_dir() and len(list((root / "Transcripts").iterdir())) == 2
    assert all(r["deleted"] for r in recs)


def test_dry_run_deletes_nothing(tmp_path):
    root, wav, mic, _ = _setup(tmp_path)
    recs = prune_recordings.prune(root, 7, dry_run=True)
    assert wav.exists() and mic.exists()
    assert {r["reason"] for r in recs} == {"dry_run"}


def test_keeps_recent_missing_mp3_missing_json_or_held(tmp_path):
    cases = {
        "too_recent": dict(age=time.time() - 86400),
        "no_mp3": dict(mp3=False),
        "no_transcript_json": dict(js=False),
        "hold_marker": dict(hold=True),
    }
    for i, (reason, kw) in enumerate(cases.items()):
        stem = f"2026-08-0{i+1}_10-00-00"
        root, wav, mic, _ = _setup(tmp_path, stem=stem, **kw)
        recs = [r for r in prune_recordings.prune(root, 7, dry_run=False) if stem in r["path"]]
        assert wav.exists() and mic.exists(), reason
        assert {r["reason"] for r in recs} == {reason}


def test_tiny_mp3_counts_as_missing(tmp_path):
    root, wav, _, _ = _setup(tmp_path, mp3=False)
    (root / "Transcripts" / f"{wav.stem}.mp3").write_bytes(b"x")
    prune_recordings.prune(root, 7, dry_run=False)
    assert wav.exists()


def _mp3_setup(root, stem, js=True, hold=None):
    for d in ("Recordings", "Transcripts"):
        (root / d).mkdir(parents=True, exist_ok=True)
    mp3 = root / "Transcripts" / f"{stem}.mp3"
    mp3.write_bytes(BIG_MP3)
    if js:
        (root / "Transcripts" / f"{stem}.json").write_text("{}")
    if hold == "wav":
        (root / "Recordings" / f"{stem}.wav.hold").write_text("")
    elif hold == "mp3":
        (root / "Transcripts" / f"{stem}.mp3.hold").write_text("")
    return mp3


def test_mp3_older_than_window_is_deleted_transcript_kept(tmp_path):
    mp3 = _mp3_setup(tmp_path, "2026-01-05_10-00-00")
    now = time.mktime((2026, 6, 1, 0, 0, 0, 0, 0, -1))
    recs = prune_recordings.prune_mp3(tmp_path, 90, dry_run=False, now=now)
    assert not mp3.exists()
    assert (tmp_path / "Transcripts" / "2026-01-05_10-00-00.json").exists()
    assert recs[0]["deleted"] and recs[0]["action"] == "prune_mp3"


def test_mp3_age_comes_from_stem_not_mtime(tmp_path):
    # Freshly rewritten (mtime = now) but recorded 200 days ago: still deleted.
    mp3 = _mp3_setup(tmp_path, "2026-01-05_10-00-00")
    now = time.mktime((2026, 7, 24, 0, 0, 0, 0, 0, -1))
    prune_recordings.prune_mp3(tmp_path, 90, dry_run=False, now=now)
    assert not mp3.exists()


def test_mp3_kept_when_recent_held_untranscribed_or_dry_run(tmp_path):
    now = time.mktime((2026, 6, 1, 0, 0, 0, 0, 0, -1))
    cases = {
        "too_recent": dict(stem="2026-05-20_10-00-00"),
        "no_transcript_json": dict(stem="2026-01-06_10-00-00", js=False),
        "hold_marker": dict(stem="2026-01-07_10-00-00", hold="wav"),
    }
    for reason, kw in cases.items():
        stem = kw.pop("stem")
        mp3 = _mp3_setup(tmp_path, stem, **kw)
        rec = [r for r in prune_recordings.prune_mp3(tmp_path, 90, dry_run=False, now=now) if stem in r["path"]]
        assert mp3.exists(), reason
        assert rec[0]["reason"] == reason
    held = _mp3_setup(tmp_path, "2026-01-08_10-00-00", hold="mp3")
    dry = _mp3_setup(tmp_path, "2026-01-09_10-00-00")
    recs = {r["path"]: r for r in prune_recordings.prune_mp3(tmp_path, 90, dry_run=True, now=now)}
    assert held.exists() and recs[str(held)]["reason"] == "hold_marker"
    assert dry.exists() and recs[str(dry)]["reason"] == "dry_run"


def test_wav_only_run_never_touches_mp3(tmp_path):
    root, wav, mic, _ = _setup(tmp_path, stem="2025-01-01_10-00-00")
    prune_recordings.prune(root, 7, dry_run=False)
    assert (root / "Transcripts" / "2025-01-01_10-00-00.mp3").exists()
