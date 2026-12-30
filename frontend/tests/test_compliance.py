"""Hackathon compliance & regression tests for YOLO-Katomaran Version 2.

Covers:
- Default config.json integrity & model presence (person_tracking_enabled=false)
- Entry/exit event schema, crop decodability, and SQLite <-> JSONL <-> events.log parity
- Duplicate event prevention across flushes
- Process interruption / crash recovery (torn JSONL, missing log line, orphan/tmp crops)
- Multiple visitors & identity persistence across Store restarts
- Live-stream graceful stop closes open visits at last_t; interrupted file run skips finish()
- External MediaMTX detection avoids spawning fallback broker (zero port conflict)
- CLI --help compatibility for run.py and eval.py
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = PROJECT_ROOT / "visitor-counter"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(FRONTEND_DIR))

from eval import check_output
from live import LiveStreamManager
from vcount.pipeline import run as run_pipeline
from vcount.recognition import Gallery
from vcount.store import Store
from vcount.visits import Event, Visits


def _dummy_crop(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)


def test_default_config_preserves_face_only_and_models_exist():
    cfg_path = BACKEND_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["person_tracking_enabled"] is False
    assert cfg["detection_frame_skip"] == 2
    assert cfg["det_input_size"] == 640
    assert cfg["det_conf"] == 0.5
    assert cfg["min_face_px"] == 32
    assert cfg["track_max_age_s"] == 1.0
    assert cfg["exit_grace_s"] == 2.0
    assert cfg["registration_min_quality"] == 0.5
    assert cfg["match_threshold"] == 0.4
    assert cfg["num_threads"] == 0
    for name, rel in cfg["models"].items():
        assert not Path(rel).is_absolute(), f"Model path '{name}' must be relative: {rel}"
        assert (BACKEND_DIR / rel).is_file(), f"Missing model file for '{name}': {rel}"


def test_event_schema_deduplication_and_store_consistency(tmp_path: Path):
    store = Store(tmp_path)
    try:
        emb = np.ones(512, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        fid = store.add_face(emb, 1.0)
        entry = Event(fid, "entry", 1.234, np.array([10, 20, 50, 70]), _dummy_crop(1))
        exit_ = Event(fid, "exit", 5.678, np.array([12, 22, 52, 72]), _dummy_crop(2))

        # Replay duplicate events in same and subsequent flushes.
        store.add_event(entry)
        store.add_event(entry)
        store.flush()
        store.add_event(entry)
        store.add_event(exit_)
        store.add_event(exit_)
        store.flush()
    finally:
        store.close()

    problems, summary = check_output(tmp_path)
    assert problems == [], f"Unexpected output problems: {problems}"
    assert summary == {"events": 2, "visitors": 1, "faces_table": 1}

    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(events) == 2
    for ev in events:
        assert set(ev.keys()) == {"face_id", "event", "video_time_s", "bbox", "crop"}
        assert isinstance(ev["face_id"], int)
        assert ev["event"] in ("entry", "exit")
        assert isinstance(ev["bbox"], list) and len(ev["bbox"]) == 4 and all(isinstance(x, int) for x in ev["bbox"])
        assert ev["crop"].startswith("logs/entries/" if ev["event"] == "entry" else "logs/exits/")
        assert cv2.imread(str(tmp_path / ev["crop"])) is not None


def test_crash_recovery_reconciles_jsonl_log_and_orphans(tmp_path: Path):
    store = Store(tmp_path)
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    fid = store.add_face(emb, 2.0)
    store.add_event(Event(fid, "entry", 2.0, np.array([1, 2, 30, 40]), _dummy_crop(10)))
    store.add_event(Event(fid, "exit", 4.0, np.array([2, 3, 32, 42]), _dummy_crop(11)))
    store.close()

    # Simulate crash artifacts: torn JSONL line, missing events.log content, orphan jpg + leftover tmp jpg.
    (tmp_path / "events.jsonl").write_text('{"face_id": 1, "event": "ent', encoding="utf-8")
    (tmp_path / "events.log").write_text("", encoding="utf-8")
    orphan = tmp_path / "logs" / "entries" / "2026-12-30" / "orphan_entry_9.99.jpg"
    leftover_tmp = tmp_path / "logs" / "exits" / "2026-12-30" / ".9_exit_1.00.123.456.tmp.jpg"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    leftover_tmp.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(orphan), _dummy_crop(99))
    leftover_tmp.write_bytes(b"partial")

    reopened = Store(tmp_path)
    try:
        assert not orphan.exists()
        assert not leftover_tmp.exists()
    finally:
        reopened.close()

    problems, summary = check_output(tmp_path)
    assert problems == [], f"Unexpected recovery problems: {problems}"
    assert summary == {"events": 2, "visitors": 1, "faces_table": 1}


def test_multiple_visitors_identity_persistence_across_restart(tmp_path: Path):
    e1 = np.zeros(512, dtype=np.float32)
    e1[0] = 1.0
    e2 = np.zeros(512, dtype=np.float32)
    e2[1] = 1.0

    store1 = Store(tmp_path)
    try:
        fid1 = store1.add_face(e1, 1.0)
        fid2 = store1.add_face(e2, 2.0)
        assert fid1 != fid2
    finally:
        store1.close()

    store2 = Store(tmp_path)
    try:
        loaded = store2.load_faces()
        assert [fid for fid, _ in loaded] == [fid1, fid2]
        gal = Gallery(threshold=0.4)
        for fid, emb in loaded:
            gal.add(fid, emb)
        m1, s1 = gal.match(e1)
        m2, s2 = gal.match(e2)
        assert m1 == fid1 and s1 > 0.99
        assert m2 == fid2 and s2 > 0.99
    finally:
        store2.close()


def test_visits_close_all_uses_last_seen_timestamp():
    visits = Visits(exit_grace_s=2.0)
    ev_in = visits.seen(1, 10.0, np.array([0, 0, 10, 10]), _dummy_crop(1), 10.0, np.array([0, 0, 10, 10]), _dummy_crop(1))
    assert ev_in is not None and ev_in.event == "entry" and ev_in.video_time_s == 10.0
    assert visits.seen(1, 12.5, np.array([1, 1, 11, 11]), _dummy_crop(2), 10.0, np.array([0, 0, 10, 10]), _dummy_crop(1)) is None
    closed = visits.close_all()
    assert len(closed) == 1
    assert closed[0].event == "exit"
    assert closed[0].video_time_s == 12.5  # stamped at last observed sighting, never stop time


def test_interrupted_file_run_does_not_call_finish():
    finished = {"called": False}
    stop = threading.Event()

    class _FakeFileSource:
        ended = False
        frames_read = 0

        def read(self, timeout=0.5):
            if stop.is_set():
                return None
            self.frames_read += 1
            return np.zeros((16, 16, 3), dtype=np.uint8), float(self.frames_read), time.perf_counter()

    class _FakePipeline:
        skip = 1

        def process(self, _frame, _t):
            stop.set()

        def finish(self):
            finished["called"] = True

    metrics = run_pipeline(_FakePipeline(), _FakeFileSource(), stop)
    assert finished["called"] is False
    assert metrics["frames_processed"] == 1


def test_live_manager_detects_external_mediamtx_without_spawning(monkeypatch):
    import live as live_mod

    mgr = LiveStreamManager(rtsp_port=28554, api_port=29997)
    spawned = []
    monkeypatch.setattr(live_mod.subprocess, "Popen", lambda *a, **kw: spawned.append(a))
    monkeypatch.setattr(live_mod, "fetch_mediamtx_paths", lambda *_a, **_kw: (True, [{"name": "live", "ready": True}], None))

    status = mgr.ensure_broker()
    assert status["broker_running"] is True
    assert status["broker_managed"] is False
    assert status["broker_backend"] == "external-mediamtx"
    assert spawned == [], "Must not spawn fallback broker when external MediaMTX is reachable"


def test_find_mediamtx_binary_falls_back_to_path(monkeypatch, tmp_path: Path):
    import live as live_mod

    fake_bin = tmp_path / "mediamtx"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(live_mod, "MEDIAMTX_EXE", tmp_path / "missing_bundled_mediamtx")
    monkeypatch.setattr(live_mod.shutil, "which", lambda name: str(fake_bin) if name == "mediamtx" else None)

    assert live_mod.find_mediamtx_binary() == fake_bin


def test_live_manager_recovers_from_dead_broker_proc(monkeypatch):
    import live as live_mod

    mgr = live_mod.LiveStreamManager(rtsp_port=28554, api_port=29997)
    mgr._mediamtx_blocked = True

    class _DeadProc:
        pid = 11111
        returncode = 0

        def poll(self):
            return 0

    class _AliveProc:
        pid = 22222
        returncode = None

        def poll(self):
            return None

    mgr._broker_proc = _DeadProc()
    mgr._broker_backend = "python-rtsp-fallback"
    spawned = []
    monkeypatch.setattr(live_mod.subprocess, "Popen", lambda cmd, **kw: (spawned.append(cmd), _AliveProc())[1])
    checks = {"n": 0}
    monkeypatch.setattr(mgr, "_is_broker_running", lambda: (checks.__setitem__("n", checks["n"] + 1) or checks["n"] >= 2, []))

    st = mgr.ensure_broker()
    assert len(spawned) == 1
    assert st["broker_running"] is True
    assert st["broker_managed"] is True
    assert st["broker_backend"] == "python-rtsp-fallback"


def test_cli_help_compatibility():
    for script, expected in (
        ("run.py", ["--source", "--config", "--out", "--stop-file"]),
        ("eval.py", ["--source", "--config", "--out", "--save-baseline", "--baseline", "--repeat", "--kill-after", "--allow-empty"]),
    ):
        proc = subprocess.run(
            [sys.executable, str(BACKEND_DIR / script), "--help"],
            cwd=str(BACKEND_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in expected:
            assert flag in proc.stdout, f"{script} --help missing {flag}"
