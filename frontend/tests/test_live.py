"""Unit tests for live RTSP validation, LiveSource PTS guard/reconnects, and live telemetry."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "frontend"))
sys.path.insert(0, str(PROJECT_ROOT / "visitor-counter"))

from live import validate_rtsp_url, validate_stream_name
from telemetry import build_telemetry
from vcount.pipeline import run as run_pipeline
from vcount.source import LiveSource


def test_validate_rtsp_url_accepts_and_rejects():
    assert validate_rtsp_url("  rtsp://127.0.0.1:8554/live  ") == "rtsp://127.0.0.1:8554/live"
    assert validate_rtsp_url("rtsps://cam.local/stream1") == "rtsps://cam.local/stream1"
    for bad in ("", "http://127.0.0.1:8554/live", "file:///c:/a.mp4", "rtsp://"):
        with pytest.raises(ValueError):
            validate_rtsp_url(bad)


def test_validate_stream_name():
    assert validate_stream_name("live") == "live"
    assert validate_stream_name("/cam_01-a.b/") == "cam_01-a.b"
    for bad in ("../evil", "a/b", "bad name", "x" * 60):
        with pytest.raises(ValueError):
            validate_stream_name(bad)


class _FakeCap:
    """Fake VideoCapture simulating stuck/NaN/looping PTS and disconnects."""

    def __init__(self, pts_seq, opened=True, frame_delay_s=0.0):
        self._pts_seq = list(pts_seq)
        self._opened = opened
        self._frame_delay_s = frame_delay_s
        self._idx = 0
        self._last_pts = 0.0

    def isOpened(self):
        return self._opened

    def read(self):
        if self._idx >= len(self._pts_seq):
            return False, None
        if self._frame_delay_s:
            time.sleep(self._frame_delay_s)
        self._last_pts = self._pts_seq[self._idx]
        self._idx += 1
        return True, np.zeros((16, 16, 3), dtype=np.uint8)

    def get(self, _prop):
        return self._last_pts

    def release(self):
        self._opened = False


def test_live_source_monotonic_pts_with_stuck_nan_and_backwards_jumps():
    caps = [
        _FakeCap([], opened=False),  # failed first open
        _FakeCap([0.0, 0.0, float("nan"), 100.0, 50.0, 200.0], frame_delay_s=0.03),
        _FakeCap([0.0, 100.0], frame_delay_s=0.03),
    ]
    idx = {"i": 0}

    def opener(_url):
        i = idx["i"]
        idx["i"] += 1
        return caps[i] if i < len(caps) else _FakeCap([], opened=False)

    src = LiveSource("rtsp://example/live", open_capture=opener, reconnect_s=0.02)
    try:
        ts = []
        deadline = time.monotonic() + 2.0
        while len(ts) < 6 and time.monotonic() < deadline:
            item = src.read(timeout=0.1)
            if item is not None:
                ts.append(item[1])
        st = src.status()
    finally:
        src.close()

    assert len(ts) >= 4
    assert all(b > a for a, b in zip(ts, ts[1:])), f"Timestamps must strictly increase: {ts}"
    assert st["reconnects"] >= 1


def test_pipeline_run_live_calls_finish_and_status_callback():
    finished = {"called": False}
    statuses = []
    stop = threading.Event()

    class _FakePipeline:
        skip = 1

        def process(self, _frame, _t):
            stop.set()

        def finish(self):
            finished["called"] = True

    src = LiveSource(
        "rtsp://example/live",
        open_capture=lambda _u: _FakeCap([0.0, 100.0, 200.0]),
        reconnect_s=0.05,
    )
    try:
        metrics = run_pipeline(_FakePipeline(), src, stop, status_callback=statuses.append, status_interval_s=0.0)
    finally:
        src.close()

    assert finished["called"] is True
    assert metrics["frames_processed"] >= 1
    assert len(statuses) >= 2
    assert statuses[-1]["is_live"] is True
    assert "connected" in statuses[-1]


def test_build_telemetry_reads_live_status_json(tmp_path: Path):
    (tmp_path / "live_status.json").write_text(
        json.dumps(
            {
                "is_live": True,
                "connected": True,
                "reconnects": 0,
                "frames_read": 42,
                "frames_processed": 30,
                "fps": 3.5,
                "last_video_t": 9.25,
            }
        ),
        encoding="utf-8",
    )
    telem = build_telemetry(tmp_path, status="running")
    assert telem["last_video_t"] == 9.25
    assert telem["live_status"]["connected"] is True
    assert telem["live_status"]["frames_processed"] == 30


def test_live_manager_caches_blocked_mediamtx_and_falls_back(monkeypatch):
    import live as live_mod

    mgr = live_mod.LiveStreamManager(rtsp_port=28554, api_port=29997)
    calls = []

    class _FakeProc:
        def __init__(self, args):
            self.pid = 99999
            self.args = args
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        calls.append(cmd[0])
        if cmd[0] == str(live_mod.MEDIAMTX_EXE):
            raise OSError("blocked by policy")
        return _FakeProc(cmd)

    monkeypatch.setattr(live_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(live_mod, "fetch_mediamtx_paths", lambda *_a, **_kw: (False, [], None))

    # First call: tries mediamtx once, caches _mediamtx_blocked, starts fallback.
    # Make API appear up immediately on second check.
    api_checks = {"n": 0}

    def fake_is_running():
        api_checks["n"] += 1
        return (api_checks["n"] >= 2, [])

    monkeypatch.setattr(mgr, "_is_broker_running", fake_is_running)
    st = mgr.ensure_broker()
    assert mgr._mediamtx_blocked is True
    assert st["broker_backend"] == "python-rtsp-fallback"
    assert str(live_mod.MEDIAMTX_EXE) in calls

    # Second call after clearing _broker_proc: must NOT retry blocked mediamtx.exe
    mgr._broker_proc = None
    calls.clear()
    api_checks["n"] = 0
    st2 = mgr.ensure_broker()
    assert str(live_mod.MEDIAMTX_EXE) not in calls
    assert st2["broker_backend"] == "python-rtsp-fallback"


def test_write_json_atomic_retries_transient_permission_error(tmp_path: Path, monkeypatch):
    import run as run_mod

    target = tmp_path / "live_status.json"
    real_replace = run_mod.os.replace
    attempts = {"n": 0}

    def flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError(5, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(run_mod.os, "replace", flaky_replace)
    run_mod._write_json_atomic(target, {"ok": True, "seq": 7}, retries=6, base_delay=0.001)

    assert attempts["n"] == 4
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True, "seq": 7}
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_json_atomic_cleans_tmp_on_persistent_permission_error(tmp_path: Path, monkeypatch):
    import run as run_mod

    target = tmp_path / "live_status.json"

    def always_denied(_src, _dst):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(run_mod.os, "replace", always_denied)
    with pytest.raises(PermissionError):
        run_mod._write_json_atomic(target, {"ok": False}, retries=3, base_delay=0.001)

    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_json_atomic_concurrent_read_write_stress(tmp_path: Path):
    import run as run_mod
    from telemetry import read_live_status

    target = tmp_path / "live_status.json"
    run_mod._write_json_atomic(target, {"seq": 0})
    stop = threading.Event()
    errors: list[BaseException] = []

    def reader():
        try:
            while not stop.is_set():
                data = read_live_status(tmp_path)
                if data is not None:
                    assert isinstance(data.get("seq"), int)
                time.sleep(0.002)
        except BaseException as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    threads = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
    for t in threads:
        t.start()

    try:
        for i in range(1, 201):
            run_mod._write_json_atomic(target, {"seq": i})
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=2.0)

    assert errors == []
    assert json.loads(target.read_text(encoding="utf-8"))["seq"] == 200
    assert list(tmp_path.glob("*.tmp")) == []


def test_store_reconcile_jsonl_retries_transient_permission_error(tmp_path: Path, monkeypatch):
    import vcount.store as store_mod

    (tmp_path / "events.jsonl").write_text("", encoding="utf-8")
    real_replace = store_mod.os.replace
    attempts = {"n": 0}

    def flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError(5, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(store_mod.os, "replace", flaky_replace)
    monkeypatch.setattr(store_mod.time, "sleep", lambda _s: None)

    store = store_mod.Store(tmp_path)
    try:
        assert attempts["n"] == 4
        assert list(tmp_path.glob("*.tmp")) == []
    finally:
        store.close()

