"""Tests for the unified YOLO-Katomaran launcher (start.py)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import start as launcher


def test_launcher_preserves_all_underlying_entry_points():
    assert launcher.RUN_PY.is_file()
    assert launcher.EVAL_PY.is_file()
    assert launcher.SERVER_PY.is_file()
    assert (launcher.LIVE_DIR / "rtsp_server.py").is_file()
    assert launcher.DEFAULT_CONFIG.is_file()


def test_launcher_check_exits_zero():
    assert launcher.run_check() == 0


def test_launcher_help_documents_modes():
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "start.py"), "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--check", "--setup-only", "--test", "--eval", "--source", "--out", "--no-browser", "--port"):
        assert flag in proc.stdout


def test_launcher_orchestrates_run_eval_and_test(monkeypatch, tmp_path: Path):
    calls: list[tuple[list[str], str | None]] = []

    class _Res:
        returncode = 0

    def fake_run(cmd, cwd=None, **_kw):
        calls.append((list(cmd), cwd))
        return _Res()

    monkeypatch.setattr(launcher, "ensure_venv_and_deps", lambda **_kw: Path(sys.executable))
    monkeypatch.setattr(launcher, "ensure_models", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    assert launcher.main(["--test"]) == 0
    assert "pytest" in calls[-1][0]

    assert launcher.main(["--source", str(tmp_path / "a.mp4"), "--out", str(tmp_path / "out")]) == 0
    assert calls[-1][0][1] == str(launcher.RUN_PY)

    assert launcher.main(["--eval", "--source", str(tmp_path / "a.mp4"), "--out", str(tmp_path / "out"), "--allow-empty"]) == 0
    assert calls[-1][0][1] == str(launcher.EVAL_PY)
    assert "--allow-empty" in calls[-1][0]


def test_launcher_default_mode_orchestrates_server(monkeypatch):
    spawned: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd, **_kw):
            spawned.append(list(cmd))
            self.returncode = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            self.returncode = 0

    monkeypatch.setattr(launcher, "ensure_venv_and_deps", lambda **_kw: Path(sys.executable))
    monkeypatch.setattr(launcher, "ensure_models", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher, "http_get_json", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher, "wait_for_health", lambda *_a, **_kw: ({"ok": True}, {"broker_backend": "python-rtsp-fallback", "rtsp_port": 8554, "api_port": 9997}))
    monkeypatch.setattr(launcher.subprocess, "Popen", _FakeProc)

    assert launcher.main(["--no-browser", "--port", "8123"]) == 0
    assert len(spawned) == 1
    assert str(launcher.SERVER_PY) in spawned[0]
    assert "8123" in spawned[0]
