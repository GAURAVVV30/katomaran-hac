#!/usr/bin/env python3
"""Unified launcher for YOLO-Katomaran Version 2.

Orchestrates existing entry points internally without replacing or deleting them:
- Default (no mode flag): ensures venv/deps/models, checks external MediaMTX,
  starts frontend/server.py (which manages the RTSP broker and spawns run.py per job),
  waits until healthy, and optionally opens the browser.
- --source <file|rtsp://...> --out <dir>: orchestrates visitor-counter/run.py.
- --eval --source <file> --out <dir>: orchestrates visitor-counter/eval.py.
- --test: runs pytest frontend/tests -v.
- --check: verifies environment, models, and configuration without starting services.
- --setup-only: creates venv, installs requirements, and downloads missing models.

Stdlib-only so it works with either system Python or visitor-counter/.venv Python.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "visitor-counter"
FRONTEND_DIR = ROOT_DIR / "frontend"
LIVE_DIR = ROOT_DIR / "live-streaming"
VENV_DIR = BACKEND_DIR / ".venv"
REQUIREMENTS_FILE = BACKEND_DIR / "requirements.txt"
DEFAULT_CONFIG = BACKEND_DIR / "config.json"
DOWNLOAD_MODELS_PY = BACKEND_DIR / "scripts" / "download_models.py"
RUN_PY = BACKEND_DIR / "run.py"
EVAL_PY = BACKEND_DIR / "eval.py"
SERVER_PY = FRONTEND_DIR / "server.py"
REQUIRED_MODELS = ("yolov8n-face.onnx", "w600k_mbf.onnx")
REQUIRED_MODULES = ("cv2", "numpy", "onnx", "onnxruntime", "psutil", "pytest")


def venv_python_path(venv_dir: Path = VENV_DIR) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _can_import_modules(python_exe: Path, modules: tuple[str, ...] = REQUIRED_MODULES) -> bool:
    if not python_exe.is_file():
        return False
    code = "import " + ", ".join(modules)
    proc = subprocess.run([str(python_exe), "-c", code], capture_output=True, text=True)
    return proc.returncode == 0


def _pick_bootstrap_python() -> str:
    """Prefer Python 3.11 or 3.12 when creating a new venv; fall back to current interpreter."""
    if sys.version_info[:2] in ((3, 11), (3, 12)):
        return sys.executable
    import shutil

    for candidate in ("python3.11", "python3.12", "python3", "python"):
        found = shutil.which(candidate)
        if not found:
            continue
        proc = subprocess.run(
            [found, "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            parts = proc.stdout.strip().split()
            if len(parts) == 2 and parts[0] == "3" and parts[1] in ("11", "12"):
                return found
    return sys.executable


def ensure_venv_and_deps(install_if_missing: bool = True) -> Path:
    py = venv_python_path()
    if not py.is_file():
        if not install_if_missing:
            raise RuntimeError(f"Virtual environment not found at {VENV_DIR}. Run `python start.py --setup-only`.")
        bootstrap = _pick_bootstrap_python()
        print(f"[launcher] Creating virtual environment with {bootstrap} -> {VENV_DIR}")
        subprocess.run([bootstrap, "-m", "venv", str(VENV_DIR)], check=True)

    if not _can_import_modules(py):
        if not install_if_missing:
            raise RuntimeError(
                f"Required packages missing in {py}. Run `{py} -m pip install -r {REQUIREMENTS_FILE}`."
            )
        print(f"[launcher] Installing dependencies from {REQUIREMENTS_FILE}...")
        subprocess.run([str(py), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)], check=True)
    return py


def missing_models() -> list[str]:
    models_dir = BACKEND_DIR / "models"
    return [name for name in REQUIRED_MODELS if not (models_dir / name).is_file()]


def ensure_models(python_exe: Path, download_if_missing: bool = True) -> None:
    missing = missing_models()
    if not missing:
        return
    if not download_if_missing:
        raise RuntimeError(f"Missing required model files in {BACKEND_DIR / 'models'}: {', '.join(missing)}")
    print(f"[launcher] Downloading missing models: {', '.join(missing)}")
    subprocess.run([str(python_exe), str(DOWNLOAD_MODELS_PY)], cwd=str(BACKEND_DIR), check=True)


def http_get_json(url: str, timeout_s: float = 1.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
        return None


def wait_for_health(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 15.0) -> tuple[dict | None, dict | None]:
    health_url = f"http://{host}:{port}/api/health"
    live_url = f"http://{host}:{port}/api/live/status"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"frontend/server.py exited early with code {proc.returncode}.")
        health = http_get_json(health_url, timeout_s=0.8)
        if health and health.get("ok"):
            return health, http_get_json(live_url, timeout_s=0.8)
        time.sleep(0.2)
    return None, None


def detect_mediamtx() -> tuple[str, Path | None]:
    """Detect native MediaMTX binary (bundled live-streaming/mediamtx/ first, then PATH)."""
    bin_name = "mediamtx.exe" if os.name == "nt" else "mediamtx"
    bundled = LIVE_DIR / "mediamtx" / bin_name
    if bundled.is_file():
        return "bundled", bundled
    on_path = shutil.which("mediamtx")
    if on_path:
        return "path", Path(on_path)
    return "missing", None


def run_check() -> int:
    print("[launcher] Environment check (no services started)")
    print(f"  Root dir     : {ROOT_DIR}")
    py = venv_python_path()
    venv_ok = py.is_file()
    deps_ok = _can_import_modules(py) if venv_ok else False
    print(f"  Venv Python  : {py} ({'OK' if venv_ok else 'MISSING'})")
    print(f"  Dependencies : {'OK' if deps_ok else 'MISSING'}")
    for entry in (RUN_PY, EVAL_PY, SERVER_PY, LIVE_DIR / "rtsp_server.py", DEFAULT_CONFIG):
        print(f"  Entry point  : {entry.relative_to(ROOT_DIR)} ({'OK' if entry.is_file() else 'MISSING'})")
    miss = missing_models()
    print(f"  Models       : {'OK' if not miss else 'MISSING ' + ', '.join(miss)}")
    mtx_src, mtx_path = detect_mediamtx()
    if mtx_path is not None:
        print(f"  MediaMTX     : FOUND ({mtx_src}: {mtx_path})")
    else:
        print("  MediaMTX     : not found (will fall back to rtsp_server.py)")
    ext_broker = http_get_json("http://127.0.0.1:9997/v3/paths/list", timeout_s=0.6)
    print(f"  RTSP API :9997 : {'RUNNING (external or active)' if ext_broker is not None else 'not running (auto-started on launch)'}")
    all_ok = venv_ok and deps_ok and not miss and all(
        p.is_file() for p in (RUN_PY, EVAL_PY, SERVER_PY, LIVE_DIR / "rtsp_server.py", DEFAULT_CONFIG)
    )
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Single-command launcher for YOLO-Katomaran (orchestrates server, RTSP broker, run.py, and eval.py)."
    )
    ap.add_argument("--host", default="127.0.0.1", help="Frontend server host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Frontend server port (default: 8000)")
    ap.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    ap.add_argument("--no-install", action="store_true", help="Fail instead of creating venv/installing/downloading")

    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check environment, entry points, and models, then exit")
    modes.add_argument("--setup-only", action="store_true", help="Ensure venv, dependencies, and models, then exit")
    modes.add_argument("--test", action="store_true", help="Run pytest frontend/tests -v")
    modes.add_argument("--eval", action="store_true", help="Run visitor-counter/eval.py (requires --source and --out)")

    ap.add_argument("--source", default=None, help="Video file or rtsp:// URL (orchestrates run.py, or eval.py with --eval)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config JSON path (default: visitor-counter/config.json)")
    ap.add_argument("--out", default=None, help="Output directory for --source / --eval runs")
    ap.add_argument("--stop-file", default=None, help="Optional sentinel stop file passed to run.py")
    ap.add_argument("--baseline", default=None, help="Baseline JSON passed to eval.py")
    ap.add_argument("--save-baseline", default=None, help="Save baseline JSON path passed to eval.py")
    ap.add_argument("--repeat", type=int, default=None, help="Repeat count passed to eval.py")
    ap.add_argument("--kill-after", type=float, default=None, help="Crash-test timeout passed to eval.py")
    ap.add_argument("--allow-empty", action="store_true", help="Allow 0-event clips in eval.py")
    return ap


def _terminate_child(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=3)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.check:
        return run_check()

    py = ensure_venv_and_deps(install_if_missing=not args.no_install)
    ensure_models(py, download_if_missing=not args.no_install)

    if args.setup_only:
        print("[launcher] Setup complete.")
        return 0

    if args.test:
        cmd = [str(py), "-m", "pytest", str(FRONTEND_DIR / "tests"), "-v"]
        return subprocess.run(cmd, cwd=str(ROOT_DIR)).returncode

    if args.eval:
        if not args.source or not args.out:
            print("[launcher] --eval requires --source and --out.", file=sys.stderr)
            return 2
        cmd = [
            str(py),
            str(EVAL_PY),
            "--source",
            str(Path(args.source).resolve()),
            "--config",
            str(Path(args.config).resolve()),
            "--out",
            str(Path(args.out).resolve()),
        ]
        if args.baseline:
            cmd += ["--baseline", str(Path(args.baseline).resolve())]
        if args.save_baseline:
            cmd += ["--save-baseline", str(Path(args.save_baseline).resolve())]
        if args.repeat is not None:
            cmd += ["--repeat", str(args.repeat)]
        if args.kill_after is not None:
            cmd += ["--kill-after", str(args.kill_after)]
        if args.allow_empty:
            cmd += ["--allow-empty"]
        return subprocess.run(cmd, cwd=str(BACKEND_DIR)).returncode

    if args.source:
        if not args.out:
            print("[launcher] --source requires --out when running CLI mode.", file=sys.stderr)
            return 2
        src = args.source if "://" in args.source else str(Path(args.source).resolve())
        cmd = [
            str(py),
            str(RUN_PY),
            "--source",
            src,
            "--config",
            str(Path(args.config).resolve()),
            "--out",
            str(Path(args.out).resolve()),
        ]
        if args.stop_file:
            cmd += ["--stop-file", str(Path(args.stop_file).resolve())]
        return subprocess.run(cmd, cwd=str(BACKEND_DIR)).returncode

    # Default mode: start the full live stack via frontend/server.py (which orchestrates MediaMTX/fallback + run.py)
    url = f"http://{args.host}:{args.port}"
    existing = http_get_json(f"{url}/api/health", timeout_s=0.6)
    if existing and existing.get("ok"):
        live = http_get_json(f"{url}/api/live/status", timeout_s=0.6) or {}
        print(f"[launcher] YOLO-Katomaran is already running at {url}")
        print(f"[launcher] RTSP broker: running={live.get('broker_running')} backend={live.get('broker_backend')}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    ext_broker = http_get_json("http://127.0.0.1:9997/v3/paths/list", timeout_s=0.6)
    if ext_broker is not None:
        print("[launcher] Detected running MediaMTX / RTSP API on http://127.0.0.1:9997 (reusing it).")
    else:
        mtx_src, mtx_path = detect_mediamtx()
        if mtx_path is not None:
            print(f"[launcher] Detected native MediaMTX ({mtx_src}: {mtx_path}); starting via dashboard.")
        else:
            print("[launcher] Native MediaMTX not found; dashboard will start built-in RTSP/TCP fallback.")

    print(f"[launcher] Starting YOLO-Katomaran stack at {url} ...")
    proc = subprocess.Popen(
        [str(py), "-u", str(SERVER_PY), "--host", args.host, "--port", str(args.port)],
        cwd=str(ROOT_DIR),
    )

    stopping = {"flag": False}

    def _handle_sig(_signum: int, _frame: object) -> None:
        if not stopping["flag"]:
            stopping["flag"] = True
            print("\n[launcher] Shutting down...")
            _terminate_child(proc)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_sig)

    try:
        health, live = wait_for_health(args.host, args.port, proc)
        if health is None:
            print(f"[launcher] Timed out waiting for {url}/api/health", file=sys.stderr)
            _terminate_child(proc)
            return 1
        backend = (live or {}).get("broker_backend") or "none"
        rtsp_port = (live or {}).get("rtsp_port", 8554)
        api_port = (live or {}).get("api_port", 9997)
        print(f"[launcher] Ready!")
        print(f"  Frontend UI  : {url}")
        print(f"  RTSP Server  : rtsp://127.0.0.1:{rtsp_port}/<path> (backend={backend})")
        print(f"  RTSP API     : http://127.0.0.1:{api_port}/v3/paths/list")
        print("  Press Ctrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(url)
        return proc.wait()
    finally:
        _terminate_child(proc)


if __name__ == "__main__":
    raise SystemExit(main())
