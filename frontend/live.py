"""Local RTSP broker (MediaMTX with pure-Python fallback) and FFmpeg test publisher manager."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import psutil

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
LIVE_DIR = PROJECT_ROOT / "live-streaming"
MEDIAMTX_BIN_NAME = "mediamtx.exe" if os.name == "nt" else "mediamtx"
MEDIAMTX_EXE = LIVE_DIR / "mediamtx" / MEDIAMTX_BIN_NAME
MEDIAMTX_CFG = LIVE_DIR / "mediamtx.yml"
FALLBACK_BROKER = LIVE_DIR / "rtsp_server.py"


def find_mediamtx_binary() -> Path | None:
    """Return the native MediaMTX binary (bundled live-streaming/mediamtx/ first, then PATH)."""
    if MEDIAMTX_EXE.is_file():
        return MEDIAMTX_EXE
    on_path = shutil.which("mediamtx")
    return Path(on_path) if on_path else None

RTSP_URL_RE = re.compile(r"^rtsps?://[^\s/]+(?::\d+)?(?:/[^\s]*)?$", re.IGNORECASE)
STREAM_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,48}$")


def validate_rtsp_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not RTSP_URL_RE.match(cleaned):
        raise ValueError("RTSP URL must start with rtsp:// or rtsps:// and include a host.")
    return cleaned


def validate_stream_name(name: str) -> str:
    cleaned = (name or "live").strip().strip("/")
    if not STREAM_NAME_RE.match(cleaned):
        raise ValueError("Stream path must be 1-48 chars using letters, numbers, '.', '_', or '-'.")
    return cleaned


def fetch_mediamtx_paths(api_url: str = "http://127.0.0.1:9997", timeout_s: float = 1.0) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Query MediaMTX-compatible /v3/paths/list API."""
    try:
        with urlopen(f"{api_url.rstrip('/')}/v3/paths/list", timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("items") or []
        return True, items, None
    except (URLError, OSError, json.JSONDecodeError) as exc:
        return False, [], str(exc)


def probe_rtsp_stream(url: str, timeout_ms: int = 4000) -> dict[str, Any]:
    """Verify an RTSP URL is reachable and decode one frame to read dimensions/FPS."""
    url = validate_rtsp_url(url)
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms]
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    meta: dict[str, Any] = {
        "url": url,
        "reachable": False,
        "width": None,
        "height": None,
        "fps": None,
        "error": None,
    }
    try:
        if not cap.isOpened():
            meta["error"] = "Unable to open RTSP stream."
            return meta
        ok, frame = cap.read()
        if not ok or frame is None:
            meta["error"] = "Stream opened but no video frame was received."
            return meta
        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        meta.update(
            {
                "reachable": True,
                "width": int(w),
                "height": int(h),
                "fps": round(fps, 2) if fps > 0 and fps < 240 else None,
            }
        )
        return meta
    finally:
        cap.release()


def _terminate_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    children: list[psutil.Process] = []
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    for c in children:
        try:
            c.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        for c in children:
            try:
                if c.is_running():
                    c.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            proc.kill()
        except OSError:
            pass


class LiveStreamManager:
    """Manages an optional local RTSP broker (MediaMTX or Python fallback) and FFmpeg test publisher."""

    def __init__(self, rtsp_port: int = 8554, api_port: int = 9997) -> None:
        self.rtsp_port = rtsp_port
        self.api_port = api_port
        self.api_url = f"http://127.0.0.1:{api_port}"
        self.lock = threading.Lock()
        self._broker_proc: subprocess.Popen[str] | None = None
        self._broker_backend: str | None = None
        self._broker_note: str | None = None
        self._mediamtx_blocked: bool = False
        self._pub_proc: subprocess.Popen[str] | None = None
        self._pub_info: dict[str, Any] | None = None
        self._pub_stderr_tail: list[str] = []

    def _is_broker_running(self) -> tuple[bool, list[dict[str, Any]]]:
        ok, items, _ = fetch_mediamtx_paths(self.api_url, timeout_s=0.6)
        return ok, items

    def status(self) -> dict[str, Any]:
        with self.lock:
            pub_alive = self._pub_proc is not None and self._pub_proc.poll() is None
            if not pub_alive and self._pub_proc is not None:
                self._pub_proc = None
                self._pub_info = None
            broker_managed = self._broker_proc is not None and self._broker_proc.poll() is None
            backend = self._broker_backend if broker_managed else None
            note = self._broker_note
            pub_info = dict(self._pub_info) if pub_info_ok(pub_alive, self._pub_info) else None

        api_ok, paths = self._is_broker_running()
        if api_ok and backend is None:
            backend = "external-mediamtx"
        return {
            "broker_running": api_ok,
            "broker_managed": broker_managed,
            "broker_backend": backend,
            "broker_note": note,
            "rtsp_port": self.rtsp_port,
            "api_port": self.api_port,
            "paths": paths,
            "publisher": pub_info,
        }

    def ensure_broker(self) -> dict[str, Any]:
        api_ok, _ = self._is_broker_running()
        if api_ok:
            return self.status()

        with self.lock:
            self._broker_note = None
            if self._broker_proc is not None and self._broker_proc.poll() is not None:
                self._broker_proc = None
                self._broker_backend = None
            # Prefer native MediaMTX binary (bundled or on PATH) when present and allowed by OS policy.
            mtx_bin = None if self._mediamtx_blocked else find_mediamtx_binary()
            if mtx_bin is not None and MEDIAMTX_CFG.is_file():
                try:
                    proc = subprocess.Popen(
                        [str(mtx_bin), str(MEDIAMTX_CFG)],
                        cwd=str(LIVE_DIR),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        text=True,
                    )
                    self._broker_proc = proc
                    self._broker_backend = "mediamtx"
                except OSError as exc:
                    self._mediamtx_blocked = True
                    self._broker_proc = None
                    self._broker_backend = None
                    self._broker_note = f"MediaMTX blocked by OS policy ({exc}); using built-in Python RTSP/TCP broker."

            if self._broker_proc is None:
                self._start_fallback_broker_locked()

        # Wait briefly for API port to come up; detect early crash immediately.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            api_ok, _ = self._is_broker_running()
            if api_ok:
                break
            with self.lock:
                proc = self._broker_proc
                backend = self._broker_backend
            if proc is not None and proc.poll() is not None:
                if backend == "mediamtx":
                    with self.lock:
                        self._mediamtx_blocked = True
                        self._broker_proc = None
                        self._broker_backend = None
                        self._broker_note = (
                            f"MediaMTX exited early (code {proc.returncode}); using built-in Python RTSP/TCP broker."
                        )
                        self._start_fallback_broker_locked()
                    deadline = time.monotonic() + 5.0
                    continue
                raise RuntimeError(f"RTSP broker exited early with code {proc.returncode}.")
            time.sleep(0.2)
        return self.status()

    def _start_fallback_broker_locked(self) -> None:
        if not FALLBACK_BROKER.is_file():
            raise RuntimeError("Neither MediaMTX nor fallback rtsp_server.py is available.")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(FALLBACK_BROKER),
                "--rtsp-port",
                str(self.rtsp_port),
                "--api-port",
                str(self.api_port),
            ],
            cwd=str(LIVE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._broker_proc = proc
        self._broker_backend = "python-rtsp-fallback"
        if self._broker_note is None:
            self._broker_note = "Using built-in Python RTSP/TCP broker (MediaMTX-compatible API)."

    def start_publisher(self, video_path: Path, stream_name: str = "live", loop: bool = True) -> dict[str, Any]:
        stream_name = validate_stream_name(stream_name)
        if not video_path.is_file():
            raise ValueError("Sample video file not found.")
        self.ensure_broker()

        with self.lock:
            if self._pub_proc is not None and self._pub_proc.poll() is None:
                _terminate_tree(self._pub_proc)
                self._pub_proc = None
                self._pub_info = None

            rtsp_url = f"rtsp://127.0.0.1:{self.rtsp_port}/{stream_name}"
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-re"]
            if loop:
                cmd += ["-stream_loop", "-1"]
            cmd += [
                "-i",
                str(video_path),
                "-c:v",
                "copy",
                "-an",
                "-f",
                "rtsp",
                "-rtsp_transport",
                "tcp",
                rtsp_url,
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self._pub_proc = proc
            self._pub_stderr_tail = []
            stderr_tail = self._pub_stderr_tail
            self._pub_info = {
                "pid": proc.pid,
                "source_name": video_path.name,
                "stream_name": stream_name,
                "rtsp_url": rtsp_url,
                "loop": bool(loop),
            }

        # Continuously drain FFmpeg stderr so the OS pipe buffer never fills and deadlocks live streams.
        def _drain_stderr(stream: Any, target: list[str]) -> None:
            if stream is None:
                return
            for line in stream:
                cleaned = line.rstrip("\r\n")
                if cleaned:
                    target.append(cleaned)
                    if len(target) > 50:
                        del target[:-50]

        t_err = threading.Thread(target=_drain_stderr, args=(proc.stderr, stderr_tail), daemon=True)
        t_err.start()

        # Wait up to 4s for path to appear ready in broker API
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                t_err.join(timeout=1.0)
                err = "\n".join(stderr_tail[-10:])
                with self.lock:
                    self._pub_proc = None
                    self._pub_info = None
                raise RuntimeError(f"FFmpeg publisher exited early: {err.strip() or proc.returncode}")
            ok, paths, _ = fetch_mediamtx_paths(self.api_url, timeout_s=0.5)
            if ok and any(p.get("name") == stream_name and p.get("ready") for p in paths):
                break
            time.sleep(0.2)

        return self.status()

    def stop_publisher(self) -> dict[str, Any]:
        with self.lock:
            proc = self._pub_proc
            self._pub_proc = None
            self._pub_info = None
        _terminate_tree(proc)
        return self.status()

    def shutdown(self) -> None:
        with self.lock:
            pub = self._pub_proc
            broker = self._broker_proc
            self._pub_proc = None
            self._pub_info = None
            self._broker_proc = None
        _terminate_tree(pub)
        _terminate_tree(broker)


def pub_info_ok(alive: bool, info: dict[str, Any] | None) -> bool:
    return alive and info is not None
