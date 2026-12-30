"""Lightweight decoupled HTTP + SSE server bridging the UI to visitor-counter/run.py.

Uses only Python stdlib + packages already installed in visitor-counter/.venv (cv2, psutil).
Never modifies visitor-counter/ files or models.
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import psutil

from live import LiveStreamManager, probe_rtsp_stream, validate_rtsp_url
from telemetry import build_telemetry

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
STATIC_DIR = FRONTEND_DIR / "static"
UPLOADS_DIR = FRONTEND_DIR / "uploads"
RUNS_DIR = FRONTEND_DIR / "runs"
SAMPLES_DIR = PROJECT_ROOT / "Video Datasets"
BACKEND_DIR = PROJECT_ROOT / "visitor-counter"
BACKEND_RUN_PY = BACKEND_DIR / "run.py"
BACKEND_CONFIG = BACKEND_DIR / "config.json"

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")

CONFIG_LIMITS: dict[str, tuple[type, float, float]] = {
    "detection_frame_skip": (int, 1, 30),
    "det_input_size": (int, 320, 1280),
    "det_conf": (float, 0.1, 0.95),
    "min_face_px": (int, 12, 320),
    "track_max_age_s": (float, 0.1, 10.0),
    "exit_grace_s": (float, 0.2, 30.0),
    "registration_min_quality": (float, 0.1, 0.95),
    "match_threshold": (float, 0.1, 0.95),
    "num_threads": (int, 0, 32),
    "bytetrack_high_thresh": (float, 0.1, 0.95),
    "bytetrack_low_thresh": (float, 0.05, 0.5),
    "bytetrack_iou_thresh": (float, 0.1, 0.9),
    "bytetrack_low_iou_thresh": (float, 0.1, 0.9),
    "bytetrack_edge_max_age_s": (float, 0.2, 10.0),
    "torso_match_threshold": (float, 0.3, 0.99),
    "torso_max_gap_s": (float, 0.2, 15.0),
    "torso_max_dist_frac": (float, 0.05, 1.0),
    "motion_heartbeat_s": (float, 0.2, 10.0),
    "person_det_conf": (float, 0.1, 0.95),
    "person_det_low_thresh": (float, 0.05, 0.5),
    "person_det_input_size": (int, 320, 1280),
    "person_min_hits": (int, 1, 15),
    "person_min_height_px": (int, 20, 500),
    "person_torso_match_threshold": (float, 0.3, 0.99),
    "person_torso_max_gap_s": (float, 0.2, 15.0),
    "person_torso_max_dist_frac": (float, 0.05, 1.0),
}

BOOL_CONFIG_DEFAULTS: dict[str, bool] = {
    "person_tracking_enabled": False,
    "bytetrack_torso_enabled": False,
    "motion_skip": True,
    "mirror_fallback": False,
    "save_full_frames": False,
}

OPTIONAL_NUMERIC_DEFAULTS: dict[str, float | int] = {
    "bytetrack_high_thresh": 0.5,
    "bytetrack_low_thresh": 0.15,
    "bytetrack_iou_thresh": 0.3,
    "bytetrack_low_iou_thresh": 0.35,
    "bytetrack_edge_max_age_s": 2.0,
    "torso_match_threshold": 0.80,
    "torso_max_gap_s": 2.5,
    "torso_max_dist_frac": 0.20,
    "motion_heartbeat_s": 1.0,
    "person_det_conf": 0.45,
    "person_det_low_thresh": 0.15,
    "person_det_input_size": 640,
    "person_min_hits": 5,
    "person_min_height_px": 80,
    "person_torso_match_threshold": 0.80,
    "person_torso_max_gap_s": 3.0,
    "person_torso_max_dist_frac": 0.25,
}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sanitize_filename(name: str) -> str:
    base = Path(unquote(name)).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._") or "video"
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise ValueError(f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}")
    return f"{stem[:64]}{ext}"


def probe_video(path: Path) -> dict[str, Any]:
    size_bytes = path.stat().st_size if path.exists() else 0
    meta: dict[str, Any] = {
        "filename": path.name,
        "size_bytes": size_bytes,
        "width": None,
        "height": None,
        "fps": None,
        "total_frames": None,
        "duration_s": None,
    }
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return meta
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (frames / fps) if fps > 0 and frames > 0 else None
        meta.update(
            {
                "width": w or None,
                "height": h or None,
                "fps": round(fps, 2) if fps > 0 else None,
                "total_frames": frames or None,
                "duration_s": round(duration, 2) if duration is not None else None,
            }
        )
    finally:
        cap.release()
    return meta


def load_default_config() -> dict[str, Any]:
    cfg = json.loads(BACKEND_CONFIG.read_text(encoding="utf-8"))
    for k, v in BOOL_CONFIG_DEFAULTS.items():
        cfg.setdefault(k, v)
    for k, v in OPTIONAL_NUMERIC_DEFAULTS.items():
        cfg.setdefault(k, v)
    return cfg


def build_job_config(overrides: dict[str, Any] | None) -> dict[str, Any]:
    base = load_default_config()
    if overrides:
        for key in BOOL_CONFIG_DEFAULTS:
            if key not in overrides or overrides[key] is None:
                continue
            raw_bool = overrides[key]
            if not isinstance(raw_bool, bool):
                raise ValueError(f"Invalid boolean value for '{key}': {raw_bool}")
            base[key] = raw_bool

        for key, (typ, lo, hi) in CONFIG_LIMITS.items():
            if key not in overrides or overrides[key] is None or overrides[key] == "":
                continue
            raw_val = overrides[key]
            if isinstance(raw_val, bool):
                raise ValueError(f"Invalid value for '{key}': {raw_val}")
            try:
                num = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value for '{key}': {raw_val}") from exc
            if not math.isfinite(num):
                raise ValueError(f"Invalid non-finite value for '{key}': {raw_val}")
            try:
                val = typ(num) if typ is float else typ(int(num))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value for '{key}': {raw_val}") from exc
            if key == "det_input_size":
                val = max(int(lo), min(int(hi), (int(val) // 32) * 32))
            else:
                val = max(lo, min(hi, val))
                val = typ(val)
            base[key] = val

    # Convert model paths to absolute so run.py works with a config stored inside frontend/runs/<id>/
    models_abs = {}
    for k, v in base.get("models", {}).items():
        p = Path(v)
        if not p.is_absolute():
            p = (BACKEND_DIR / v).resolve()
        models_abs[k] = str(p)
    base["models"] = models_abs
    return base


@dataclass
class Job:
    id: str
    source_name: str
    source_path: Path
    source_kind: str  # "upload" | "sample" | "live"
    out_dir: Path
    config: dict[str, Any]
    video_meta: dict[str, Any]
    source_url: str | None = None
    created_at: str = field(default_factory=now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    status: str = "queued"  # queued | running | completed | failed | stopped
    error: str | None = None
    exit_code: int | None = None
    stdout_tail: list[str] = field(default_factory=list)
    stderr_tail: list[str] = field(default_factory=list)
    pid: int | None = None
    cpu_summary: dict[str, Any] | None = None
    _proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    _ps_proc: psutil.Process | None = field(default=None, repr=False)
    _ps_cache: dict[int, psutil.Process] = field(default_factory=dict, repr=False)
    _cpu_times_by_pid: dict[int, float] = field(default_factory=dict, repr=False)
    _peak_rss_mb: float = field(default=0.0, repr=False)
    _sample_stop: threading.Event | None = field(default=None, repr=False)
    _start_mono: float | None = field(default=None, repr=False)
    _end_mono: float | None = field(default=None, repr=False)
    _stop_requested: bool = field(default=False, repr=False)

    def _compute_cpu_summary(self) -> dict[str, Any] | None:
        if not self._cpu_times_by_pid and self._peak_rss_mb <= 0:
            return self.cpu_summary
        cpu_s = round(sum(self._cpu_times_by_pid.values()), 2)
        wall_s = max(0.01, self.elapsed_s())
        logical = os.cpu_count() or 1
        avg_cores = round(cpu_s / wall_s, 2)
        avg_load_pct = round((avg_cores / logical) * 100.0, 1)
        return {
            "cpu_s": cpu_s,
            "wall_s": round(self.elapsed_s(), 2),
            "avg_cores": avg_cores,
            "logical_cores": logical,
            "avg_load_pct": avg_load_pct,
            "peak_rss_mb": round(self._peak_rss_mb, 1),
        }

    def elapsed_s(self) -> float:
        if self._start_mono is None:
            return 0.0
        end = self._end_mono if self._end_mono is not None else time.monotonic()
        return round(max(0.0, end - self._start_mono), 2)

    def runtime_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "pid": self.pid,
            "wall_s": self.elapsed_s(),
            "cpu_pct": None,
            "rss_mb": None,
            "cpu_summary": self.cpu_summary,
        }
        if self.status == "running" and self._ps_proc is not None:
            try:
                live_pids: set[int] = set()
                cpu_total = 0.0
                rss_total = 0
                raw_procs = [self._ps_proc] + self._ps_proc.children(recursive=True)
                for p in raw_procs:
                    live_pids.add(p.pid)
                    cached = self._ps_cache.get(p.pid)
                    if cached is None:
                        try:
                            cached = psutil.Process(p.pid)
                            cached.cpu_percent(interval=None)  # prime baseline
                            self._ps_cache[p.pid] = cached
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    try:
                        with cached.oneshot():
                            cpu_total += cached.cpu_percent(interval=None)
                            ct = cached.cpu_times()
                            rss_total += cached.memory_info().rss
                            prev_t = self._cpu_times_by_pid.get(p.pid, 0.0)
                            cur_t = float(ct.user + ct.system)
                            if cur_t > prev_t:
                                self._cpu_times_by_pid[p.pid] = cur_t
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        self._ps_cache.pop(p.pid, None)
                        continue
                # Prune exited child PIDs from handle cache (keep cumulative CPU times!)
                for stale in [pid for pid in self._ps_cache if pid not in live_pids]:
                    self._ps_cache.pop(stale, None)
                rss_mb = round(rss_total / (1024 * 1024), 1)
                if rss_mb > self._peak_rss_mb:
                    self._peak_rss_mb = rss_mb
                stats["cpu_pct"] = round(cpu_total, 1)
                stats["rss_mb"] = rss_mb
                stats["cpu_summary"] = self._compute_cpu_summary()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return stats

    def persist_meta(self) -> None:
        meta_path = self.out_dir / "job.json"
        payload = {
            "id": self.id,
            "source_name": self.source_name,
            "source_path": str(self.source_path),
            "source_url": self.source_url,
            "source_kind": self.source_kind,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "error": self.error,
            "exit_code": self.exit_code,
            "cpu_summary": self.cpu_summary,
            "video_meta": self.video_meta,
            "config": {k: v for k, v in self.config.items() if k != "models"},
            "stdout_tail": self.stdout_tail[-20:],
            "stderr_tail": self.stderr_tail[-20:],
        }
        tmp = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        data = json.dumps(payload, indent=2)
        try:
            tmp.write_text(data, encoding="utf-8")
            for attempt in range(12):
                try:
                    os.replace(tmp, meta_path)
                    return
                except PermissionError:
                    if attempt == 11:
                        raise
                    time.sleep(min(0.1, 0.02 * (attempt + 1)))
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def snapshot(self) -> dict[str, Any]:
        match_thresh = float(self.config.get("match_threshold", 0.4))
        duration_s = self.video_meta.get("duration_s")
        telem = build_telemetry(
            self.out_dir,
            match_threshold=match_thresh,
            video_duration_s=duration_s,
            status=self.status,
        )
        runtime = self.runtime_stats()
        skip = max(1, int(self.config.get("detection_frame_skip", 1)))
        video_fps = self.video_meta.get("fps")
        # Estimate live FPS from video time processed / wall time while running
        est_fps = None
        if telem.get("metrics") and telem["metrics"].get("fps") is not None:
            est_fps = telem["metrics"]["fps"]
        elif telem.get("live_status") and telem["live_status"].get("fps") is not None:
            est_fps = telem["live_status"]["fps"]
        elif runtime["wall_s"] > 0.5 and telem["last_video_t"] > 0 and video_fps:
            est_frames = (telem["last_video_t"] * video_fps) / skip
            est_fps = round(est_frames / runtime["wall_s"], 2)

        is_live = self.source_kind == "live"
        live_connected = bool((telem.get("live_status") or {}).get("connected"))
        phase = {
            "queued": "Queued",
            "running": (
                ("Monitoring live RTSP stream" if live_connected else "Connecting to RTSP stream…")
                if is_live
                else (
                    "Loading ONNX models & decoding first frames"
                    if telem["last_video_t"] <= 0 and telem["total_events"] == 0
                    else "Processing video frames"
                )
            ),
            "completed": "Completed",
            "failed": "Failed",
            "stopped": "Stopped by user",
        }.get(self.status, self.status)

        return {
            "id": self.id,
            "source_name": self.source_name,
            "source_kind": self.source_kind,
            "source_url": self.source_url,
            "is_live": is_live,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "phase": phase,
            "error": self.error,
            "exit_code": self.exit_code,
            "cpu_summary": self.cpu_summary,
            "video_meta": self.video_meta,
            "config": {k: v for k, v in self.config.items() if k != "models"},
            "runtime": {**runtime, "est_fps": est_fps},
            "stdout_tail": self.stdout_tail[-10:],
            "stderr_tail": self.stderr_tail[-10:],
            "telemetry": telem,
        }


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not RUNS_DIR.exists():
            return
        for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or not JOB_ID_RE.match(d.name):
                continue
            meta_file = d / "job.json"
            if not meta_file.exists():
                continue
            try:
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                status = m.get("status", "failed")
                if status in ("queued", "running"):
                    status = "stopped"
                job = Job(
                    id=m["id"],
                    source_name=m.get("source_name", "video"),
                    source_path=Path(m.get("source_path", "")),
                    source_kind=m.get("source_kind", "upload"),
                    source_url=m.get("source_url"),
                    out_dir=d,
                    config=m.get("config", {}),
                    video_meta=m.get("video_meta", {}),
                    created_at=m.get("created_at", now_iso()),
                    started_at=m.get("started_at"),
                    finished_at=m.get("finished_at"),
                    status=status,
                    error=m.get("error"),
                    exit_code=m.get("exit_code"),
                    cpu_summary=m.get("cpu_summary"),
                    stdout_tail=m.get("stdout_tail", []),
                    stderr_tail=m.get("stderr_tail", []),
                )
                self.jobs[job.id] = job
            except (OSError, KeyError, json.JSONDecodeError):
                continue

    def create_and_start(
        self,
        source_path: Path,
        source_name: str,
        source_kind: str,
        overrides: dict[str, Any] | None,
        source_url: str | None = None,
        video_meta: dict[str, Any] | None = None,
    ) -> Job:
        job_id = uuid.uuid4().hex[:12]
        out_dir = RUNS_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = build_job_config(overrides)
        cfg_path = out_dir / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if video_meta is None:
            video_meta = (
                {
                    "filename": source_name,
                    "url": source_url,
                    "size_bytes": None,
                    "width": None,
                    "height": None,
                    "fps": None,
                    "total_frames": None,
                    "duration_s": None,
                }
                if source_kind == "live"
                else probe_video(source_path)
            )

        job = Job(
            id=job_id,
            source_name=source_name,
            source_path=source_path,
            source_kind=source_kind,
            source_url=source_url,
            out_dir=out_dir,
            config=cfg,
            video_meta=video_meta,
            status="queued",
        )
        job.persist_meta()

        with self.lock:
            self.jobs[job_id] = job

        t = threading.Thread(target=self._run_job, args=(job, cfg_path), daemon=True)
        t.start()
        return job

    def _run_job(self, job: Job, cfg_path: Path) -> None:
        stop_file = job.out_dir / "stop.flag"
        source_arg = job.source_url if job.source_kind == "live" and job.source_url else str(job.source_path)
        cmd = [
            sys.executable,
            "-u",
            str(BACKEND_RUN_PY),
            "--source",
            source_arg,
            "--config",
            str(cfg_path),
            "--out",
            str(job.out_dir),
            "--stop-file",
            str(stop_file),
        ]
        job.status = "running"
        job.started_at = now_iso()
        job._start_mono = time.monotonic()
        job.persist_meta()

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BACKEND_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            job._proc = proc
            job.pid = proc.pid
            try:
                job._ps_proc = psutil.Process(proc.pid)
                job._ps_proc.cpu_percent(interval=None)  # prime cpu %
                job._ps_cache[proc.pid] = job._ps_proc
            except psutil.Error:
                job._ps_proc = None

            def _drain(stream: Any, target: list[str]) -> None:
                if stream is None:
                    return
                for line in stream:
                    cleaned = line.rstrip("\r\n")
                    if cleaned:
                        target.append(cleaned)
                        if len(target) > 100:
                            del target[:-100]

            t_out = threading.Thread(target=_drain, args=(proc.stdout, job.stdout_tail), daemon=True)
            t_err = threading.Thread(target=_drain, args=(proc.stderr, job.stderr_tail), daemon=True)
            t_out.start()
            t_err.start()

            sample_stop = threading.Event()
            job._sample_stop = sample_stop

            def _sample_cpu() -> None:
                while not sample_stop.is_set():
                    job.runtime_stats()
                    sample_stop.wait(0.2)

            t_cpu = threading.Thread(target=_sample_cpu, daemon=True)
            t_cpu.start()

            rc = proc.wait()
            sample_stop.set()
            t_cpu.join(timeout=1)
            t_out.join(timeout=2)
            t_err.join(timeout=2)

            job.exit_code = rc
            job._end_mono = time.monotonic()
            job.finished_at = now_iso()
            job.cpu_summary = job._compute_cpu_summary()

            if job._stop_requested:
                job.status = "stopped"
            elif rc == 0 and (job.out_dir / "metrics.json").exists():
                job.status = "completed"
            else:
                job.status = "failed"
                err_msg = "\n".join(job.stderr_tail[-5:]) or f"Process exited with code {rc}"
                job.error = err_msg
        except Exception as exc:
            job._end_mono = time.monotonic()
            job.finished_at = now_iso()
            job.status = "failed"
            job.error = str(exc)
        finally:
            if job._sample_stop is not None:
                job._sample_stop.set()
            job.cpu_summary = job._compute_cpu_summary()
            job._proc = None
            job._ps_proc = None
            job._ps_cache.clear()
            job.persist_meta()

    def stop(self, job_id: str) -> Job | None:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            return None
        proc = job._proc
        if proc is not None and proc.poll() is None:
            job._stop_requested = True
            # Signal graceful stop first so run.py closes open visits and writes metrics.json.
            try:
                (job.out_dir / "stop.flag").write_text("stop", encoding="ascii")
                proc.wait(timeout=6)
                job.status = "stopped"
                return job
            except (OSError, subprocess.TimeoutExpired):
                pass
            # Fallback: terminate full process tree (important on Windows where venv launcher spawns child python)
            children: list[psutil.Process] = []
            try:
                parent = psutil.Process(proc.pid)
                children = parent.children(recursive=True)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            for child in children:
                try:
                    child.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                for child in children:
                    try:
                        if child.is_running():
                            child.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                try:
                    proc.kill()
                except OSError:
                    pass
            else:
                _, alive = psutil.wait_procs(children, timeout=2)
                for child in alive:
                    try:
                        child.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            job.status = "stopped"
        return job

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            items = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
        out = []
        for j in items[:25]:
            snap = j.snapshot()
            out.append(
                {
                    "id": snap["id"],
                    "source_name": snap["source_name"],
                    "source_kind": snap["source_kind"],
                    "status": snap["status"],
                    "created_at": snap["created_at"],
                    "unique_visitors": snap["telemetry"]["unique_visitors"],
                    "total_events": snap["telemetry"]["total_events"],
                    "fps": (snap["telemetry"]["metrics"] or {}).get("fps"),
                    "progress_pct": snap["telemetry"]["progress_pct"],
                }
            )
        return out

    def shutdown(self) -> None:
        with self.lock:
            running = [j for j in self.jobs.values() if j._proc is not None and j._proc.poll() is None]
        for j in running:
            self.stop(j.id)


MANAGER = JobManager()
LIVE = LiveStreamManager()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet routine static/SSE polling logs; keep errors visible
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0:
            return {}
        if length > 1024 * 1024:
            raise ValueError("JSON body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json(
                {
                    "ok": True,
                    "backend_run_exists": BACKEND_RUN_PY.exists(),
                    "python": sys.executable,
                }
            )
            return

        if path == "/api/config":
            cfg = load_default_config()
            cfg_public = {k: v for k, v in cfg.items() if k != "models"}
            self._send_json({"defaults": cfg_public, "limits": {k: [t.__name__, lo, hi] for k, (t, lo, hi) in CONFIG_LIMITS.items()}})
            return

        if path == "/api/samples":
            samples = []
            if SAMPLES_DIR.exists():
                for p in sorted(SAMPLES_DIR.iterdir()):
                    if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS:
                        samples.append(
                            {
                                "name": p.name,
                                "size_bytes": p.stat().st_size,
                            }
                        )
            self._send_json({"samples": samples})
            return

        if path.startswith("/api/samples/") and path.endswith("/meta"):
            raw_name = path[len("/api/samples/") : -len("/meta")]
            try:
                safe = sanitize_filename(raw_name)
                p = (SAMPLES_DIR / safe).resolve()
                p.relative_to(SAMPLES_DIR.resolve())
            except ValueError:
                self._send_json({"error": "Invalid sample name"}, 400)
                return
            if not p.is_file():
                self._send_json({"error": "Sample not found"}, 404)
                return
            self._send_json(probe_video(p))
            return

        if path == "/api/jobs":
            self._send_json({"jobs": MANAGER.list_jobs()})
            return

        if path == "/api/live/status":
            self._send_json(LIVE.status())
            return

        m_job = re.match(r"^/api/jobs/([a-f0-9]{12})$", path)
        if m_job:
            job = MANAGER.get(m_job.group(1))
            if not job:
                self._send_json({"error": "Job not found"}, 404)
                return
            self._send_json(job.snapshot())
            return

        m_stream = re.match(r"^/api/jobs/([a-f0-9]{12})/stream$", path)
        if m_stream:
            job = MANAGER.get(m_stream.group(1))
            if not job:
                self._send_json({"error": "Job not found"}, 404)
                return
            self._serve_sse(job)
            return

        m_crop = re.match(r"^/api/jobs/([a-f0-9]{12})/crop$", path)
        if m_crop:
            job = MANAGER.get(m_crop.group(1))
            if not job:
                self._send_json({"error": "Job not found"}, 404)
                return
            qs = parse_qs(parsed.query)
            rel = (qs.get("path") or [""])[0]
            if not rel:
                self._send_json({"error": "Missing path parameter"}, 400)
                return
            try:
                target = (job.out_dir / rel).resolve()
                target.relative_to(job.out_dir.resolve())
            except ValueError:
                self._send_json({"error": "Invalid crop path"}, 403)
                return
            if not target.is_file():
                self._send_json({"error": "Crop not found"}, 404)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/api/"):
            self._send_json({"error": "Not found"}, 404)
            return

        self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/upload":
            self._handle_upload()
            return

        if path == "/api/live/probe":
            try:
                body = self._read_json_body()
                url = validate_rtsp_url(str(body.get("url", "")))
                self._send_json(probe_rtsp_stream(url))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": f"Stream probe failed: {exc}"}, 500)
            return

        if path == "/api/live/broker/start":
            try:
                self._send_json(LIVE.ensure_broker())
            except Exception as exc:
                self._send_json({"error": f"Failed to start RTSP broker: {exc}"}, 500)
            return

        if path == "/api/live/publisher/start":
            try:
                body = self._read_json_body()
                upload_id = body.get("upload_id")
                if upload_id:
                    upload_id = str(upload_id)
                    if not re.match(r"^[a-f0-9]{12}_[A-Za-z0-9._-]+$", upload_id):
                        raise ValueError("Invalid upload_id")
                    video_path = (UPLOADS_DIR / upload_id).resolve()
                    video_path.relative_to(UPLOADS_DIR.resolve())
                    if not video_path.is_file():
                        self._send_json({"error": "Uploaded video file not found"}, 404)
                        return
                else:
                    safe_name = sanitize_filename(str(body.get("source_name", "")))
                    video_path = (SAMPLES_DIR / safe_name).resolve()
                    video_path.relative_to(SAMPLES_DIR.resolve())
                    if not video_path.is_file():
                        self._send_json({"error": "Sample video file not found"}, 404)
                        return
                stream_name = str(body.get("stream_name") or "live")
                loop = bool(body.get("loop", True))
                self._send_json(LIVE.start_publisher(video_path, stream_name=stream_name, loop=loop))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": f"Failed to start test stream: {exc}"}, 500)
            return

        if path == "/api/live/publisher/stop":
            try:
                self._send_json(LIVE.stop_publisher())
            except Exception as exc:
                self._send_json({"error": f"Failed to stop test stream: {exc}"}, 500)
            return

        if path == "/api/jobs":
            try:
                body = self._read_json_body()
                source_kind = body.get("source_kind", "sample")
                overrides = body.get("config") or {}
                source_url: str | None = None
                video_meta: dict[str, Any] | None = None
                if source_kind == "sample":
                    safe_name = sanitize_filename(str(body.get("source_name", "")))
                    source_path = (SAMPLES_DIR / safe_name).resolve()
                    source_path.relative_to(SAMPLES_DIR.resolve())
                elif source_kind == "upload":
                    upload_id = str(body.get("upload_id", ""))
                    if not re.match(r"^[a-f0-9]{12}_[A-Za-z0-9._-]+$", upload_id):
                        raise ValueError("Invalid upload_id")
                    source_path = (UPLOADS_DIR / upload_id).resolve()
                    source_path.relative_to(UPLOADS_DIR.resolve())
                    safe_name = str(body.get("source_name") or upload_id.split("_", 1)[1])
                elif source_kind == "live":
                    source_url = validate_rtsp_url(str(body.get("rtsp_url") or body.get("source_url") or ""))
                    source_path = Path("")
                    parsed_u = urlparse(source_url)
                    stream_label = parsed_u.path.strip("/") or "live"
                    safe_name = str(body.get("source_name") or f"rtsp:{stream_label}")
                    video_meta = body.get("video_meta") if isinstance(body.get("video_meta"), dict) else None
                else:
                    raise ValueError("source_kind must be 'sample', 'upload', or 'live'")

                if source_kind != "live" and not source_path.is_file():
                    self._send_json({"error": "Video file not found"}, 404)
                    return

                job = MANAGER.create_and_start(
                    source_path,
                    safe_name,
                    source_kind,
                    overrides,
                    source_url=source_url,
                    video_meta=video_meta,
                )
                self._send_json(job.snapshot(), HTTPStatus.CREATED)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": f"Failed to start job: {exc}"}, 500)
            return

        m_stop = re.match(r"^/api/jobs/([a-f0-9]{12})/stop$", path)
        if m_stop:
            job = MANAGER.stop(m_stop.group(1))
            if not job:
                self._send_json({"error": "Job not found"}, 404)
                return
            self._send_json(job.snapshot())
            return

        self._send_json({"error": "Not found"}, 404)

    def _handle_upload(self) -> None:
        raw_name = self.headers.get("X-Filename", "")
        if not raw_name:
            self._send_json({"error": "Missing X-Filename header"}, 400)
            return
        try:
            safe_name = sanitize_filename(raw_name)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
            return

        length_str = self.headers.get("Content-Length")
        if not length_str:
            self._send_json({"error": "Missing Content-Length header"}, 400)
            return
        try:
            total = int(length_str)
        except ValueError:
            self._send_json({"error": "Invalid Content-Length header"}, 400)
            return
        if total <= 0 or total > 500 * 1024 * 1024:
            self._send_json({"error": "Upload must be between 1 byte and 500 MB"}, 400)
            return

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        upload_id = f"{uuid.uuid4().hex[:12]}_{safe_name}"
        dest = UPLOADS_DIR / upload_id
        remaining = total
        try:
            with open(dest, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            if remaining != 0:
                dest.unlink(missing_ok=True)
                self._send_json({"error": "Incomplete upload received"}, 400)
                return
        except OSError as exc:
            dest.unlink(missing_ok=True)
            self._send_json({"error": f"Upload write failed: {exc}"}, 500)
            return

        meta = probe_video(dest)
        if not meta.get("width") or not meta.get("height") or not meta.get("fps"):
            dest.unlink(missing_ok=True)
            self._send_json(
                {"error": "Uploaded file could not be decoded as a valid video. Please choose a readable video file."},
                400,
            )
            return
        self._send_json(
            {
                "upload_id": upload_id,
                "source_name": safe_name,
                "video_meta": meta,
            },
            HTTPStatus.CREATED,
        )

    def _serve_sse(self, job: Job) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        try:
            while True:
                snap = job.snapshot()
                payload = json.dumps(snap)
                event_name = "update" if snap["status"] in ("queued", "running") else "done"
                msg = f"event: {event_name}\ndata: {payload}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()
                if event_name == "done":
                    break
                time.sleep(0.25)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def _serve_static(self, req_path: str) -> None:
        if req_path == "/" or req_path == "":
            rel = "index.html"
        else:
            rel = req_path.lstrip("/")
        try:
            target = (STATIC_DIR / rel).resolve()
            target.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_json({"error": "Forbidden"}, 403)
            return
        if not target.is_file():
            target = STATIC_DIR / "index.html"
            if not target.is_file():
                self._send_json({"error": "Not found"}, 404)
                return
        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8" if (ctype or "").startswith("text/") or ctype == "application/javascript" else (ctype or "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO-Katomaron Frontend Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        live_status = LIVE.ensure_broker()
        print(
            f"RTSP broker ready: backend={live_status.get('broker_backend')} "
            f"rtsp=127.0.0.1:{live_status.get('rtsp_port')} api=127.0.0.1:{live_status.get('api_port')}"
        )
    except Exception as exc:
        print(f"Warning: RTSP broker auto-start failed: {exc}")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    def _stop(*_: Any) -> None:
        MANAGER.shutdown()
        LIVE.shutdown()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _stop)

    print(f"YOLO-Katomaron Frontend running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    finally:
        MANAGER.shutdown()
        LIVE.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
