"""Unit tests for frontend/server.py validation and edge cases."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import Job, build_job_config, sanitize_filename


def test_sanitize_filename_allows_video_exts():
    assert sanitize_filename("my clip (1).mp4") == "my_clip_1.mp4"
    assert sanitize_filename("../../dir/test.MOV") == "test.mov"


def test_sanitize_filename_rejects_bad_ext():
    with pytest.raises(ValueError, match="Unsupported video format"):
        sanitize_filename("malware.exe")


def test_build_job_config_rejects_nan_inf_bool():
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, "abc"):
        with pytest.raises(ValueError):
            build_job_config({"det_conf": bad})


def test_build_job_config_clamps_and_aligns_det_input_size():
    cfg = build_job_config({"det_input_size": 655, "det_conf": 0.999, "detection_frame_skip": 0})
    assert cfg["det_input_size"] == 640
    assert cfg["det_conf"] == 0.95
    assert cfg["detection_frame_skip"] == 1


def test_job_persist_meta_retries_transient_permission_error_and_cleans_tmp(tmp_path: Path, monkeypatch):
    import server as server_mod

    job = Job(
        id="0123456789ab",
        source_name="rtsp:live",
        source_path=tmp_path,
        source_kind="live",
        out_dir=tmp_path,
        config={"match_threshold": 0.4},
        video_meta={"fps": 25},
        source_url="rtsp://127.0.0.1:8554/live",
        status="running",
    )
    real_replace = server_mod.os.replace
    attempts = {"n": 0}

    def flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError(5, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(server_mod.os, "replace", flaky_replace)
    monkeypatch.setattr(server_mod.time, "sleep", lambda _s: None)
    job.persist_meta()

    assert attempts["n"] == 4
    meta = json.loads((tmp_path / "job.json").read_text(encoding="utf-8"))
    assert meta["id"] == "0123456789ab"
    assert meta["status"] == "running"
    assert list(tmp_path.glob("*.tmp")) == []

    def always_denied(_src, _dst):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(server_mod.os, "replace", always_denied)
    with pytest.raises(PermissionError):
        job.persist_meta()
    assert list(tmp_path.glob("*.tmp")) == []


def test_build_job_config_supports_booleans_and_bytetrack_torso():
    with pytest.raises(ValueError):
        build_job_config({"bytetrack_torso_enabled": "yes"})
    cfg = build_job_config({"bytetrack_torso_enabled": True, "torso_match_threshold": 0.85, "motion_skip": False})
    assert cfg["bytetrack_torso_enabled"] is True
    assert cfg["torso_match_threshold"] == 0.85
    assert cfg["motion_skip"] is False


def test_job_compute_cpu_summary(tmp_path: Path):
    job = Job(
        id="deadbeef1234",
        source_name="sample.mp4",
        source_path=tmp_path / "sample.mp4",
        source_kind="sample",
        out_dir=tmp_path,
        config={},
        video_meta={},
    )
    job._start_mono = 10.0
    job._end_mono = 20.0
    job._cpu_times_by_pid = {101: 12.5, 102: 7.5}
    job._peak_rss_mb = 256.4
    summary = job._compute_cpu_summary()
    assert summary is not None
    assert summary["cpu_s"] == 20.0
    assert summary["wall_s"] == 10.0
    assert summary["avg_cores"] == 2.0
    assert summary["peak_rss_mb"] == 256.4
    assert summary["avg_load_pct"] > 0
