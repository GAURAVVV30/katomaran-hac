"""Unit tests for frontend/telemetry.py covering happy path and edge cases."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telemetry import build_telemetry, parse_events_jsonl, parse_events_log


def test_empty_output_dir(tmp_path):
    t = build_telemetry(tmp_path, match_threshold=0.4, video_duration_s=10.0, status="running")
    assert t["progress_pct"] == 0.0
    assert t["unique_visitors"] == 0
    assert t["total_events"] == 0
    assert t["consistency"]["db_jsonl_match"] is None
    assert t["consistency"]["all_crops_valid"] is True
    assert t["consistency"]["metrics_written"] is False
    assert t["ground_truth_metrics"]["available"] is False


def test_parse_events_log_metrics_and_id_switch(tmp_path):
    log = tmp_path / "events.log"
    log.write_text(
        "\n".join(
            [
                "2026-01-01 00:00:00,000 start: 0 known faces",
                "2026-01-01 00:00:00,100 t=0.50 tracking start track=1 bbox=[10, 20, 100, 120]",
                "2026-01-01 00:00:00,200 t=0.50 embedding track=1 quality=0.72 best=None sim=-1.000",
                "2026-01-01 00:00:00,201 t=0.50 registration face_id=1 track=1 quality=0.72",
                "2026-01-01 00:00:00,300 t=1.25 embedding track=1 quality=0.81 best=1 sim=0.645",
                "2026-01-01 00:00:00,400 t=2.10 embedding track=2 quality=0.60 best=1 sim=0.250",
                "2026-01-01 00:00:00,401 t=2.10 recognition track=2 face_id=2->1 sim=0.455",
                "2026-01-01 00:00:00,500 t=3.00 tracking lost track=1 face_id=1",
            ]
        ),
        encoding="utf-8",
    )
    res = parse_events_log(log, match_threshold=0.4)
    assert res["last_video_t"] == 3.0
    assert res["tracks_started"] == 1
    assert res["tracks_lost"] == 1
    assert res["registrations"] == 1
    assert res["recognitions"] == 1
    assert res["id_switches"] == 1
    assert res["embeddings_count"] == 3
    assert res["quality_scores"] == [0.72, 0.81, 0.6]
    assert res["similarity_scores"] == [0.645, 0.25]
    assert res["above_threshold_count"] == 1
    assert res["torso_recognitions"] == 0
    assert res["torso_upgrades"] == 0


def test_torso_telemetry_and_db_hygiene_checks(tmp_path):
    log = tmp_path / "events.log"
    log.write_text(
        "\n".join(
            [
                "2026-12-30 00:00:01,000 t=1.00 torso_recognition track=5 face_id=1 sim=0.88",
                "2026-12-30 00:00:02,000 t=2.00 torso_upgrade track=5 face_id=1 sim=0.62 quality=0.71",
            ]
        ),
        encoding="utf-8",
    )
    orphan_dir = tmp_path / "logs" / "entries" / "2026-12-30"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "99_entry_9.99.jpg").write_bytes(b"orphan")
    (orphan_dir / ".1_entry_1.00.1.2.tmp.jpg").write_bytes(b"tmp")
    (tmp_path / "job.json.tmp").write_bytes(b"tmp")

    out = build_telemetry(tmp_path, status="completed")
    assert out["tracking"]["torso_recognitions"] == 1
    assert out["tracking"]["torso_upgrades"] == 1
    assert out["consistency"]["orphan_crops"] == 1
    assert out["consistency"]["leftover_tmp_files"] == 2


def test_parse_events_jsonl_skips_torn_line(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_text(
        '{"face_id": 1, "event": "entry", "video_time_s": 0.5, "bbox": [1,2,3,4], "crop": "a.jpg"}\n'
        '{"face_id": 1, "event": "ex',
        encoding="utf-8",
    )
    events = parse_events_jsonl(p)
    assert len(events) == 1
    assert events[0]["event"] == "entry"


def test_build_telemetry_consistency_and_path_traversal(tmp_path):
    # Create valid crop and DB + JSONL + metrics
    crop = tmp_path / "logs" / "entries" / "2026-01-01" / "1_entry_0.50.jpg"
    crop.parent.mkdir(parents=True)
    crop.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")

    db = tmp_path / "visitors.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB)")
    conn.execute(
        "CREATE TABLE events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL, "
        "x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)"
    )
    conn.execute("INSERT INTO faces VALUES (1, 0.5, '2026-01-01T00:00:00', X'00')")
    conn.execute("INSERT INTO events VALUES (1, 1, 'entry', 0.5, 0, 0, 10, 10, 'logs/entries/2026-01-01/1_entry_0.50.jpg', 'now')")
    conn.execute("INSERT INTO events VALUES (2, 1, 'exit', 2.0, 0, 0, 10, 10, '../../outside.jpg', 'now')")
    conn.commit()
    conn.close()

    jsonl = tmp_path / "events.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"face_id": 1, "event": "entry", "video_time_s": 0.5, "bbox": [0, 0, 10, 10], "crop": "logs/entries/2026-01-01/1_entry_0.50.jpg"}),
                json.dumps({"face_id": 1, "event": "exit", "video_time_s": 2.0, "bbox": [0, 0, 10, 10], "crop": "../../outside.jpg"}),
            ]
        ),
        encoding="utf-8",
    )

    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "frames_read": 100,
                "frames_processed": 50,
                "wall_s": 5.0,
                "fps": 10.0,
                "latency_ms_p50": 50.0,
                "latency_ms_p95": 80.0,
                "latency_ms_max": 120.0,
                "fps_by_tenth": [10.0] * 10,
            }
        ),
        encoding="utf-8",
    )

    t = build_telemetry(tmp_path, match_threshold=0.4, video_duration_s=8.0, status="completed")
    assert t["progress_pct"] == 100.0
    assert t["unique_visitors"] == 1
    assert t["entries"] == 1
    assert t["exits"] == 1
    assert t["consistency"]["db_jsonl_match"] is True
    assert t["consistency"]["crops_valid"] == 1
    assert t["consistency"]["crops_total"] == 2
    assert t["consistency"]["all_crops_valid"] is False
    assert t["consistency"]["balanced_entry_exit"] is True
    assert t["consistency"]["metrics_written"] is True


def test_person_only_breakdown_and_log_parsing(tmp_path):
    db = tmp_path / "visitors.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, "
        "embedding BLOB, id_source TEXT DEFAULT 'arcface')"
    )
    conn.execute(
        "CREATE TABLE events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL, "
        "x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)"
    )
    conn.execute("INSERT INTO faces VALUES (1, 1.0, 'now', X'00', 'arcface')")
    conn.execute("INSERT INTO faces VALUES (2, 2.0, 'now', NULL, 'person_only')")
    conn.execute("INSERT INTO faces VALUES (3, 3.0, 'now', NULL, 'person_only')")
    conn.commit()
    conn.close()

    log = tmp_path / "events.log"
    log.write_text(
        "\n".join(
            [
                "2026-12-30 00:00:01,000 t=1.00 person_only_registration face_id=1 track=1",
                "2026-12-30 00:00:02,000 t=2.00 person_upgrade face_id=1 track=1 quality=0.55",
                "2026-12-30 00:00:03,000 t=3.00 person_only_registration face_id=2 track=2",
                "2026-12-30 00:00:03,500 t=3.50 person_only_upgrade track=2 face_id=2->1 sim=0.612",
                "2026-12-30 00:00:04,000 t=4.00 person_only_registration face_id=3 track=3",
            ]
        ),
        encoding="utf-8",
    )

    out = build_telemetry(tmp_path, status="completed")
    assert out["unique_visitors"] == 3
    assert out["face_identified"] == 1
    assert out["person_only"] == 2
    assert out["tracking"]["person_only_registrations"] == 3
    assert out["tracking"]["person_upgrades"] == 2
