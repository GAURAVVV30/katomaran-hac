"""Pure, testable telemetry parsing and consistency checks for visitor-counter outputs."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

# Regexes matching visitor-counter/vcount/pipeline.py and store.py log lines
_TS_RE = re.compile(r"\bt=([0-9]+(?:\.[0-9]+)?)")
_TRACK_START_RE = re.compile(r"\btracking start track=(\d+)\b")
_TRACK_LOST_RE = re.compile(r"\btracking lost track=(\d+)\b")
_EMBEDDING_RE = re.compile(
    r"\bembedding track=(\d+) quality=([0-9]+(?:\.[0-9]+)?) best=(\S+) sim=(-?[0-9]+(?:\.[0-9]+)?)"
)
_RECOG_RE = re.compile(
    r"\brecognition track=(\d+) face_id=(\d+)(?:->(\d+))? sim=(-?[0-9]+(?:\.[0-9]+)?)"
)
_REG_RE = re.compile(
    r"\bregistration face_id=(\d+) track=(\d+) quality=([0-9]+(?:\.[0-9]+)?)"
)
_TORSO_REC_RE = re.compile(r"\btorso_recognition track=(\d+)\b")
_TORSO_UPG_RE = re.compile(r"\btorso_upgrade track=(\d+)\b")
_PERSON_ONLY_REG_RE = re.compile(r"\bperson_only_registration face_id=(\d+)\b")
_PERSON_UPG_RE = re.compile(r"\bperson(?:_only)?_upgrade\b")


def _summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None, "p50": None, "p95": None}
    s = sorted(values)
    n = len(s)

    def pct(p: float) -> float:
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return round(s[lo] + (s[hi] - s[lo]) * frac, 4)

    return {
        "count": n,
        "mean": round(sum(s) / n, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "p50": pct(50),
        "p95": pct(95),
    }


def _histogram(values: list[float], low: float = 0.0, high: float = 1.0, bins: int = 10) -> list[dict[str, Any]]:
    if bins <= 0:
        return []
    width = (high - low) / bins
    counts = [0] * bins
    for v in values:
        if v <= low:
            counts[0] += 1
        elif v >= high:
            counts[-1] += 1
        else:
            idx = min(bins - 1, int((v - low) / width))
            counts[idx] += 1
    out = []
    for i, c in enumerate(counts):
        lo = round(low + i * width, 2)
        hi = round(low + (i + 1) * width, 2)
        out.append({"range": f"{lo:.1f}-{hi:.1f}", "low": lo, "high": hi, "count": c})
    return out


def parse_events_log(log_path: Path, match_threshold: float = 0.4, tail_lines: int = 40) -> dict[str, Any]:
    """Parse visitor-counter events.log into live telemetry without modifying backend."""
    result: dict[str, Any] = {
        "last_video_t": 0.0,
        "tracks_started": 0,
        "tracks_lost": 0,
        "registrations": 0,
        "recognitions": 0,
        "id_switches": 0,
        "torso_recognitions": 0,
        "torso_upgrades": 0,
        "person_only_registrations": 0,
        "person_upgrades": 0,
        "log_crop_markers": 0,
        "embeddings_count": 0,
        "quality_scores": [],
        "similarity_scores": [],
        "matched_similarities": [],
        "above_threshold_count": 0,
        "tail": [],
    }
    if not log_path.exists():
        return result

    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return result

    lines = text.splitlines()
    result["tail"] = lines[-tail_lines:] if tail_lines > 0 else []
    log_crops: set[str] = set()

    for line in lines:
        c_idx = line.find("crop=")
        if c_idx != -1:
            log_crops.add(line[c_idx + 5 :].strip())
        m_ts = _TS_RE.search(line)
        if m_ts:
            t = float(m_ts.group(1))
            if t > result["last_video_t"]:
                result["last_video_t"] = t

        if _TRACK_START_RE.search(line):
            result["tracks_started"] += 1
        elif _TRACK_LOST_RE.search(line):
            result["tracks_lost"] += 1

        m_emb = _EMBEDDING_RE.search(line)
        if m_emb:
            q = float(m_emb.group(2))
            best = m_emb.group(3)
            sim = float(m_emb.group(4))
            result["embeddings_count"] += 1
            result["quality_scores"].append(q)
            if best != "None" and sim >= -1.0:
                result["similarity_scores"].append(sim)
                if sim >= match_threshold:
                    result["above_threshold_count"] += 1
            continue

        m_reg = _REG_RE.search(line)
        if m_reg:
            result["registrations"] += 1
            continue

        m_rec = _RECOG_RE.search(line)
        if m_rec:
            result["recognitions"] += 1
            if m_rec.group(3) is not None:
                result["id_switches"] += 1
            result["matched_similarities"].append(float(m_rec.group(4)))
            continue

        if _TORSO_REC_RE.search(line):
            result["torso_recognitions"] += 1
        elif _TORSO_UPG_RE.search(line):
            result["torso_upgrades"] += 1
        elif _PERSON_ONLY_REG_RE.search(line):
            result["person_only_registrations"] += 1
        elif _PERSON_UPG_RE.search(line):
            result["person_upgrades"] += 1

    result["log_crop_markers"] = len(log_crops)
    return result


def parse_events_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    """Read complete JSONL event rows, gracefully skipping any torn last line."""
    events: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return events
    try:
        raw_lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return events
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue
    return events


def read_sqlite_counts(db_path: Path) -> dict[str, int] | None:
    """Safely read face and event counts from visitors.db (read-only)."""
    if not db_path.exists():
        return None
    try:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            faces = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            cols = {row[1] for row in conn.execute("PRAGMA table_info(faces)").fetchall()}
            if "id_source" in cols:
                person_only = conn.execute(
                    "SELECT COUNT(*) FROM faces WHERE id_source = 'person_only' OR embedding IS NULL"
                ).fetchone()[0]
            else:
                person_only = conn.execute(
                    "SELECT COUNT(*) FROM faces WHERE embedding IS NULL"
                ).fetchone()[0]
            face_identified = max(0, int(faces) - int(person_only))
            return {
                "faces": int(faces),
                "events": int(events),
                "face_identified": face_identified,
                "person_only": int(person_only),
            }
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def read_metrics_json(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def read_live_status(out_dir: Path) -> dict[str, Any] | None:
    return read_metrics_json(out_dir / "live_status.json")


def build_telemetry(
    out_dir: Path,
    match_threshold: float = 0.4,
    video_duration_s: float | None = None,
    status: str = "unknown",
) -> dict[str, Any]:
    """Build unified live/final telemetry payload from a visitor-counter output directory."""
    log_data = parse_events_log(out_dir / "events.log", match_threshold=match_threshold)
    events = parse_events_jsonl(out_dir / "events.jsonl")
    db_counts = read_sqlite_counts(out_dir / "visitors.db")
    metrics = read_metrics_json(out_dir / "metrics.json")
    live_status = read_live_status(out_dir)

    entries = sum(1 for e in events if e.get("event") == "entry")
    exits = sum(1 for e in events if e.get("event") == "exit")
    last_event_t = max((float(e.get("video_time_s", 0.0)) for e in events), default=0.0)
    live_t = float(live_status.get("last_video_t", 0.0)) if live_status else 0.0
    last_video_t = max(log_data["last_video_t"], last_event_t, live_t)

    # Check crop file integrity, orphan crops, and leftover temp files
    crops_total = len(events)
    crops_valid = 0
    referenced_crops: set[str] = set()
    out_resolved = out_dir.resolve()
    for ev in events:
        rel = ev.get("crop")
        if not isinstance(rel, str) or not rel:
            continue
        referenced_crops.add(rel.replace("\\", "/"))
        p = (out_dir / rel).resolve()
        try:
            p.relative_to(out_resolved)
        except ValueError:
            continue
        if p.is_file() and p.stat().st_size > 0:
            crops_valid += 1

    orphan_crops = 0
    leftover_tmp_files = 0
    for sub in ("entries", "exits"):
        root = out_dir / "logs" / sub
        if not root.exists():
            continue
        for p in root.rglob("*.jpg"):
            rel_norm = p.relative_to(out_dir).as_posix()
            if p.name.endswith(".tmp.jpg"):
                leftover_tmp_files += 1
            elif rel_norm not in referenced_crops:
                orphan_crops += 1
    for p in out_dir.glob("*.tmp"):
        leftover_tmp_files += 1

    unique_visitors = db_counts["faces"] if db_counts is not None else len({e.get("face_id") for e in events if e.get("face_id") is not None})
    face_identified = db_counts["face_identified"] if db_counts is not None else unique_visitors
    person_only = db_counts["person_only"] if db_counts is not None else 0
    db_events = db_counts["events"] if db_counts is not None else None

    if status == "completed" and metrics is not None:
        progress_pct = 100.0
    elif video_duration_s and video_duration_s > 0:
        progress_pct = round(min(99.0 if status == "running" else 100.0, (last_video_t / video_duration_s) * 100.0), 1)
    else:
        progress_pct = 0.0

    quality_scores = log_data["quality_scores"]
    sim_scores = log_data["similarity_scores"]
    above_thresh_pct = (
        round((log_data["above_threshold_count"] / len(sim_scores)) * 100.0, 1) if sim_scores else None
    )

    consistency = {
        "db_jsonl_match": (db_events == len(events)) if db_events is not None else None,
        "db_events_count": db_events,
        "jsonl_events_count": len(events),
        "crops_valid": crops_valid,
        "crops_total": crops_total,
        "all_crops_valid": (crops_valid == crops_total) if crops_total > 0 else True,
        "entries": entries,
        "exits": exits,
        "open_visits": max(0, entries - exits),
        "balanced_entry_exit": entries == exits,
        "metrics_written": metrics is not None,
        "events_log_synced": (log_data["log_crop_markers"] == db_events) if db_events is not None else None,
        "log_crop_markers": log_data["log_crop_markers"],
        "orphan_crops": orphan_crops,
        "leftover_tmp_files": leftover_tmp_files,
    }

    return {
        "progress_pct": progress_pct,
        "last_video_t": round(last_video_t, 2),
        "unique_visitors": unique_visitors,
        "face_identified": face_identified,
        "person_only": person_only,
        "entries": entries,
        "exits": exits,
        "total_events": len(events),
        "metrics": metrics,
        "live_status": live_status,
        "quality": {
            "summary": _summary(quality_scores),
            "histogram": _histogram(quality_scores, 0.0, 1.0, 10),
            "recent": [round(x, 3) for x in quality_scores[-60:]],
            "note": "Lower bound on YOLO det.score (face_quality = min(det.score, size, sharpness, frontalness)).",
        },
        "similarity": {
            "threshold": match_threshold,
            "summary": _summary(sim_scores),
            "histogram": _histogram(sim_scores, 0.0, 1.0, 10),
            "recent": [round(x, 3) for x in sim_scores[-60:]],
            "above_threshold_pct": above_thresh_pct,
            "matched_summary": _summary(log_data["matched_similarities"]),
        },
        "tracking": {
            "tracks_started": log_data["tracks_started"],
            "tracks_lost": log_data["tracks_lost"],
            "embeddings": log_data["embeddings_count"],
            "registrations": log_data["registrations"],
            "recognitions": log_data["recognitions"],
            "id_switches": log_data["id_switches"],
            "torso_recognitions": log_data["torso_recognitions"],
            "torso_upgrades": log_data["torso_upgrades"],
            "person_only_registrations": log_data["person_only_registrations"],
            "person_upgrades": log_data["person_upgrades"],
        },
        "ground_truth_metrics": {
            "available": False,
            "reason": "No ground-truth annotations provided; labeled metrics require evaluation via visitor-counter/eval.py.",
            "precision": None,
            "recall": None,
            "f1": None,
            "idf1": None,
            "mota": None,
        },
        "consistency": consistency,
        "events": events,
        "log_tail": log_data["tail"],
    }
