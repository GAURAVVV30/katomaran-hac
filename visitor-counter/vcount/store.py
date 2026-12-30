"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops."""
import json
import logging
import os
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB,
    id_source TEXT DEFAULT 'arcface');
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _replace_with_retry(tmp, path, retries=12, base_delay=0.02):
    try:
        for attempt in range(retries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(min(0.1, base_delay * (attempt + 1)))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _write_jpeg_atomic(path, image, quality=90):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG for {path}")
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.jpg")
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp, path)


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "visitors.db")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript(SCHEMA)
        cols = {row[1] for row in self.db.execute("PRAGMA table_info(faces)").fetchall()}
        if "id_source" not in cols:
            self.db.execute("ALTER TABLE faces ADD COLUMN id_source TEXT DEFAULT 'arcface'")
            self.db.commit()
        try:
            self.db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_events_unique ON events(face_id, event, video_time_s)"
            )
        except sqlite3.IntegrityError:
            pass  # Legacy DB with pre-existing duplicate rows; leave intact instead of crashing startup.
        self._reconcile_jsonl()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")
        self.pending_events = []
        self._created_dirs = set()

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)
        self._reconcile_log()
        self._cleanup_orphan_crops()

    def _reconcile_jsonl(self):
        """After a crash: drop a torn last line, then re-append lines for committed rows that missed theirs."""
        path = self.out / "events.jsonl"
        if not path.exists():
            return
        lines = []
        for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not raw.endswith("\n"):
                continue
            try:
                lines.append((raw, json.loads(raw)))
            except json.JSONDecodeError:
                continue
        have = Counter((d["face_id"], d["event"], d["video_time_s"]) for _, d in lines)
        missing = []
        rows = self.db.execute("SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id")
        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            if have[(face_id, event, t)] > 0:
                have[(face_id, event, t)] -= 1
            else:
                line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": [x1, y1, x2, y2], "crop": crop}
                missing.append(json.dumps(line) + "\n")
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(raw for raw, _ in lines) + "".join(missing))
            f.flush()
            os.fsync(f.fileno())
        _replace_with_retry(tmp, path)

    def _reconcile_log(self):
        """Append any committed SQLite event missing from events.log (kill between commit and log write)."""
        log_path = self.out / "events.log"
        existing_crops = set()
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                idx = line.find("crop=")
                if idx != -1:
                    existing_crops.add(line[idx + 5 :].strip())
        rows = self.db.execute(
            "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id"
        ).fetchall()
        appended = False
        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            if crop not in existing_crops:
                self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, event, face_id, [x1, y1, x2, y2], crop)
                appended = True
        if appended:
            self._handler.flush()

    def _cleanup_orphan_crops(self):
        """Remove unreferenced JPEG crops and leftover .tmp.jpg files (kill between crop save and DB commit)."""
        valid = {row[0].replace("\\", "/") for row in self.db.execute("SELECT crop FROM events")}
        for sub in ("entries", "exits"):
            root = self.out / "logs" / sub
            if not root.exists():
                continue
            for p in root.rglob("*.jpg"):
                rel = p.relative_to(self.out).as_posix()
                if p.name.endswith(".tmp.jpg") or rel not in valid:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass

    def load_faces(self):
        rows = self.db.execute(
            "SELECT face_id, embedding FROM faces WHERE embedding IS NOT NULL ORDER BY face_id"
        ).fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s, id_source="arcface"):
        blob = None if emb is None else emb.astype(np.float32).tobytes()
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding, id_source) VALUES (?, ?, ?, ?)",
            (round(video_s, 2), now_iso(), blob, id_source),
        )
        self.db.commit()
        return cur.lastrowid

    def update_face_embedding(self, face_id, emb, id_source="arcface"):
        blob = None if emb is None else emb.astype(np.float32).tobytes()
        self.db.execute(
            "UPDATE faces SET embedding = ?, id_source = ? WHERE face_id = ?",
            (blob, id_source, int(face_id)),
        )
        self.db.commit()

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        folder = "entries" if ev.event == "entry" else "exits"
        rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        path = self.out / rel
        if path.parent not in self._created_dirs:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._created_dirs.add(path.parent)
        key = (ev.face_id, ev.event, t)
        row = (ev.face_id, ev.event, t, *bbox, rel, now_iso())
        line = json.dumps({"face_id": ev.face_id, "event": ev.event, "video_time_s": t, "bbox": bbox, "crop": rel})
        self.pending_events.append((key, path, ev.crop, row, line, (t, ev.event, ev.face_id, bbox, rel)))

    def flush(self):
        """Strict commit order: 1) Atomic crop write -> 2) SQLite INSERT OR IGNORE + commit -> 3) JSONL & events.log."""
        if not self.pending_events:
            if self.db.in_transaction:
                self.db.commit()
            return

        # Step 0: Deduplicate against committed rows and within this batch before encoding any JPEGs.
        existing = {
            (r[0], r[1], r[2])
            for r in self.db.execute("SELECT face_id, event, video_time_s FROM events")
        }
        to_write = []
        seen = set()
        for item in self.pending_events:
            key = item[0]
            if key in existing or key in seen:
                continue
            seen.add(key)
            to_write.append(item)
        self.pending_events = []
        if not to_write:
            return

        # Step 1: Write crops atomically (write-temp-sync-rename) before DB commit.
        for _, path, crop, _, _, _ in to_write:
            _write_jpeg_atomic(path, crop, quality=90)

        # Step 2: Insert idempotently and commit in one SQLite transaction.
        inserted = []
        for _, _, _, row, line, log_args in to_write:
            cur = self.db.execute(
                "INSERT OR IGNORE INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            if cur.rowcount == 1:
                inserted.append((line, log_args))
        self.db.commit()

        # Step 3: Append only newly committed rows to events.jsonl (fsynced) and events.log.
        if inserted:
            self.jsonl.write("".join(line + "\n" for line, _ in inserted))
            self.jsonl.flush()
            os.fsync(self.jsonl.fileno())
            for _, log_args in inserted:
                self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", *log_args)
            self._handler.flush()

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        t = round(float(ev.video_time_s), 2)
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        if path.parent not in self._created_dirs:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._created_dirs.add(path.parent)
        _write_jpeg_atomic(path, frame, quality=90)
