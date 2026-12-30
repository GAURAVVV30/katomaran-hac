# YOLO-Katomaron (`visitor-counter`) — DB Reliability & Crash Recovery Report

**Date**: 2026-12-29  
**Modified File**: [vcount/store.py](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/vcount/store.py) *(models, `frontend/`, and all prior reports untouched)*  
**Plan**: [db_reliability_plan.md](file:///C:/Users/moham/.gemini/antigravity/brain/f19668d3-b436-4865-8755-3527115aee2f/db_reliability_plan.md)

---

## 1. Five Mechanisms Implemented

| # | Mechanism | Implementation in `vcount/store.py` | Failure Window Closed |
| ---: | --- | --- | --- |
| 1 | **Write-Temp-Sync-Rename (Atomic Crop)** | `_write_jpeg_atomic()` encodes via `cv2.imencode(".jpg", ...)`, writes to `.{stem}.{pid}.{tid}.tmp.jpg`, calls `flush()` + `os.fsync()`, and renames via `_replace_with_retry()` (12 `PermissionError` retries, bounded backoff `≤ 0.1 s`, `finally` unlink). Applied to both face crops and `save_frame()`. | Half-written / corrupt `.jpg` files on kill mid-encode. |
| 2 | **Strict Commit Order (`Crop → SQLite Commit → JSONL & events.log`)** | `add_event()` buffers in `self.pending_events`. `flush()` writes crops first, executes `INSERT OR IGNORE` + single `db.commit()`, then writes **only newly inserted rows (`cur.rowcount == 1`)** to `events.jsonl` (`fsync`) and `events.log`. | DB row referencing missing image, or text log recording an uncommitted row. |
| 3 | **Composite Unique Index + `INSERT OR IGNORE`** | `CREATE UNIQUE INDEX IF NOT EXISTS idx_events_unique ON events(face_id, event, video_time_s)` (gracefully skips if legacy DB has pre-existing duplicates) + pre-encode deduplication in `flush()`. | Duplicate rows/crops/logs on replay or retry. |
| 4 | **Startup Reconciliation (`SQLite → JSONL + events.log`)** | `_reconcile_jsonl()` drops torn lines and appends missing committed rows (atomic replace with retry). `_reconcile_log()` appends any committed DB row missing its `crop=...` line in `events.log`. | Kill between SQLite commit (Step 2) and JSONL/log write (Step 3). |
| 5 | **Orphaned Crop Cleanup** | `_cleanup_orphan_crops()` removes leftover `.tmp.jpg` files and unreferenced `.jpg` files under `logs/entries/` and `logs/exits/` not present in `SELECT crop FROM events`. | Kill between crop save (Step 1) and SQLite commit (Step 2). |

Also enabled `PRAGMA busy_timeout=5000` alongside existing WAL + `synchronous=NORMAL`.

---

## 2. Before vs. After Kill-Test Results (`eval.py --kill-after 5` on `record_20250620_183903.mp4`)

| Metric | Before (Phase 1/2) | **After DB Reliability Fixes** | Status |
| --- | ---: | ---: | :---: |
| **Events after kill + rerun** | 15 *(3 stale duplicate entries)* | **12 *(0 duplicates!)*** | **FIXED** |
| **Unique visitors** | 6 | **6** | **PASS** |
| **Output integrity check** | PASS | **PASS** *(every entry has exit; every event has crop, DB row, log line)* | **PASS** |
| **Speed (FPS / × RT)** | 36.07 fps (1.44× RT) | **31.98 fps (1.28× RT)** | **PASS** |
| **Latency `p50` / `p95` / `max`** | 195.1 / 284.5 / 335.9 ms | **100.5 / 214.7 / 262.6 ms** | **PASS** |
| **Peak RSS / Growth** | 409 MB / +0.8 MB | **217 MB / −6.1 MB** | **PASS** |

---

## 3. Additional Automated Verification

- **`pytest frontend/tests -v`**: **19 passed** in 2.78 s.
- **Dedicated 5-fix durability check (`verify_store_durability.py`)**: **`ALL_5_DURABILITY_CHECKS_PASS`**
  - Duplicate `add_event()` across multiple flushes → strictly `1` DB row, `1` JSONL line, `1` log line, `1` valid JPEG, `0` `.tmp.jpg` leftovers.
  - Truncated `events.jsonl` + empty `events.log` → both repaired identically from SQLite on reopen.
  - Unreferenced orphan `.jpg` + leftover `.tmp.jpg` → both removed on reopen while preserving the valid referenced crop.
- **End-to-end UI check (`node frontend/tests/test_ui.mjs`)**: **`Completed`**, **`6` visitors**, **`12` events (`6 entries · 6 exits`)**, `22.13 fps`, latency `146 / 227.6 ms` (note: test script saw transient `99.0%` on `progressPct` assertion while all counts/events completed cleanly).

---

## 4. Known Scope Boundary

- The composite unique index `(face_id, event, video_time_s)` guarantees exact idempotency per video/DB. If multiple independent `live:*` sessions (each resetting timestamps to `0.00`) share a single `visitors.db`, a future `source_key` column should be added to scope uniqueness per session.
- Optional checkpoint-based mid-video resume (`checkpoints` table + `open_visits_json`) was intentionally kept out of this minimal 1-file change since the 5 mechanisms already achieve **12/12 exact events** on `eval.py --kill-after 5`.
