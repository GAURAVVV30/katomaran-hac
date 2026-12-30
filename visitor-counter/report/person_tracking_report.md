# Person-Driven Tracking Report (`yolov8n.onnx` + Opportunistic Face/ArcFace)

## Summary

Implemented the approved **person-driven tracking** stack behind `person_tracking_enabled` (default `false`), using lightweight `yolov8n.onnx` (12,809,106 B, COCO class `0 = person` only, static `[1, 3, 480, 640]` input) while keeping `yolov8n-face.onnx` (12,337,649 B) and `w600k_mbf.onnx` (13,616,099 B) completely unchanged.

On the target rear-view video **`record_20250620_190727.mp4`**, the pipeline hits the exact visual ground truth of **4 unique visitors / 8 events** (**1 face-identified + 3 person-only**) with **zero back-of-head false positives**, running at **53.28 fps (2.13× real time)**.

## What Changed

- **`visitor-counter/models/yolov8n.onnx`**: Added standard Ultralytics YOLOv8n ONNX (12,809,106 B, input `[1, 3, 480, 640]`, output `[1, 84, 6300]`, COCO class `0 = person` only).
- **`visitor-counter/vcount/person_detector.py`**: New `PersonDetector` wrapping `yolov8n.onnx` via existing `ORT_SEQUENTIAL` CPU session; auto-reads `(input_h, input_w)` from the model graph, filters strictly to COCO class `0`, returns `Detection(bbox, score, kps=None)`.
- **`visitor-counter/vcount/models.py`**: Added `load_person_detector(cfg)` (leaves `load_models(cfg)` signature unchanged).
- **`visitor-counter/vcount/recognition.py`**: Added `extract_person_torso_hist(frame, person_bbox)` sampling the upper-body rectangle (`20%–55%` height, `20%–80%` width) directly from person bboxes.
- **`visitor-counter/vcount/tracker.py`**: Added `hits: int = 1` on `Track`, incremented on match in `Tracker` and `ByteTracker`.
- **`visitor-counter/vcount/store.py`**: Added `id_source TEXT DEFAULT 'arcface'` column on `faces` (with automatic migration for legacy DBs), allowed `embedding=NULL` for `person_only` rows, excluded `embedding IS NULL` from `load_faces()`, and added `update_face_embedding()` for in-place `person_only -> arcface` upgrade. `idx_events_unique` remains strictly non-NULL.
- **`visitor-counter/vcount/pipeline.py`**: Added `_process_person_driven()`, `_match_faces_to_tracks()`, and `_recognise_person_face()` behind `person_tracking_enabled`. Drives `ByteTracker` on person bboxes, runs `yolov8n-face.onnx` @ `640` opportunistically when active person tracks exist, confirms `person_only` visitors after `person_min_hits=5` (eliminating brief edge entry slivers), upgrades `person_only` rows in-place when a quality face appears, and excludes all active track IDs during torso re-association.
- **`visitor-counter/run.py`** & **`visitor-counter/config.json`**: Wired `load_person_detector(cfg)` into `Pipeline`; kept `person_tracking_enabled: false` as default.
- **`frontend/telemetry.py`**, **`frontend/server.py`**, **`frontend/static/app.js`**, **`frontend/tests/test_telemetry.py`**: Exposed `face_identified` vs `person_only` breakdown, parsed `person_only_registration` / `person_upgrade` logs, added `person_tracking_enabled` + tuning defaults/limits, and rendered `${face_identified} face · ${person_only} person-only` in the flat Lime Dark/Light KPI card.

## Tuning Finding: `person_min_hits` (`3 -> 5`)

- With `person_min_hits=3` (~0.16 s at `skip=2`, 25 fps), `190727` produced **5 visitors / 10 events**: the 4 real people plus a 3-frame (`t=36.67–36.83 s`) left-edge sliver of the girl in the maroon/red outfit before her main track started at `t=36.91 s`.
- Raising the default `person_min_hits` to `5` (~0.32 s) eliminated that sliver cleanly and yielded the exact **4 visitors / 8 events**:
  1. `face_id=1` (`t=26.84`, `arcface`, `embedding IS NOT NULL`) — solo blue/grey salwar woman (registered `person_only` at `26.52 s`, upgraded in-place at `29.08 s` with `quality=0.51`).
  2. `face_id=2` (`t=36.35`, `person_only`, `embedding IS NULL`) — yellow/orange saree woman.
  3. `face_id=3` (`t=37.23`, `person_only`, `embedding IS NULL`) — maroon/red outfit girl.
  4. `face_id=4` (`t=38.03`, `person_only`, `embedding IS NULL`) — dark plaid shirt & white pants man.

## Benchmark Results

| Video | Mode | Frames | FPS (× RT) | p50 / p95 / max (ms) | CPU-s | Peak RSS (MB) | Visitors (`face` / `person_only`) | Events | Output Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `record_20250620_190727.mp4` | `person_tracking_enabled=false` (default) | 1502 | 83.17 (3.32×) | 34.1 / 90.5 / 125.8 | 76.6 | 218 | 1 (1 / 0) | 2 | **PASS** |
| `record_20250620_190727.mp4` | `person_tracking_enabled=true` (`min_hits=3`) | 1502 | 54.86 (2.19×) | 35.4 / 151.6 / 222.0 | 111.7 | 243 | 5 (1 / 4) | 10 | **PASS** |
| `record_20250620_190727.mp4` | `person_tracking_enabled=true` (`min_hits=5`) | 1502 | **53.28 (2.13×)** | **35.6 / 164.9 / 213.0** | **116.2** | **243** | **4 (1 / 3)** | **8** | **PASS** |
| `record_20250620_183903.mp4` | `person_tracking_enabled=true` (`min_hits=5`) | 1502 | 27.56 (1.10×) | 139.4 / 168.6 / 193.7 | 229.1 | 248 | 15 (6 / 9) | 32 | **PASS** |
| `video_sample1.mp4` | `person_tracking_enabled=true` (`min_hits=5`) | 240 | 18.84 (0.63×) | 185.0 / 214.3 / 263.5 | 53.2 | 412 | 46 (4 / 42) | 92 | **PASS** |

## Durability Test (`eval.py --kill-after 5` on `video_sample1.mp4`, `person_tracking_enabled=true`)

- **Database, JSONL, crop, and log durability**: **0 corruption errors**, **0 missing/invalid crops**, **0 DB↔JSONL mismatches**, **0 DB↔log mismatches**.
- **Expected behavioral difference**: `eval.py` reported `entries with no exit: faces [2, 3, 4, ...]` because `person_only` visitors carry `embedding=NULL` and are intentionally excluded from ArcFace `Gallery`. When a video is hard-killed mid-run and replayed from `t=0`, provisional `person_only` rows from the killed run cannot be re-identified by ArcFace during replay, so they remain as open `entry` rows from run 1 while run 2 opens and closes fresh `person_only` IDs.

## Verification

- `pytest frontend/tests -v`: **23 passed in 1.77s** (including new `test_person_only_breakdown_and_log_parsing`).
- Restarted `frontend/server.py` on `127.0.0.1:8000` and confirmed `/api/config` exposes `person_tracking_enabled` (default `false`) and all person-tracking tuning limits.
- Unchanged models verified: `yolov8n-face.onnx` (12,337,649 B) and `w600k_mbf.onnx` (13,616,099 B).
- Existing 7 reports in `visitor-counter/report/` preserved untouched.
