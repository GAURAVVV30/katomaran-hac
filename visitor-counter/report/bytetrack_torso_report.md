# ByteTrack + HSV Torso Fallback Prototype — Benchmark & Accuracy Report

**Date**: 2026-12-30  
**Hardware**: AMD Ryzen 5 5600H (6 physical cores / 12 logical processors), 15.3 GB RAM, CPU-only  
**Runtime**: Python `3.13.14` (`visitor-counter/.venv/Scripts/python.exe`)  
**Models (Unchanged)**: `yolov8n-face.onnx` (`12,337,649` B) · `w600k_mbf.onnx` (`13,616,099` B)  
**Feature Flag**: `bytetrack_torso_enabled` (default `false` — unmodified `visitor-counter/config.json` keeps baseline behavior intact)  
**ON Prototype Config**: `bytetrack_high_thresh=0.5`, `bytetrack_low_thresh=0.15`, `bytetrack_iou_thresh=0.3`, `bytetrack_low_iou_thresh=0.35`, `bytetrack_edge_max_age_s=2.0`, `torso_match_threshold=0.80`, `torso_max_gap_s=2.5`, `torso_max_dist_frac=0.20` (stored in conversation scratch dir with absolute model paths, leaving `visitor-counter/config.json` untouched)  
**Tool**: `visitor-counter/eval.py` (clean scratch `--out` per video/mode)  
**Preserved Reports**: [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md) · [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) · [first_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/first_benchmark.md) · [second_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/second_benchmark.md) · [every_video_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report.md) · [db_reliability_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/db_reliability_report.md)

> **Accuracy Measurement Honesty Note**  
> The `Video Datasets/` directory contains **no ground-truth annotations** (no human-labeled bounding boxes, visitor counts, or track IDs). Standard supervised metrics — **Precision, Recall, F1, IDF1, and MOTA** — are therefore explicitly **`N/A (needs ground-truth labels)`**. All measurable entry/exit/visitor/track/quality/similarity/integrity metrics from `eval.py` (`scorecard.json`, `metrics.json`, `events.jsonl`, `visitors.db`, `events.log`) are reported directly below.

---

## 1. What Changed (Minimal Non-Breaking Stack)

| File | Substance |
| --- | --- |
| `visitor-counter/vcount/tracker.py` | Pure-NumPy 8-state constant-velocity `_KalmanBox` and `ByteTracker` (2-stage high+low score IoU matching, edge-aware `edge_max_age_s`). Preserved `Tracker` and `update(dets, t) -> (matched, new, removed)` signature compatibility (`frame_shape=None` optional). |
| `visitor-counter/vcount/recognition.py` | `extract_torso_hist(frame, bbox, bins=(16, 16), min_valid_frac=0.10)` (OpenCV HSV H-S histogram with `V >= 25` shadow mask and 10% minimum valid-pixel fraction guard, L2-normalized) and `TorsoGallery` with optional spatio-temporal gating (`max_gap_s=2.5`, `max_dist_frac=0.20`), `exclude_ids`, and `touch()`. |
| `visitor-counter/vcount/pipeline.py` | Wired `bytetrack_torso_enabled` (default `False`). When `False`, exact baseline path runs untouched. When `True`, selects `ByteTracker`, lowers `detector.conf` to `min(conf, bytetrack_low_thresh)`, keeps ArcFace primary, uses spatio-temporally gated `TorsoGallery` (excluding IDs currently held by live ArcFace tracks) as additive fallback, and fixes `torso_upgrade` so that (a) a competing ArcFace match (`best_id != prev_id`) resets `first_t/bbox/crop`, and (b) when no competing ArcFace identity matches (`best_id is None`), it enriches `prev_id` with the sharper embedding instead of splitting into a duplicate `face_id`. |

Unchanged: `frontend/`, `eval.py`, `vcount/store.py` (all 5 DB durability fixes intact), `vcount/detector.py`, `vcount/models.py`, `visitor-counter/config.json`, both ONNX models, and all 6 existing reports.

---

## 2. Review Fixes Applied in This Pass

1. **Fixed `183903` ON duplicate-visitor false split (`7 → 6` visitors, `14 → 12` events)**: Visual inspection of `2_entry_16.46.jpg`, `2_exit_22.21.jpg`, `4_entry_21.81.jpg`, and `4_exit_26.77.jpg` from the prior run confirmed `face_id=4` was the exact same woman as `face_id=2` (identical gold earring, purple-and-white patterned top with tan/gold border). Previously, when `track=12` matched `face_id=2` via torso (`sim=0.949`) and then produced a sharp face (`quality=0.73`) whose ArcFace similarity to `face_id=2`'s blurry `quality=0.51` embedding was `0.287 < 0.40`, `pipeline.py` discarded `prev_id=2` and registered a duplicate `face_id=4`. Now it enriches `face_id=2` with the sharp embedding (`torso_upgrade track=12 face_id=2 sim=0.287 quality=0.73`) and keeps exact **6 visitors / 12 events** parity.
2. **Added spatio-temporal gating + active-ArcFace exclusion to `TorsoGallery`**: Previously, `TorsoGallery` matched globally across the entire frame, allowing `video_sample1.mp4` ON to teleport `face_id=3` from `[1383, 0]` to `[3789, 1232]` (2,400+ px away in 0.27 s). With `max_gap_s=2.5`, `max_dist_frac=0.20`, and `exclude_ids`, the instant 2,400 px jump is eliminated (`torso_rec` reduced `15 → 12`).

---

## 3. Head-to-Head Benchmark: OFF (Baseline Parity) vs ON (ByteTrack + Gated Torso)

### 3.1 Primary Problem Video: `record_20250620_190727.mp4` (2688×1520, 25.03 fps, 1502 frames, 60.0 s)

| Metric | Prior Report (`every_video_report.md`) | OFF (Baseline Parity) | ON (ByteTrack + Torso) | Delta (ON vs OFF) |
| --- | ---: | ---: | ---: | ---: |
| **Speed (FPS / ×RT)** | 78.87 fps / 3.15× | **84.66 fps / 3.38×** | **86.30 fps / 3.45×** | +1.64 fps (+1.9%) |
| **Latency `p50` / `p95` / `max` (ms)** | 37.4 / 94.0 / 105.7 | **33.7 / 85.9 / 132.7** | **33.2 / 79.4 / 93.1** | -0.5 / -6.5 / -39.6 ms |
| **CPU-s / Avg cores / Load %** | 79.2 s / — / — | **74.5 s / 4.09 / 34.1%** | **73.8 s / 4.13 / 34.4%** | -0.7 CPU-s (-0.9%) |
| **Peak RSS (MB) / Growth** | 219 MB / — | **218 MB / -14.8 MB** | **219 MB / +2.5 MB** | +1 MB |
| **Visitors (`faces` table)** | 1 (1) | **1 (1)** | **1 (1)** | **Exact parity** |
| **Events (Entry / Exit)** | 2 (1 / 1) | **2 (1 / 1)** | **2 (1 / 1)** | **Exact parity** |
| **Tracks started / lost** | 7 / 7 | **7 / 7** (1 id, 6 unid) | **4 / 4** (1 id, 3 unid) | **-42.9% started (-50.0% unid lost)** |
| **Registrations / Recognitions / ID sw** | 1 / 0 / 0 | **1 / 0 / 0** | **1 / 0 / 0** | Same |
| **Torso recognitions / upgrades** | N/A | 0 / 0 | **0 / 0** | — |
| **Visitor 1 timeline (entry → exit)** | — | `28.20 s → 29.24 s` | `28.20 s → 30.04 s` | **Tracked +0.80 s longer** |
| **`face_quality` (min / mean / max)** | 0.510 / 0.510 / 0.510 | 0.510 / 0.510 / 0.510 (n=2) | 0.510 / 0.510 / 0.510 (n=2) | Identical |
| **ArcFace sim (valid n)** | N/A (n=0) | N/A (n=0) | N/A (n=0) | Identical |
| **`eval.py` output check** | PASS | **PASS** | **PASS** | — |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A (no labels)** | **N/A (no labels)** | — |

### 3.2 Regression Check 1: `record_20250620_183903.mp4` (2688×1520, 25.03 fps, 1502 frames, 60.0 s)

| Metric | Prior Report (`every_video_report.md`) | OFF (Baseline Parity) | ON (ByteTrack + Torso) | Delta (ON vs OFF) |
| --- | ---: | ---: | ---: | ---: |
| **Speed (FPS / ×RT)** | 36.09 fps / 1.44× | **52.08 fps / 2.08×** | **50.77 fps / 2.03×** | -1.31 fps (-2.5%) |
| **Latency `p50` / `p95` / `max` (ms)** | 103.7 / 170.6 / 211.7 | **75.8 / 104.1 / 132.1** | **77.7 / 105.4 / 131.7** | +1.9 / +1.3 / -0.4 ms |
| **CPU-s / Avg cores / Load %** | 172.5 s / 4.10 / 34.1% | **125.3 s / 4.28 / 35.7%** | **127.2 s / 4.24 / 35.3%** | +1.9 CPU-s (+1.5%) |
| **Peak RSS (MB) / Growth** | 221 MB / +0.9 MB | **217 MB / +0.6 MB** | **218 MB / -10.9 MB** | +1 MB |
| **Visitors (`faces` table)** | 6 (6) | **6 (6)** | **6 (6)** | **Exact parity (fixed 7→6!)** |
| **Events (Entry / Exit)** | 12 (6 / 6) | **12 (6 / 6)** | **12 (6 / 6)** | **Exact parity (fixed 14→12!)** |
| **Tracks started / lost** | 33 / 31 | **33 / 31** (9 id, 22 unid) | **25 / 23** (13 id, 10 unid) | **-24.2% started (-54.5% unid lost)** |
| **Registrations / Recognitions / ID sw** | 6 / 3 / 0 | **6 / 3 / 0** | **6 / 5 / 0** | +2 ArcFace recogs, 0 ID sw |
| **Torso recognitions / upgrades** | N/A | 0 / 0 | **3 / 1** | Safe enrich of `face_id=2` |
| **`face_quality` (min / mean / max)** | 0.500 / 0.601 / 0.780 | 0.500 / 0.598 / 0.780 (n=196) | 0.500 / 0.599 / 0.780 (n=197) | +0.001 mean |
| **Logged sim (min / mean / max)** | 0.077 / 0.750 / 0.931 | 0.077 / 0.750 / 0.931 (n=192) | 0.077 / 0.764 / 0.973 (n=198) | **+0.014 mean** (includes torso sims) |
| **Similarity `≥ 0.4` rate** | 90.48% | 90.62% (174/192) | **92.42% (183/198)** | **+1.80 pts** |
| **`eval.py` output check** | PASS | **PASS** | **PASS** | — |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A (no labels)** | **N/A (no labels)** | — |

### 3.3 Regression Check 2: `video_sample1.mp4` (3840×2160, 29.97 fps, 240 frames, 8.0 s)

| Metric | Prior Report (`every_video_report.md`) | OFF (Baseline Parity) | ON (ByteTrack + Torso) | Delta (ON vs OFF) |
| --- | ---: | ---: | ---: | ---: |
| **Speed (FPS / ×RT)** | 31.43 fps / 1.05× | **34.04 fps / 1.14×** | **32.19 fps / 1.07×** | -1.85 fps (-5.4%) |
| **Latency `p50` / `p95` / `max` (ms)** | 105.9 / 127.9 / 146.3 | **95.5 / 116.5 / 135.0** | **105.0 / 124.0 / 136.8** | +9.5 / +7.5 / +1.8 ms |
| **CPU-s / Avg cores / Load %** | 42.3 s / — / — | **38.4 s / 5.09 / 42.4%** | **36.9 s / 4.64 / 38.6%** | -1.5 CPU-s (-3.9%) |
| **Peak RSS (MB) / Growth** | 351 MB / — | **338 MB / +3.3 MB** | **358 MB / -15.9 MB** | +20 MB |
| **Visitors (`faces` table)** | 6 (6) | **6 (6)** | **6 (6)** | **Exact parity** |
| **Events (Entry / Exit)** | 12 (6 / 6) | **12 (6 / 6)** | **12 (6 / 6)** | **Exact parity** |
| **Tracks started / lost** | 155 / 115 | **155 / 115** (4 id, 111 unid) | **135 / 90** (8 id, 82 unid) | **-12.9% started (-26.1% unid lost)** |
| **Registrations / Recognitions / ID sw** | 6 / 1 / 0 | **6 / 1 / 0** | **6 / 1 / 0** | Same |
| **Torso recognitions / upgrades** | N/A | 0 / 0 | **12 / 0** | Reduced from 15 → 12 |
| **`face_quality` (min / mean / max)** | 0.500 / 0.557 / 0.650 | 0.500 / 0.555 / 0.650 (n=21) | 0.500 / 0.555 / 0.650 (n=21) | Identical |
| **Logged sim (min / mean / max)** | 0.135 / 0.527 / 0.793 | 0.135 / 0.527 / 0.793 (n=15) | 0.135 / 0.705 / 0.988 (n=27) | Includes 12 torso sims (`0.848–0.988`) |
| **Similarity `≥ 0.4` rate** | 64.29% | 66.67% (10/15) | 81.48% (22/27) | Includes 12 torso sims |
| **`eval.py` output check** | PASS | **PASS** | **PASS** | — |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A (no labels)** | **N/A (no labels)** | — |

---

## 4. Per-Visitor Entry/Exit Timelines (OFF vs ON)

### `record_20250620_190727.mp4`
- **OFF**: `1: 28.20→29.24`
- **ON**: `1: 28.20→30.04` (+0.80 s continuous tracking before exit)

### `record_20250620_183903.mp4`
- **OFF** (6 visitors / 12 events): `1: 0.00→1.84`, `2: 16.46→26.69`, `3: 19.73→27.00`, `4: 27.24→34.27`, `5: 27.88→33.80`, `6: 58.64→58.88`
- **ON** (6 visitors / 12 events): `1: 0.00→1.76`, `2: 16.46→26.77`, `3: 20.21→26.53`, `4: 27.24→34.27`, `5: 27.56→34.27`, `6: 57.76→59.60`

### `video_sample1.mp4`
- **OFF** (6 visitors / 12 events): `1: 0.00→0.87`, `2: 0.80→7.94`, `3: 2.80→3.47`, `4: 0.00→3.40`, `5: 5.27→7.94`, `6: 1.47→6.74`
- **ON** (6 visitors / 12 events): `1: 0.00→7.41`, `2: 0.80→7.94`, `3: 2.80→7.94`, `4: 2.54→3.47`, `5: 5.27→7.94`, `6: 5.41→6.74`

---

## 5. Known Issues & Remaining Risk

1. **No ground-truth labels**: `Video Datasets/` has no human-labeled P/R/F1/IDF1/MOTA annotations.
2. **Dense-crowd torso chaining (`video_sample1.mp4` ON)**: Although spatio-temporal gating eliminated the prior 2,400 px instant jump, calling `torso_gallery.touch(best_id, t, tr.det.bbox)` on torso-only matches still allows an ID to hop across nearby people wearing similar muted colors in dense 4K crowds (e.g., `face_id=3` hopped `track=46 → 96 → 120 → 124 → 126 → 127 → 131`). Only refreshing `meta` on **ArcFace-verified** sightings (or tightening `torso_max_dist_frac` / requiring a higher HSV saturation) would prevent torso random-walk drift.
3. **Full 23-video sweep not run**: Only 3 videos were benchmarked in this pass; run the remaining 20 videos before flipping `bytetrack_torso_enabled` to `true` by default.
4. **No `--kill-after` re-run**: `vcount/store.py` was untouched in both attempts, so crash-recovery durability was not re-tested.
