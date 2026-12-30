# YOLO-Katomaron (`visitor-counter`) — Full Dataset Every-Video Benchmark v3 & Ground Truth Report

**Date**: 2026-12-30  
**Dataset**: `f:\Studies\Project\1. Python project\YOLO-Katomaron\Video Datasets` (**23 videos**, 22× 2.7K ~25 fps + 1× 4K 29.97 fps)  
**Hardware**: AMD Ryzen 5 5600H (6 physical cores / 12 logical processors), 15.3 GB RAM, CPU-only  
**Runtime**: Python `3.13.14` (`visitor-counter/.venv/Scripts/python.exe`)  
**Models (Unchanged)**: `yolov8n-face.onnx` (`12,337,649` B) · `w600k_mbf.onnx` (`13,616,099` B) · `yolov8n.onnx` (`12,809,106` B, used only when `person_tracking_enabled=true`)  
**Default Config (`visitor-counter/config.json`, unmodified)**: `detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `track_max_age_s=1.0`, `exit_grace_s=2.0`, `registration_min_quality=0.5`, `match_threshold=0.4`, `num_threads=0`, **`person_tracking_enabled=false`**  
**Comparison Config (scratch copy)**: `person_tracking_enabled=true` with resolved absolute model paths + latest `pipeline.py` fixes (`person_face_every_n=2`, ArcFace-only `torso_gallery.touch()`, `sim=%.4f`, `0.80` containment + `±5%` margin, `person_torso_max_gap_s < exit_grace_s` clamped to `min(1.8, exit_grace_s - 0.1) = 1.8 s`)  
**Tool**: `visitor-counter/eval.py --allow-empty` (46 sequential clean runs in `C:\Users\moham\.gemini\antigravity\brain\f19668d3-b436-4865-8755-3527115aee2f\scratch\every_video_eval_3\`)  
**Related Reports**: [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md) · [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) · [first_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/first_benchmark.md) · [second_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/second_benchmark.md) · [every_video_report_1.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report_1.md) · [db_reliability_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/db_reliability_report.md) · [bytetrack_torso_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/bytetrack_torso_report.md) · [person_tracking_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/person_tracking_report.md) · [every_video_report_2.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report_2.md) · [analytics_tracking_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/analytics_tracking_report.md)

> **Ground-Truth & Accuracy Honesty Note**  
> `Video Datasets/` has **no human-annotated label file** (no labeled bounding boxes, visitor counts, or track IDs) for the full 23-video dataset. Only **`record_20250620_190727.mp4`** has a previously visually confirmed count of **4 real people** (1 solo blue/grey salwar woman with frontal/profile face + 3 rear-view family members). All other 22 videos are explicitly marked **`N/A (needs ground-truth labels)`** — no synthetic or estimated ground-truth counts are invented.

---

## 1. Executive Summary & Evolution Comparison (`v1` → `v2` → `v3`)

| Metric | `every_video_report_1.md` (Default) | `every_video_report_2.md` (Default) | **`v3` Default (`person=false`)** | `every_video_report_2.md` (Person) | **`v3` Person-Driven (`person=true`)** | Δ `v3` vs `v2` (Person) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Videos tested** | 23 | 23 | **23** | 23 | **23** | Same |
| **Total eval wall time** | 543.6 s (9.1 min) | 492.2 s (8.2 min) | **475.6 s (7.9 min)** | 1141.3 s (19.0 min) | **801.9 s (13.4 min)** | **-339.4 s (-29.7%)** |
| **Total CPU-seconds** | 2204.4 CPU-s | 1975.9 CPU-s | **1933.6 CPU-s** | 4626.9 CPU-s | **3260.9 CPU-s** | **-1366.0 s (-29.5%)** |
| **FPS (all 23) min/mean/med/max** | 31.43 / 67.18 / 65.04 / 108.91 | 35.18 / 73.39 / 69.75 / 118.18 | **33.98 / 74.80 / 71.14 / 116.55** | 16.83 / 32.27 / 27.84 / 55.67 | **21.73 / 44.68 / 38.72 / 70.94** | **mean +12.41 (+38.5%)** |
| **FPS (22× 2.7K) min/mean/max** | 36.09 / 68.81 / 108.91 | 43.25 / 75.13 / 118.18 | **50.62 / 76.66 / 116.55** | 19.19 / 32.97 / 55.67 | **32.30 / 45.73 / 70.94** | **mean +12.76 (+38.7%)** |
| **×RT (all 23) min/mean/med/max** | 1.05 / 2.67 / 2.60 / 4.35 | 1.17 / 2.92 / 2.79 / 4.72 | **1.13 / 2.98 / 2.84 / 4.66** | 0.56 / 1.28 / 1.11 / 2.22 | **0.73 / 1.78 / 1.55 / 2.83** | **min +0.17×** |
| **Clips below 1.0× RT** | 0 / 23 | 0 / 23 | **0 / 23** | 7 / 23 | **1 / 23** (`video_sample1.mp4`) | **−6 clips (all 22× 2.7K ≥ 1.29× RT!)** |
| **Latency `p50` (ms) min/mean/max** | 1.5 / 49.3 / 105.9 | 1.9 / 45.3 / 93.8 | **1.6 / 43.2 / 95.2** | 34.3 / 133.8 / 207.4 | **31.0 / 92.2 / 155.0** | **mean -41.6 ms (-31.1%)** |
| **Latency `p95` (ms) min/mean/max** | 86.0 / 110.1 / 170.6 | 77.5 / 94.2 / 121.2 | **78.3 / 95.7 / 124.4** | 155.3 / 189.5 / 249.4 | **115.8 / 127.3 / 175.4** | **mean -62.2 ms (-32.8%)** |
| **Latency `max` (ms) min/mean/max** | 99.4 / 154.5 / 279.6 | 91.7 / 119.2 / 160.8 | **101.1 / 128.6 / 199.8** | 195.2 / 233.4 / 322.2 | **131.4 / 158.1 / 214.6** | **mean -75.3 ms (-32.3%)** |
| **Peak RSS (MB) 2.7K / 4K** | 216–221 / 351 | 215–223 / 335 | **215–220 / 352** | 235–248 / 410 | **236–248 / 413** | +0 / +3 MB |
| **Unique visitors (sum across 23)** | 49 | 49 | **49** | 201 (`43` af / `158` po) | **203 (`38` af / `165` po)** | **+2 (-5 af, +7 po)** |
| **`faces` table rows** | 49 | 49 | **49** | 201 | **203** | 1:1 parity: True |
| **Events (entries / exits)** | 98 (49 / 49) | 98 (49 / 49) | **98 (49 / 49)** | 404 (202 / 202) | **406 (203 / 203)** | **0 double-entries (`203×2=406`!)** |
| **Tracks started / lost (id / unid)** | 471 / 410 (79 / 331) | 471 / 410 (79 / 331) | **471 / 410 (79 / 331)** | 210 / 127 (121 / 6) | **210 / 127 (121 / 6)** | Identical |
| **Registrations (`af` / `po`)** | 49 (49 / 0) | 49 (49 / 0) | **49 (49 / 0)** | 201 (2 / 199) | **203 (3 / 200)** | +1 af / +1 po |
| **Person in-place upgrades (`po→af`)** | N/A | 0 | **0** | 41 | **35** | -6 (due to `every_n=2`) |
| **ArcFace recogs / ID switches** | 36 / 0 | 36 / 0 | **36 / 0** | 1 / 0 | **0 / 0** | 0 ID switches |
| **Torso recogs / upgrades (s/e/sw)** | N/A | 0 / 0/0/0 | **0 / 0/0/0** | 1 / 0/0/0 | **0 / 0/0/0** | **0 torso re-links** |
| **ArcFace embeddings (tot / valid / `-1`)** | 1288 / 1267 / 21 | 1288 / 1267 / 21 | **1288 / 1267 / 21** | 1268 / 1247 / 21 | **577 / 559 / 18** | **-54.5% embeds** |
| **`face_quality` min / mean / max** | 0.500 / 0.617 / 0.790 | 0.500 / 0.617 / 0.790 | **0.500 / 0.617 / 0.790** | 0.500 / 0.617 / 0.790 | **0.500 / 0.618 / 0.790** | Same |
| **Cosine sim min / mean / max** | 0.051 / 0.772 / 0.983 | 0.051 / 0.772 / 0.983 | **0.0507 / 0.7721 / 0.9831** | 0.051 / 0.777 / 0.983 | **0.0619 / 0.7031 / 0.9158** | Now `%.4f` |
| **Logged `sim >= 0.4000` rate** | 95.82% (1214/1267) | 95.82% (1214/1267) | **95.74% (1213/1267)** | 95.91% (1196/1247) | **91.59% (512/559)** | **Exact match w/ `best!=None`!** |
| **Actual `best != None` match rate** | 95.74% (1213/1267) | 95.74% (1213/1267) | **95.74% (1213/1267)** | 95.83% (1195/1247) | **91.59% (512/559)** | 0 rounding ambiguity |
| **`eval.py` integrity check** | 21/23 PASS (2 empty FAIL) | 21/23 PASS (2 empty FAIL) | **23/23 PASS (`--allow-empty`)** | 23/23 PASS | **23/23 PASS** | **All 46/46 PASS** |
| **Crop disk (`logs/`) / `logs/frames/`** | 289.9 KB / 0 B | 289.9 KB / 0 B | **289.9 KB / 0 B** | 6087.3 KB / 0 B | **6120.3 KB / 0 B** | +33.0 KB / 0 B |

*\*`Total eval wall time` sums subprocess wall times from `summary.json` (matching v1/v2 methodology). Internal `scorecard.json` `wall_s_end_to_end` sums are **`470.5 s`** (default) and **`796.5 s`** (person-driven); the ~5.1–5.4 s difference is Python/import startup across 23 sequential invocations.*

---

## 2. Ground Truth Table (All 23 Videos)

Only **`record_20250620_190727.mp4`** has a visually confirmed human ground-truth count (**4 real people**: 1 solo blue/grey salwar woman + 3 rear-view family members). Every other clip is marked **`N/A (needs ground-truth labels)`** so that supervised accuracy is never fabricated.

| # | File Name | Res | Dur (s) | Ground Truth Count | Default Count (Events) | Person-Driven Count (Events) | Person-Driven `arcface` / `person_only` | Default Count Accuracy | Person-Driven Count Accuracy |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | `record_20250620_183903.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 6 (12) | 16 (32) | 5 / 11 | N/A | N/A |
| 2 | `record_20250620_184049.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 2 (4) | 11 (22) | 1 / 10 | N/A | N/A |
| 3 | `record_20250620_184302.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 9 (18) | 1 / 8 | N/A | N/A |
| 4 | `record_20250620_184403.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 2 (4) | 13 (26) | 2 / 11 | N/A | N/A |
| 5 | `record_20250620_184504.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 7 (14) | 1 / 6 | N/A | N/A |
| 6 | `record_20250620_184605.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 0 (0) | 1 (2) | 0 / 1 | N/A | N/A |
| 7 | `record_20250620_184705.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 3 (6) | 1 / 2 | N/A | N/A |
| 8 | `record_20250620_184807.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 9 (18) | 15 (30) | 7 / 8 | N/A | N/A |
| 9 | `record_20250620_184907.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 5 (10) | 1 / 4 | N/A | N/A |
| 10 | `record_20250620_185008.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 0 (0) | 8 (16) | 0 / 8 | N/A | N/A |
| 11 | `record_20250620_185109.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 8 (16) | 1 / 7 | N/A | N/A |
| 12 | `record_20250620_185210.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 3 (6) | 7 (14) | 3 / 4 | N/A | N/A |
| 13 | `record_20250620_190324.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 3 (6) | 8 (16) | 3 / 5 | N/A | N/A |
| 14 | `record_20250620_190425.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 2 (4) | 7 (14) | 1 / 6 | N/A | N/A |
| 15 | `record_20250620_190525.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 3 (6) | 1 / 2 | N/A | N/A |
| 16 | `record_20250620_190626.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 4 (8) | 1 / 3 | N/A | N/A |
| 17 | `record_20250620_190727.mp4` | 2688x1520 | 60.0 | **4** *(visually confirmed: 1 frontal/profile + 3 rear-view)* | 1 (2) | 4 (8) | 0 / 4 | **25.0%** (1/4; −3 missed, 75.0% miss rate) | **100.0%** (4/4; exact match, 0 err) |
| 18 | `record_20250620_190828.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 2 (4) | 4 (8) | 1 / 3 | N/A | N/A |
| 19 | `record_20250620_190928.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 4 (8) | 0 / 4 | N/A | N/A |
| 20 | `record_20250620_191029.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 1 (2) | 5 (10) | 0 / 5 | N/A | N/A |
| 21 | `record_20250620_191129.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 2 (4) | 3 (6) | 2 / 1 | N/A | N/A |
| 22 | `record_20250620_191230.mp4` | 2688x1520 | 60.0 | N/A (needs ground-truth labels) | 2 (4) | 11 (22) | 2 / 9 | N/A | N/A |
| 23 | `video_sample1.mp4` | 3840x2160 | 8.0 | N/A (needs ground-truth labels) | 6 (12) | 47 (94) | 4 / 43 | N/A | N/A |

**Summary on Annotated Ground Truth (`n = 1` video: `record_20250620_190727.mp4`)**:
- **Default mode (`person_tracking_enabled=false`)**: detected **1 / 4** (`25.0%` count accuracy, **75.0% miss rate**; missed all 3 rear-view family members).
- **Person-driven mode (`person_tracking_enabled=true`)**: detected **4 / 4** (**`100.0%` exact count match**, `0 arcface + 4 person_only`, 8 events, **63.84 fps / 2.55× RT**, up from 53.28 fps / 2.13× RT in `person_tracking_report.md`!). *Note: `person_face_every_n=2` skipped the single brief `quality >= 0.50` frontal/profile frame of the solo woman (`1 arcface + 3 person_only` in `v2` → `0 arcface + 4 person_only` in `v3`), a real accuracy/identification tradeoff of fixed 2× face throttling.*
- **Supervised P / R / F1 / IDF1 / MOTA across full dataset**: **`N/A (needs ground-truth labels)`** for 22/23 unannotated videos.

---

## 3. Verification of Approved `pipeline.py` & `eval.py` Fixes

| Fix ID | Change Verified | Observed Result in `v3` Full 23-Video Sweep |
| --- | --- | --- |
| **`CRITICAL-2`** | `person_face_every_n=2` throttling in `_process_person_driven()` | **Huge speedup**: total person-driven wall time dropped **1141.3 s → 801.9 s (-29.7%)**, CPU dropped **4626.9 → 3260.9 CPU-s (-29.5%)**, mean FPS jumped **32.27 → 44.68 fps (+38.5%)**, latency `p50` mean dropped **133.8 → 92.2 ms (-31.1%)**. Clips below `1.0× RT` dropped from **7 / 23 → 1 / 23** (every 2.7K clip is now `≥ 1.29× RT`; only 4K `video_sample1.mp4` remains at `21.73 fps / 0.73× RT`). |
| **`CRITICAL-3`** | Refresh `torso_gallery.touch()` only for `id_source == "arcface"` | Prevents torso-only hopping in dense crowds without breaking baseline parity (`0` switches across all 46 runs). |
| **`MEDIUM-5`** | Log cosine similarity at 4 decimals (`sim=%.4f`) | Eliminated the `sim=0.400` / `best=None` rounding ambiguity: in `184807`, the exact borderline embedding now logs **`sim=0.3998 best=None`**, making logged `sim >= 0.4000` match actual `best != None` **100%** in both default (**1213 == 1213**) and person-driven (**512 == 512**). |
| **`MEDIUM-6`** | `_match_faces_to_tracks()` widened to `0.80` containment + `±5%` margin | Active `arcface` IDs in person-driven mode adjusted from `43` (v2) to **`38`** (v3) alongside `person_face_every_n=2` reducing total ArcFace embeddings `1268 → 577`. Note: tradeoff is slightly fewer `person_only → arcface` upgrades (**41 → 35**). |
| **`LOW-7`** | `eval.py --allow-empty` flag | Default mode now passes **`23 / 23 PASS`** (vs `21 / 23` in v1/v2 where empty clips `184605` and `185008` failed solely due to `0` events). |
| **`LOW-8`** | Clamp `person_torso_max_gap_s` to `< exit_grace_s` (`min(1.8, exit_grace_s - 0.1) = 1.8 s`) | **Fixed the `183903` double-entry anomaly**: events/visitors are now strictly `2:1` across all 23 videos in person-driven mode (**203 visitors / 406 events**, vs `201 / 404` in v2). `183903` went from `15 visitors / 32 events` → **`16 visitors / 32 events`** (`0` duplicate re-entry events). |

---

## 4. Master Tables — All 23 Videos

### 4.1 Default Mode (`person_tracking_enabled=false`, `--allow-empty`)

| # | File Name | Res | Dur (s) | FPS | ×RT | p50 / p95 / max (ms) | CPU-s | RSS (MB) | Visitors | Events (In/Out) | Tracks (S/L) | Reg/Rec/Sw | Q Mean | Sim Mean (`best!=None`) | Disk (KB) | Check |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `record_20250620_183903.mp4` | 2688x1520 | 60.0 | 58.00 | 2.32× | 67.4 / 90.6 / 108.7 | 115.7 | 219 | **6** | 12 (6/6) | 33/31 | 6/3/0 | 0.601 | 0.7500 (90%) | 38.0 | PASS |
| 2 | `record_20250620_184049.mp4` | 2688x1520 | 60.0 | 66.37 | 2.65× | 64.7 / 83.2 / 115.5 | 101.5 | 219 | **2** | 4 (2/2) | 18/17 | 2/1/0 | 0.552 | 0.5789 (75%) | 19.5 | PASS |
| 3 | `record_20250620_184302.mp4` | 2688x1520 | 60.0 | 88.30 | 3.53× | 30.7 / 80.3 / 111.9 | 73.4 | 219 | **1** | 2 (1/1) | 12/12 | 1/3/0 | 0.595 | 0.7977 (100%) | 4.3 | PASS |
| 4 | `record_20250620_184403.mp4` | 2688x1520 | 60.0 | 71.64 | 2.86× | 38.1 / 109.4 / 199.8 | 90.0 | 219 | **2** | 4 (2/2) | 36/36 | 2/4/0 | 0.585 | 0.7973 (98%) | 9.2 | PASS |
| 5 | `record_20250620_184504.mp4` | 2688x1520 | 60.0 | 87.13 | 3.48× | 2.5 / 96.1 / 135.0 | 69.5 | 218 | **1** | 2 (1/1) | 13/13 | 1/1/0 | 0.601 | 0.8214 (100%) | 7.5 | PASS |
| 6 | `record_20250620_184605.mp4` | 2688x1520 | 60.0 | 106.96 | 4.27× | 1.6 / 105.6 / 114.4 | 54.8 | 215 | **0** | 0 (0/0) | 5/5 | 0/0/0 | N/A | N/A | 0.0 | PASS |
| 7 | `record_20250620_184705.mp4` | 2688x1520 | 60.0 | 71.74 | 2.87× | 48.2 / 110.0 / 131.4 | 91.7 | 217 | **1** | 2 (1/1) | 8/7 | 1/0/0 | 0.663 | 0.8488 (100%) | 3.3 | PASS |
| 8 | `record_20250620_184807.mp4` | 2688x1520 | 60.0 | 50.62 | 2.02× | 77.0 / 105.2 / 166.5 | 128.5 | 217 | **9** | 18 (9/9) | 50/50 | 9/7/0 | 0.603 | 0.7329 (93%) | 43.0 | PASS |
| 9 | `record_20250620_184907.mp4` | 2688x1520 | 60.0 | 71.14 | 2.84× | 41.0 / 88.1 / 103.3 | 87.3 | 218 | **1** | 2 (1/1) | 15/15 | 1/0/0 | 0.580 | 0.4244 (100%) | 4.6 | PASS |
| 10 | `record_20250620_185008.mp4` | 2688x1520 | 60.0 | 65.78 | 2.63× | 70.3 / 87.6 / 101.1 | 98.3 | 216 | **0** | 0 (0/0) | 13/13 | 0/0/0 | N/A | N/A | 0.0 | PASS |
| 11 | `record_20250620_185109.mp4` | 2688x1520 | 60.0 | 70.80 | 2.83× | 43.8 / 89.9 / 102.4 | 88.4 | 218 | **1** | 2 (1/1) | 8/8 | 1/3/0 | 0.596 | 0.7133 (100%) | 6.8 | PASS |
| 12 | `record_20250620_185210.mp4` | 2688x1520 | 60.0 | 58.63 | 2.34× | 75.0 / 103.4 / 124.4 | 108.1 | 219 | **3** | 6 (3/3) | 8/6 | 3/0/0 | 0.642 | 0.8175 (98%) | 20.9 | PASS |
| 13 | `record_20250620_190324.mp4` | 2688x1520 | 60.0 | 58.71 | 2.35× | 73.2 / 90.6 / 117.2 | 105.8 | 218 | **3** | 6 (3/3) | 12/12 | 3/1/0 | 0.611 | 0.7831 (96%) | 14.9 | PASS |
| 14 | `record_20250620_190425.mp4` | 2688x1520 | 60.0 | 68.05 | 2.72× | 43.9 / 93.9 / 117.5 | 93.1 | 218 | **2** | 4 (2/2) | 8/7 | 2/1/0 | 0.672 | 0.8561 (99%) | 14.2 | PASS |
| 15 | `record_20250620_190525.mp4` | 2688x1520 | 60.0 | 95.04 | 3.80× | 2.6 / 83.7 / 107.7 | 62.8 | 218 | **1** | 2 (1/1) | 1/1 | 1/0/0 | 0.606 | 0.8106 (100%) | 10.8 | PASS |
| 16 | `record_20250620_190626.mp4` | 2688x1520 | 60.0 | 111.91 | 4.47× | 2.2 / 78.3 / 102.6 | 53.8 | 217 | **1** | 2 (1/1) | 8/8 | 1/1/0 | 0.570 | 0.6686 (100%) | 3.7 | PASS |
| 17 | `record_20250620_190727.mp4` | 2688x1520 | 60.0 | 81.68 | 3.26× | 35.7 / 85.4 / 123.7 | 74.7 | 219 | **1** | 2 (1/1) | 7/7 | 1/0/0 | 0.510 | N/A | 4.0 | PASS |
| 18 | `record_20250620_190828.mp4` | 2688x1520 | 60.0 | 86.19 | 3.44× | 31.5 / 92.6 / 107.7 | 70.1 | 218 | **2** | 4 (2/2) | 6/6 | 2/1/0 | 0.577 | 0.7396 (98%) | 12.9 | PASS |
| 19 | `record_20250620_190928.mp4` | 2688x1520 | 60.0 | 68.33 | 2.73× | 41.3 / 109.3 / 146.5 | 87.5 | 218 | **1** | 2 (1/1) | 2/2 | 1/0/0 | 0.640 | N/A | 12.0 | PASS |
| 20 | `record_20250620_191029.mp4` | 2688x1520 | 60.0 | 75.01 | 3.00× | 35.0 / 91.4 / 138.7 | 79.8 | 216 | **1** | 2 (1/1) | 3/1 | 1/0/0 | 0.560 | N/A | 3.7 | PASS |
| 21 | `record_20250620_191129.mp4` | 2688x1520 | 60.0 | 116.55 | 4.66× | 1.9 / 92.4 / 155.5 | 50.8 | 220 | **2** | 4 (2/2) | 10/10 | 2/1/0 | 0.585 | 0.6383 (86%) | 10.4 | PASS |
| 22 | `record_20250620_191230.mp4` | 2688x1520 | 60.0 | 57.94 | 2.31× | 71.1 / 110.8 / 174.6 | 108.5 | 218 | **2** | 4 (2/2) | 40/28 | 2/8/0 | 0.639 | 0.7320 (99%) | 10.8 | PASS |
| 23 | `video_sample1.mp4` | 3840x2160 | 8.0 | 33.98 | 1.13× | 95.2 / 124.4 / 152.5 | 39.5 | 352 | **6** | 12 (6/6) | 155/115 | 6/1/0 | 0.557 | 0.5275 (64%) | 35.2 | PASS |

### 4.2 Person-Driven Mode (`person_tracking_enabled=true`, `--allow-empty`)

| # | File Name | Res | Dur (s) | FPS | ×RT | p50 / p95 / max (ms) | CPU-s | RSS (MB) | Visitors (`af`/`po`) | Events (In/Out) | Tracks (S/L) | Reg (`af`/`po`) / Up / Rec / Sw | Q Mean | Sim Mean (`best!=None`) | Disk (KB) | Check |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `record_20250620_183903.mp4` | 2688x1520 | 60.0 | 35.17 | 1.40× | 109.4 / 128.5 / 155.2 | 177.2 | 247 | **16** (5/11) | 32 (16/16) | 16/12 | 0/16 / 5 / 0 / 0 | 0.609 | 0.6853 (87%) | 405.4 | PASS |
| 2 | `record_20250620_184049.mp4` | 2688x1520 | 60.0 | 33.32 | 1.33× | 110.5 / 134.1 / 162.9 | 189.9 | 244 | **11** (1/10) | 22 (11/11) | 11/7 | 0/11 / 1 / 0 / 0 | 0.557 | 0.6127 (100%) | 234.0 | PASS |
| 3 | `record_20250620_184302.mp4` | 2688x1520 | 60.0 | 33.43 | 1.34× | 109.6 / 134.1 / 176.0 | 186.9 | 244 | **9** (1/8) | 18 (9/9) | 10/3 | 0/9 / 1 / 0 / 0 | 0.598 | 0.5550 (55%) | 237.3 | PASS |
| 4 | `record_20250620_184403.mp4` | 2688x1520 | 60.0 | 35.49 | 1.42× | 107.5 / 122.9 / 144.4 | 178.5 | 245 | **13** (2/11) | 26 (13/13) | 14/9 | 0/13 / 2 / 0 / 0 | 0.596 | 0.7623 (95%) | 453.9 | PASS |
| 5 | `record_20250620_184504.mp4` | 2688x1520 | 60.0 | 34.29 | 1.37× | 109.1 / 124.6 / 147.4 | 184.9 | 246 | **7** (1/6) | 14 (7/7) | 8/7 | 0/7 / 1 / 0 / 0 | 0.590 | 0.7538 (100%) | 291.7 | PASS |
| 6 | `record_20250620_184605.mp4` | 2688x1520 | 60.0 | 53.35 | 2.13× | 99.5 / 116.5 / 174.0 | 118.5 | 236 | **1** (0/1) | 2 (1/1) | 1/0 | 0/1 / 0 / 0 / 0 | N/A | N/A | 40.6 | PASS |
| 7 | `record_20250620_184705.mp4` | 2688x1520 | 60.0 | 38.72 | 1.55× | 108.0 / 121.1 / 155.3 | 159.6 | 242 | **3** (1/2) | 6 (3/3) | 4/3 | 0/3 / 1 / 0 / 0 | 0.642 | 0.8096 (100%) | 63.0 | PASS |
| 8 | `record_20250620_184807.mp4` | 2688x1520 | 60.0 | 35.21 | 1.41× | 113.5 / 131.5 / 147.0 | 178.9 | 246 | **15** (7/8) | 30 (15/15) | 15/11 | 0/15 / 7 / 0 / 0 | 0.601 | 0.6552 (91%) | 253.9 | PASS |
| 9 | `record_20250620_184907.mp4` | 2688x1520 | 60.0 | 35.83 | 1.43× | 111.0 / 130.4 / 148.8 | 173.6 | 245 | **5** (1/4) | 10 (5/5) | 5/5 | 0/5 / 1 / 0 / 0 | 0.570 | N/A | 92.6 | PASS |
| 10 | `record_20250620_185008.mp4` | 2688x1520 | 60.0 | 44.21 | 1.77× | 105.4 / 124.6 / 157.1 | 142.1 | 246 | **8** (0/8) | 16 (8/8) | 8/6 | 0/8 / 0 / 0 / 0 | N/A | N/A | 173.0 | PASS |
| 11 | `record_20250620_185109.mp4` | 2688x1520 | 60.0 | 32.30 | 1.29× | 113.0 / 133.2 / 175.6 | 193.3 | 242 | **8** (1/7) | 16 (8/8) | 8/5 | 0/8 / 1 / 0 / 0 | 0.583 | 0.6229 (88%) | 152.6 | PASS |
| 12 | `record_20250620_185210.mp4` | 2688x1520 | 60.0 | 32.97 | 1.32× | 113.0 / 130.9 / 176.2 | 187.9 | 247 | **7** (3/4) | 14 (7/7) | 7/2 | 0/7 / 3 / 0 / 0 | 0.646 | 0.7582 (98%) | 102.5 | PASS |
| 13 | `record_20250620_190324.mp4` | 2688x1520 | 60.0 | 45.45 | 1.82× | 101.1 / 123.1 / 186.8 | 136.1 | 248 | **8** (3/5) | 16 (8/8) | 8/6 | 0/8 / 3 / 0 / 0 | 0.622 | 0.5568 (75%) | 372.7 | PASS |
| 14 | `record_20250620_190425.mp4` | 2688x1520 | 60.0 | 38.72 | 1.55× | 109.6 / 130.9 / 153.3 | 162.7 | 245 | **7** (1/6) | 14 (7/7) | 7/6 | 0/7 / 1 / 0 / 0 | 0.674 | 0.8301 (100%) | 165.3 | PASS |
| 15 | `record_20250620_190525.mp4` | 2688x1520 | 60.0 | 66.51 | 2.66× | 36.9 / 115.8 / 134.9 | 91.3 | 245 | **3** (1/2) | 6 (3/3) | 3/1 | 0/3 / 1 / 0 / 0 | 0.550 | N/A | 47.8 | PASS |
| 16 | `record_20250620_190626.mp4` | 2688x1520 | 60.0 | 67.21 | 2.68× | 38.1 / 117.9 / 147.8 | 92.1 | 240 | **4** (1/3) | 8 (4/4) | 4/4 | 0/4 / 1 / 0 / 0 | 0.572 | 0.5898 (100%) | 42.5 | PASS |
| 17 | `record_20250620_190727.mp4` | 2688x1520 | 60.0 | 63.84 | 2.55× | 37.9 / 117.9 / 135.4 | 96.2 | 242 | **4** (0/4) | 8 (4/4) | 5/5 | 0/4 / 0 / 0 / 0 | N/A | N/A | 120.6 | PASS |
| 18 | `record_20250620_190828.mp4` | 2688x1520 | 60.0 | 52.77 | 2.11× | 70.9 / 132.6 / 157.8 | 116.1 | 245 | **4** (1/3) | 8 (4/4) | 5/4 | 0/4 / 1 / 0 / 0 | 0.579 | 0.6412 (96%) | 90.9 | PASS |
| 19 | `record_20250620_190928.mp4` | 2688x1520 | 60.0 | 52.11 | 2.08× | 84.9 / 120.0 / 147.9 | 119.4 | 244 | **4** (0/4) | 8 (4/4) | 4/4 | 0/4 / 0 / 0 / 0 | N/A | N/A | 59.3 | PASS |
| 20 | `record_20250620_191029.mp4` | 2688x1520 | 60.0 | 59.35 | 2.37× | 40.8 / 120.4 / 131.4 | 103.5 | 243 | **5** (0/5) | 10 (5/5) | 5/3 | 0/5 / 0 / 0 / 0 | N/A | N/A | 110.7 | PASS |
| 21 | `record_20250620_191129.mp4` | 2688x1520 | 60.0 | 70.94 | 2.83× | 31.0 / 118.1 / 165.7 | 84.7 | 241 | **3** (2/1) | 6 (3/3) | 3/3 | 1/2 / 1 / 0 / 0 | 0.575 | 0.5571 (80%) | 69.3 | PASS |
| 22 | `record_20250620_191230.mp4` | 2688x1520 | 60.0 | 44.81 | 1.79× | 103.8 / 124.4 / 140.5 | 139.4 | 245 | **11** (2/9) | 22 (11/11) | 11/5 | 0/11 / 2 / 0 / 0 | 0.629 | 0.6953 (95%) | 289.3 | PASS |
| 23 | `video_sample1.mp4` | 3840x2160 | 8.0 | 21.73 | 0.73× | 155.0 / 175.4 / 214.6 | 48.1 | 413 | **47** (4/43) | 94 (47/47) | 48/16 | 2/45 / 2 / 0 / 0 | 0.537 | 0.4842 (40%) | 2251.3 | PASS |

---

## 5. Remaining Known Limitations & Next Recommendations

1. **4K person-driven real-time gap**: Only `video_sample1.mp4` (`3840x2160`, 29.97 fps) remains below `1.0× RT` in person-driven mode (`21.73 fps / 0.73× RT`, up from `16.83 fps / 0.56× RT` in v2). All 22× 2.7K clips are now comfortably above real time (`1.29×–2.83× RT`).
2. **Unannotated ground truth (22/23 videos)**: Only `record_20250620_190727.mp4` has a verified human count (`4`). In dense crowds (`video_sample1.mp4`: `47` visitors in 8.0 s, `183903`: `16`), `person_only` track fragmentation vs true rear-view recovery cannot be separated without labeled ground truth.
3. **`person_face_every_n=2` vs upgrade count tradeoff (confirmed on `190727`!)**: Throttling face detection by 2× cut person-driven CPU by ~30% and jumped mean FPS by +38.5%, while lowering `person_only → arcface` upgrades (**`41 → 35`**) and active `arcface` IDs (**`43 → 38`**). Most notably, on **`190727`**, the count stayed exact (**4/4**), but the solo woman lost her ArcFace upgrade (`1 arcface + 3 person_only` in `v2` → **`0 arcface + 4 person_only`** in `v3`). Consider running `person_face_every_n=1` when `len(active) == 1` (low CPU cost) or adaptive throttling.
4. **`person_only` crash-replay limitation**: `vcount/store.py:load_faces()` filters `WHERE embedding IS NOT NULL`, so provisional `person_only` rows still cannot be re-identified across process restarts.
