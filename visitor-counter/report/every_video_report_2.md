# YOLO-Katomaron (`visitor-counter`) — Full Dataset Every-Video Benchmark v2 & Vulnerability Report

**Date**: 2026-12-30  
**Dataset**: `f:\Studies\Project\1. Python project\YOLO-Katomaron\Video Datasets` (**23 videos**, 22× 2.7K ~25 fps + 1× 4K 29.97 fps)  
**Hardware**: AMD Ryzen 5 5600H (6 physical cores / 12 logical processors), 15.3 GB RAM, CPU-only  
**Runtime**: Python `3.13.14` (`visitor-counter/.venv/Scripts/python.exe`)  
**Models (Unchanged)**: `yolov8n-face.onnx` (12,337,649 B) · `w600k_mbf.onnx` (13,616,099 B) · `yolov8n.onnx` (12,809,106 B, used only when `person_tracking_enabled=true`)  
**Default Config (`visitor-counter/config.json`, unmodified)**: `detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `track_max_age_s=1.0`, `exit_grace_s=2.0`, `registration_min_quality=0.5`, `match_threshold=0.4`, `num_threads=0`, **`person_tracking_enabled=false`**, `bytetrack_torso_enabled` unset (`false`)  
**Comparison Config (scratch dir only)**: exact copy of `config.json` with **`person_tracking_enabled=true`** (`person_min_hits=5`, `person_min_height_px=80`, `person_det_conf=0.45`, `person_det_low_thresh=0.15`, `person_torso_match_threshold=0.80`, `person_torso_max_gap_s=3.0`, `person_torso_max_dist_frac=0.25`)  
**Tool**: `visitor-counter/eval.py` (sequential clean runs in scratch dir `17a7173e-7194-4912-ba26-39ae3d0647bf/scratch/every_video_eval_2/`)  
**Previous Report**: [every_video_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report.md)  
**Related Reports**: [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md) · [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) · [db_reliability_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/db_reliability_report.md) · [bytetrack_torso_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/bytetrack_torso_report.md) · [person_tracking_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/person_tracking_report.md)

> **Accuracy Measurement Honesty Note**  
> `Video Datasets/` contains **no ground-truth annotations** (no labeled bounding boxes, visitor counts, or track IDs), except the **visually confirmed 4 people in `record_20250620_190727.mp4`** (1 frontal/profile face + 3 rear-view). Therefore, standard supervised metrics — **Precision, Recall, F1, IDF1, and MOTA** — are explicitly reported as **`N/A (needs ground-truth labels)`** for every video. All measurable label-free performance, latency, tracking, quality, ArcFace similarity, torso-match, `id_source` breakdown, and `eval.py` integrity metrics are reported directly from each run's `scorecard.json`, `metrics.json`, `visitors.db`, `events.jsonl`, and `events.log`.

---

## 1. Executive Summary & Three-Way Comparison

Because `visitor-counter/config.json` currently sets **`person_tracking_enabled: false`**, this benchmark ran **all 23 videos twice** (46 full `eval.py` executions) against the latest codebase:
1. **Latest Code — Default Config (`person_tracking_enabled=false`)**: exact `visitor-counter/config.json`, directly comparable to [every_video_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report.md).
2. **Latest Code — Person-Driven Config (`person_tracking_enabled=true`)**: scratch config enabling `yolov8n.onnx` person detection + `ByteTracker` + torso fallback + opportunistic face/ArcFace upgrades.

| Metric | Previous Report (`every_video_report.md`) | Latest Default (`person=false`) | Delta (Default vs Prev) | Latest Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: | ---: |
| **Videos tested** | 23 (21 w/ visitors, 2 empty) | **23** (21 w/ visitors, 2 empty) | — | **23** (23 w/ visitors, 0 empty) |
| **Total video duration / frames / size** | 1328.0 s (22.1 min) · 33,284 fr · 228.43 MB | **1328.0 s** · 33,284 fr · 228.43 MB | Same | **1328.0 s** · 33,284 fr · 228.43 MB |
| **Total eval wall time** | 543.6 s (9.1 min) | **492.2 s (8.2 min)** | -51.4 s (-9.5%) | **1141.3 s (19.0 min)** |
| **Total CPU-seconds** | 2204.4 CPU-s | **1975.9 CPU-s** | -228.5 s (-10.4%) | **4626.9 CPU-s** |
| **Throughput FPS (all 23) — min / mean / med / max** | 31.43 / 67.18 / 65.04 / 108.91 | **35.18 / 73.39 / 69.75 / 118.18** | mean +6.21 fps (+9.2%) | **16.83 / 32.27 / 27.84 / 55.67** |
| **Throughput FPS (22× 2.7K) — min / mean / max** | 36.09 / 68.81 / 108.91 | **43.25 / 75.13 / 118.18** | mean +6.32 fps (+9.2%) | **19.19 / 32.97 / 55.67** |
| **Real-time factor (×RT) — min / mean / med / max** | 1.05 / 2.67 / 2.60 / 4.35 | **1.17 / 2.92 / 2.79 / 4.72** | min +0.12× (+11.4%) | **0.56 / 1.28 / 1.11 / 2.22** |
| **Clips below 1.0× RT** | **0 / 23** | **0 / 23** | — | **7 / 23** (`record_20250620_184403.mp4`, `record_20250620_184504.mp4`, `record_20250620_184705.mp4`, `record_20250620_184807.mp4`, `record_20250620_184907.mp4`, `record_20250620_185210.mp4`, `video_sample1.mp4`) |
| **Latency `p50` (ms) — min / mean / max** | 1.5 / 49.3 / 105.9 | **1.9 / 45.3 / 93.8** | mean -4.0 ms (-8.0%) | **34.3 / 133.8 / 207.4** |
| **Latency `p95` (ms) — min / mean / max** | 86.0 / 110.1 / 170.6 | **77.5 / 94.2 / 121.2** | mean -15.9 ms (-14.5%) | **155.3 / 189.5 / 249.4** |
| **Latency `max` (ms) — min / mean / max** | 99.4 / 154.5 / 279.6 | **91.7 / 119.2 / 160.8** | mean -35.3 ms (-22.8%) | **195.2 / 233.4 / 322.2** |
| **Peak RSS (MB) — 2.7K min/mean/max · 4K** | 216/218/221 · 351 | **215/219/223 · 335** | 4K -16 MB | **235/244/248 · 410** |
| **Sum of per-video unique visitors** | 49 | **49** | 0 (exact parity) | **201** (`arcface`: 43, `person_only`: 158) |
| **Total `faces` table rows** | 49 | **49** | 0 | **201** (1:1 w/ visitors: True) |
| **Total events (entries / exits)** | 98 (49 / 49) | **98 (49 / 49)** | 0 | **404 (202 / 202)** |
| **Tracks started / lost (id / unid)** | 471 / 410 (79 / 331) | **471 / 410 (79 / 331)** | 0 | **210 / 127 (121 / 6)** |
| **Registrations (`arcface` / `person_only`)** | 49 (49 / 0) | **49 (49 / 0)** | 0 | **201 (2 / 199)** |
| **Person in-place upgrades (`person_only -> arcface`)** | N/A | 0 | — | **41** |
| **ArcFace recognitions / ID switches** | 36 / 0 | **36 / 0** | 0 | **1 / 0** |
| **Torso recognitions / upgrades (same/enrich/switch)** | N/A | 0 / 0/0/0 | — | **1 / 0/0/0** |
| **ArcFace embeddings (total / valid / empty `-1.0`)** | 1288 / 1267 / 21 | **1288 / 1267 / 21** | 0 | **1268 / 1247 / 21** |
| **`face_quality` (min / mean / max)** | 0.500 / 0.617 / 0.790 | **0.500 / 0.617 / 0.790** | 0.000 | **0.500 / 0.617 / 0.790** |
| **ArcFace cosine sim (min / mean / max)** | 0.051 / 0.772 / 0.983 | **0.051 / 0.772 / 0.983** | 0.000 | **0.051 / 0.777 / 0.983** |
| **Logged `sim >= 0.400` rate** | 95.82% (1214 / 1267) | **95.82% (1214 / 1267)** | 0.00 pts | **95.91% (1196 / 1247)** |
| **Actual `best != None` match rate** | 95.74% (1213 / 1267) | **95.74% (1213 / 1267)** | 0.00 pts | **95.83% (1195 / 1247)** |
| **`eval.py` integrity check** | 21/23 PASS (2 empty FAIL*) | **21/23 PASS** (2 empty FAIL*) | Same | **23/23 PASS** |
| **Crop disk (`logs/`) / full-frame bloat (`logs/frames/`)** | 289.9 KB / 0 B | **289.9 KB (296,863 B) / 0 B** | 0 B | **6087.3 KB (6,233,445 B) / 0 B** |
| **Supervised Accuracy (P / R / F1 / IDF1 / MOTA)** | N/A | **N/A (needs ground-truth labels)** | — | **N/A (needs ground-truth labels)** |

---

## 2. Critical Vulnerabilities & Engineering Findings

Ranked by severity based on the full 46-run dataset sweep and source inspection of `vcount/pipeline.py`, `vcount/store.py`, and `vcount/recognition.py`:

### CRITICAL-1: Massive Rear-View / Side-Profile Under-Counting in Default Config (`person_tracking_enabled=false`)
- **Evidence**: With default `config.json`, the app detects **49** visitors total across 23 videos. With `person_tracking_enabled=true`, it detects **201** visitors (`43 arcface` + **`158 person_only`**). On the visually confirmed benchmark clip **`record_20250620_190727.mp4` (4 real people)**, default mode detects only **1** visitor (**75% miss rate**), while person-driven mode detects **4** (`1 arcface + 3 person_only`).
- **Even "empty" clips had people**: `record_20250620_184605.mp4` (`0 → 1 person_only`) and `record_20250620_185008.mp4` (`0 → 8 person_only`) were reported completely empty (`eval.py` FAIL) by default face-only mode.
- **Root cause**: `yolov8n-face.onnx` + `registration_min_quality=0.5` drops every back-of-head, occluded, or steeply angled visitor (`331 / 410` lost tracks in default mode died unidentified).

### CRITICAL-2: Real-Time Throughput Failure in Person-Driven Mode (`7 / 23` Videos < 1.0× RT)
- **Evidence**: When `person_tracking_enabled=true`, **`7 of 23` videos fall below 1.0× real time** on CPU-only Ryzen 5 5600H:
  - `record_20250620_184403.mp4` (2688x1520): **24.29 fps (0.97× RT)**, latency p50=148.8 ms / p95=229.3 ms
  - `record_20250620_184504.mp4` (2688x1520): **19.19 fps (0.77× RT)**, latency p50=202.5 ms / p95=219.9 ms
  - `record_20250620_184705.mp4` (2688x1520): **22.25 fps (0.89× RT)**, latency p50=199.5 ms / p95=215.3 ms
  - `record_20250620_184807.mp4` (2688x1520): **20.37 fps (0.81× RT)**, latency p50=207.4 ms / p95=237.7 ms
  - `record_20250620_184907.mp4` (2688x1520): **22.09 fps (0.88× RT)**, latency p50=198.3 ms / p95=211.2 ms
  - `record_20250620_185210.mp4` (2688x1520): **24.66 fps (0.99× RT)**, latency p50=153.1 ms / p95=187.5 ms
  - `video_sample1.mp4` (3840x2160): **16.83 fps (0.56× RT)**, latency p50=205.7 ms / p95=249.4 ms
- **Worst case**: 4K `video_sample1.mp4` drops from **35.18 fps (1.17× RT)** in default mode to **16.83 fps (0.56× RT)** — nearly 2× slower than real time — with peak RSS jumping **335 MB → 410 MB**.
- **Root cause**: `_process_person_driven()` runs `yolov8n.onnx` (480×640) *and* `yolov8n-face.onnx` (640×640) on every processed frame that has any active person track, plus HSV torso histogram extraction on every track.

### CRITICAL-3: Severe Over-Counting / Identity Fragmentation in Crowded Scenes (`person_only` + Torso Chaining)
- **Evidence**: On `video_sample1.mp4` (8.0 s dense 4K clip where default ArcFace finds **6** visitors), `person_tracking_enabled=true` explodes to **46 visitors (`4 arcface + 42 person_only`) / 92 events** — and notice `arcface` actually **dropped from 6 → 4** compared to default mode (likely because `person_only` tracks absorbed or missed 2 face crops).
- **Similarly**: `183903` jumped `6 → 15` visitors (`6 arcface + 9 person_only`), `184049` jumped `2 → 11` (`1 arcface + 10 person_only`), `184403` jumped `2 → 13`, `184807` jumped `9 → 15`, `191230` jumped `2 → 11`. Without ground-truth labels, we cannot separate true rear-view recoveries from `person_only` track-loss duplicates, but `46` unique people in an 8-second clip strongly indicates track fragmentation / duplicate `person_only` registrations.
- **Root cause**: `person_only` visitors carry `embedding=NULL` and are re-linked *only* by HSV torso histogram (`person_torso_match_threshold=0.80`, `max_gap_s=3.0`, `max_dist_frac=0.25`). Any occlusion > 3 s, fast motion > 25% of frame diagonal, or lighting shift mints a brand-new `person_only` `face_id`.

### HIGH-4: Non-Recoverable `person_only` Identities Across Process Restarts / Crashes
- **Evidence**: `vcount/store.py:load_faces()` explicitly filters `WHERE embedding IS NOT NULL`. As confirmed in [person_tracking_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/person_tracking_report.md), hard-killing during `person_tracking_enabled=true` leaves open `entry` rows from run 1 because `person_only` IDs cannot be re-identified on restart/replay; run 2 mints duplicate IDs.

### MEDIUM-5: Uncalibrated `match_threshold=0.4` & Logging Rounding Ambiguity
- **Evidence**: Across default mode, **`1,213 / 1,267` (95.74%)** valid gallery calls returned `best != None`, and `record_20250620_184807.mp4` still reproduces the rounding edge case at **`t=45.38 track=31 sim=0.400` with `best=None`** (true float cosine similarity was `0.3995–0.39999`, logged to 3 decimals as `0.400`).
- **Note**: In `person_tracking_enabled=true`, **`1,195 / 1,247` (95.83%)** valid gallery calls returned `best != None`, with the same 1 rounded edge case at **`record_20250620_184807.mp4` `t=45.38 track=7 sim=0.400` with `best=None`**.

### MEDIUM-6: `person_tracking_enabled=true` `arcface` Drop on 5 Clips (4 Track-Split Fixes / Gallery Merges, 1 Containment Drop)
- **Evidence**: Comparing `arcface` visitor count (`person_tracking_enabled=true`) vs default (`person_tracking_enabled=false`):
  - `record_20250620_184049.mp4`: `arcface` **2 → 1** (`-1`)
  - `record_20250620_184807.mp4`: `arcface` **9 → 8** (`-1`)
  - `record_20250620_190425.mp4`: `arcface` **2 → 1** (`-1`)
  - `record_20250620_190828.mp4`: `arcface` **2 → 1** (`-1`)
  - `video_sample1.mp4`: `arcface` **6 → 4** (`-2`)
- **Verified Root Cause** (checked directly against `vcount/pipeline.py:267` and `events.log`):
  - `pipeline.py:267` runs `self.detector.detect(frame)` on the **full frame** whenever any person track is active (not inside person crops); `_match_faces_to_tracks()` then assigns each detected face whose center falls inside the upper 65% of an active person box.
  - On **4 of the 5 clips**, **no face detection was dropped** — continuous `ByteTracker` person tracking kept one track alive across a gap where default face-only tracking lost the face track and spawned a new track whose `sim < 0.40` registered a second `arcface` ID:
    - `184049` (`2 → 1`): `track=10` (`face_id=10`) stayed alive across `t=43.78` → `44.26` (`sim=0.470`, gallery updated) → `45.70` (`sim=0.611`, matched `face_id=10` vs default mode's `0.274` → `face_id=2`). Without ground-truth labels, this could be either a prevented split or a gallery-drift merge caused by the borderline `0.470` update.
    - `184807` (`9 → 8`): `track=2` (`face_id=2`) stayed alive across `t=14.78` → `15.82` (`sim=0.356`), avoiding default mode's duplicate `face_id=3` registration.
    - `190425` (`2 → 1`): `track=2` (`face_id=2`) stayed alive across `t=2.08` → `2.80` (`sim=0.783` vs default mode's `0.172` → duplicate `face_id=2`).
    - `190828` (`2 → 1`): `track=2` (`face_id=2`) stayed alive across `t=45.86` → `47.94` (`sim=0.312`) / `48.18` (`sim=0.358`), avoiding default mode's duplicate `face_id=2` registration.
  - Only on **`video_sample1.mp4` (`6 → 4`)** were 2 face detections (`t=3.40`, `sim=0.296` and `t=6.74`, `sim=0.135` in default mode) actually absent from person-driven `events.log` (not matched to an active person track's upper 65% on those frames).

### LOW-7: `eval.py` Treats Empty-Scene Videos as `FAIL` & `person_tracking_enabled=true` Un-checked `id_switches`
- **Evidence**: Default mode passes **21/23** solely because `eval.py:check_output()` flags `no events in events.jsonl` as `FAIL` for `184605` and `185008`. Meanwhile `person_tracking_enabled=true` had **`0` ID switches** and **`0` torso-upgrade switches** across 23 videos (vs **0** in default mode).

### LOW-8: `183903` Re-Entry Anomaly in Person-Driven Mode (`15` Visitors / `32` Events) — `exit_grace_s` < `person_torso_max_gap_s`
- **Evidence**: In `person_tracking_enabled=true`, `record_20250620_183903.mp4` recorded **15 unique visitors** but **32 events** (16 entries / 16 exits). Specifically, `face_id=6` exited at `t=15.42` (`bbox=[946, 15, 1002, 280]`) and was re-linked via the sweep's **only** torso recognition (`torso_recognition track=9 face_id=6 sim=0.901`) at `t=17.82` (`entry` at `t=17.50`, `bbox=[1113, 89, 1200, 290]`).
- **Root cause**: `exit_grace_s=2.0 s` is shorter than `person_torso_max_gap_s=3.0 s`. Any torso re-recognition occurring in the `2.0–3.0 s` gap deterministically closes the prior visit and creates a second entry/exit pair for the same `face_id`.

---

## 3. Master Comparison Table — All 23 Videos

### 3.1 Latest Default (`person_tracking_enabled=false`) vs Previous Report (`every_video_report.md`)

| # | File Name | Res | Dur (s) | Prev FPS (×RT) | New FPS (×RT) | Δ FPS | p50 / p95 / max (ms) | CPU-s | RSS (MB) | Visitors (Prev→New) | Events (In/Out) | Tracks (S/L) | Reg/Rec/Sw | Sim Mean (`best!=None`) | Check |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `record_20250620_183903.mp4` | 2688x1520 | 60.0 | 36.09 (1.44×) | **43.25 (1.73×)** | +7.16 | 88.0 / 121.2 / 160.8 | 137.1 | 219 | 6→**6** | 12 (6/6) | 33/31 | 6/3/0 | 0.750 (90%) | PASS |
| 2 | `record_20250620_184049.mp4` | 2688x1520 | 60.0 | 49.35 (1.97×) | **53.64 (2.14×)** | +4.29 | 76.2 / 93.6 / 118.2 | 114.7 | 219 | 2→**2** | 4 (2/2) | 18/17 | 2/1/0 | 0.579 (75%) | PASS |
| 3 | `record_20250620_184302.mp4` | 2688x1520 | 60.0 | 57.74 (2.31×) | **68.31 (2.73×)** | +10.57 | 35.7 / 101.3 / 123.3 | 83.0 | 218 | 1→**1** | 2 (1/1) | 12/12 | 1/3/0 | 0.798 (100%) | PASS |
| 4 | `record_20250620_184403.mp4` | 2688x1520 | 60.0 | 51.02 (2.04×) | **67.16 (2.68×)** | +16.14 | 42.9 / 105.7 / 132.2 | 87.6 | 223 | 2→**2** | 4 (2/2) | 36/36 | 2/4/0 | 0.797 (98%) | PASS |
| 5 | `record_20250620_184504.mp4` | 2688x1520 | 60.0 | 68.76 (2.75×) | **78.73 (3.15×)** | +9.97 | 2.4 / 107.0 / 132.1 | 74.0 | 219 | 1→**1** | 2 (1/1) | 13/13 | 1/1/0 | 0.821 (100%) | PASS |
| 6 | `record_20250620_184605.mp4` | 2688x1520 | 60.0 | 99.27 (3.97×) | **109.91 (4.39×)** | +10.64 | 2.2 / 80.9 / 118.3 | 48.8 | 215 | 0→**0** | 0 (0/0) | 5/5 | 0/0/0 | N/A | FAIL* |
| 7 | `record_20250620_184705.mp4` | 2688x1520 | 60.0 | 65.04 (2.60×) | **73.78 (2.95×)** | +8.74 | 37.1 / 102.9 / 132.5 | 76.4 | 218 | 1→**1** | 2 (1/1) | 8/7 | 1/0/0 | 0.849 (100%) | PASS |
| 8 | `record_20250620_184807.mp4` | 2688x1520 | 60.0 | 40.44 (1.62×) | **47.95 (1.92×)** | +7.51 | 82.8 / 110.0 / 139.3 | 131.4 | 221 | 9→**9** | 18 (9/9) | 50/50 | 9/7/0 | 0.733 (93%) | PASS |
| 9 | `record_20250620_184907.mp4` | 2688x1520 | 60.0 | 64.41 (2.57×) | **76.01 (3.04×)** | +11.60 | 40.7 / 82.5 / 101.4 | 84.9 | 216 | 1→**1** | 2 (1/1) | 15/15 | 1/0/0 | 0.424 (100%) | PASS |
| 10 | `record_20250620_185008.mp4` | 2688x1520 | 60.0 | 61.04 (2.44×) | **65.00 (2.60×)** | +3.96 | 72.5 / 85.4 / 108.3 | 101.6 | 219 | 0→**0** | 0 (0/0) | 13/13 | 0/0/0 | N/A | FAIL* |
| 11 | `record_20250620_185109.mp4` | 2688x1520 | 60.0 | 68.95 (2.75×) | **69.75 (2.79×)** | +0.80 | 44.4 / 89.6 / 106.8 | 90.8 | 220 | 1→**1** | 2 (1/1) | 8/8 | 1/3/0 | 0.713 (100%) | PASS |
| 12 | `record_20250620_185210.mp4` | 2688x1520 | 60.0 | 57.59 (2.30×) | **57.95 (2.31×)** | +0.36 | 74.8 / 106.4 / 128.5 | 110.4 | 220 | 3→**3** | 6 (3/3) | 8/6 | 3/0/0 | 0.817 (98%) | PASS |
| 13 | `record_20250620_190324.mp4` | 2688x1520 | 60.0 | 57.36 (2.29×) | **58.02 (2.32×)** | +0.66 | 75.5 / 89.6 / 108.7 | 115.0 | 219 | 3→**3** | 6 (3/3) | 12/12 | 3/1/0 | 0.783 (96%) | PASS |
| 14 | `record_20250620_190425.mp4` | 2688x1520 | 60.0 | 66.00 (2.64×) | **65.55 (2.62×)** | -0.45 | 50.5 / 95.3 / 123.5 | 98.6 | 218 | 2→**2** | 4 (2/2) | 8/7 | 2/1/0 | 0.856 (99%) | PASS |
| 15 | `record_20250620_190525.mp4` | 2688x1520 | 60.0 | 90.22 (3.60×) | **94.45 (3.77×)** | +4.23 | 2.6 / 84.2 / 98.6 | 65.2 | 217 | 1→**1** | 2 (1/1) | 1/1 | 1/0/0 | 0.811 (100%) | PASS |
| 16 | `record_20250620_190626.mp4` | 2688x1520 | 60.0 | 97.74 (3.90×) | **111.48 (4.45×)** | +13.74 | 2.1 / 77.5 / 91.7 | 54.6 | 218 | 1→**1** | 2 (1/1) | 8/8 | 1/1/0 | 0.669 (100%) | PASS |
| 17 | `record_20250620_190727.mp4` | 2688x1520 | 60.0 | 78.87 (3.15×) | **82.74 (3.31×)** | +3.87 | 35.8 / 82.9 / 124.3 | 75.9 | 219 | 1→**1** | 2 (1/1) | 7/7 | 1/0/0 | N/A | PASS |
| 18 | `record_20250620_190828.mp4` | 2688x1520 | 60.0 | 86.18 (3.44×) | **87.31 (3.49×)** | +1.13 | 32.3 / 91.1 / 106.8 | 72.2 | 217 | 2→**2** | 4 (2/2) | 6/6 | 2/1/0 | 0.740 (98%) | PASS |
| 19 | `record_20250620_190928.mp4` | 2688x1520 | 60.0 | 76.95 (3.07×) | **77.11 (3.08×)** | +0.16 | 42.7 / 86.9 / 113.0 | 82.9 | 218 | 1→**1** | 2 (1/1) | 2/2 | 1/0/0 | N/A | PASS |
| 20 | `record_20250620_191029.mp4` | 2688x1520 | 60.0 | 80.71 (3.22×) | **82.64 (3.30×)** | +1.93 | 35.5 / 82.8 / 92.8 | 78.2 | 216 | 1→**1** | 2 (1/1) | 3/1 | 1/0/0 | N/A | PASS |
| 21 | `record_20250620_191129.mp4` | 2688x1520 | 60.0 | 108.91 (4.35×) | **118.18 (4.72×)** | +9.27 | 1.9 / 84.2 / 124.3 | 50.0 | 219 | 2→**2** | 4 (2/2) | 10/10 | 2/1/0 | 0.638 (86%) | PASS |
| 22 | `record_20250620_191230.mp4` | 2688x1520 | 60.0 | 51.14 (2.04×) | **63.93 (2.55×)** | +12.79 | 70.6 / 94.3 / 120.7 | 104.0 | 220 | 2→**2** | 4 (2/2) | 40/28 | 2/8/0 | 0.732 (99%) | PASS |
| 23 | `video_sample1.mp4` | 3840x2160 | 8.0 | 31.43 (1.05×) | **35.18 (1.17×)** | +3.75 | 93.8 / 110.4 / 136.0 | 38.6 | 335 | 6→**6** | 12 (6/6) | 155/115 | 6/1/0 | 0.527 (64%) | PASS |

### 3.2 Person-Driven (`person_tracking_enabled=true`) vs Default (`person_tracking_enabled=false`)

| # | File Name | Def FPS (×RT) | Per FPS (×RT) | Per p50/p95/max (ms) | Per CPU-s | Per RSS | Def Vis | Per Vis (`af` / `po`) | Events (In/Out) | Tracks (S/L) | Reg (`af`/`po`) / Upg | Torso Rec/Upg | ID Sw | RT OK? | Check |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | `record_20250620_183903.mp4` | 43.25 (1.73×) | **26.40 (1.05×)** | 148.0/177.3/195.2 | 234.7 | 245 | 6 | **15** (6 / 9) | 32 (16/16) | 16/12 | 0/15 / 6 | 1/0 | 0 | YES | PASS |
| 2 | `record_20250620_184049.mp4` | 53.64 (2.14×) | **25.48 (1.02×)** | 148.0/167.6/241.0 | 245.5 | 243 | 2 | **11** (1 / 10) | 22 (11/11) | 11/7 | 0/11 / 1 | 0/0 | 0 | YES | PASS |
| 3 | `record_20250620_184302.mp4` | 68.31 (2.73×) | **25.20 (1.01×)** | 149.3/174.7/200.8 | 247.8 | 244 | 1 | **9** (1 / 8) | 18 (9/9) | 10/3 | 0/9 / 1 | 0/0 | 0 | YES | PASS |
| 4 | `record_20250620_184403.mp4` | 67.16 (2.68×) | **24.29 (0.97×)** | 148.8/229.3/259.7 | 259.0 | 245 | 2 | **13** (2 / 11) | 26 (13/13) | 14/9 | 0/13 / 2 | 0/0 | 0 | **NO** | PASS |
| 5 | `record_20250620_184504.mp4` | 78.73 (3.15×) | **19.19 (0.77×)** | 202.5/219.9/236.5 | 339.6 | 246 | 1 | **7** (1 / 6) | 14 (7/7) | 8/7 | 0/7 / 1 | 0/0 | 0 | **NO** | PASS |
| 6 | `record_20250620_184605.mp4` | 109.91 (4.39×) | **31.79 (1.27×)** | 191.8/209.5/229.0 | 197.1 | 235 | 0 | **1** (0 / 1) | 2 (1/1) | 1/0 | 0/1 / 0 | 0/0 | 0 | YES | PASS |
| 7 | `record_20250620_184705.mp4` | 73.78 (2.95×) | **22.25 (0.89×)** | 199.5/215.3/234.0 | 285.5 | 242 | 1 | **3** (1 / 2) | 6 (3/3) | 4/3 | 0/3 / 1 | 0/0 | 0 | **NO** | PASS |
| 8 | `record_20250620_184807.mp4` | 47.95 (1.92×) | **20.37 (0.81×)** | 207.4/237.7/259.8 | 312.9 | 246 | 9 | **15** (8 / 7) | 30 (15/15) | 15/11 | 0/15 / 8 | 0/0 | 0 | **NO** | PASS |
| 9 | `record_20250620_184907.mp4` | 76.01 (3.04×) | **22.09 (0.88×)** | 198.3/211.2/241.9 | 289.0 | 244 | 1 | **5** (1 / 4) | 10 (5/5) | 5/5 | 0/5 / 1 | 0/0 | 0 | **NO** | PASS |
| 10 | `record_20250620_185008.mp4` | 65.00 (2.60×) | **27.84 (1.11×)** | 166.6/214.2/251.8 | 227.5 | 244 | 0 | **8** (0 / 8) | 16 (8/8) | 8/6 | 0/8 / 0 | 0/0 | 0 | YES | PASS |
| 11 | `record_20250620_185109.mp4` | 69.75 (2.79×) | **25.37 (1.01×)** | 149.1/171.6/205.2 | 244.3 | 241 | 1 | **8** (1 / 7) | 16 (8/8) | 8/5 | 0/8 / 1 | 0/0 | 0 | YES | PASS |
| 12 | `record_20250620_185210.mp4` | 57.95 (2.31×) | **24.66 (0.99×)** | 153.1/187.5/226.8 | 247.9 | 248 | 3 | **7** (3 / 4) | 14 (7/7) | 7/2 | 0/7 / 3 | 0/0 | 0 | **NO** | PASS |
| 13 | `record_20250620_190324.mp4` | 58.02 (2.32×) | **34.32 (1.37×)** | 142.7/162.7/196.0 | 179.0 | 246 | 3 | **8** (3 / 5) | 16 (8/8) | 8/6 | 0/8 / 3 | 0/0 | 0 | YES | PASS |
| 14 | `record_20250620_190425.mp4` | 65.55 (2.62×) | **30.67 (1.23×)** | 147.3/170.9/199.5 | 198.4 | 245 | 2 | **7** (1 / 6) | 14 (7/7) | 7/6 | 0/7 / 1 | 0/0 | 0 | YES | PASS |
| 15 | `record_20250620_190525.mp4` | 94.45 (3.77×) | **48.78 (1.95×)** | 35.4/167.2/228.6 | 118.1 | 244 | 1 | **3** (1 / 2) | 6 (3/3) | 3/1 | 0/3 / 1 | 0/0 | 0 | YES | PASS |
| 16 | `record_20250620_190626.mp4` | 111.48 (4.45×) | **55.67 (2.22×)** | 37.0/155.3/209.0 | 108.3 | 240 | 1 | **4** (1 / 3) | 8 (4/4) | 4/4 | 0/4 / 1 | 0/0 | 0 | YES | PASS |
| 17 | `record_20250620_190727.mp4` | 82.74 (3.31×) | **50.41 (2.01×)** | 39.6/163.0/210.6 | 116.3 | 244 | 1 | **4** (1 / 3) | 8 (4/4) | 5/5 | 0/4 / 1 | 0/0 | 0 | YES | PASS |
| 18 | `record_20250620_190828.mp4` | 87.31 (3.49×) | **43.89 (1.75×)** | 69.4/161.7/231.8 | 134.7 | 245 | 2 | **4** (1 / 3) | 8 (4/4) | 5/4 | 0/4 / 1 | 0/0 | 0 | YES | PASS |
| 19 | `record_20250620_190928.mp4` | 77.11 (3.08×) | **38.55 (1.54×)** | 113.5/173.1/239.0 | 152.3 | 243 | 1 | **4** (1 / 3) | 8 (4/4) | 4/4 | 0/4 / 1 | 0/0 | 0 | YES | PASS |
| 20 | `record_20250620_191029.mp4` | 82.64 (3.30×) | **46.48 (1.86×)** | 41.2/163.7/215.9 | 125.4 | 243 | 1 | **5** (1 / 4) | 10 (5/5) | 5/3 | 0/5 / 1 | 0/0 | 0 | YES | PASS |
| 21 | `record_20250620_191129.mp4` | 118.18 (4.72×) | **50.00 (2.00×)** | 34.3/189.0/322.2 | 116.5 | 244 | 2 | **3** (2 / 1) | 6 (3/3) | 3/3 | 1/2 / 1 | 0/0 | 0 | YES | PASS |
| 22 | `record_20250620_191230.mp4` | 63.93 (2.55×) | **31.64 (1.26×)** | 149.6/187.0/239.6 | 188.2 | 245 | 2 | **11** (2 / 9) | 22 (11/11) | 11/5 | 0/11 / 2 | 0/0 | 0 | YES | PASS |
| 23 | `video_sample1.mp4` | 35.18 (1.17×) | **16.83 (0.56×)** | 205.7/249.4/293.4 | 58.9 | 410 | 6 | **46** (4 / 42) | 92 (46/46) | 48/16 | 1/45 / 3 | 0/0 | 0 | **NO** | PASS |

---

## 4. Detailed Per-Video Reports (All 23 Videos)

### 4.1 `record_20250620_183903.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `12.28 MB` (`12,874,754` B) · `1716.6 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 36.09 (1.44×) | **43.25 (1.73×)** | **26.40 (1.05×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 103.7 / 170.6 / 211.7 | 88.0 / 121.2 / 160.8 | 148.0 / 177.3 / 195.2 |
| **CPU-s / Avg cores / Load %** | 172.5 / — / — | 137.1 / 3.86 / 32.2% | 234.7 / 4.09 / 34.1% |
| **Peak RSS (MB) / Growth** | 221 / — | 219 / 1.0 MB | 245 / 1.5 MB |
| **Subprocess wall time (s)** | — | 35.71 | 57.61 |
| **Unique visitors (`arcface` / `person_only`)** | 6 (6 / 0) | **6** (6 / 0) | **15** (6 / 9) |
| **Events (entries / exits)** | 12 (6 / 6) | 12 (6 / 6) | 32 (16 / 16) |
| **Tracks started / lost (id / unid)** | 33 / 31 | 33 / 31 (9 / 22) | 16 / 12 (12 / 0) |
| **Registrations (`arcface` / `person_only`)** | 6 / 0 | 6 / 0 | 0 / 15 |
| **Person in-place upgrades** | N/A | 0 | 6 |
| **Recognitions / ID switches** | 3 / 0 | 3 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 1 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.601 | 0.500 / 0.601 / 0.780 (n=190) | 0.500 / 0.601 / 0.780 (n=190) |
| **ArcFace sim (min/mean/max)** | 0.750 (90%) | 0.077 / 0.750 / 0.931 (n=189) | 0.077 / 0.751 / 0.931 (n=189) |
| **Actual `best != None` rate** | — | 90.48% (171 / 189) | 90.48% (171 / 189) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 38.0 KB / 0 B | 405.4 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.2 `record_20250620_184049.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `9.64 MB` (`10,107,471` B) · `1347.7 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 49.35 (1.97×) | **53.64 (2.14×)** | **25.48 (1.02×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 74.5 / 115.2 / 244.3 | 76.2 / 93.6 / 118.2 | 148.0 / 167.6 / 241.0 |
| **CPU-s / Avg cores / Load %** | 130.4 / — / — | 114.7 / 4.03 / 33.6% | 245.5 / 4.13 / 34.4% |
| **Peak RSS (MB) / Growth** | 220 / — | 219 / 7.4 MB | 243 / 4.0 MB |
| **Subprocess wall time (s)** | — | 28.69 | 59.69 |
| **Unique visitors (`arcface` / `person_only`)** | 2 (2 / 0) | **2** (2 / 0) | **11** (1 / 10) |
| **Events (entries / exits)** | 4 (2 / 2) | 4 (2 / 2) | 22 (11 / 11) |
| **Tracks started / lost (id / unid)** | 18 / 17 | 18 / 17 (3 / 14) | 11 / 7 (7 / 0) |
| **Registrations (`arcface` / `person_only`)** | 2 / 0 | 2 / 0 | 0 / 11 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.552 | 0.520 / 0.552 / 0.600 (n=5) | 0.520 / 0.552 / 0.600 (n=5) |
| **ArcFace sim (min/mean/max)** | 0.579 (75%) | 0.274 / 0.579 / 0.811 (n=4) | 0.470 / 0.663 / 0.811 (n=4) |
| **Actual `best != None` rate** | — | 75.00% (3 / 4) | 100.00% (4 / 4) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 19.5 KB / 0 B | 234.0 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.3 `record_20250620_184302.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `7.90 MB` (`8,286,073` B) · `1104.8 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 57.74 (2.31×) | **68.31 (2.73×)** | **25.20 (1.01×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 49.3 / 131.3 / 193.8 | 35.7 / 101.3 / 123.3 | 149.3 / 174.7 / 200.8 |
| **CPU-s / Avg cores / Load %** | 108.1 / — / — | 83.0 / 3.70 / 30.8% | 247.8 / 4.12 / 34.4% |
| **Peak RSS (MB) / Growth** | 218 / — | 218 / 31.0 MB | 244 / 8.0 MB |
| **Subprocess wall time (s)** | — | 22.67 | 60.31 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **9** (1 / 8) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 18 (9 / 9) |
| **Tracks started / lost (id / unid)** | 12 / 12 | 12 / 12 (4 / 8) | 10 / 3 (3 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 9 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 3 / 0 | 3 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.595 | 0.500 / 0.595 / 0.730 (n=43) | 0.500 / 0.595 / 0.730 (n=43) |
| **ArcFace sim (min/mean/max)** | 0.798 (100%) | 0.519 / 0.798 / 0.892 (n=42) | 0.519 / 0.803 / 0.892 (n=42) |
| **Actual `best != None` rate** | — | 100.00% (42 / 42) | 100.00% (42 / 42) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 4.3 KB / 0 B | 237.3 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.4 `record_20250620_184403.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `8.08 MB` (`8,471,282` B) · `1129.5 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 51.02 (2.04×) | **67.16 (2.68×)** | **24.29 (0.97×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 59.9 / 128.3 / 147.0 | 42.9 / 105.7 / 132.2 | 148.8 / 229.3 / 259.7 |
| **CPU-s / Avg cores / Load %** | 115.7 / — / — | 87.6 / 3.83 / 32.0% | 259.0 / 4.15 / 34.6% |
| **Peak RSS (MB) / Growth** | 219 / — | 223 / 9.5 MB | 245 / 7.8 MB |
| **Subprocess wall time (s)** | — | 23.05 | 62.59 |
| **Unique visitors (`arcface` / `person_only`)** | 2 (2 / 0) | **2** (2 / 0) | **13** (2 / 11) |
| **Events (entries / exits)** | 4 (2 / 2) | 4 (2 / 2) | 26 (13 / 13) |
| **Tracks started / lost (id / unid)** | 36 / 36 | 36 / 36 (6 / 30) | 14 / 9 (8 / 1) |
| **Registrations (`arcface` / `person_only`)** | 2 / 0 | 2 / 0 | 0 / 13 |
| **Person in-place upgrades** | N/A | 0 | 2 |
| **Recognitions / ID switches** | 4 / 0 | 4 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.585 | 0.500 / 0.585 / 0.710 (n=44) | 0.500 / 0.585 / 0.710 (n=44) |
| **ArcFace sim (min/mean/max)** | 0.797 (98%) | 0.192 / 0.797 / 0.926 (n=43) | 0.192 / 0.810 / 0.926 (n=43) |
| **Actual `best != None` rate** | — | 97.67% (42 / 43) | 97.67% (42 / 43) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 9.2 KB / 0 B | 453.9 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.5 `record_20250620_184504.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `9.24 MB` (`9,686,224` B) · `1291.5 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 68.76 (2.75×) | **78.73 (3.15×)** | **19.19 (0.77×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 2.3 / 127.4 / 144.4 | 2.4 / 107.0 / 132.1 | 202.5 / 219.9 / 236.5 |
| **CPU-s / Avg cores / Load %** | 88.5 / — / — | 74.0 / 3.79 / 31.5% | 339.6 / 4.31 / 35.9% |
| **Peak RSS (MB) / Growth** | 219 / — | 219 / -26.8 MB | 246 / -3.8 MB |
| **Subprocess wall time (s)** | — | 19.78 | 79.06 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **7** (1 / 6) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 14 (7 / 7) |
| **Tracks started / lost (id / unid)** | 13 / 13 | 13 / 13 (2 / 11) | 8 / 7 (6 / 1) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 7 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.601 | 0.500 / 0.601 / 0.740 (n=54) | 0.500 / 0.601 / 0.740 (n=54) |
| **ArcFace sim (min/mean/max)** | 0.821 (100%) | 0.565 / 0.821 / 0.932 (n=53) | 0.565 / 0.825 / 0.932 (n=53) |
| **Actual `best != None` rate** | — | 100.00% (53 / 53) | 100.00% (53 / 53) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 7.5 KB / 0 B | 291.7 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.6 `record_20250620_184605.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `5.61 MB` (`5,882,323` B) · `784.3 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 99.27 (3.97×) | **109.91 (4.39×)** | **31.79 (1.27×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 1.5 / 104.5 / 113.1 | 2.2 / 80.9 / 118.3 | 191.8 / 209.5 / 229.0 |
| **CPU-s / Avg cores / Load %** | 59.2 / — / — | 48.8 / 3.45 / 28.8% | 197.1 / 4.13 / 34.4% |
| **Peak RSS (MB) / Growth** | 216 / — | 215 / 34.5 MB | 235 / 0.9 MB |
| **Subprocess wall time (s)** | — | 14.33 | 48.00 |
| **Unique visitors (`arcface` / `person_only`)** | 0 (0 / 0) | **0** (0 / 0) | **1** (0 / 1) |
| **Events (entries / exits)** | 0 (0 / 0) | 0 (0 / 0) | 2 (1 / 1) |
| **Tracks started / lost (id / unid)** | 5 / 5 | 5 / 5 (0 / 5) | 1 / 0 (0 / 0) |
| **Registrations (`arcface` / `person_only`)** | 0 / 0 | 0 / 0 | 0 / 1 |
| **Person in-place upgrades** | N/A | 0 | 0 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | N/A | N/A | N/A |
| **ArcFace sim (min/mean/max)** | N/A | N/A | N/A |
| **Actual `best != None` rate** | — | N/A | N/A |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 0.0 KB / 0 B | 40.6 KB / 0 B |
| **`eval.py` output check** | FAIL* | FAIL (no events in events.jsonl) | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.7 `record_20250620_184705.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `6.39 MB` (`6,704,296` B) · `893.9 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 65.04 (2.60×) | **73.78 (2.95×)** | **22.25 (0.89×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 50.6 / 119.7 / 279.6 | 37.1 / 102.9 / 132.5 | 199.5 / 215.3 / 234.0 |
| **CPU-s / Avg cores / Load %** | 92.6 / — / — | 76.4 / 3.67 / 30.6% | 285.5 / 4.19 / 35.0% |
| **Peak RSS (MB) / Growth** | 217 / — | 218 / -9.4 MB | 242 / 6.8 MB |
| **Subprocess wall time (s)** | — | 21.03 | 68.27 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **3** (1 / 2) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 6 (3 / 3) |
| **Tracks started / lost (id / unid)** | 8 / 7 | 8 / 7 (1 / 6) | 4 / 3 (2 / 1) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 3 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.663 | 0.510 / 0.663 / 0.780 (n=23) | 0.510 / 0.663 / 0.780 (n=23) |
| **ArcFace sim (min/mean/max)** | 0.849 (100%) | 0.709 / 0.849 / 0.930 (n=22) | 0.709 / 0.849 / 0.930 (n=22) |
| **Actual `best != None` rate** | — | 100.00% (22 / 22) | 100.00% (22 / 22) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 3.3 KB / 0 B | 63.0 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.8 `record_20250620_184807.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `12.09 MB` (`12,679,570` B) · `1690.6 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 40.44 (1.62×) | **47.95 (1.92×)** | **20.37 (0.81×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 94.6 / 141.5 / 268.6 | 82.8 / 110.0 / 139.3 | 207.4 / 237.7 / 259.8 |
| **CPU-s / Avg cores / Load %** | 157.3 / — / — | 131.4 / 4.13 / 34.5% | 312.9 / 4.21 / 35.1% |
| **Peak RSS (MB) / Growth** | 219 / — | 221 / 0.5 MB | 246 / 3.3 MB |
| **Subprocess wall time (s)** | — | 32.01 | 74.53 |
| **Unique visitors (`arcface` / `person_only`)** | 9 (9 / 0) | **9** (9 / 0) | **15** (8 / 7) |
| **Events (entries / exits)** | 18 (9 / 9) | 18 (9 / 9) | 30 (15 / 15) |
| **Tracks started / lost (id / unid)** | 50 / 50 | 50 / 50 (16 / 34) | 15 / 11 (11 / 0) |
| **Registrations (`arcface` / `person_only`)** | 9 / 0 | 9 / 0 | 0 / 15 |
| **Person in-place upgrades** | N/A | 0 | 8 |
| **Recognitions / ID switches** | 7 / 0 | 7 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.603 | 0.500 / 0.603 / 0.760 (n=197) | 0.500 / 0.603 / 0.760 (n=197) |
| **ArcFace sim (min/mean/max)** | 0.733 (93%) | 0.130 / 0.733 / 0.950 (n=196) | 0.130 / 0.738 / 0.950 (n=196) |
| **Actual `best != None` rate** | — | 92.86% (182 / 196) | 92.86% (182 / 196) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 43.0 KB / 0 B | 253.9 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

> Rounding note (default): logged `sim >= 0.400` with `best=None` at `t=45.38 track=31 sim=0.400`.

> Rounding note (person-driven): logged `sim >= 0.400` with `best=None` at `t=45.38 track=7 sim=0.400`.

### 4.9 `record_20250620_184907.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `7.71 MB` (`8,080,424` B) · `1077.4 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 64.41 (2.57×) | **76.01 (3.04×)** | **22.09 (0.88×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 49.9 / 100.9 / 113.7 | 40.7 / 82.5 / 101.4 | 198.3 / 211.2 / 241.9 |
| **CPU-s / Avg cores / Load %** | 97.0 / — / — | 84.9 / 4.20 / 35.0% | 289.0 / 4.22 / 35.1% |
| **Peak RSS (MB) / Growth** | 217 / — | 216 / 0.4 MB | 244 / 3.0 MB |
| **Subprocess wall time (s)** | — | 20.43 | 68.76 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **5** (1 / 4) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 10 (5 / 5) |
| **Tracks started / lost (id / unid)** | 15 / 15 | 15 / 15 (1 / 14) | 5 / 5 (5 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 5 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.580 | 0.560 / 0.580 / 0.610 (n=3) | 0.560 / 0.580 / 0.610 (n=3) |
| **ArcFace sim (min/mean/max)** | 0.424 (100%) | 0.413 / 0.424 / 0.436 (n=2) | 0.413 / 0.424 / 0.436 (n=2) |
| **Actual `best != None` rate** | — | 100.00% (2 / 2) | 100.00% (2 / 2) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 4.6 KB / 0 B | 92.6 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.10 `record_20250620_185008.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `10.30 MB` (`10,801,312` B) · `1440.2 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 61.04 (2.44×) | **65.00 (2.60×)** | **27.84 (1.11×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 73.5 / 97.8 / 122.8 | 72.5 / 85.4 / 108.3 | 166.6 / 214.2 / 251.8 |
| **CPU-s / Avg cores / Load %** | 106.0 / — / — | 101.6 / 4.31 / 35.9% | 227.5 / 4.17 / 34.8% |
| **Peak RSS (MB) / Growth** | 216 / — | 219 / 0.5 MB | 244 / 1.1 MB |
| **Subprocess wall time (s)** | — | 23.77 | 54.74 |
| **Unique visitors (`arcface` / `person_only`)** | 0 (0 / 0) | **0** (0 / 0) | **8** (0 / 8) |
| **Events (entries / exits)** | 0 (0 / 0) | 0 (0 / 0) | 16 (8 / 8) |
| **Tracks started / lost (id / unid)** | 13 / 13 | 13 / 13 (0 / 13) | 8 / 6 (6 / 0) |
| **Registrations (`arcface` / `person_only`)** | 0 / 0 | 0 / 0 | 0 / 8 |
| **Person in-place upgrades** | N/A | 0 | 0 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | N/A | N/A | N/A |
| **ArcFace sim (min/mean/max)** | N/A | N/A | N/A |
| **Actual `best != None` rate** | — | N/A | N/A |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 0.0 KB / 0 B | 173.0 KB / 0 B |
| **`eval.py` output check** | FAIL* | FAIL (no events in events.jsonl) | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.11 `record_20250620_185109.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `7.76 MB` (`8,135,626` B) · `1084.8 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 68.95 (2.75×) | **69.75 (2.79×)** | **25.37 (1.01×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 44.9 / 93.1 / 111.3 | 44.4 / 89.6 / 106.8 | 149.1 / 171.6 / 205.2 |
| **CPU-s / Avg cores / Load %** | 93.6 / — / — | 90.8 / 4.13 / 34.4% | 244.3 / 4.09 / 34.1% |
| **Peak RSS (MB) / Growth** | 218 / — | 220 / -17.9 MB | 241 / 4.4 MB |
| **Subprocess wall time (s)** | — | 22.21 | 59.91 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **8** (1 / 7) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 16 (8 / 8) |
| **Tracks started / lost (id / unid)** | 8 / 8 | 8 / 8 (4 / 4) | 8 / 5 (5 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 8 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 3 / 0 | 3 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.596 | 0.500 / 0.596 / 0.690 (n=50) | 0.500 / 0.596 / 0.690 (n=50) |
| **ArcFace sim (min/mean/max)** | 0.713 (100%) | 0.421 / 0.713 / 0.863 (n=49) | 0.421 / 0.715 / 0.863 (n=49) |
| **Actual `best != None` rate** | — | 100.00% (49 / 49) | 100.00% (49 / 49) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 6.8 KB / 0 B | 152.6 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.12 `record_20250620_185210.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `10.92 MB` (`11,454,391` B) · `1527.3 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 57.59 (2.30×) | **57.95 (2.31×)** | **24.66 (0.99×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 75.3 / 106.8 / 128.7 | 74.8 / 106.4 / 128.5 | 153.1 / 187.5 / 226.8 |
| **CPU-s / Avg cores / Load %** | 114.5 / — / — | 110.4 / 4.19 / 34.9% | 247.9 / 4.04 / 33.6% |
| **Peak RSS (MB) / Growth** | 217 / — | 220 / 2.8 MB | 248 / 11.6 MB |
| **Subprocess wall time (s)** | — | 26.59 | 61.64 |
| **Unique visitors (`arcface` / `person_only`)** | 3 (3 / 0) | **3** (3 / 0) | **7** (3 / 4) |
| **Events (entries / exits)** | 6 (3 / 3) | 6 (3 / 3) | 14 (7 / 7) |
| **Tracks started / lost (id / unid)** | 8 / 6 | 8 / 6 (1 / 5) | 7 / 2 (2 / 0) |
| **Registrations (`arcface` / `person_only`)** | 3 / 0 | 3 / 0 | 0 / 7 |
| **Person in-place upgrades** | N/A | 0 | 3 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.642 | 0.500 / 0.642 / 0.790 (n=324) | 0.500 / 0.642 / 0.790 (n=320) |
| **ArcFace sim (min/mean/max)** | 0.817 (98%) | 0.051 / 0.817 / 0.983 (n=323) | 0.051 / 0.818 / 0.983 (n=319) |
| **Actual `best != None` rate** | — | 98.14% (317 / 323) | 98.12% (313 / 319) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 20.9 KB / 0 B | 102.5 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.13 `record_20250620_190324.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `10.34 MB` (`10,841,794` B) · `1445.6 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 57.36 (2.29×) | **58.02 (2.32×)** | **34.32 (1.37×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 75.3 / 93.1 / 120.1 | 75.5 / 89.6 / 108.7 | 142.7 / 162.7 / 196.0 |
| **CPU-s / Avg cores / Load %** | 113.7 / — / — | 115.0 / 4.36 / 36.4% | 179.0 / 4.04 / 33.7% |
| **Peak RSS (MB) / Growth** | 217 / — | 219 / 0.7 MB | 246 / 0.4 MB |
| **Subprocess wall time (s)** | — | 26.56 | 44.50 |
| **Unique visitors (`arcface` / `person_only`)** | 3 (3 / 0) | **3** (3 / 0) | **8** (3 / 5) |
| **Events (entries / exits)** | 6 (3 / 3) | 6 (3 / 3) | 16 (8 / 8) |
| **Tracks started / lost (id / unid)** | 12 / 12 | 12 / 12 (4 / 8) | 8 / 6 (6 / 0) |
| **Registrations (`arcface` / `person_only`)** | 3 / 0 | 3 / 0 | 0 / 8 |
| **Person in-place upgrades** | N/A | 0 | 3 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.611 | 0.500 / 0.611 / 0.770 (n=46) | 0.500 / 0.611 / 0.770 (n=46) |
| **ArcFace sim (min/mean/max)** | 0.783 (96%) | 0.128 / 0.783 / 0.911 (n=45) | 0.128 / 0.784 / 0.911 (n=45) |
| **Actual `best != None` rate** | — | 95.56% (43 / 45) | 95.56% (43 / 45) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 14.9 KB / 0 B | 372.7 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.14 `record_20250620_190425.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `9.53 MB` (`9,996,967` B) · `1332.9 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 66.00 (2.64×) | **65.55 (2.62×)** | **30.67 (1.23×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 46.3 / 96.2 / 125.4 | 50.5 / 95.3 / 123.5 | 147.3 / 170.9 / 199.5 |
| **CPU-s / Avg cores / Load %** | 95.9 / — / — | 98.6 / 4.22 / 35.2% | 198.4 / 4.01 / 33.4% |
| **Peak RSS (MB) / Growth** | 218 / — | 218 / 0.5 MB | 245 / -0.8 MB |
| **Subprocess wall time (s)** | — | 23.57 | 49.69 |
| **Unique visitors (`arcface` / `person_only`)** | 2 (2 / 0) | **2** (2 / 0) | **7** (1 / 6) |
| **Events (entries / exits)** | 4 (2 / 2) | 4 (2 / 2) | 14 (7 / 7) |
| **Tracks started / lost (id / unid)** | 8 / 7 | 8 / 7 (3 / 4) | 7 / 6 (6 / 0) |
| **Registrations (`arcface` / `person_only`)** | 2 / 0 | 2 / 0 | 0 / 7 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.672 | 0.520 / 0.672 / 0.790 (n=83) | 0.520 / 0.673 / 0.790 (n=74) |
| **ArcFace sim (min/mean/max)** | 0.856 (99%) | 0.172 / 0.856 / 0.947 (n=82) | 0.738 / 0.879 / 0.947 (n=73) |
| **Actual `best != None` rate** | — | 98.78% (81 / 82) | 100.00% (73 / 73) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 14.2 KB / 0 B | 165.3 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.15 `record_20250620_190525.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `6.50 MB` (`6,815,768` B) · `908.8 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 90.22 (3.60×) | **94.45 (3.77×)** | **48.78 (1.95×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 2.7 / 92.5 / 212.3 | 2.6 / 84.2 / 98.6 | 35.4 / 167.2 / 228.6 |
| **CPU-s / Avg cores / Load %** | 66.8 / — / — | 65.2 / 3.98 / 33.2% | 118.1 / 3.77 / 31.4% |
| **Peak RSS (MB) / Growth** | 217 / — | 217 / 22.7 MB | 244 / 12.2 MB |
| **Subprocess wall time (s)** | — | 16.57 | 31.54 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **3** (1 / 2) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 6 (3 / 3) |
| **Tracks started / lost (id / unid)** | 1 / 1 | 1 / 1 (1 / 0) | 3 / 1 (1 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 3 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.606 | 0.510 / 0.606 / 0.740 (n=25) | 0.510 / 0.606 / 0.740 (n=25) |
| **ArcFace sim (min/mean/max)** | 0.811 (100%) | 0.630 / 0.811 / 0.916 (n=24) | 0.630 / 0.811 / 0.916 (n=24) |
| **Actual `best != None` rate** | — | 100.00% (24 / 24) | 100.00% (24 / 24) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 10.8 KB / 0 B | 47.8 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.16 `record_20250620_190626.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `6.04 MB` (`6,332,968` B) · `844.4 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 97.74 (3.90×) | **111.48 (4.45×)** | **55.67 (2.22×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 2.2 / 87.2 / 118.8 | 2.1 / 77.5 / 91.7 | 37.0 / 155.3 / 209.0 |
| **CPU-s / Avg cores / Load %** | 58.4 / — / — | 54.6 / 3.92 / 32.7% | 108.3 / 3.94 / 32.8% |
| **Peak RSS (MB) / Growth** | 217 / — | 218 / 30.9 MB | 240 / 22.5 MB |
| **Subprocess wall time (s)** | — | 14.13 | 27.70 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **4** (1 / 3) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 8 (4 / 4) |
| **Tracks started / lost (id / unid)** | 8 / 8 | 8 / 8 (2 / 6) | 4 / 4 (4 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 4 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.570 | 0.500 / 0.570 / 0.620 (n=7) | 0.500 / 0.570 / 0.620 (n=7) |
| **ArcFace sim (min/mean/max)** | 0.669 (100%) | 0.482 / 0.669 / 0.848 (n=6) | 0.482 / 0.669 / 0.848 (n=6) |
| **Actual `best != None` rate** | — | 100.00% (6 / 6) | 100.00% (6 / 6) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 3.7 KB / 0 B | 42.5 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.17 `record_20250620_190727.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `8.30 MB` (`8,701,103` B) · `1160.1 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 78.87 (3.15×) | **82.74 (3.31×)** | **50.41 (2.01×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 37.4 / 94.0 / 105.7 | 35.8 / 82.9 / 124.3 | 39.6 / 163.0 / 210.6 |
| **CPU-s / Avg cores / Load %** | 79.2 / — / — | 75.9 / 4.08 / 34.0% | 116.3 / 3.83 / 32.0% |
| **Peak RSS (MB) / Growth** | 219 / — | 219 / -23.6 MB | 244 / 1.9 MB |
| **Subprocess wall time (s)** | — | 18.81 | 30.55 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **4** (1 / 3) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 8 (4 / 4) |
| **Tracks started / lost (id / unid)** | 7 / 7 | 7 / 7 (1 / 6) | 5 / 5 (4 / 1) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 4 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.510 | 0.510 / 0.510 / 0.510 (n=1) | 0.510 / 0.510 / 0.510 (n=1) |
| **ArcFace sim (min/mean/max)** | N/A | N/A | N/A |
| **Actual `best != None` rate** | — | N/A | N/A |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 4.0 KB / 0 B | 120.6 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

> **Visual Ground-Truth Check (`record_20250620_190727.mp4`)**: Visually confirmed **4 real people** (1 face-visible + 3 rear-view). Default mode: **1** (misses 3/4, 75%). Person-driven mode: **4** (`1 arcface + 3 person_only`, exact count).

### 4.18 `record_20250620_190828.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `8.12 MB` (`8,516,885` B) · `1135.6 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 86.18 (3.44×) | **87.31 (3.49×)** | **43.89 (1.75×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 33.3 / 91.6 / 110.1 | 32.3 / 91.1 / 106.8 | 69.4 / 161.7 / 231.8 |
| **CPU-s / Avg cores / Load %** | 73.2 / — / — | 72.2 / 4.09 / 34.1% | 134.7 / 3.88 / 32.3% |
| **Peak RSS (MB) / Growth** | 218 / — | 217 / 2.4 MB | 245 / 4.8 MB |
| **Subprocess wall time (s)** | — | 17.86 | 34.96 |
| **Unique visitors (`arcface` / `person_only`)** | 2 (2 / 0) | **2** (2 / 0) | **4** (1 / 3) |
| **Events (entries / exits)** | 4 (2 / 2) | 4 (2 / 2) | 8 (4 / 4) |
| **Tracks started / lost (id / unid)** | 6 / 6 | 6 / 6 (3 / 3) | 5 / 4 (3 / 1) |
| **Registrations (`arcface` / `person_only`)** | 2 / 0 | 2 / 0 | 0 / 4 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.577 | 0.500 / 0.577 / 0.720 (n=51) | 0.500 / 0.577 / 0.720 (n=51) |
| **ArcFace sim (min/mean/max)** | 0.740 (98%) | 0.312 / 0.740 / 0.884 (n=50) | 0.312 / 0.733 / 0.884 (n=50) |
| **Actual `best != None` rate** | — | 98.00% (49 / 50) | 96.00% (48 / 50) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 12.9 KB / 0 B | 90.9 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.19 `record_20250620_190928.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `8.07 MB` (`8,459,123` B) · `1127.9 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 76.95 (3.07×) | **77.11 (3.08×)** | **38.55 (1.54×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 38.9 / 91.3 / 110.8 | 42.7 / 86.9 / 113.0 | 113.5 / 173.1 / 239.0 |
| **CPU-s / Avg cores / Load %** | 82.1 / — / — | 82.9 / 4.15 / 34.6% | 152.3 / 3.86 / 32.1% |
| **Peak RSS (MB) / Growth** | 217 / — | 218 / -19.4 MB | 243 / -1.9 MB |
| **Subprocess wall time (s)** | — | 20.17 | 39.69 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **4** (1 / 3) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 8 (4 / 4) |
| **Tracks started / lost (id / unid)** | 2 / 2 | 2 / 2 (1 / 1) | 4 / 4 (4 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 4 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.640 | 0.640 / 0.640 / 0.640 (n=1) | 0.640 / 0.640 / 0.640 (n=1) |
| **ArcFace sim (min/mean/max)** | N/A | N/A | N/A |
| **Actual `best != None` rate** | — | N/A | N/A |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 12.0 KB / 0 B | 59.3 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.20 `record_20250620_191029.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `9.10 MB` (`9,537,626` B) · `1271.7 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 80.71 (3.22×) | **82.64 (3.30×)** | **46.48 (1.86×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 36.4 / 86.0 / 99.4 | 35.5 / 82.8 / 92.8 | 41.2 / 163.7 / 215.9 |
| **CPU-s / Avg cores / Load %** | 78.2 / — / — | 78.2 / 4.19 / 34.9% | 125.4 / 3.82 / 31.9% |
| **Peak RSS (MB) / Growth** | 218 / — | 216 / 8.8 MB | 243 / 2.6 MB |
| **Subprocess wall time (s)** | — | 18.86 | 33.03 |
| **Unique visitors (`arcface` / `person_only`)** | 1 (1 / 0) | **1** (1 / 0) | **5** (1 / 4) |
| **Events (entries / exits)** | 2 (1 / 1) | 2 (1 / 1) | 10 (5 / 5) |
| **Tracks started / lost (id / unid)** | 3 / 1 | 3 / 1 (0 / 1) | 5 / 3 (3 / 0) |
| **Registrations (`arcface` / `person_only`)** | 1 / 0 | 1 / 0 | 0 / 5 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 0 / 0 | 0 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.560 | 0.560 / 0.560 / 0.560 (n=1) | 0.560 / 0.560 / 0.560 (n=1) |
| **ArcFace sim (min/mean/max)** | N/A | N/A | N/A |
| **Actual `best != None` rate** | — | N/A | N/A |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 3.7 KB / 0 B | 110.7 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.21 `record_20250620_191129.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `6.04 MB` (`6,337,784` B) · `845.0 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 108.91 (4.35×) | **118.18 (4.72×)** | **50.00 (2.00×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 1.9 / 99.1 / 130.6 | 1.9 / 84.2 / 124.3 | 34.3 / 189.0 / 322.2 |
| **CPU-s / Avg cores / Load %** | 52.6 / — / — | 50.0 / 3.80 / 31.6% | 116.5 / 3.81 / 31.8% |
| **Peak RSS (MB) / Growth** | 219 / — | 219 / -28.7 MB | 244 / -25.9 MB |
| **Subprocess wall time (s)** | — | 13.36 | 30.79 |
| **Unique visitors (`arcface` / `person_only`)** | 2 (2 / 0) | **2** (2 / 0) | **3** (2 / 1) |
| **Events (entries / exits)** | 4 (2 / 2) | 4 (2 / 2) | 6 (3 / 3) |
| **Tracks started / lost (id / unid)** | 10 / 10 | 10 / 10 (3 / 7) | 3 / 3 (3 / 0) |
| **Registrations (`arcface` / `person_only`)** | 2 / 0 | 2 / 0 | 1 / 2 |
| **Person in-place upgrades** | N/A | 0 | 1 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.585 | 0.520 / 0.585 / 0.730 (n=29) | 0.520 / 0.581 / 0.730 (n=28) |
| **ArcFace sim (min/mean/max)** | 0.638 (86%) | 0.093 / 0.638 / 0.934 (n=28) | 0.093 / 0.643 / 0.934 (n=27) |
| **Actual `best != None` rate** | — | 85.71% (24 / 28) | 85.19% (23 / 27) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 10.4 KB / 0 B | 69.3 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.22 `record_20250620_191230.mp4`

- **File & Stream**: `2688x1520` · `25.03 fps` · `60.000 s` · `1502` frames · `9.99 MB` (`10,477,657` B) · `1397.0 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 51.14 (2.04×) | **63.93 (2.55×)** | **31.64 (1.26×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 73.6 / 136.1 / 195.5 | 70.6 / 94.3 / 120.7 | 149.6 / 187.0 / 239.6 |
| **CPU-s / Avg cores / Load %** | 126.6 / — / — | 104.0 / 4.34 / 36.2% | 188.2 / 3.92 / 32.7% |
| **Peak RSS (MB) / Growth** | 219 / — | 220 / 2.0 MB | 245 / 2.6 MB |
| **Subprocess wall time (s)** | — | 24.16 | 48.26 |
| **Unique visitors (`arcface` / `person_only`)** | 2 (2 / 0) | **2** (2 / 0) | **11** (2 / 9) |
| **Events (entries / exits)** | 4 (2 / 2) | 4 (2 / 2) | 22 (11 / 11) |
| **Tracks started / lost (id / unid)** | 40 / 28 | 40 / 28 (10 / 18) | 11 / 5 (5 / 0) |
| **Registrations (`arcface` / `person_only`)** | 2 / 0 | 2 / 0 | 0 / 11 |
| **Person in-place upgrades** | N/A | 0 | 2 |
| **Recognitions / ID switches** | 8 / 0 | 8 / 0 | 0 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.639 | 0.500 / 0.639 / 0.770 (n=96) | 0.500 / 0.640 / 0.770 (n=93) |
| **ArcFace sim (min/mean/max)** | 0.732 (99%) | 0.254 / 0.732 / 0.891 (n=95) | 0.254 / 0.746 / 0.891 (n=92) |
| **Actual `best != None` rate** | — | 98.95% (94 / 95) | 98.91% (91 / 92) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 10.8 KB / 0 B | 289.3 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

### 4.23 `video_sample1.mp4`

- **File & Stream**: `3840x2160` · `29.97 fps` · `8.008 s` · `240` frames · `38.48 MB` (`40,345,968` B) · `40305.7 kbps`

| Metric | Previous (`every_video_report.md`) | Default (`person=false`) | Person-Driven (`person=true`) |
| --- | ---: | ---: | ---: |
| **Throughput (FPS / ×RT)** | 31.43 (1.05×) | **35.18 (1.17×)** | **16.83 (0.56×)** |
| **Latency `p50` / `p95` / `max` (ms)** | 105.9 / 127.9 / 146.3 | 93.8 / 110.4 / 136.0 | 205.7 / 249.4 / 293.4 |
| **CPU-s / Avg cores / Load %** | 42.3 / — / — | 38.6 / 5.25 / 43.8% | 58.9 / 3.98 / 33.1% |
| **Peak RSS (MB) / Growth** | 351 / — | 335 / -9.3 MB | 410 / -5.9 MB |
| **Subprocess wall time (s)** | — | 7.60 | 15.16 |
| **Unique visitors (`arcface` / `person_only`)** | 6 (6 / 0) | **6** (6 / 0) | **46** (4 / 42) |
| **Events (entries / exits)** | 12 (6 / 6) | 12 (6 / 6) | 92 (46 / 46) |
| **Tracks started / lost (id / unid)** | 155 / 115 | 155 / 115 (4 / 111) | 48 / 16 (15 / 1) |
| **Registrations (`arcface` / `person_only`)** | 6 / 0 | 6 / 0 | 1 / 45 |
| **Person in-place upgrades** | N/A | 0 | 3 |
| **Recognitions / ID switches** | 1 / 0 | 1 / 0 | 1 / 0 |
| **Torso rec / upg (same/enrich/sw)** | N/A | 0 / 0/0/0 | 0 / 0/0/0 |
| **`face_quality` (min/mean/max)** | 0.557 | 0.500 / 0.557 / 0.650 (n=15) | 0.500 / 0.548 / 0.640 (n=12) |
| **ArcFace sim (min/mean/max)** | 0.527 (64%) | 0.135 / 0.527 / 0.793 (n=14) | 0.315 / 0.549 / 0.793 (n=11) |
| **Actual `best != None` rate** | — | 64.29% (9 / 14) | 63.64% (7 / 11) |
| **Crops (`logs/`) / Bloat (`logs/frames/`)** | — / 0 B | 35.2 KB / 0 B | 2218.4 KB / 0 B |
| **`eval.py` output check** | PASS | PASS | PASS |
| **Supervised P / R / F1 / IDF1 / MOTA** | N/A | **N/A** (needs ground-truth labels) | **N/A** (needs ground-truth labels) |

---

## 5. Recommendations & Next Steps

1. **Keep `person_tracking_enabled=false` as default for real-time 4K / constrained CPUs** until `yolov8n.onnx` + `yolov8n-face.onnx` cost is reduced (e.g., running `yolov8n-face.onnx` only on cropped person upper-body ROIs rather than full 2.7K/4K frames, or increasing `detection_frame_skip` when `person_tracking_enabled=true`).
2. **Create a small ground-truth labeled subset** (especially `183903`, `184605`, `185008`, `190727`, and `video_sample1`) with human-verified visitor counts and track IDs to measure true **Precision, Recall, F1, IDF1, and MOTA** and quantify how many of the `158` `person_only` IDs are real missed visitors vs. duplicate track splits.
3. **Harden `person_only` re-identification** before enabling `person_tracking_enabled=true` in production: fix torso random-walk chaining in dense crowds (like `video_sample1`'s `46` visitors in 8 s), and decide on restart/crash semantics for `embedding IS NULL` rows.
4. **Log full-precision similarity or match verdict** in `events.log` (`embedding ... sim=%.3f`) to avoid `sim=0.400 best=None` rounding confusion like `184807` `t=45.38`.
5. **Optionally update `eval.py`** to emit `PASS (empty scene)` or a distinct warning code for 0-visitor clips instead of `FAIL`.
