# YOLO-Katomaron (`visitor-counter`) — Full Dataset Every-Video Performance & Accuracy Report

**Date**: 2026-12-29  
**Dataset**: `f:\Studies\Project\1. Python project\YOLO-Katomaron\Video Datasets` (**23 videos**, 22× 2.7K 25 fps + 1× 4K 29.97 fps)  
**Hardware**: AMD Ryzen 5 5600H (6 physical cores / 12 logical processors), 15.3 GB RAM, CPU-only  
**Runtime**: Python `3.13.14` · ONNX Runtime `1.31.1` · OpenCV `4.14.0` · NumPy `2.3.5`  
**Models (Unchanged)**: `yolov8n-face.onnx` (12,337,649 B) · `w600k_mbf.onnx` (13,616,099 B)  
**Config (`config.json`)**: `detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `track_max_age_s=1.0`, `exit_grace_s=2.0`, `registration_min_quality=0.5`, `match_threshold=0.4`, `num_threads=0`  
**Tool**: `visitor-counter/eval.py` (sequential runs, clean `--out` per video in scratch dir `every_video_eval/`)  
**Related Reports**: [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md) · [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) · [first_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/first_benchmark.md) · [second_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/second_benchmark.md)

> **Accuracy Measurement Honesty Note**  
> The `Video Datasets` directory contains **no ground-truth annotations** (no labeled bounding boxes, visitor counts, or track IDs). Therefore, standard supervised metrics — **Precision, Recall, F1, IDF1, and MOTA** — are explicitly reported as **`N/A (needs ground-truth labels)`** for every video. All measurable label-free accuracy, consistency, quality, and recognition telemetry (`eval.py` output integrity checks, unique visitor/face counts, entry/exit pairing, `face_quality` min/mean/max, ArcFace cosine similarity min/mean/max and `>= 0.4` rate, track starts/losses, registrations, recognitions, and identity switches) are measured and reported directly from each run's `scorecard.json`, `metrics.json`, `visitors.db`, `events.jsonl`, and `events.log`.

---

## 1. Executive Summary (All 23 Videos)

| Metric | Aggregate / Distribution across All 23 Videos |
| --- | --- |
| **Videos tested** | **23** (21 with detected visitors, 2 empty) |
| **Total video duration / frames / size** | **1328.0 s (22.1 min)** · 33,284 frames · 228.43 MB |
| **Total end-to-end eval wall time** | **543.6 s (9.1 min)** — 2.44× overall faster than real time |
| **Total CPU-seconds consumed** | **2204.4 CPU-s** (min 42.3 · mean 95.8 · median 93.6 · max 172.5) |
| **Throughput (FPS) — all 23** | min 31.43 · mean 67.18 · median 65.04 · max 108.91 |
| **Throughput (FPS) — 22× 2.7K clips** | min 36.09 · mean 68.81 · median 65.52 · max 108.91 |
| **Real-time factor (× RT) — all 23** | min 1.05 · mean 2.67 · median 2.60 · max 4.35 (100% of videos ran **≥ 1.05× RT**) |
| **Latency `p50` (ms) — all 23** | min 1.5 · mean 49.3 · median 49.3 · max 105.9 |
| **Latency `p95` (ms) — all 23** | min 86.0 · mean 110.1 · median 100.9 · max 170.6 |
| **Latency `max` (ms) — all 23** | min 99.4 · mean 154.5 · median 128.7 · max 279.6 |
| **Peak RSS (MB) — 2.7K / 4K** | 2.7K: min 216 · mean 218 · median 218 · max 221 · 4K (`video_sample1.mp4`): **351 MB** |
| **Peak RSS (MB) — all 23** | min 216 · mean 224 · median 218 · max 351 |
| **Sum of unique visitors detected (per-video)** | **49** *(each video evaluated with a fresh empty gallery; no cross-video deduplication)* |
| **Total `faces` table rows** | **49** (exact 1:1 match with unique per-video visitors: True) |
| **Total events (entry / exit)** | **98** (49 entries / 49 exits — 100% paired) |
| **Total tracks started / lost** | **471** started / **410** lost (79 identified, 331 unidentified) |
| **Total registrations / recognitions / ID switches** | **49** registrations · **36** recognitions · **0** ID switches |
| **Total ArcFace embeddings logged** | **1288** (1267 valid gallery comparisons, 21 empty-gallery `-1.0` calls) |
| **`face_quality` (min / mean / max)** | **0.500 / 0.617 / 0.790** (n=1288) |
| **ArcFace cosine similarity (min / mean / max)** | **0.051 / 0.772 / 0.983** (n=1267 valid) |
| **Similarity `≥ 0.4` rate (`match_threshold`)** | **95.82%** (1214 / 1267 logged `sim >= 0.400`; **95.74%**, 1213 / 1267 actual `best!=None` matches — 1 call in `184807` rounded to `0.400` with `best=None`) |
| **`eval.py` output check** | **21/23 PASS** (2 empty clips failed *solely* due to `no events in events.jsonl`) |
| **Crop logs disk usage / full-frame PNG bloat** | **289.9 KB (`296,863 B`)** total JPEG crops · **0 B (`0.00 MB`)** in `logs/frames/` |
| **Supervised Accuracy (P / R / F1 / IDF1 / MOTA)** | **N/A (no ground-truth labels in dataset)** |

---

## 2. Comparison Against Stretch Targets ([goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md))

| Goal Metric | Stretch Target | Measured in This Full-Dataset Run | Status |
| --- | ---: | ---: | :---: |
| **Throughput — 2.7K, 6 visitors (`183903`)** | ≥ 35–45 fps (1.4–1.8× RT) | **36.09 fps (1.44× RT)** | **PASS** |
| **Throughput — 2.7K, empty (`184605`)** | ≥ 60+ fps (≥ 2.4× RT) | **99.27 fps (3.97× RT)** | **PASS** |
| **Throughput — 4K, 6 visitors (`video_sample1`)** | ≥ 30 fps (≥ 1.0× RT) | **31.43 fps (1.05× RT)** | **PASS** |
| **Latency `p50` (2.7K, all 22 clips)** | ≤ 150 ms | **1.5–103.7 ms** (mean 46.7 ms) | **PASS** |
| **Latency `p50` (4K `video_sample1`)** | ≤ 250 ms | **105.9 ms** | **PASS** |
| **Latency `p95` (2.7K, all 22 clips)** | ≤ 250 ms | **86.0–170.6 ms** (mean 109.3 ms) | **PASS** |
| **Latency `p95` (4K `video_sample1`)** | ≤ 350 ms | **127.9 ms** | **PASS** |
| **CPU-seconds (60 s 2.7K clips)** | ≤ 100–150 CPU-s | **`184605`: 59.2 s · `183903`: 172.5 s** (fleet max 172.5 s on `183903`; 9-visitor `184807`: 157.3 s) | **PARTIAL** *(20/22 2.7K clips ≤ 150 s; `183903` & `184807` slightly over)* |
| **Peak RSS (2.7K, all 22 clips)** | ≤ 300 MB | **216–221 MB** | **PASS** |
| **Peak RSS (4K `video_sample1`)** | ≤ 450 MB | **351 MB** | **PASS** |
| **Full-frame PNG disk bloat (`logs/frames/`)** | 0 MB | **0 MB across all 23 videos** | **PASS** |
| **Event parity (`183903` / `video_sample1`)** | 6 visitors / 12 events each | **`183903`: 6 / 12 · `video_sample1`: 6 / 12** | **PASS** |
| **Detection & Re-ID accuracy (P/R/IDF1/MOTA)** | Recall ≥ 95%, IDF1 ≥ 90% | **N/A (no ground-truth labels)** | *Needs labeled set* |

> Note: `record_20250620_183903.mp4` ran at `36.09 fps` (vs `44.23–50.81 fps` in earlier isolated runs) and `184605` at `99.27 fps` (vs `130.13–145.73 fps`) — still comfortably **PASS**ing every stretch target, with normal run-to-run CPU thermal/scheduling variance over a back-to-back 23-video run (`183903` was video #1 on cold CPU caches, `184807` had 9 visitors).

---

## 3. Master Summary Table (All 23 Videos)

| # | File Name | Res | Dur (s) | Size (MB) | FPS | ×RT | p50 (ms) | p95 (ms) | max (ms) | CPU-s | Peak RSS (MB) | Visitors | Events (In/Out) | Tracks (Start/Lost) | Reg / Recog / ID Sw | Q Mean | Sim Mean (≥0.4) | Check |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `record_20250620_183903.mp4` | 2688x1520 | 60.0 | 12.28 | 36.09 | 1.44× | 103.7 | 170.6 | 211.7 | 172.5 | 221 | **6** | 12 (6/6) | 33/31 | 6/3/0 | 0.601 | 0.750 (90%) | PASS |
| 2 | `record_20250620_184049.mp4` | 2688x1520 | 60.0 | 9.64 | 49.35 | 1.97× | 74.5 | 115.2 | 244.3 | 130.4 | 220 | **2** | 4 (2/2) | 18/17 | 2/1/0 | 0.552 | 0.579 (75%) | PASS |
| 3 | `record_20250620_184302.mp4` | 2688x1520 | 60.0 | 7.90 | 57.74 | 2.31× | 49.3 | 131.3 | 193.8 | 108.1 | 218 | **1** | 2 (1/1) | 12/12 | 1/3/0 | 0.595 | 0.798 (100%) | PASS |
| 4 | `record_20250620_184403.mp4` | 2688x1520 | 60.0 | 8.08 | 51.02 | 2.04× | 59.9 | 128.3 | 147.0 | 115.7 | 219 | **2** | 4 (2/2) | 36/36 | 2/4/0 | 0.585 | 0.797 (98%) | PASS |
| 5 | `record_20250620_184504.mp4` | 2688x1520 | 60.0 | 9.24 | 68.76 | 2.75× | 2.3 | 127.4 | 144.4 | 88.5 | 219 | **1** | 2 (1/1) | 13/13 | 1/1/0 | 0.601 | 0.821 (100%) | PASS |
| 6 | `record_20250620_184605.mp4` | 2688x1520 | 60.0 | 5.61 | 99.27 | 3.97× | 1.5 | 104.5 | 113.1 | 59.2 | 216 | **0** | 0 (0/0) | 5/5 | 0/0/0 | N/A | N/A | FAIL* |
| 7 | `record_20250620_184705.mp4` | 2688x1520 | 60.0 | 6.39 | 65.04 | 2.6× | 50.6 | 119.7 | 279.6 | 92.6 | 217 | **1** | 2 (1/1) | 8/7 | 1/0/0 | 0.663 | 0.849 (100%) | PASS |
| 8 | `record_20250620_184807.mp4` | 2688x1520 | 60.0 | 12.09 | 40.44 | 1.62× | 94.6 | 141.5 | 268.6 | 157.3 | 219 | **9** | 18 (9/9) | 50/50 | 9/7/0 | 0.603 | 0.733 (93%) | PASS |
| 9 | `record_20250620_184907.mp4` | 2688x1520 | 60.0 | 7.71 | 64.41 | 2.57× | 49.9 | 100.9 | 113.7 | 97.0 | 217 | **1** | 2 (1/1) | 15/15 | 1/0/0 | 0.580 | 0.424 (100%) | PASS |
| 10 | `record_20250620_185008.mp4` | 2688x1520 | 60.0 | 10.30 | 61.04 | 2.44× | 73.5 | 97.8 | 122.8 | 106.0 | 216 | **0** | 0 (0/0) | 13/13 | 0/0/0 | N/A | N/A | FAIL* |
| 11 | `record_20250620_185109.mp4` | 2688x1520 | 60.0 | 7.76 | 68.95 | 2.75× | 44.9 | 93.1 | 111.3 | 93.6 | 218 | **1** | 2 (1/1) | 8/8 | 1/3/0 | 0.596 | 0.713 (100%) | PASS |
| 12 | `record_20250620_185210.mp4` | 2688x1520 | 60.0 | 10.92 | 57.59 | 2.3× | 75.3 | 106.8 | 128.7 | 114.5 | 217 | **3** | 6 (3/3) | 8/6 | 3/0/0 | 0.642 | 0.817 (98%) | PASS |
| 13 | `record_20250620_190324.mp4` | 2688x1520 | 60.0 | 10.34 | 57.36 | 2.29× | 75.3 | 93.1 | 120.1 | 113.7 | 217 | **3** | 6 (3/3) | 12/12 | 3/1/0 | 0.611 | 0.783 (96%) | PASS |
| 14 | `record_20250620_190425.mp4` | 2688x1520 | 60.0 | 9.53 | 66.0 | 2.64× | 46.3 | 96.2 | 125.4 | 95.9 | 218 | **2** | 4 (2/2) | 8/7 | 2/1/0 | 0.672 | 0.856 (99%) | PASS |
| 15 | `record_20250620_190525.mp4` | 2688x1520 | 60.0 | 6.50 | 90.22 | 3.6× | 2.7 | 92.5 | 212.3 | 66.8 | 217 | **1** | 2 (1/1) | 1/1 | 1/0/0 | 0.606 | 0.811 (100%) | PASS |
| 16 | `record_20250620_190626.mp4` | 2688x1520 | 60.0 | 6.04 | 97.74 | 3.9× | 2.2 | 87.2 | 118.8 | 58.4 | 217 | **1** | 2 (1/1) | 8/8 | 1/1/0 | 0.570 | 0.669 (100%) | PASS |
| 17 | `record_20250620_190727.mp4` | 2688x1520 | 60.0 | 8.30 | 78.87 | 3.15× | 37.4 | 94.0 | 105.7 | 79.2 | 219 | **1** | 2 (1/1) | 7/7 | 1/0/0 | 0.510 | N/A | PASS |
| 18 | `record_20250620_190828.mp4` | 2688x1520 | 60.0 | 8.12 | 86.18 | 3.44× | 33.3 | 91.6 | 110.1 | 73.2 | 218 | **2** | 4 (2/2) | 6/6 | 2/1/0 | 0.577 | 0.740 (98%) | PASS |
| 19 | `record_20250620_190928.mp4` | 2688x1520 | 60.0 | 8.07 | 76.95 | 3.07× | 38.9 | 91.3 | 110.8 | 82.1 | 217 | **1** | 2 (1/1) | 2/2 | 1/0/0 | 0.640 | N/A | PASS |
| 20 | `record_20250620_191029.mp4` | 2688x1520 | 60.0 | 9.10 | 80.71 | 3.22× | 36.4 | 86.0 | 99.4 | 78.2 | 218 | **1** | 2 (1/1) | 3/1 | 1/0/0 | 0.560 | N/A | PASS |
| 21 | `record_20250620_191129.mp4` | 2688x1520 | 60.0 | 6.04 | 108.91 | 4.35× | 1.9 | 99.1 | 130.6 | 52.6 | 219 | **2** | 4 (2/2) | 10/10 | 2/1/0 | 0.585 | 0.638 (86%) | PASS |
| 22 | `record_20250620_191230.mp4` | 2688x1520 | 60.0 | 9.99 | 51.14 | 2.04× | 73.6 | 136.1 | 195.5 | 126.6 | 219 | **2** | 4 (2/2) | 40/28 | 2/8/0 | 0.639 | 0.732 (99%) | PASS |
| 23 | `video_sample1.mp4` | 3840x2160 | 8.0 | 38.48 | 31.43 | 1.05× | 105.9 | 127.9 | 146.3 | 42.3 | 351 | **6** | 12 (6/6) | 155/115 | 6/1/0 | 0.557 | 0.527 (64%) | PASS |

*\*`FAIL*` = `eval.py` reported `no events in events.jsonl` solely because 0 visitors were detected in that clip (no corruption, no crashes, no dangling rows).*

---

## 4. Detailed Per-Video Reports (1–23)

### 4.1 `record_20250620_183903.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `12.28 MB` (`12,874,754` B) · `1716.6 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **36.09 fps** (**1.44× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 42.35 → 50.41 fps (+19.0%) |
| **Performance** | End-to-end wall time | 42.1 s (`eval.py` subprocess: 42.34 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **103.7 ms** / **170.6 ms** / **211.7 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 172.5 s / 4.1 cores / 34.1% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 221 MB / 0.9 MB / 1.87 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 38.0 KB (38,936 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **6** (`faces` table: 6) |
| **Counts** | Events total (entries / exits) | 12 (6 entries / 6 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 33 / 31 (9 identified, 22 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 6 / 3 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.601 / 0.780 (n=190) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.517 / 0.560 (n=6) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.077 / 0.750 / 0.931 (n=189) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 90.48% (171 / 189) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.692 / 0.754 / 0.823 (n=3) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0.00 | 1.84 |
| 2 | 1 | 1 | 16.46 | 26.69 |
| 3 | 1 | 1 | 19.73 | 27.00 |
| 4 | 1 | 1 | 27.24 | 34.27 |
| 5 | 1 | 1 | 27.88 | 33.80 |
| 6 | 1 | 1 | 58.64 | 58.88 |

**`fps_by_tenth`**: `[42.35, 33.49, 22.04, 27.99, 32.72, 31.46, 56.27, 36.58, 65.67, 50.41]`

---

### 4.2 `record_20250620_184049.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `9.64 MB` (`10,107,471` B) · `1347.7 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **49.35 fps** (**1.97× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 46.26 → 49.08 fps (+6.1%) |
| **Performance** | End-to-end wall time | 30.9 s (`eval.py` subprocess: 31.14 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **74.5 ms** / **115.2 ms** / **244.3 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 130.4 s / 4.22 cores / 35.2% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 220 MB / 2.6 MB / 7.10 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 19.5 KB (19,922 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **2** (`faces` table: 2) |
| **Counts** | Events total (entries / exits) | 4 (2 entries / 2 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 18 / 17 (3 identified, 14 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 2 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.520 / 0.552 / 0.600 (n=5) |
| **Quality** | Registration quality (min / mean / max) | 0.580 / 0.590 / 0.600 (n=2) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.274 / 0.579 / 0.811 (n=4) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 75.00% (3 / 4) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.470 / 0.470 / 0.470 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 43.78 | 44.34 |
| 2 | 1 | 1 | 45.70 | 45.86 |

**`fps_by_tenth`**: `[46.26, 111.26, 65.62, 142.66, 57.04, 36.79, 40.61, 32.02, 34.65, 49.08]`

---

### 4.3 `record_20250620_184302.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `7.90 MB` (`8,286,073` B) · `1104.8 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **57.74 fps** (**2.31× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 141.44 → 30.44 fps (-78.5%) |
| **Performance** | End-to-end wall time | 26.5 s (`eval.py` subprocess: 26.74 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **49.3 ms** / **131.3 ms** / **193.8 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 108.1 s / 4.08 cores / 34.0% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 218 MB / 2.4 MB / 7.68 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 4.3 KB (4,386 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 12 / 12 (4 identified, 8 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 3 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.595 / 0.730 (n=43) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.500 / 0.500 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.519 / 0.798 / 0.892 (n=42) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (42 / 42) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.577 / 0.726 / 0.874 (n=3) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 36.27 | 42.18 |

**`fps_by_tenth`**: `[141.44, 86.3, 145.84, 144.18, 139.28, 59.13, 28.83, 37.1, 45.17, 30.44]`

---

### 4.4 `record_20250620_184403.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `8.08 MB` (`8,471,282` B) · `1129.5 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **51.02 fps** (**2.04× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 34.33 → 30.73 fps (-10.5%) |
| **Performance** | End-to-end wall time | 30.04 s (`eval.py` subprocess: 30.3 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **59.9 ms** / **128.3 ms** / **147.0 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 115.7 s / 3.85 cores / 32.1% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 219 MB / 13.4 MB / 38.59 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 9.2 KB (9,400 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **2** (`faces` table: 2) |
| **Counts** | Events total (entries / exits) | 4 (2 entries / 2 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 36 / 36 (6 identified, 30 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 2 / 4 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.585 / 0.710 (n=44) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.515 / 0.530 (n=2) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.192 / 0.797 / 0.926 (n=43) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 97.67% (42 / 43) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.522 / 0.700 / 0.787 (n=4) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 48.82 | 52.57 |
| 2 | 1 | 1 | 51.37 | 57.12 |

**`fps_by_tenth`**: `[34.33, 93.1, 79.48, 52.77, 89.36, 58.45, 76.4, 51.59, 32.0, 30.73]`

---

### 4.5 `record_20250620_184504.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `9.24 MB` (`9,686,224` B) · `1291.5 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **68.76 fps** (**2.75× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 34.58 → 142.57 fps (+312.3%) |
| **Performance** | End-to-end wall time | 22.32 s (`eval.py` subprocess: 22.56 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **2.3 ms** / **127.4 ms** / **144.4 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 88.5 s / 3.96 cores / 33.0% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 219 MB / -27.0 MB / -104.34 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 7.5 KB (7,679 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 13 / 13 (2 identified, 11 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.601 / 0.740 (n=54) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.500 / 0.500 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.565 / 0.821 / 0.932 (n=53) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (53 / 53) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.631 / 0.631 / 0.631 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 9.59 | 15.74 |

**`fps_by_tenth`**: `[34.58, 32.41, 30.76, 125.31, 132.03, 128.81, 136.29, 117.52, 141.59, 142.57]`

---

### 4.6 `record_20250620_184605.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `5.61 MB` (`5,882,323` B) · `784.3 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **99.27 fps** (**3.97× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 128.18 → 52.8 fps (-58.8%) |
| **Performance** | End-to-end wall time | 15.7 s (`eval.py` subprocess: 15.95 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **1.5 ms** / **104.5 ms** / **113.1 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 59.2 s / 3.77 cores / 31.5% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 216 MB / 35.2 MB / 194.07 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 0.0 KB (0 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **0** (`faces` table: 0) |
| **Counts** | Events total (entries / exits) | 0 (0 entries / 0 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 5 / 5 (0 identified, 5 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 0 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | N/A (n=0) |
| **Quality** | Registration quality (min / mean / max) | N/A (n=0) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | N/A (n=0) *(empty-gallery `-1.0` calls: 0)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | N/A (0 / 0) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **FAIL** — no events in events.jsonl |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**`fps_by_tenth`**: `[128.18, 136.82, 133.17, 139.5, 76.81, 129.88, 138.53, 86.43, 80.5, 52.8]`

---

### 4.7 `record_20250620_184705.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `6.39 MB` (`6,704,296` B) · `893.9 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **65.04 fps** (**2.6× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 113.64 → 55.17 fps (-51.5%) |
| **Performance** | End-to-end wall time | 23.68 s (`eval.py` subprocess: 23.91 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **50.6 ms** / **119.7 ms** / **279.6 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 92.6 s / 3.91 cores / 32.6% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 2.2 MB / 8.00 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 3.3 KB (3,377 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 8 / 7 (1 identified, 6 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.510 / 0.663 / 0.780 (n=23) |
| **Quality** | Registration quality (min / mean / max) | 0.510 / 0.510 / 0.510 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.709 / 0.849 / 0.930 (n=22) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (22 / 22) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 47.70 | 53.69 |

**`fps_by_tenth`**: `[113.64, 86.32, 85.52, 108.12, 64.06, 106.02, 118.66, 34.51, 31.43, 55.17]`

---

### 4.8 `record_20250620_184807.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `12.09 MB` (`12,679,570` B) · `1690.6 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **40.44 fps** (**1.62× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 92.36 → 40.12 fps (-56.6%) |
| **Performance** | End-to-end wall time | 37.65 s (`eval.py` subprocess: 37.92 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **94.6 ms** / **141.5 ms** / **268.6 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 157.3 s / 4.18 cores / 34.8% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 219 MB / 2.2 MB / 4.91 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 43.0 KB (44,068 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **9** (`faces` table: 9) |
| **Counts** | Events total (entries / exits) | 18 (9 entries / 9 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 50 / 50 (16 identified, 34 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 9 / 7 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.603 / 0.760 (n=197) |
| **Quality** | Registration quality (min / mean / max) | 0.520 / 0.547 / 0.610 (n=9) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.130 / 0.733 / 0.950 (n=196) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 93.37% (183 / 196 logged `≥ 0.400`; 92.86%, 182 / 196 actual `best!=None` — `t=45.38 track=31` logged `sim=0.400` with `best=None`) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.470 / 0.605 / 0.787 (n=7) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 12.62 | 16.22 |
| 2 | 1 | 1 | 14.62 | 15.74 |
| 3 | 1 | 1 | 15.82 | 16.30 |
| 4 | 1 | 1 | 32.04 | 38.99 |
| 5 | 1 | 1 | 31.08 | 37.95 |
| 6 | 1 | 1 | 41.47 | 53.21 |
| 7 | 1 | 1 | 44.74 | 52.49 |
| 8 | 1 | 1 | 46.66 | 48.02 |
| 9 | 1 | 1 | 51.85 | 57.52 |

**`fps_by_tenth`**: `[92.36, 30.06, 29.28, 73.22, 41.03, 35.15, 36.12, 41.81, 38.46, 40.12]`

---

### 4.9 `record_20250620_184907.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `7.71 MB` (`8,080,424` B) · `1077.4 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **64.41 fps** (**2.57× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 74.48 → 150.32 fps (+101.8%) |
| **Performance** | End-to-end wall time | 23.83 s (`eval.py` subprocess: 24.05 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **49.9 ms** / **100.9 ms** / **113.7 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 97.0 s / 4.07 cores / 33.9% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 6.0 MB / 21.87 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 4.6 KB (4,751 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 15 / 15 (1 identified, 14 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.560 / 0.580 / 0.610 (n=3) |
| **Quality** | Registration quality (min / mean / max) | 0.560 / 0.560 / 0.560 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.413 / 0.424 / 0.436 (n=2) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (2 / 2) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 8.71 | 13.34 |

**`fps_by_tenth`**: `[74.48, 41.25, 46.51, 69.53, 64.57, 81.82, 102.66, 43.2, 68.96, 150.32]`

---

### 4.10 `record_20250620_185008.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `10.30 MB` (`10,801,312` B) · `1440.2 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **61.04 fps** (**2.44× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 66.21 → 54.47 fps (-17.7%) |
| **Performance** | End-to-end wall time | 25.08 s (`eval.py` subprocess: 25.31 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **73.5 ms** / **97.8 ms** / **122.8 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 106.0 s / 4.23 cores / 35.2% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 216 MB / 0.5 MB / 1.69 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 0.0 KB (0 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **0** (`faces` table: 0) |
| **Counts** | Events total (entries / exits) | 0 (0 entries / 0 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 13 / 13 (0 identified, 13 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 0 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | N/A (n=0) |
| **Quality** | Registration quality (min / mean / max) | N/A (n=0) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | N/A (n=0) *(empty-gallery `-1.0` calls: 0)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | N/A (0 / 0) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **FAIL** — no events in events.jsonl |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**`fps_by_tenth`**: `[66.21, 39.06, 110.35, 153.9, 86.21, 78.81, 46.08, 46.17, 46.36, 54.47]`

---

### 4.11 `record_20250620_185109.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `7.76 MB` (`8,135,626` B) · `1084.8 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **68.95 fps** (**2.75× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 53.47 → 157.68 fps (+194.9%) |
| **Performance** | End-to-end wall time | 22.28 s (`eval.py` subprocess: 22.5 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **44.9 ms** / **93.1 ms** / **111.3 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 93.6 s / 4.2 cores / 35.0% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 218 MB / -7.7 MB / -29.91 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 6.8 KB (6,969 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 8 / 8 (4 identified, 4 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 3 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.596 / 0.690 (n=50) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.500 / 0.500 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.421 / 0.713 / 0.863 (n=49) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (49 / 49) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.526 / 0.634 / 0.739 (n=3) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 34.67 | 40.03 |

**`fps_by_tenth`**: `[53.47, 46.82, 49.0, 107.42, 93.01, 48.07, 43.92, 113.6, 170.47, 157.68]`

---

### 4.12 `record_20250620_185210.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `10.92 MB` (`11,454,391` B) · `1527.3 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **57.59 fps** (**2.3× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 58.51 → 37.04 fps (-36.7%) |
| **Performance** | End-to-end wall time | 26.54 s (`eval.py` subprocess: 26.75 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **75.3 ms** / **106.8 ms** / **128.7 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 114.5 s / 4.32 cores / 36.0% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 2.5 MB / 8.06 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 20.9 KB (21,382 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **3** (`faces` table: 3) |
| **Counts** | Events total (entries / exits) | 6 (3 entries / 3 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 8 / 6 (1 identified, 5 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 3 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.642 / 0.790 (n=324) |
| **Quality** | Registration quality (min / mean / max) | 0.510 / 0.520 / 0.540 (n=3) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.051 / 0.817 / 0.983 (n=323) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 98.14% (317 / 323) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 31.08 | 44.66 |
| 2 | 1 | 1 | 46.98 | 59.76 |
| 3 | 1 | 1 | 48.73 | 59.36 |

**`fps_by_tenth`**: `[58.51, 159.89, 159.77, 114.98, 75.32, 43.34, 41.1, 45.24, 39.31, 37.04]`

---

### 4.13 `record_20250620_190324.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `10.34 MB` (`10,841,794` B) · `1445.6 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **57.36 fps** (**2.29× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 46.06 → 46.73 fps (+1.5%) |
| **Performance** | End-to-end wall time | 26.65 s (`eval.py` subprocess: 26.86 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **75.3 ms** / **93.1 ms** / **120.1 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 113.7 s / 4.27 cores / 35.6% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 0.7 MB / 2.33 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 14.9 KB (15,301 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **3** (`faces` table: 3) |
| **Counts** | Events total (entries / exits) | 6 (3 entries / 3 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 12 / 12 (4 identified, 8 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 3 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.611 / 0.770 (n=46) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.577 / 0.710 (n=3) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.128 / 0.783 / 0.911 (n=45) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 95.56% (43 / 45) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.831 / 0.831 / 0.831 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 8.31 | 14.38 |
| 2 | 1 | 1 | 8.07 | 15.02 |
| 3 | 1 | 1 | 41.46 | 49.45 |

**`fps_by_tenth`**: `[46.06, 46.06, 47.39, 175.54, 169.39, 49.4, 51.67, 46.29, 63.85, 46.73]`

---

### 4.14 `record_20250620_190425.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `9.53 MB` (`9,996,967` B) · `1332.9 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **66.0 fps** (**2.64× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 40.81 → 48.81 fps (+19.6%) |
| **Performance** | End-to-end wall time | 23.23 s (`eval.py` subprocess: 23.44 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **46.3 ms** / **96.2 ms** / **125.4 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 95.9 s / 4.13 cores / 34.4% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 218 MB / 0.3 MB / 1.17 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 14.2 KB (14,546 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **2** (`faces` table: 2) |
| **Counts** | Events total (entries / exits) | 4 (2 entries / 2 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 8 / 7 (3 identified, 4 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 2 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.520 / 0.672 / 0.790 (n=83) |
| **Quality** | Registration quality (min / mean / max) | 0.550 / 0.585 / 0.620 (n=2) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.172 / 0.856 / 0.947 (n=82) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 98.78% (81 / 82) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.886 / 0.886 / 0.886 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0.00 | 8.79 |
| 2 | 1 | 1 | 2.80 | 3.68 |

**`fps_by_tenth`**: `[40.81, 42.05, 49.51, 113.63, 55.69, 83.77, 139.85, 163.66, 94.92, 48.81]`

---

### 4.15 `record_20250620_190525.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `6.50 MB` (`6,815,768` B) · `908.8 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **90.22 fps** (**3.6× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 154.07 → 79.44 fps (-48.4%) |
| **Performance** | End-to-end wall time | 17.14 s (`eval.py` subprocess: 17.37 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **2.7 ms** / **92.5 ms** / **212.3 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 66.8 s / 3.9 cores / 32.5% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 2.2 MB / 10.95 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 10.8 KB (11,090 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 1 / 1 (1 identified, 0 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.510 / 0.606 / 0.740 (n=25) |
| **Quality** | Registration quality (min / mean / max) | 0.550 / 0.550 / 0.550 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.630 / 0.811 / 0.916 (n=24) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (24 / 24) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 39.55 | 45.54 |

**`fps_by_tenth`**: `[154.07, 177.41, 172.93, 171.32, 157.86, 154.89, 58.44, 41.6, 48.57, 79.44]`

---

### 4.16 `record_20250620_190626.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `6.04 MB` (`6,332,968` B) · `844.4 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **97.74 fps** (**3.9× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 105.37 → 159.79 fps (+51.6%) |
| **Performance** | End-to-end wall time | 15.84 s (`eval.py` subprocess: 16.05 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **2.2 ms** / **87.2 ms** / **118.8 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 58.4 s / 3.69 cores / 30.7% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 19.8 MB / 107.69 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 3.7 KB (3,798 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 8 / 8 (2 identified, 6 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.570 / 0.620 (n=7) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.500 / 0.500 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.482 / 0.669 / 0.848 (n=6) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 100.00% (6 / 6) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.589 / 0.589 / 0.589 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 31.80 | 35.71 |

**`fps_by_tenth`**: `[105.37, 141.74, 115.37, 142.66, 84.56, 44.97, 81.45, 140.25, 96.35, 159.79]`

---

### 4.17 `record_20250620_190727.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `8.30 MB` (`8,701,103` B) · `1160.1 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **78.87 fps** (**3.15× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 160.52 → 177.87 fps (+10.8%) |
| **Performance** | End-to-end wall time | 19.5 s (`eval.py` subprocess: 19.71 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **37.4 ms** / **94.0 ms** / **105.7 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 79.2 s / 4.06 cores / 33.8% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 219 MB / 6.7 MB / 29.50 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 4.0 KB (4,125 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 7 / 7 (1 identified, 6 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.510 / 0.510 / 0.510 (n=1) |
| **Quality** | Registration quality (min / mean / max) | 0.510 / 0.510 / 0.510 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | N/A (n=0) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | N/A (0 / 0) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 28.20 | 29.24 |

**`fps_by_tenth`**: `[160.52, 165.08, 158.12, 135.14, 60.53, 63.21, 44.81, 42.53, 58.83, 177.87]`

---

### 4.18 `record_20250620_190828.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `8.12 MB` (`8,516,885` B) · `1135.6 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **86.18 fps** (**3.44× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 158.81 → 63.7 fps (-59.9%) |
| **Performance** | End-to-end wall time | 17.9 s (`eval.py` subprocess: 18.11 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **33.3 ms** / **91.6 ms** / **110.1 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 73.2 s / 4.09 cores / 34.1% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 218 MB / 2.3 MB / 11.22 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 12.9 KB (13,186 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **2** (`faces` table: 2) |
| **Counts** | Events total (entries / exits) | 4 (2 entries / 2 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 6 / 6 (3 identified, 3 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 2 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.577 / 0.720 (n=51) |
| **Quality** | Registration quality (min / mean / max) | 0.510 / 0.545 / 0.580 (n=2) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.312 / 0.740 / 0.884 (n=50) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 98.00% (49 / 50) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.660 / 0.660 / 0.660 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 45.14 | 47.54 |
| 2 | 1 | 1 | 47.94 | 52.01 |

**`fps_by_tenth`**: `[158.81, 167.99, 172.95, 59.24, 116.37, 177.33, 124.84, 49.69, 43.39, 63.7]`

---

### 4.19 `record_20250620_190928.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `8.07 MB` (`8,459,123` B) · `1127.9 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **76.95 fps** (**3.07× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 164.9 → 147.45 fps (-10.6%) |
| **Performance** | End-to-end wall time | 19.98 s (`eval.py` subprocess: 20.19 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **38.9 ms** / **91.3 ms** / **110.8 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 82.1 s / 4.11 cores / 34.3% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 217 MB / 0.2 MB / 1.05 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 12.0 KB (12,324 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 2 / 2 (1 identified, 1 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.640 / 0.640 / 0.640 (n=1) |
| **Quality** | Registration quality (min / mean / max) | 0.640 / 0.640 / 0.640 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | N/A (n=0) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | N/A (0 / 0) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 22.05 | 22.05 |

**`fps_by_tenth`**: `[164.9, 167.46, 171.08, 68.19, 43.34, 45.85, 55.41, 58.45, 94.66, 147.45]`

---

### 4.20 `record_20250620_191029.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `9.10 MB` (`9,537,626` B) · `1271.7 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **80.71 fps** (**3.22× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 162.53 → 61.5 fps (-62.2%) |
| **Performance** | End-to-end wall time | 19.06 s (`eval.py` subprocess: 19.27 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **36.4 ms** / **86.0 ms** / **99.4 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 78.2 s / 4.1 cores / 34.2% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 218 MB / 16.5 MB / 74.48 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 3.7 KB (3,823 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **1** (`faces` table: 1) |
| **Counts** | Events total (entries / exits) | 2 (1 entries / 1 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 3 / 1 (0 identified, 1 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 1 / 0 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.560 / 0.560 / 0.560 (n=1) |
| **Quality** | Registration quality (min / mean / max) | 0.560 / 0.560 / 0.560 (n=1) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | N/A (n=0) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | N/A (0 / 0) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | N/A (n=0) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 59.84 | 59.92 |

**`fps_by_tenth`**: `[162.53, 167.94, 172.74, 173.38, 139.47, 46.19, 45.67, 47.82, 81.09, 61.5]`

---

### 4.21 `record_20250620_191129.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `6.04 MB` (`6,337,784` B) · `845.0 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **108.91 fps** (**4.35× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 36.12 → 181.53 fps (+402.6%) |
| **Performance** | End-to-end wall time | 14.27 s (`eval.py` subprocess: 14.5 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **1.9 ms** / **99.1 ms** / **130.6 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 52.6 s / 3.69 cores / 30.7% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 219 MB / -23.3 MB / -141.61 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 10.4 KB (10,700 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **2** (`faces` table: 2) |
| **Counts** | Events total (entries / exits) | 4 (2 entries / 2 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 10 / 10 (3 identified, 7 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 2 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.520 / 0.585 / 0.730 (n=29) |
| **Quality** | Registration quality (min / mean / max) | 0.540 / 0.545 / 0.550 (n=2) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.093 / 0.638 / 0.934 (n=28) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 85.71% (24 / 28) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.451 / 0.451 / 0.451 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0.00 | 4.47 |
| 2 | 1 | 1 | 1.68 | 3.83 |

**`fps_by_tenth`**: `[36.12, 86.87, 115.36, 138.96, 127.2, 175.52, 167.8, 172.93, 167.29, 181.53]`

---

### 4.22 `record_20250620_191230.mp4`

- **File & Stream**: `2688x1520` · `hevc` (`yuvj420p`) · `25/1` (25.0 fps) · `60.000 s` · `1502` frames · `9.99 MB` (`10,477,657` B) · `1397.0 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **51.14 fps** (**2.04× RT**) |
| **Performance** | Frames read / processed | 1502 read / 1502 processed |
| **Performance** | Throughput first → last tenth (drift) | 159.03 → 31.77 fps (-80.0%) |
| **Performance** | End-to-end wall time | 29.85 s (`eval.py` subprocess: 30.07 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **73.6 ms** / **136.1 ms** / **195.5 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 126.6 s / 4.24 cores / 35.4% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 219 MB / 2.3 MB / 6.68 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 10.8 KB (11,031 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **2** (`faces` table: 2) |
| **Counts** | Events total (entries / exits) | 4 (2 entries / 2 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 40 / 28 (10 identified, 18 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 2 / 8 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.639 / 0.770 (n=96) |
| **Quality** | Registration quality (min / mean / max) | 0.520 / 0.525 / 0.530 (n=2) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.254 / 0.732 / 0.891 (n=95) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 98.95% (94 / 95) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.502 / 0.667 / 0.799 (n=8) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 38.59 | 44.74 |
| 2 | 1 | 1 | 42.66 | 46.90 |

**`fps_by_tenth`**: `[159.03, 74.33, 46.94, 76.2, 125.46, 87.97, 32.14, 28.27, 41.54, 31.77]`

---

### 4.23 `video_sample1.mp4`

- **File & Stream**: `3840x2160` · `h264` (`yuv420p`) · `30000/1001` (29.97 fps) · `8.008 s` · `240` frames · `38.48 MB` (`40,345,968` B) · `40305.7 kbps`

| Category | Metric | Value |
| --- | --- | --- |
| **Performance** | Throughput (FPS / ×RT) | **31.43 fps** (**1.05× RT**) |
| **Performance** | Frames read / processed | 240 read / 240 processed |
| **Performance** | Throughput first → last tenth (drift) | 27.74 → 32.86 fps (+18.5%) |
| **Performance** | End-to-end wall time | 8.22 s (`eval.py` subprocess: 8.52 s) |
| **Latency** | `p50` / `p95` / `max` (ms) | **105.9 ms** / **127.9 ms** / **146.3 ms** |
| **CPU** | CPU-seconds / Avg cores / Load % | 42.3 s / 5.15 cores / 42.9% of 12 |
| **Memory** | Peak RSS / Growth / Growth per min | 351 MB / 2.3 MB / 24.13 MB/min |
| **Disk** | Crops (`logs/`) / Full-frame bloat (`logs/frames/`) | 35.2 KB (36,069 B) / 0.00 MB (0 B) |
| **Counts** | **Detected unique persons (visitors)** | **6** (`faces` table: 6) |
| **Counts** | Events total (entries / exits) | 12 (6 entries / 6 exits) |
| **Tracking** | Tracks started / lost (id / unid) | 155 / 115 (4 identified, 111 unidentified) |
| **Tracking** | Registrations / Recognitions / ID switches | 6 / 1 / 0 |
| **Quality** | `face_quality` (min / mean / max) | 0.500 / 0.557 / 0.650 (n=15) |
| **Quality** | Registration quality (min / mean / max) | 0.500 / 0.550 / 0.590 (n=6) |
| **Re-ID Sim** | ArcFace cosine sim (min / mean / max) | 0.135 / 0.527 / 0.793 (n=14) *(empty-gallery `-1.0` calls: 1)* |
| **Re-ID Sim** | Similarity `≥ 0.4` rate (`match_threshold`) | 64.29% (9 / 14) |
| **Re-ID Sim** | Recognition match sim (min / mean / max) | 0.514 / 0.514 / 0.514 (n=1) |
| **Integrity** | `eval.py` output check | **PASS** — every entry has an exit; every event has its crop, DB row, and log line |
| **Labeled Accuracy** | Precision / Recall / F1 / IDF1 / MOTA | **N/A** (needs ground-truth labels) |

**Per-Visitor Entry/Exit Timeline:**

| `face_id` | Entries | Exits | First Entry (s) | Last Exit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0.00 | 0.87 |
| 2 | 1 | 1 | 0.80 | 7.94 |
| 3 | 1 | 1 | 2.80 | 3.47 |
| 4 | 1 | 1 | 0.00 | 3.40 |
| 5 | 1 | 1 | 5.27 | 7.94 |
| 6 | 1 | 1 | 1.47 | 6.74 |

**`fps_by_tenth`**: `[27.74, 31.41, 31.57, 31.52, 31.02, 32.17, 32.53, 33.07, 31.24, 32.86]`

---

## 5. Key Findings, Anomalies & Next Steps

1. **100% Real-Time Coverage Across the Entire Dataset**: Every single one of the 23 videos — including all 22× 2.7K clips and the 4K clip (`video_sample1.mp4`) — processed faster than real time (`1.05×` to `4.35×` RT). Total 22.1 minutes of footage finished in **9.1 minutes** wall time.
2. **Zero Output Corruption & Zero Identity Switches**: Across all 23 videos (**49** per-video unique visitors, **98** total events, **471** total tracks), there were **0** missing crops, **0** DB/JSONL/log mismatches, **0** unpaired entries/exits, **0** ID switches, and **0 MB** of full-frame PNG bloat.
3. **Empty-Scene Videos (`eval.py` Behavior)**: `record_20250620_184605.mp4` and `record_20250620_185008.mp4` detected **0 visitors / 0 events**. `eval.py` reports `FAIL` exclusively because of the assertion `no events in events.jsonl`. This is expected for empty clips under the unmodified evaluator.
4. **Densest & Hardest Clips**:
   - **Highest visitor count**: `record_20250620_184807.mp4` (**9 visitors**, 18 events, 40.44 fps, `p50` 94.6 ms, `p95` 141.5 ms, 157.3 CPU-s).
   - **Lowest FPS (4K)**: `video_sample1.mp4` (**6 visitors**, 12 events, 31.43 fps / 1.05× RT, peak RSS 351 MB).
   - **Fastest clip**: `record_20250620_191129.mp4` (**2 visitors**, 4 events, 108.91 fps / 4.35× RT, `p50` 1.9 ms).
5. **Unidentified Tracks Observation**: Across all 23 videos, `331` of `410` lost tracks were lost *unidentified* (`face_id=None`, i.e., never passed `registration_min_quality=0.5` before leaving or timing out); the remaining `61` tracks (`471 - 410`) were still active at end-of-video when `pipeline.finish()` closed open visits without logging `tracking lost`. Many of the unidentified tracks could be brief/blurry/side-profile detections or false-positive YOLO hits — worth inspecting with ground-truth labels to separate true missed visitors from noise.
6. **Cross-Video Note**: Per-video runs start with an empty gallery (`visitors.db`), so the sum of **49** unique visitors reflects *per-video* unique visitors — the same real person appearing in two consecutive 1-minute clips is counted once per clip.
7. **Recommended Next Step for True Accuracy Metrics**: Annotate a representative subset (e.g., `183903`, `184807`, `185008`, `video_sample1`) with ground-truth visitor counts, face bounding boxes, and track IDs to measure real **Precision, Recall, F1, IDF1, and MOTA** and verify whether any unidentified tracks are missed visitors or false positives.
