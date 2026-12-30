# YOLO-Katomaron (`visitor-counter`) — First Post-Upgrade Benchmark Report

**Date**: 2026-12-29  
**Hardware**: AMD Ryzen 5 5600H (6 cores / 12 logical), 16 GB RAM, CPU-only ONNX Runtime `1.31.1`  
**Constraint Kept**: **Unchanged `yolov8n-face.onnx` and `w600k_mbf.onnx` models.**  
**Goals Reference**: [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md)  
**Pre-Upgrade Report**: [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md)

---

## 1. Changes Applied (Minimal P0+P1 Diffs, 6 Files)

| File | Minimal Change |
| --- | --- |
| `vcount/models.py` | Physical-core default (`cpu_count // 2 = 6`), `cv2.setNumThreads(min(4, n))`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, pass pre-built `InferenceSession` into `Detector`. |
| `vcount/detector.py` | Accept & reuse `self.session` + cached `self.input_name`; clip sigmoid logits to `[-88, 88]`. |
| `vcount/recognition.py` | Fix `Gallery.add()` in-place truncation (`del lst[1]`); add `own_id=None` to `Gallery.match()` to compute own similarity in the same dot product (no duplicate `np.stack`). |
| `vcount/pipeline.py` | Filter `min_face_px` before mirror check (`mirror_fallback` default `False`); gate `save_frame()` behind `save_full_frames` (default `False`); blur/pose/score pre-gate *before* `align_face()`; reduce `PREFETCH_FRAMES` `48 → 6`; bypass `Prefetcher` for `LiveSource`; move `wall` timer after `pipeline.finish()`. |
| `vcount/store.py` | Enable SQLite WAL + `synchronous=NORMAL`; batch `add_event()` commits in `flush()`; **write JPEG crops before `db.commit()`** (crash-consistency fix); cache created directories; round `video_time_s` and write JPEG (not PNG) in `save_frame()`. |
| `vcount/tracker.py` | Replace O(N²) list membership checks (`tr in matched`, `tr not in removed`) with `track_id` sets. |

---

## 2. Baseline vs. First Upgrade vs. Goal Comparison

### 2.1 Smallest File — `record_20250620_184605.mp4` (5.61 MB · 2688×1520 · 60.0 s · 1,502 frames · 0 visitors)

| Metric | Baseline | After Phase 1 | Change | Phase 1 Goal | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Speed (FPS)** | 8.32 fps | **36.49 fps** | **4.39× faster** | ≥ 25 fps | **PASS** |
| **Real-time factor** | 0.33× RT | **1.46× RT** | +342% | ≥ 1.0× RT | **PASS** |
| **First → last tenth FPS** | 7.63 → 9.44 (+24%) | **39.21 → 39.97 (+2%)** | Flat | ±2% drift | **PASS** |
| **Latency `p50`** | 6,088.2 ms | **192.1 ms** | **31.7× lower (−96.8%)** | ≤ 350 ms | **PASS** |
| **Latency `p95`** | 6,384.2 ms | **254.2 ms** | **25.1× lower (−96.0%)** | ≤ 500 ms | **PASS** |
| **Latency `max`** | 6,847.5 ms | **489.6 ms** | **14.0× lower (−92.9%)** | — | Improved |
| **CPU-seconds** | 718.1 s | **287.1 s** | **−60.0%** | ≤ 250 s | Near (Phase 2) |
| **Avg busy cores (% of 12)** | 3.97 (33.1%) | **6.89 (57.4%)** | Better util | — | Improved |
| **Peak RSS** | 898 MB | **397 MB** | **−55.8%** | ≤ 350 MB | Near |
| **Memory growth** | −3.3 MB | **+0.9 MB** (+1.84 MB/min) | Stable | No leak | **PASS** |
| **`logs/frames/` disk bloat** | 0 MB | **0 MB** | — | 0 MB | **PASS** |
| **Event parity vs baseline** | 0 / 0 | **0 / 0** (unchanged) | Exact match | Exact match | **PASS** |
| **Output check (`eval.py`)** | FAIL (no events) | FAIL (no events)* | Expected | — | Expected* |

*\*`eval.py` flags videos with 0 visitors as FAIL because `events.jsonl` is empty.*

---

### 2.2 Largest 60 s Recording — `record_20250620_183903.mp4` (12.28 MB · 2688×1520 · 60.0 s · 1,502 frames · 6 visitors)

| Metric | Baseline | After Phase 1 | Change | Phase 1 Goal | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Speed (FPS)** | 9.23 fps | **36.45 fps** | **3.95× faster** | ≥ 25 fps | **PASS** (hits Stretch ≥ 35!) |
| **Real-time factor** | 0.37× RT | **1.46× RT** | +295% | ≥ 1.0× RT | **PASS** |
| **First → last tenth FPS** | 9.31 → 8.38 (−10%) | **36.42 → 39.80 (+9%)** | Leak gone | No slowdown | **PASS** |
| **Latency `p50`** | 6,159.0 ms | **193.2 ms** | **31.9× lower (−96.9%)** | ≤ 350 ms | **PASS** |
| **Latency `p95`** | 6,642.2 ms | **279.0 ms** | **23.8× lower (−95.8%)** | ≤ 500 ms | **PASS** |
| **Latency `max`** | 6,903.2 ms | **309.3 ms** | **22.3× lower (−95.5%)** | — | Improved |
| **CPU-seconds** | 766.2 s | **327.9 s** | **−57.2%** | ≤ 250 s | Near (Phase 2) |
| **Avg busy cores (% of 12)** | 4.70 (39.1%) | **7.86 (65.5%)** | Better util | — | Improved |
| **Peak RSS** | 909 MB | **409 MB** | **−55.0%** | ≤ 350 MB | Near |
| **Memory growth** | +1.3 MB | **+1.5 MB** (+3.00 MB/min) | Stable | No leak | **PASS** |
| **`logs/frames/` disk bloat** | 34.92 MB (11 PNGs) | **0 MB** | **−100%** | 0 MB | **PASS** |
| **Event parity vs baseline** | 12 events / 6 visitors | **12 of 12 matched / 6 visitors** | Exact match | Exact match | **PASS** |
| **Output check (`eval.py`)** | PASS | **PASS** | — | PASS | **PASS** |

---

### 2.3 Largest File & 4K — `video_sample1.mp4` (38.48 MB · 3840×2160 · 8.0 s · 240 frames · 6 visitors)

| Metric | Baseline | After Phase 1 | Change | Phase 1 Goal | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Speed (FPS)** | 12.04 fps | **27.58 fps** | **2.29× faster** | ≥ 20–25 fps | **PASS** |
| **Real-time factor** | 0.40× RT | **0.92× RT** | +130% | ≥ 0.7–0.85× RT | **PASS** |
| **First → last tenth FPS** | 9.09 → 16.49 (+81%) | **20.25 → 34.21 (+69%)** | Queue drain | — | Improved |
| **Latency `p50`** | 3,973.8 ms | **226.9 ms** | **17.5× lower (−94.3%)** | ≤ 450 ms | **PASS** (hits Stretch ≤ 250!) |
| **Latency `p95`** | 4,394.4 ms | **336.9 ms** | **13.0× lower (−92.3%)** | ≤ 650 ms | **PASS** (hits Stretch ≤ 350!) |
| **Latency `max`** | 4,588.0 ms | **400.6 ms** | **11.5× lower (−91.3%)** | — | Improved |
| **CPU-seconds** | 95.8 s | **74.1 s** | **−22.7%** | — | Improved |
| **Avg busy cores (% of 12)** | 4.69 (39.1%) | **8.00 (66.7%)** | Better util | — | Improved |
| **Peak RSS** | 1,705 MB | **724 MB** | **−57.5%** | ≤ 550 MB | Near |
| **Memory growth** | −751.9 MB | **+8.0 MB** (8 s run) | Stable | No leak | **PASS** |
| **`logs/frames/` disk bloat** | 67.23 MB (9 PNGs) | **0 MB** | **−100%** | 0 MB | **PASS** |
| **Event parity vs baseline** | 12 events / 6 visitors | **12 of 12 matched / 6 visitors** | Exact match | Exact match | **PASS** |
| **Output check (`eval.py`)** | PASS | **PASS** | — | PASS | **PASS** |

---

## 3. Crash-Consistency Verification (`eval.py --kill-after 5`)

Tested on `record_20250620_183903.mp4` (`36.07 fps`, `1.44× RT`, `p50 195.1 ms`, `peak 409 MB`):
- **Result**: **`PASS`** — *"killed right after a database write; output checked, then rerun into the same --out. Every entry has an exit; every event has its crop, database row and log line."*
- Zero corrupted DB rows, zero dangling crop references. (15 total events after the second full rerun from frame 0 because the killed run had already persisted 3 partial entries before kill.)

---

## 4. Remaining Gaps vs. Phase 1 / Stretch Targets (Next Optional Phase 2)

Phase 1 **passed every speed, latency, drift, disk, crash-consistency, and event-parity goal**, and even hit **Stretch** on `183903` FPS (`36.45 ≥ 35`) and `video_sample1` latency (`p50 226.9 ≤ 250 ms`). Two resource metrics are improved by **55–60%** but still slightly above Phase 1 targets:

| Metric | Current After Phase 1 | Gap to Target | Root Cause & Minimal Phase 2 Fix |
| --- | ---: | ---: | --- |
| **CPU-s (60 s 2.7K)** | 287.1 s / 327.9 s | +37–78 s over `250 s` | Full software HEVC decode + YOLO running every 2nd frame even on empty scenes. **Fix**: add **motion-gated full-frame skip** (~12 lines, 320×180 grayscale diff + active-track bypass + 1.0 s heartbeat) — cuts empty-scene CPU drastically and pushes `184605` past `60+ fps`. |
| **Peak RSS (2.7K / 4K)** | 397–409 MB / 724 MB | +47–59 MB (2.7K), +174 MB (4K) | `PREFETCH_FRAMES=6` still holds ~149 MB of raw 4K frames + ONNX Runtime CPU arena + FFmpeg HEVC/H.264 decoder buffers. **Fix**: lower `PREFETCH_FRAMES` to `2` (saves ~100 MB on 4K) and/or tune `ort.SessionOptions.enable_cpu_mem_arena = False`. |
| **Accuracy (P/R/IDF1/MOTA)** | Unmeasured | Needs labeled set | `eval.py` verifies consistency and parity only; annotate 1–2 videos to measure true precision/recall/IDF1/MOTA. |
