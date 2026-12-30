# YOLO-Katomaron (`visitor-counter`) — Second Post-Upgrade Benchmark Report (Stretch Target Achieved)

**Date**: 2026-12-29  
**Hardware**: AMD Ryzen 5 5600H (6 cores / 12 logical), 16 GB RAM, CPU-only ONNX Runtime `1.31.1`, OpenCV `4.14.0`  
**Constraint Kept**: **Unchanged `yolov8n-face.onnx` (12,337,649 B) and `w600k_mbf.onnx` (13,616,099 B) models.**  
**Goals Reference**: [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md)  
**Prior Reports**: [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md) · [first_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/first_benchmark.md)  
**Phase 2 Plan**: [phase2_stretch_plan.md](file:///C:/Users/moham/.gemini/antigravity/brain/ca394d75-84db-47e7-aa1d-b6d815ea3e4b/phase2_stretch_plan.md)

---

## 1. Phase 2 Changes Applied (Minimal Diffs, 4 Files)

| File | Minimal Change |
| --- | --- |
| `vcount/source.py` | Cap FFmpeg decoder threads via `[cv2.CAP_PROP_N_THREADS, 4]` in `VideoSource`; add `skip=1` using `cap.grab()` on skipped frames (avoiding YUV→BGR conversion and 12–25 MB allocations) while returning `(None, video_t, read_t)` so `frames_read`, `frames_processed`, and `fps` remain apples-to-apples. |
| `vcount/models.py` | Disable ORT CPU memory arena (`enable_cpu_mem_arena = False`) and busy-spinning (`session.intra_op.allow_spinning = "0"`) on both ONNX Runtime sessions. |
| `vcount/detector.py` | Preallocate and reuse `self._canvas` for letterboxing instead of allocating a fresh 1.2 MB array per call. Kept `cv2.INTER_AREA` untouched for exact face-detection parity. |
| `vcount/pipeline.py` | Lower `PREFETCH_FRAMES` `6 → 2`; wire `source.skip = pipeline.skip` for `VideoSource`; add **motion-gated detection skip** (`motion_skip=True`, `frame[::8, ::8]` strided grayscale absdiff, `motion_pixel_thresh=15`, `motion_min_frac=0.005`, `motion_heartbeat_s=1.0`) with active-track (`self.tracker.tracks`) and open-visit (`self.visits.open`) bypasses and `visits.expire(t)` on skipped frames. |

---

## 2. Stretch Target Summary Table

| Metric | Baseline (Unmodified) | Phase 1 | **Phase 2 (Actual)** | Stretch Target | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Throughput — 2.7K, 6 visitors (`183903`)** | 9.23 fps (0.37× RT) | 36.45 fps (1.46× RT) | **50.81 fps (2.03× RT)** | ≥ 35–45 fps (1.4–1.8× RT) | **PASS** |
| **Throughput — 2.7K, empty (`184605`)** | 8.32 fps (0.33× RT) | 36.49 fps (1.46× RT) | **145.73 fps (5.82× RT)** | ≥ 60+ fps (≥ 2.4× RT) | **PASS** |
| **Throughput — 4K, 6 visitors (`video_sample1`)** | 12.04 fps (0.40× RT) | 27.58 fps (0.92× RT) | **33.67 fps (1.12× RT)** | ≥ 30 fps (≥ 1.0× RT) | **PASS** |
| **Latency `p50` (2.7K `184605` / `183903`)** | 6,088 / 6,159 ms | 192.1 / 193.2 ms | **1.5 ms / 77.7 ms** | ≤ 150 ms | **PASS** |
| **Latency `p50` (4K `video_sample1`)** | 3,974 ms | 226.9 ms | **97.2 ms** | ≤ 250 ms | **PASS** |
| **Latency `p95` (2.7K `184605` / `183903`)** | 6,384 / 6,642 ms | 254.2 / 279.0 ms | **72.1 ms / 111.7 ms** | ≤ 250 ms | **PASS** |
| **Latency `p95` (4K `video_sample1`)** | 4,394 ms | 336.9 ms | **116.6 ms** | ≤ 350 ms | **PASS** |
| **CPU-seconds (60 s `184605` / `183903`)** | 718.1 / 766.2 s | 287.1 / 327.9 s | **37.7 s / 125.4 s** | ≤ 100–150 CPU-s | **PASS** |
| **Peak RSS (2.7K `184605` / `183903`)** | 898 / 909 MB | 397 / 409 MB | **216 MB / 218 MB** | ≤ 300 MB | **PASS** |
| **Peak RSS (4K `video_sample1`)** | 1,705 MB | 724 MB | **357 MB** | ≤ 450 MB | **PASS** |
| **Full-frame PNG disk bloat (`logs/frames/`)** | 34.9–67.2 MB | 0 MB | **0 MB** | 0 MB | **PASS** |
| **Crash consistency (`eval.py --kill-after 5`)** | Bug (commit-before-crop) | PASS | **PASS** (0 missing crops) | PASS | **PASS** |
| **Event parity (`183903` / `video_sample1`)** | 6 visitors / 12 events | 12 / 12 | **12 of 12 / 12 of 12** | Match | **PASS** |
| **Detection & Re-ID accuracy (P/R/IDF1/MOTA)** | Unmeasured | Unmeasured | **Unmeasured (no labels)** | Recall ≥ 95%, IDF1 ≥ 90% | *Needs labeled set* |

> **Every measurable performance, latency, CPU, memory, disk, crash-consistency, and event-parity Stretch Target in [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) is achieved.**

---

## 3. Detailed Per-Video Comparison

### 3.1 Empty Scene — `record_20250620_184605.mp4` (2688×1520 · 60.0 s · 1,502 frames · 0 visitors)

| Metric | Baseline | Phase 1 | Phase 2 | vs Baseline | Stretch Goal |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Speed (FPS)** | 8.32 fps | 36.49 fps | **145.73 fps** | **17.52× faster** | ≥ 60+ fps (**PASS**) |
| **Real-time factor** | 0.33× RT | 1.46× RT | **5.82× RT** | +1,664% | ≥ 2.4× RT (**PASS**) |
| **First → last tenth FPS** | 7.63 → 9.44 | 39.21 → 39.97 | **173.34 → 115.74 (−33%)**\* | — | See note\* |
| **Latency `p50` / `p95` / `max`** | 6,088 / 6,384 / 6,848 ms | 192.1 / 254.2 / 489.6 ms | **1.5 / 72.1 / 100.8 ms** | **4,059× lower p50** | ≤ 150 / 250 ms (**PASS**) |
| **CPU-seconds** | 718.1 s | 287.1 s | **37.7 s** | **−94.8%** | ≤ 100–150 s (**PASS**) |
| **Avg busy cores (% of 12)** | 3.97 (33.1%) | 6.89 (57.4%) | **3.50 (29.2%)** | Much lower load | — |
| **Peak RSS** | 898 MB | 397 MB | **216 MB** | **−75.9%** | ≤ 300 MB (**PASS**) |
| **Memory growth** | −3.3 MB | +0.9 MB | **+24.9 MB** (10.3 s run)\* | Short run warm-up\* | See note\* |
| **`logs/frames/` disk bloat** | 0 MB | 0 MB | **0 MB** | — | 0 MB (**PASS**) |
| **Event parity vs baseline** | 0 / 0 | 0 / 0 | **0 / 0** (unchanged) | Exact match | **PASS** |

*\*Because `184605` finishes in only 10.3 seconds wall time, `eval.py`'s `20–30%` early RSS window sits inside FFmpeg/ORT cold warm-up, and the last tenth reflects more heartbeat/motion-triggered detections near the end of the clip. On the longer 29.6 s `183903` run, memory growth is only `+0.5 MB (+1.35 MB/min)`.*

---

### 3.2 2.7K Active Scene — `record_20250620_183903.mp4` (2688×1520 · 60.0 s · 1,502 frames · 6 visitors)

| Metric | Baseline | Phase 1 | Phase 2 | vs Baseline | Stretch Goal |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Speed (FPS)** | 9.23 fps | 36.45 fps | **50.81 fps** | **5.50× faster** | ≥ 35–45 fps (**PASS**) |
| **Real-time factor** | 0.37× RT | 1.46× RT | **2.03× RT** | +449% | ≥ 1.4–1.8× RT (**PASS**) |
| **First → last tenth FPS** | 9.31 → 8.38 (−10%) | 36.42 → 39.80 (+9%) | **43.64 → 65.28 (+50%)** | Speeds up when empty | No leak (**PASS**) |
| **Latency `p50` / `p95` / `max`** | 6,159 / 6,642 / 6,903 ms | 193.2 / 279.0 / 309.3 ms | **77.7 / 111.7 / 175.7 ms** | **79.3× lower p50** | ≤ 150 / 250 ms (**PASS**) |
| **CPU-seconds** | 766.2 s | 327.9 s | **125.4 s** | **−83.6%** | ≤ 100–150 s (**PASS**) |
| **Avg busy cores (% of 12)** | 4.70 (39.1%) | 7.86 (65.5%) | **4.18 (34.8%)** | Much lower load | — |
| **Peak RSS** | 909 MB | 409 MB | **218 MB** | **−76.0%** | ≤ 300 MB (**PASS**) |
| **Memory growth** | +1.3 MB | +1.5 MB | **+0.5 MB (+1.35 MB/min)** | Flat | No leak (**PASS**) |
| **`logs/frames/` disk bloat** | 34.92 MB | 0 MB | **0 MB** | **−100%** | 0 MB (**PASS**) |
| **Event parity vs baseline** | 12 / 6 visitors | 12 / 12 | **12 of 12 matched / 6 visitors** | Exact match | **PASS** |
| **Output check (`eval.py`)** | PASS | PASS | **PASS** | — | **PASS** |

---

### 3.3 4K Active Scene — `video_sample1.mp4` (3840×2160 · 8.0 s · 240 frames · 6 visitors)

| Metric | Baseline | Phase 1 | Phase 2 | vs Baseline | Stretch Goal |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Speed (FPS)** | 12.04 fps | 27.58 fps | **33.67 fps** | **2.80× faster** | ≥ 30 fps (**PASS**) |
| **Real-time factor** | 0.40× RT | 0.92× RT | **1.12× RT** | +180% | ≥ 1.0× RT (**PASS**) |
| **First → last tenth FPS** | 9.09 → 16.49 (+81%) | 20.25 → 34.21 (+69%) | **30.11 → 35.68 (+18%)** | Smoother ramp | — |
| **Latency `p50` / `p95` / `max`** | 3,974 / 4,394 / 4,588 ms | 226.9 / 336.9 / 400.6 ms | **97.2 / 116.6 / 127.4 ms** | **40.9× lower p50** | ≤ 250 / 350 ms (**PASS**) |
| **CPU-seconds** | 95.8 s | 74.1 s | **39.1 s** | **−59.2%** | — |
| **Avg busy cores (% of 12)** | 4.69 (39.1%) | 8.00 (66.7%) | **5.13 (42.8%)** | Much lower load | — |
| **Peak RSS** | 1,705 MB | 724 MB | **357 MB** | **−79.1%** | ≤ 450 MB (**PASS**) |
| **Memory growth** | −751.9 MB | +8.0 MB | **+3.4 MB** (8 s run) | Stable | No leak (**PASS**) |
| **`logs/frames/` disk bloat** | 67.23 MB | 0 MB | **0 MB** | **−100%** | 0 MB (**PASS**) |
| **Event parity vs baseline** | 12 / 6 visitors | 12 / 12 | **12 of 12 matched / 6 visitors** | Exact match | **PASS** |
| **Output check (`eval.py`)** | PASS | PASS | **PASS** | — | **PASS** |

---

## 4. Crash-Consistency & Edge-Case Verification

1. **Crash test (`eval.py --kill-after 5` on `record_20250620_183903.mp4`)**:
   - **Result**: **`PASS`** (`44.66 fps`, `1.78× RT`, `p50 75.3 ms`, `p95 162.3 ms`, `141.9 CPU-s`, `peak 220 MB`, `+0.4 MB` growth / `+1.10 MB/min`).
   - *"killed right after a database write; output checked, then rerun into the same --out. 15 events, 6 visitors — every entry has an exit; every event has its crop, database row and log line."*
2. **Unit edge-case checks**:
   - `VideoSource(skip=1/2/3)` on `video_sample1.mp4`: exact `frames_read=240` in all cases (`frames=240/120/80`, `skipped_none=0/120/160`).
   - `Pipeline` motion-skip behavior: frame 1 runs detector, static frame skips, `motion_heartbeat_s=1.0` triggers detector, large motion triggers detector, resolution change resets thumbnail safely without crashing.
   - `logs/frames/` verified absent (`0 bytes`) on all three Phase 2 benchmark outputs.

---

## 5. Remaining Note (Out of Scope Without Ground-Truth Labels)

- **Detection & Re-ID accuracy (Precision / Recall / IDF1 / MOTA)** remains unmeasured because the dataset has no ground-truth annotations. All other Stretch Targets in [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) are verified **PASS** while keeping `yolov8n-face.onnx` and `w600k_mbf.onnx` unchanged.
- **Note on `motion_skip` with `184605` empty video**: `eval.py` still reports `Output check: FAIL` for `184605` solely because `events.jsonl` is empty on a 0-visitor clip (identical to unmodified baseline).

---

## 6. Independent Review & Hardening Verification

Three small robustness fixes were applied after reviewing the Phase 2 diff:
1. `vcount/pipeline.py`: Compare `_has_motion()` against the **last detected** thumbnail instead of overwriting `self._prev_gray` on skipped frames (so gradual motion below `motion_pixel_thresh` per frame accumulates instead of being silently reset), check `motion_heartbeat_s` before running `absdiff`, and remove unreachable `visits.expire()` / `store.flush()` inside the `not self.visits.open` branch.
2. `vcount/source.py`: Add a fallback to `cv2.VideoCapture(path)` if opening with `cv2.CAP_FFMPEG` and `[cv2.CAP_PROP_N_THREADS, 4]` fails.

### Post-Fix Re-Verification (`eval.py --baseline` & `--kill-after 5`)

| Test | Speed (FPS / × RT) | `p50` / `p95` Latency | CPU-s | Peak RSS | Growth | Output / Parity |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `184605` (2.7K empty, 60 s) | **130.13 fps (5.20× RT)** | 1.7 / 71.6 ms | 42.6 s | 215 MB | +29.2 MB (11.5 s warm-up) | 0 / 0 unchanged |
| `183903` (2.7K 6 visitors, 60 s) | **44.23 fps (1.77× RT)** | 88.8 / 121.4 ms | 142.0 s | 217 MB | −9.9 MB (−24.59 MB/min) | **PASS, 12 / 12** |
| `video_sample1` (4K 6 visitors, 8 s) | **34.51 fps (1.15× RT)** | 91.3 / 114.2 ms | 37.5 s | 348 MB | +2.3 MB | **PASS, 12 / 12** |
| `183903` crash test (`--kill-after 5`) | **52.69 fps (2.10× RT)** | 73.3 / 104.4 ms | 121.0 s | 219 MB | +0.8 MB (+2.33 MB/min) | **PASS (15 events, 6 visitors)** |

### Multi-Minute Leak & Drift Verification (`eval.py --repeat 3`, pre-fix)
- `184605_x3` (4,506 frames, 180 s video): **148.88 fps (5.95× RT)**, peak **217 MB** (flat vs 216 MB on 1×); `fps_by_tenth` cycled periodically per clip (`171.09, 177.82, 126.1, 151.84, 171.87, 145.8, 124.66, 173.83, 177.03, 110.11`), confirming no progressive slowdown.
- `183903_x3` (4,506 frames, 180 s video): **52.91 fps (2.11× RT)**, peak **218 MB** (flat vs 217 MB on 1×), growth **−11.5 MB (−11.49 MB/min)**, `fps_by_tenth` `56.6 → 59.62 (+5%)`, **PASS, 36 events / 6 visitors**.
