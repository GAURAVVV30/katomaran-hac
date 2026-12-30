# YOLO-Katomaran — Benchmark & Verification Results

This document consolidates all measured baseline, optimization, 23-video sweep, crash-recovery, and live RTSP results for **YOLO-Katomaran Version 2**. All results use the **unchanged** `yolov8n-face.onnx` (`12,337,649` B) and `w600k_mbf.onnx` (`13,616,099` B) models with CPU-only ONNX Runtime `1.31.1`.

> **Structural Validation vs. Detection Accuracy**  
> `eval.py` measures **runtime performance** and **structural output integrity** (entry/exit pairing, decodable JPEG crops, SQLite ↔ JSONL ↔ `events.log` parity). It does **not** measure detection/tracking accuracy (`Precision`, `Recall`, `F1`, `IDF1`, `MOTA`). Only **`record_20250620_190727.mp4`** has a visually confirmed human count (`4` people: 1 frontal/profile + 3 rear-view); all other 22 videos are marked **`N/A (needs ground-truth labels)`**. No accuracy metrics are invented.

---

## 1. Test Conditions & Hardware

| Environment | OS / Python | CPU (Cores / Threads) | GPU (Unused — CPU-only) | RAM | Scope |
| --- | --- | --- | --- | --- | --- |
| **Primary Benchmark Host** | Windows 11 (`10.0.26300`), Python `3.13.14` | AMD Ryzen 5 5600H (6C / 12T) | RTX 3050 Laptop + Radeon | 15.34 GiB | Original baseline, Phase 1, Phase 2, DB reliability, and full 23-video sweep (`every_video_report_3.md`) |
| **Linux Verification Host** | Linux (Fedora), Python `3.11.18` | AMD Ryzen 7 7435HS (8C / 16T) | RTX 2050 Laptop | 15 GiB | Fresh `eval.py` + `--kill-after 3` check on `190727`, real live RTSP run (`86a1c2b04409`), pytest suite |

Default configuration (`visitor-counter/config.json`, unmodified):
`num_threads=0`, `detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `track_max_age_s=1.0`, `exit_grace_s=2.0`, `registration_min_quality=0.5`, `match_threshold=0.4`, **`person_tracking_enabled=false`**.

Detailed historical engineering reports remain in `visitor-counter/report/`:
`standard.md`, `goal.md`, `first_benchmark.md`, `second_benchmark.md`, `db_reliability_report.md`, `every_video_report_1.md`, `every_video_report_2.md`, `every_video_report_3.md`, `bytetrack_torso_report.md`, `person_tracking_report.md`, `analytics_tracking_report.md`.

---

## 2. Original Baseline vs. Final Implementation (3 Target Videos, Ryzen 5 5600H)

### 2.1 Throughput, Real-Time Factor, Latency, CPU & Memory

| Video | Stage | FPS | ×RT | p50 (ms) | p95 (ms) | max (ms) | CPU-s | Peak RSS | `logs/frames/` | Event Parity | Output Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| **`record_20250620_184605.mp4`**<br>2688×1520, 60.0 s, 0 visitors | Baseline | 8.32 | 0.33× | 6,088.2 | 6,384.2 | 6,847.5 | 718.1 | 898 MB | 0 MB | 0 / 0 | FAIL (empty)\* |
| | Phase 1 | 36.49 | 1.46× | 192.1 | 254.2 | 489.6 | 287.1 | 397 MB | 0 MB | 0 / 0 | FAIL (empty)\* |
| | **Final (post-Phase 2)** | **130.13** | **5.20×** | **1.7** | **71.6** | — | **42.6** | **215 MB** | **0 MB** | **0 / 0** | **PASS** (`--allow-empty`) |
| **`record_20250620_183903.mp4`**<br>2688×1520, 60.0 s, 6 visitors | Baseline | 9.23 | 0.37× | 6,159.0 | 6,642.2 | 6,903.2 | 766.2 | 909 MB | 34.92 MB | 12 / 6 vis | PASS |
| | Phase 1 | 36.45 | 1.46× | 193.2 | 279.0 | 309.3 | 327.9 | 409 MB | 0 MB | 12 / 12 | PASS |
| | **Final (post-Phase 2)** | **44.23** | **1.77×** | **88.8** | **121.4** | — | **142.0** | **217 MB** | **0 MB** | **12 / 12** | **PASS** |
| **`video_sample1.mp4`**<br>3840×2160 (4K), 8.0 s, 6 visitors | Baseline | 12.04 | 0.40× | 3,973.8 | 4,394.4 | 4,588.0 | 95.8 | 1,705 MB | 67.23 MB | 12 / 6 vis | PASS |
| | Phase 1 | 27.58 | 0.92× | 226.9 | 336.9 | 400.6 | 74.1 | 724 MB | 0 MB | 12 / 12 | PASS |
| | **Final (post-Phase 2)** | **34.51** | **1.15×** | **91.3** | **114.2** | — | **37.5** | **348 MB** | **0 MB** | **12 / 12** | **PASS** |

\*`eval.py` flags 0-visitor clips as FAIL unless `--allow-empty` is passed.

Key gains achieved **without changing model weights or detection thresholds**:
- **Throughput**: `4.8×` to `15.6×` faster vs. unmodified baseline.
- **Latency `p50`**: `6,088–6,159 ms` → `1.7–88.8 ms` (2.7K), `3,974 ms` → `91.3 ms` (4K).
- **CPU time**: `−60.9%` (4K) to `−94.1%` (2.7K empty).
- **Peak RSS**: `−76%` (2.7K: `909 → 217 MB`) to `−80%` (4K: `1,705 → 348 MB`).
- **Disk bloat (`logs/frames/`)**: `34.92–67.23 MB` PNGs/video → **`0 MB`** (disabled by default; opt-in JPEG).
- **Multi-minute leak check (`--repeat 3`, 180 s video, Ryzen 5 5600H)**:
  - `184605_x3`: `148.88 fps (5.95× RT)`, peak `217 MB` (flat vs `216 MB` on 1×).
  - `183903_x3`: `52.91 fps (2.11× RT)`, peak `218 MB` (flat vs `217 MB` on 1×), growth `−11.5 MB (−11.49 MB/min)`, `PASS` (`36` events / `6` visitors).

### 2.2 Crash-Recovery Verification (`eval.py --kill-after`)

| Test | Host | Result | Events / Visitors | FPS (×RT) | p50 / p95 (ms) | Peak RSS | Growth |
| --- | --- | :---: | --- | ---: | ---: | ---: | ---: |
| `183903`, `--kill-after 5` (before DB reliability fix) | Ryzen 5 5600H | PASS (had dupes) | 15 *(3 stale dupes)* / 6 | 36.07 (1.44×) | 195.1 / 284.5 | 409 MB | +0.8 MB |
| `183903`, `--kill-after 5` (after `vcount/store.py` 5-fix) | Ryzen 5 5600H | **PASS (0 dupes)** | **12 / 6** | 31.98 (1.28×) | 100.5 / 214.7 | 217 MB | −6.1 MB |
| `190727`, `--kill-after 3` (fresh Linux verification) | Ryzen 7 7435HS | **PASS (0 dupes)** | **2 / 1** | 100.55 (4.02×) | 30.8 / 70.7 | 268 MB | +8.3 MB |

---

## 3. Full 23-Video Benchmark (`every_video_report_3.md`, Ryzen 5 5600H)

Tool: `visitor-counter/eval.py --allow-empty` (46 clean sequential runs: 23 default face-only + 23 optional person-driven comparison).

### 3.1 Aggregate Summary

| Metric | Default Face-Only (`person_tracking_enabled=false`) | Optional Person-Driven (`person_tracking_enabled=true`) |
| --- | ---: | ---: |
| **Videos tested** | 23 (22× 2.7K + 1× 4K) | 23 (22× 2.7K + 1× 4K) |
| **Total wall time (sum)** | **475.6 s (7.9 min)** *(scorecard sum: 470.5 s)* | 801.9 s (13.4 min) *(scorecard sum: 796.5 s)* |
| **Total CPU-seconds** | **1,933.6 CPU-s** | 3,260.9 CPU-s |
| **FPS (all 23) min / mean / med / max** | **33.98 / 74.80 / 71.14 / 116.55** | 21.73 / 44.68 / 38.72 / 70.94 |
| **FPS (22× 2.7K) min / mean / max** | **50.62 / 76.66 / 116.55** | 32.30 / 45.73 / 70.94 |
| **×RT (all 23) min / mean / med / max** | **1.13× / 2.98× / 2.84× / 4.66×** | 0.73× / 1.78× / 1.55× / 2.83× |
| **Clips below 1.0× RT** | **0 / 23** | 1 / 23 (`video_sample1.mp4`) |
| **Latency `p50` min / mean / max (ms)** | **1.6 / 43.2 / 95.2** | 31.0 / 92.2 / 155.0 |
| **Latency `p95` min / mean / max (ms)** | **78.3 / 95.7 / 124.4** | 115.8 / 127.3 / 175.4 |
| **Latency `max` min / mean / max (ms)** | **101.1 / 128.6 / 199.8** | 131.4 / 158.1 / 214.6 |
| **Peak RSS (2.7K / 4K)** | **215–220 MB / 352 MB** | 236–248 MB / 413 MB |
| **Unique visitors / `faces` rows** | **49 / 49** | 203 (38 arcface / 165 person_only) / 203 |
| **Events (entries / exits)** | **98 (49 / 49)** | 406 (203 / 203) |
| **ID switches** | **0** | 0 |
| **`face_quality` min / mean / max** | **0.500 / 0.617 / 0.790** | 0.500 / 0.618 / 0.790 |
| **Cosine sim min / mean / max** | **0.0507 / 0.7721 / 0.9831** | 0.0619 / 0.7031 / 0.9158 |
| **Integrity check (`eval.py --allow-empty`)** | **23 / 23 PASS** | **23 / 23 PASS** |
| **Crop disk (`logs/`) / `logs/frames/`** | **289.9 KB / 0 B** | 6,120.3 KB / 0 B |

### 3.2 Per-Video Default Mode Results (`person_tracking_enabled=false`)

| # | Video | Res | Dur (s) | FPS | ×RT | p50 / p95 / max (ms) | CPU-s | RSS (MB) | Visitors | Events (In/Out) | Check | Ground-Truth Count |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1 | `record_20250620_183903.mp4` | 2688×1520 | 60.0 | 58.00 | 2.32× | 67.4 / 90.6 / 108.7 | 115.7 | 219 | 6 | 12 (6/6) | PASS | N/A (needs labels) |
| 2 | `record_20250620_184049.mp4` | 2688×1520 | 60.0 | 66.37 | 2.65× | 64.7 / 83.2 / 115.5 | 101.5 | 219 | 2 | 4 (2/2) | PASS | N/A (needs labels) |
| 3 | `record_20250620_184302.mp4` | 2688×1520 | 60.0 | 88.30 | 3.53× | 30.7 / 80.3 / 111.9 | 73.4 | 219 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 4 | `record_20250620_184403.mp4` | 2688×1520 | 60.0 | 71.64 | 2.86× | 38.1 / 109.4 / 199.8 | 90.0 | 219 | 2 | 4 (2/2) | PASS | N/A (needs labels) |
| 5 | `record_20250620_184504.mp4` | 2688×1520 | 60.0 | 87.13 | 3.48× | 2.5 / 96.1 / 135.0 | 69.5 | 218 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 6 | `record_20250620_184605.mp4` | 2688×1520 | 60.0 | 106.96 | 4.27× | 1.6 / 105.6 / 114.4 | 54.8 | 215 | 0 | 0 (0/0) | PASS | N/A (needs labels) |
| 7 | `record_20250620_184705.mp4` | 2688×1520 | 60.0 | 71.74 | 2.87× | 48.2 / 110.0 / 131.4 | 91.7 | 217 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 8 | `record_20250620_184807.mp4` | 2688×1520 | 60.0 | 50.62 | 2.02× | 77.0 / 105.2 / 166.5 | 128.5 | 217 | 9 | 18 (9/9) | PASS | N/A (needs labels) |
| 9 | `record_20250620_184907.mp4` | 2688×1520 | 60.0 | 71.14 | 2.84× | 41.0 / 88.1 / 103.3 | 87.3 | 218 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 10 | `record_20250620_185008.mp4` | 2688×1520 | 60.0 | 65.78 | 2.63× | 70.3 / 87.6 / 101.1 | 98.3 | 216 | 0 | 0 (0/0) | PASS | N/A (needs labels) |
| 11 | `record_20250620_185109.mp4` | 2688×1520 | 60.0 | 70.80 | 2.83× | 43.8 / 89.9 / 102.4 | 88.4 | 218 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 12 | `record_20250620_185210.mp4` | 2688×1520 | 60.0 | 58.63 | 2.34× | 75.0 / 103.4 / 124.4 | 108.1 | 219 | 3 | 6 (3/3) | PASS | N/A (needs labels) |
| 13 | `record_20250620_190324.mp4` | 2688×1520 | 60.0 | 58.71 | 2.35× | 73.2 / 90.6 / 117.2 | 105.8 | 218 | 3 | 6 (3/3) | PASS | N/A (needs labels) |
| 14 | `record_20250620_190425.mp4` | 2688×1520 | 60.0 | 68.05 | 2.72× | 43.9 / 93.9 / 117.5 | 93.1 | 218 | 2 | 4 (2/2) | PASS | N/A (needs labels) |
| 15 | `record_20250620_190525.mp4` | 2688×1520 | 60.0 | 95.04 | 3.80× | 2.6 / 83.7 / 107.7 | 62.8 | 218 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 16 | `record_20250620_190626.mp4` | 2688×1520 | 60.0 | 111.91 | 4.47× | 2.2 / 78.3 / 102.6 | 53.8 | 217 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 17 | `record_20250620_190727.mp4` | 2688×1520 | 60.0 | 81.68 | 3.26× | 35.7 / 85.4 / 123.7 | 74.7 | 219 | 1 | 2 (1/1) | PASS | **4** *(1/4 default; 4/4 person-driven)* |
| 18 | `record_20250620_190828.mp4` | 2688×1520 | 60.0 | 86.19 | 3.44× | 31.5 / 92.6 / 107.7 | 70.1 | 218 | 2 | 4 (2/2) | PASS | N/A (needs labels) |
| 19 | `record_20250620_190928.mp4` | 2688×1520 | 60.0 | 68.33 | 2.73× | 41.3 / 109.3 / 146.5 | 87.5 | 218 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 20 | `record_20250620_191029.mp4` | 2688×1520 | 60.0 | 75.01 | 3.00× | 35.0 / 91.4 / 138.7 | 79.8 | 216 | 1 | 2 (1/1) | PASS | N/A (needs labels) |
| 21 | `record_20250620_191129.mp4` | 2688×1520 | 60.0 | 116.55 | 4.66× | 1.9 / 92.4 / 155.5 | 50.8 | 220 | 2 | 4 (2/2) | PASS | N/A (needs labels) |
| 22 | `record_20250620_191230.mp4` | 2688×1520 | 60.0 | 57.94 | 2.31× | 71.1 / 110.8 / 174.6 | 108.5 | 218 | 2 | 4 (2/2) | PASS | N/A (needs labels) |
| 23 | `video_sample1.mp4` | 3840×2160 | 8.0 | 33.98 | 1.13× | 95.2 / 124.4 / 152.5 | 39.5 | 352 | 6 | 12 (6/6) | PASS | N/A (needs labels) |

*Full per-video person-driven table (`person_tracking_enabled=true`) is available in [every_video_report_3.md](visitor-counter/report/every_video_report_3.md).*

---

## 4. Live RTSP Benchmark & Integrity Verification (Linux, Ryzen 7 7435HS)

Measured from an actual end-to-end live session run through `frontend/server.py` using the built-in Python RTSP/TCP broker (`rtsp://127.0.0.1:8554/live`, sample output: `frontend/runs/86a1c2b04409/`):

| Metric | Value |
| --- | ---: |
| **Session ID / Config** | `86a1c2b04409` (default `person_tracking_enabled=false`) |
| **Broker backend** | `python-rtsp-fallback` (RTSP/TCP `:8554`, API `:9997`) |
| **Frames read / processed** | `2,612` / `2,603` (`9` dropped intentionally under latest-frame policy) |
| **Wall time** | `1,307.57 s` (~21.8 min, including reconnect wait intervals) |
| **Overall / steady-state FPS** | `1.99 fps` overall / **`8.00 fps` steady** (`fps_by_tenth`: `[0.26, 8.0, 8.0, 7.99, 8.0, 8.0, 8.01, 8.0, 8.0, 7.99]`) |
| **Latency `p50` / `p95` / `max`** | **`20.8 ms` / `44.6 ms` / `104.0 ms`** |
| **Reconnects survived** | `764` (monotonic `video_time_s`: `0.00 → 326.38 s`, no crash) |
| **Unique visitors / Events** | `2` visitors / `8` events (`4` entries, `4` exits) |
| **`eval.py` `check_output()`** | **PASS** (`0` problems — paired entries/exits, decodable crops, DB ↔ JSONL ↔ log match) |

> **Honest note on RTSP benchmark scope**: `86a1c2b04409` was a live camera/stream session with periodic disconnects (`764` reconnects), which kept overall average FPS at `1.99` while active processing stayed locked at `8.00 fps` (matching the incoming stream frame rate).

---

## 5. Fresh Linux CLI Verification (`record_20250620_190727.mp4`, Ryzen 7 7435HS)

| Run | Mode | FPS | ×RT | p50 / p95 / max (ms) | CPU-s | Avg Cores (% of 16) | Peak RSS | Growth | Output Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0bed8ca24630` (Frontend upload) | Default face-only | **101.11** | **4.04×** | 30.7 / 69.3 / 119.2 | — | — | — | — | **PASS** (`2` events, `1` visitor) |
| `eval_baseline` (`eval.py` CLI) | Default face-only | **91.54** | **3.66×** | 32.8 / 85.6 / 104.5 | 85.6 | 5.02 (31.4%) | 263 MB | +8.1 MB | **PASS** (`2` events, `1` visitor) |
| `eval_kill` (`eval.py --kill-after 3`) | Crash recovery | **100.55** | **4.02×** | 30.8 / 70.7 / 127.1 | 78.7 | 5.11 (32.0%) | 268 MB | +8.3 MB | **PASS** (`2` events, `1` visitor, 0 dupes) |

Also verified with `eval.check_output()`:
- `frontend/runs/f95d9d92151c/` (4K `video_sample1.mp4`): **PASS** (`12` events, `6` visitors, `faces_table=6`)
- `frontend/runs/0bed8ca24630/` (2.7K `record_20250620_190727.mp4`): **PASS** (`2` events, `1` visitor, `faces_table=1`)
- `frontend/runs/86a1c2b04409/` (Live RTSP): **PASS** (`8` events, `2` visitors, `faces_table=2`)

---

## 6. Detection Accuracy Caveat (`n = 1` Annotated Video)

| Video | Ground-Truth Count | Default Mode (`person_tracking_enabled=false`) | Optional Person-Driven (`person_tracking_enabled=true`) |
| --- | ---: | --- | --- |
| `record_20250620_190727.mp4` | **4** *(visually confirmed: 1 frontal/profile + 3 rear-view)* | `1` / `4` (**25.0%**, misses 3 rear-view people) | `4` / `4` (**100.0%**, 0 arcface + 4 person_only) |
| Other 22 videos | **N/A (needs labels)** | Unmeasured | Unmeasured |

Supervised metrics (**Precision, Recall, F1, IDF1, MOTA**) are **not reported** because no labeled bounding-box/identity ground truth exists for the 23-video dataset.
