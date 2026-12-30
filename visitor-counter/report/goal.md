# YOLO-Katomaron (`visitor-counter`) — Post-Upgrade Benchmark Goals

**Hardware**: AMD Ryzen 5 5600H (6 physical cores / 12 logical processors), 16 GB RAM, CPU-only ONNX Runtime (`1.31.1`)  
**Hard Constraint**: **Keep `yolov8n-face.onnx` (no YOLO version change) and `w600k_mbf.onnx` unchanged.**  
**Verification Tool**: `visitor-counter/eval.py --baseline` against saved unmodified baselines.

| Metric | Baseline (Unmodified) | Phase 1 Target (P0+P1 Minimal Fixes) | Stretch Target (With Motion Skip + Tuning) |
| --- | ---: | ---: | ---: |
| **Throughput — 2.7K, 6 visitors (`record_20250620_183903.mp4`)** | 9.23 fps (0.37× RT) | **≥ 25 fps (≥ 1.0× RT)** | **≥ 35–45 fps (1.4–1.8× RT)** |
| **Throughput — 2.7K, empty (`record_20250620_184605.mp4`)** | 8.32 fps (0.33× RT) | **≥ 25 fps (≥ 1.0× RT)** | **≥ 60+ fps (≥ 2.4× RT)** |
| **Throughput — 4K, 6 visitors (`video_sample1.mp4`)** | 12.04 fps (0.40× RT) | **≥ 20–25 fps (0.7–0.85× RT)** | **≥ 30 fps (≥ 1.0× RT)** |
| **Latency `p50` (2.7K / 4K)** | 6,088–6,159 ms / 3,974 ms | **≤ 350 ms / ≤ 450 ms** | **≤ 150 ms / ≤ 250 ms** |
| **Latency `p95` (2.7K / 4K)** | 6,384–6,642 ms / 4,394 ms | **≤ 500 ms / ≤ 650 ms** | **≤ 250 ms / ≤ 350 ms** |
| **CPU-seconds (60 s video)** | 718–766 CPU-s | **≤ 180–250 CPU-s** | **≤ 100–150 CPU-s** |
| **Peak RSS (2.7K / 4K)** | 898–909 MB / 1,705 MB | **≤ 350 MB / ≤ 550 MB** | **≤ 300 MB / ≤ 450 MB** |
| **Throughput drift (`fps_by_tenth`)** | −10% on `183903` | **0% leak (flat ±2%)** | **0% leak (flat ±2%)** |
| **Full-frame PNG disk bloat (`logs/frames/`)** | 34.9–67.2 MB / video | **0 MB (off by default)** | **0 MB (opt-in JPEG)** |
| **Crash consistency (`eval.py --kill-after`)** | Commit-before-crop bug | **PASS (0 missing crops)** | **PASS (0 missing crops)** |
| **Event parity (`eval.py --baseline`)** | 6 visitors / 12 events (`183903`, `video_sample1`) | **Exact match (6 / 12)** | **Match (or improved w/ labels)** |
| **Detection & Re-ID accuracy (P/R/IDF1/MOTA)** | Unmeasured (no labels) | Create labeled test set | **Track recall ≥ 95%, IDF1 ≥ 90%** |

> **Note**: `eval.py` checks internal output consistency only (no ground-truth labels). Precision, Recall, IDF1, and MOTA require an annotated ground-truth set.
