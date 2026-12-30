# YOLO-Katomaron (`visitor-counter`) — End-to-End Analytics, Performance & Accuracy Tracking Report

**Date**: 2026-12-30  
**Scope**: Full chronological comparison across **all 10 reports** in `visitor-counter/report/` — from baseline ([standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md)) through the latest 46-run benchmark ([every_video_report_3.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report_3.md)).  
**Hardware**: AMD Ryzen 5 5600H (6 physical cores / 12 logical processors), ~15.3–16 GB RAM, CPU-only ONNX Runtime `1.31.1`  
**Models Kept Unchanged**: `yolov8n-face.onnx` (`12,337,649` B) · `w600k_mbf.onnx` (`13,616,099` B) · *plus optional* `yolov8n.onnx` (`12,809,106` B) for `person_tracking_enabled=true`.

---

## 1. Complete Report Timeline (`visitor-counter/report/`)

| Stage | Report File | Focus / Key Milestone |
| ---: | --- | --- |
| 1 | [standard.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/standard.md) | Baseline unmodified profiling (bottleneck discovery: session recreation, mirror fallback, 48-frame queue, full-frame PNG bloat). |
| 2 | [goal.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/goal.md) | Defined Phase 1 & Stretch targets while locking `yolov8n-face.onnx` and `w600k_mbf.onnx`. |
| 3 | [first_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/first_benchmark.md) | Phase 1 P0+P1 fixes (session reuse, WAL batching, crop-before-commit, `PREFETCH_FRAMES 48→6`, physical core threading). |
| 4 | [second_benchmark.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/second_benchmark.md) | Phase 2 Stretch fixes (`cap.grab()` skip, `enable_cpu_mem_arena=False`, letterbox reuse, `PREFETCH_FRAMES 6→2`, motion-gated skip). |
| 5 | [every_video_report_1.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report_1.md) | First full 23-video sweep (default face-only mode). |
| 6 | [db_reliability_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/db_reliability_report.md) | 5 DB durability fixes (atomic temp-sync-rename JPEG, strict commit order, unique index, startup reconciliation, orphan cleanup). |
| 7 | [bytetrack_torso_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/bytetrack_torso_report.md) | ByteTrack + spatio-temporally gated HSV torso fallback prototype (3-video comparison). |
| 8 | [person_tracking_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/person_tracking_report.md) | Person-driven tracking (`yolov8n.onnx` + opportunistic face/ArcFace + `person_min_hits=5`), reaching exact **4/4** on `190727`. |
| 9 | [every_video_report_2.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report_2.md) | Second full 23-video sweep (46 runs: default + person-driven) uncovering `CRITICAL-1..3`, `MEDIUM-5..6`, `LOW-7..8`. |
| 10 | [every_video_report_3.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/every_video_report_3.md) | Latest 46-run sweep with GT table & verified fixes (`person_face_every_n=2`, ArcFace-only `touch()`, `sim=%.4f`, `0.80` containment, `--allow-empty`, gap clamping). |

---

## 2. Core Single-Video Performance Evolution (`183903`, `184605`, `video_sample1`, `190727`)

### 2.1 Active 2.7K — `record_20250620_183903.mp4` (2688×1520, 60.0 s, 6 face visitors)

| Stage / Report | FPS (×RT) | `p50` / `p95` Latency (ms) | CPU-s | Peak RSS (MB) | `logs/frames/` | Visitors (Events) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`standard.md`) | 9.23 (0.37×) | 6,159.0 / 6,642.2 | 766.2 | 909 | 34.92 MB | 6 (12) |
| Phase 1 (`first_benchmark.md`) | 36.45 (1.46×) | 193.2 / 279.0 | 327.9 | 409 | 0 MB | 6 (12) |
| Phase 2 (`second_benchmark.md`) | 50.81 (2.03×) | 77.7 / 111.7 | 125.4 | 218 | 0 MB | 6 (12) |
| Full Sweep v1 (`every_video_report_1.md`) | 36.09 (1.44×) | 103.7 / 170.6 | 172.5 | 221 | 0 MB | 6 (12) |
| DB Reliability kill-test (`db_reliability_report.md`) | 31.98 (1.28×) | 100.5 / 214.7 | — | 217 | 0 MB | 6 (12, 0 dup!) |
| ByteTrack+Torso ON (`bytetrack_torso_report.md`) | 50.77 (2.03×) | 77.7 / 105.4 | 127.2 | 218 | 0 MB | 6 (12) |
| Person-Driven (`person_tracking_report.md`) | 27.56 (1.10×) | 139.4 / 168.6 | 229.1 | 248 | 0 MB | 15 (32) |
| Full Sweep v2 Default (`every_video_report_2.md`) | 43.25 (1.73×) | 88.0 / 121.2 | 137.1 | 219 | 0 MB | 6 (12) |
| Full Sweep v2 Person (`every_video_report_2.md`) | 26.40 (1.05×) | 148.0 / 177.3 | 234.7 | 245 | 0 MB | 15 (32) |
| **v3 Default (`every_video_report_3.md`)** | **58.00 (2.32×)** | **67.4 / 90.6** | **115.7** | **219** | **0 MB** | **6 (12)** |
| **v3 Person-Driven (`every_video_report_3.md`)** | **35.17 (1.40×)** | **109.4 / 128.5** | **177.2** | **247** | **0 MB** | **16 (32)** |

### 2.2 Empty 2.7K — `record_20250620_184605.mp4` (2688×1520, 60.0 s, 0 face visitors)

| Stage / Report | FPS (×RT) | `p50` / `p95` Latency (ms) | CPU-s | Peak RSS (MB) | Visitors (Events) | `eval.py` Check |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Baseline (`standard.md`) | 8.32 (0.33×) | 6,088.2 / 6,384.2 | 718.1 | 898 | 0 (0) | FAIL (0 ev) |
| Phase 1 (`first_benchmark.md`) | 36.49 (1.46×) | 192.1 / 254.2 | 287.1 | 397 | 0 (0) | FAIL (0 ev) |
| Phase 2 (`second_benchmark.md`) | 145.73 (5.82×) | 1.5 / 72.1 | 37.7 | 216 | 0 (0) | FAIL (0 ev) |
| Full Sweep v1 (`every_video_report_1.md`) | 99.27 (3.97×) | 1.5 / 104.5 | 59.2 | 216 | 0 (0) | FAIL (0 ev) |
| Full Sweep v2 Default (`every_video_report_2.md`) | 109.91 (4.39×) | 2.2 / 80.9 | 48.8 | 215 | 0 (0) | FAIL (0 ev) |
| Full Sweep v2 Person (`every_video_report_2.md`) | 31.79 (1.27×) | 191.8 / 209.5 | 197.1 | 235 | 1 (2) | PASS |
| **v3 Default (`every_video_report_3.md`)** | **106.96 (4.27×)** | **1.6 / 105.6** | **54.8** | **215** | **0 (0)** | **PASS (`--allow-empty`)** |
| **v3 Person-Driven (`every_video_report_3.md`)** | **53.35 (2.13×)** | **99.5 / 116.5** | **118.5** | **236** | **1 (2)** | **PASS** |

### 2.3 Dense 4K — `video_sample1.mp4` (3840×2160, 8.0 s, 29.97 fps)

| Stage / Report | FPS (×RT) | `p50` / `p95` Latency (ms) | CPU-s | Peak RSS (MB) | `logs/frames/` | Visitors (Events) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`standard.md`) | 12.04 (0.40×) | 3,973.8 / 4,394.4 | 95.8 | 1,705 | 67.23 MB | 6 (12) |
| Phase 1 (`first_benchmark.md`) | 27.58 (0.92×) | 226.9 / 336.9 | 74.1 | 724 | 0 MB | 6 (12) |
| Phase 2 (`second_benchmark.md`) | 33.67 (1.12×) | 97.2 / 116.6 | 39.1 | 357 | 0 MB | 6 (12) |
| Full Sweep v1 (`every_video_report_1.md`) | 31.43 (1.05×) | 105.9 / 127.9 | 42.3 | 351 | 0 MB | 6 (12) |
| ByteTrack+Torso ON (`bytetrack_torso_report.md`) | 32.19 (1.07×) | 105.0 / 124.0 | 36.9 | 358 | 0 MB | 6 (12) |
| Person-Driven (`person_tracking_report.md`) | 18.84 (0.63×) | 185.0 / 214.3 | 53.2 | 412 | 0 MB | 46 (92) |
| Full Sweep v2 Default (`every_video_report_2.md`) | 35.18 (1.17×) | 93.8 / 110.4 | 38.6 | 335 | 0 MB | 6 (12) |
| Full Sweep v2 Person (`every_video_report_2.md`) | 16.83 (0.56×) | 205.7 / 249.4 | 58.9 | 410 | 0 MB | 46 (92) |
| **v3 Default (`every_video_report_3.md`)** | **33.98 (1.13×)** | **95.2 / 124.4** | **39.5** | **352** | **0 MB** | **6 (12)** |
| **v3 Person-Driven (`every_video_report_3.md`)** | **21.73 (0.73×)** | **155.0 / 175.4** | **48.1** | **413** | **0 MB** | **47 (94)** |

### 2.4 Ground-Truth Rear-View Benchmark — `record_20250620_190727.mp4` (**GT = 4 real people**)

| Stage / Report | FPS (×RT) | `p50` / `p95` (ms) | CPU-s | Peak RSS | Visitors (`af`/`po`) | Count Accuracy vs GT=4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Sweep v1 (`every_video_report_1.md`) | 78.87 (3.15×) | 37.4 / 94.0 | 79.2 | 219 MB | 1 (1 / 0) | 25.0% (−3 missed) |
| ByteTrack+Torso ON (`bytetrack_torso_report.md`) | 86.30 (3.45×) | 33.2 / 79.4 | 73.8 | 219 MB | 1 (1 / 0) | 25.0% (−3 missed) |
| Person-Driven `min_hits=3` (`person_tracking_report.md`) | 54.86 (2.19×) | 35.4 / 151.6 | 111.7 | 243 MB | 5 (1 / 4) | Over-count (+1 sliver) |
| Person-Driven `min_hits=5` (`person_tracking_report.md`) | 53.28 (2.13×) | 35.6 / 164.9 | 116.2 | 243 MB | **4 (1 / 3)** | **100.0% (exact!)** |
| Full Sweep v2 Default (`every_video_report_2.md`) | 82.74 (3.31×) | 35.8 / 82.9 | 75.9 | 219 MB | 1 (1 / 0) | 25.0% (−3 missed) |
| Full Sweep v2 Person (`every_video_report_2.md`) | 50.41 (2.01×) | 39.6 / 163.0 | 116.3 | 244 MB | **4 (1 / 3)** | **100.0% (exact!)** |
| **v3 Default (`every_video_report_3.md`)** | **81.68 (3.26×)** | **35.7 / 85.4** | **74.7** | **219 MB** | **1 (1 / 0)** | **25.0% (−3 missed)** |
| **v3 Person-Driven (`every_video_report_3.md`)** | **63.84 (2.55×)** | **37.9 / 117.9** | **96.2** | **242 MB** | **4 (0 / 4)** | **100.0% (exact!)** |

---

## 3. Full 23-Video Fleet Progression (`v1` → `v2` → `v3`)

| Fleet Metric (All 23 Videos, 1328.0 s, 33,284 Frames) | `v1` Default | `v2` Default | **`v3` Default** | `v2` Person | **`v3` Person** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Total eval wall time** | 543.6 s | 492.2 s | **475.6 s** | 1141.3 s | **801.9 s** |
| **Total CPU-seconds** | 2204.4 s | 1975.9 s | **1933.6 s** | 4626.9 s | **3260.9 s** |
| **Mean FPS (all 23)** | 67.18 | 73.39 | **74.80** | 32.27 | **44.68** |
| **Min ×RT (all 23)** | 1.05× | 1.17× | **1.13×** | 0.56× | **0.73×** |
| **Videos < 1.0× RT** | 0 / 23 | 0 / 23 | **0 / 23** | 7 / 23 | **1 / 23** |
| **Mean `p50` / `p95` (ms)** | 49.3 / 110.1 | 45.3 / 94.2 | **43.2 / 95.7** | 133.8 / 189.5 | **92.2 / 127.3** |
| **Peak RSS 2.7K / 4K (MB)** | 216–221 / 351 | 215–223 / 335 | **215–220 / 352** | 235–248 / 410 | **236–248 / 413** |
| **Unique visitors (sum)** | 49 | 49 | **49** | 201 | **203** |
| **Events (total)** | 98 | 98 | **98** | 404 | **406** |
| **ID switches / Torso switches** | 0 / N/A | 0 / 0 | **0 / 0** | 0 / 0 | **0 / 0** |
| **`eval.py` PASS rate** | 21/23 | 21/23 | **23/23** | 23/23 | **23/23** |
| **Full-frame PNG bloat** | 0 B | 0 B | **0 B** | 0 B | **0 B** |

---

## 4. Overall Speedup & Resource Gains (Baseline → Latest `v3`)

- **2.7K active (`183903`) default**: `9.23 → 58.00 fps` (**6.28× faster**), `p50` `6,159 → 67.4 ms` (**91.4× lower**), CPU `766.2 → 115.7 s` (**-84.9%**), RSS `909 → 219 MB` (**-75.9%**), disk bloat `34.92 MB → 0 B` (**−100%**).
- **2.7K empty (`184605`) default**: `8.32 → 106.96 fps` (**12.86× faster**), `p50` `6,088 → 1.6 ms`, CPU `718.1 → 54.8 s` (**-92.4%**), RSS `898 → 215 MB` (**-76.1%**).
- **4K active (`video_sample1`) default**: `12.04 → 33.98 fps` (**2.82× faster**), `p50` `3,974 → 95.2 ms` (**41.7× lower**), RSS `1,705 → 352 MB` (**-79.4%**), disk bloat `67.23 MB → 0 B` (**−100%**).
- **Reliability**: Crash-recovery duplicate events fixed from `15` (3 stale duplicates) → **`12` (0 duplicates)** in [db_reliability_report.md](file:///f:/Studies/Project/1.%20Python%20project/YOLO-Katomaron/visitor-counter/report/db_reliability_report.md). All 5 durability checks pass.
- **Accuracy & Recall**: Rear-view recall on the single visually verified clip (`190727`, GT=4) jumped from **`25%` (1/4)** in face-only mode to **`100%` (4/4)** in person-driven mode, while **`v3` cut person-driven wall time by 29.7%** and eliminated all 6 real-time failures on 2.7K clips.

---

## 5. Remaining Gaps & Priority Next Steps

1. **Create human-annotated ground-truth labels** for at least 3–5 representative clips (`183903`, `184807`, `185008`, `video_sample1`, plus `190727` already verified) to unlock true Precision, Recall, F1, IDF1, and MOTA.
2. **Close the 4K person-driven real-time gap**: `video_sample1.mp4` is `21.73 fps (0.73× RT)` in person-driven mode vs `33.98 fps (1.13× RT)` in default mode.
3. **Evaluate `person_only` duplicate fragmentation**: Verify whether `47` visitors in 8.0 s on `video_sample1.mp4` are real passersby or fragmented `person_only` tracks.
4. **Crash-replay durability for `person_only` rows**: Decide whether `person_only` visitors should persist/re-link via torso histograms across restarts or remain intentionally session-scoped.
5. **Adaptive face throttling (`person_face_every_n`)**: Fixed `person_face_every_n=2` delivered a massive +38.5% mean FPS gain in person-driven mode, but skipped the single brief `quality >= 0.50` face frame in `190727` (`1 arcface + 3 person_only` in `v2` → `0 arcface + 4 person_only` in `v3`, keeping 4/4 count exact). Running `every_n=1` when `len(active) == 1` preserves both speed and ArcFace identification.
