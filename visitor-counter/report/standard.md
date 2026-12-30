# YOLO-Katomaron (`visitor-counter`) — Standard Bottleneck & Efficiency Report

**Date**: 2026-12-29  
**Mode**: Read-only evaluation (no source code modified)  
**Hard Constraint**: **YOLO model version (`yolov8n-face.onnx`) cannot be changed or upgraded.** Every optimization opportunity in this report operates strictly within the existing YOLOv8n-face + ArcFace `w600k_mbf.onnx` architecture.

---

## 1. Executive Summary

On a 6-core / 12-thread AMD Ryzen 5 5600H, the unmodified `visitor-counter` pipeline runs at **0.33× to 0.40× real time** (`8.32–12.04 fps` against `25.03–29.97 fps` video), takes **3.97–6.16 seconds typical per-frame latency (`p50`)**, consumes **718–766 CPU-seconds** per 60 seconds of video, and spikes to **1,705 MB peak RSS** on an 8-second 4K clip.

**The YOLO architecture itself is NOT the primary bottleneck.** Most latency, CPU burn, and memory waste come from **runtime plumbing around YOLO and ArcFace**:

1. **ONNX `InferenceSession` recreated from disk on every single `detect()` call** (`vcount/detector.py:51-52`) — reloads & recompiles the 12.3 MB model graph 751+ times per 60 s video (up to 1,502 times on empty scenes).
2. **Double-inference mirror fallback on empty frames** (`vcount/pipeline.py:58-62`) — copies a full 2.7K/4K frame and reloads/runs YOLO a *second* time whenever zero raw detections occur. That made the **empty** 60 s video (`8.32 fps`) **slower** than the **6-visitor** 60 s video (`9.23 fps`).
3. **48-frame raw BGR prefetch queue** (`vcount/pipeline.py:120, 163`) — holds **~561 MiB** (2.7K) or **~1,139 MiB** (4K) in RAM and adds **4–6 seconds of pure queue dwell time** to `read_t`→processed latency.
4. **Synchronous zlib-compressed full-frame PNG writes in the hot loop** (`vcount/store.py:123-126`) — wrote **67.23 MB** of PNGs for a 38.48 MB 8-second video and **34.92 MB** for a 12.28 MB 60-second video.
5. **Unbounded `Gallery.add()` list leak + duplicate dot products** (`vcount/recognition.py:33-38`, `vcount/pipeline.py:104, 111`) — drives repeated full `np.stack` rebuilds and degrades active-scene throughput over time (`9.31 → 8.38 fps`, **−10%**).
6. **Thread oversubscription** (`vcount/models.py:17-23`) — `ORT_PARALLEL` with `intra=12` + `inter=12` + OpenCV `12` threads + `Prefetcher` on a 6-core CPU.

---

## 2. Environment, Hardware, Python & Complete Package Versions

### 2.1 Host Hardware & OS

| Component | Exact Value |
| --- | --- |
| **OS** | `Windows-11-10.0.26300-SP0` |
| **CPU** | `AMD Ryzen 5 5600H with Radeon Graphics` — **6 physical cores / 12 logical processors**, 3,301 MHz base |
| **RAM** | `16,473,231,360` bytes (**15.34 GiB** / 16 GB nominal) |
| **GPUs (unused)** | `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM) + `AMD Radeon(TM) Graphics` (512 MB) |
| **FFmpeg / FFprobe** | `9.1-full_build-www.gyan.dev` (built with `gcc 16.2.0`, MSYS2) |
| **Git Repository** | None (`.git` not present in workspace) |

> **CPU-only note**: `README.md` specifies CPU-only execution, and the installed `onnxruntime` wheel exposes only `['AzureExecutionProvider', 'CPUExecutionProvider']`. No CUDA / DirectML provider is installed in this environment.

### 2.2 Python Runtime

| Item | Exact Value |
| --- | --- |
| **Python Version** | `3.13.14 (tags/v3.13.14:fd17997, Jun 10 2026, 13:03:48) [MSC v.1944 64 bit (AMD64)]` |
| **Virtualenv Interpreter** | `F:\Studies\Project\1. Python project\YOLO-Katomaron\visitor-counter\.venv\Scripts\python.exe` |
| **Base Interpreter** | `D:\Python\Python313\python.exe` |
| **Environment Note** | `uv` (`0.11.29`) downloaded CPython `3.12.13`, which Windows Application Control blocked (`os error 4551`). Using the trusted local Python `3.13.14` succeeded with matching `cp313-win_amd64` wheels for every pinned package in `requirements.txt`. |

### 2.3 Complete Installed Packages (`visitor-counter/.venv`)

Every direct and transitive package currently installed in the virtual environment:

| Package | Installed Version | Role | Direct (`requirements.txt`)? |
| --- | --- | --- | --- |
| `numpy` | `2.3.5` | Array math, image buffers, NMS, cosine similarity, Umeyama alignment | Yes |
| `onnx` | `1.23.2` | Dynamic H/W graph rewrite in `scripts/download_models.py` | Yes |
| `onnxruntime` | `1.31.1` | CPU inference (`CPUExecutionProvider`) for detector & recognizer | Yes |
| `opencv-python-headless` | `4.14.0.94` (`cv2.__version__ == 4.14.0`) | Video decode, resize, affine warp, Laplacian sharpness, JPEG/PNG encoding (default `threads=12`, `optimized=True`) | Yes |
| `psutil` | `7.2.2` | External CPU & RSS sampling in `eval.py` (0.2 s interval) | Yes |
| `pytest` | `9.1.1` | Test runner | Yes |
| `colorama` | `0.4.6` | Transitive (`pytest`) | No |
| `flatbuffers` | `26.12.11` | Transitive (`onnxruntime`) | No |
| `iniconfig` | `2.3.1` | Transitive (`pytest`) | No |
| `ml_dtypes` | `0.7.0` | Transitive (`onnx`) | No |
| `packaging` | `26.4` | Transitive (`onnxruntime`, `pytest`) | No |
| `pip` | `26.3.1` | Package installer | No |
| `pluggy` | `1.7.0` | Transitive (`pytest`) | No |
| `protobuf` | `7.37.1` | Transitive (`onnx`) | No |
| `Pygments` | `2.21.1` | Transitive (`pytest`) | No |
| `typing_extensions` | `4.16.0` | Transitive (`onnx`) | No |

### 2.4 Development Tools Status (Outside `.venv`)

| Tool | Version / Status | Location |
| --- | --- | --- |
| `graphify` (`graphifyy`) | `0.9.18` (installed) | `D:\Python\Python313\Scripts\graphify.exe`, `C:\Users\moham\.local\bin\graphify.exe` |
| `Playwright` (npm global) | `1.66.1` (installed, JS only) | `D:\npm\Packages\playwright.cmd` |
| `Ponytail` | Skills installed (no CLI) | `C:\Users\moham\.agents\skills\` |
| `uv` | `0.11.29` (installed) | WinGet (`astral-sh.uv`) |
| `ICM` | Not installed | Upstream: `https://github.com/rtk-ai/icm` |
| `autocompact` | Not installed | `sasa-fajkovic/better-auto-compact` (macOS/Linux only); `AutoCompact/AutoCompact` (research repo) |

### 2.5 Project Models & Checksums (`visitor-counter/models/`)

| File | Size (Bytes) | Source & SHA-256 |
| --- | ---: | --- |
| `yolov8n-face.onnx` | `12,337,649` (11.77 MiB) | `hpc203/yolov8-face-landmarks-opencv-dnn` (commit `3deb14bb...`); dynamic H/W rewrite applied by `download_models.py`; source SHA-256 `d22820ff...52afeb5` |
| `w600k_mbf.onnx` | `13,616,099` (12.99 MiB) | InsightFace `buffalo_s.zip` v0.7; member SHA-256 `9cc6e4a7...9eb4f` |

### 2.6 Project Python Module Inventory (`visitor-counter/`)

| Module Path | Size | Lines | Primary Responsibility |
| --- | ---: | ---: | --- |
| `run.py` | 1,760 B | 44 | CLI entry point, signal handling, config load, writes `out/metrics.json` |
| `eval.py` | 19,110 B | 352 | External benchmark & integrity-check harness (no ground-truth labels) |
| `scripts/download_models.py` | 2,769 B | 62 | Fetches & SHA-256 verifies ONNX models; marks detector H/W dynamic |
| `vcount/__init__.py` | 0 B | 0 | Package marker |
| `vcount/source.py` | 3,046 B | 72 | `VideoSource` (sequential `cv2.VideoCapture`) & `LiveSource` (latest-frame thread) |
| `vcount/models.py` | 886 B | 21 | Sets `cv2.setNumThreads`, builds ArcFace `InferenceSession`, instantiates `Detector` |
| `vcount/detector.py` | 3,576 B | 71 | YOLOv8n-face letterbox, RGB blob, ONNX inference, sigmoid + DFL decode, NMS |
| `vcount/align.py` | 2,227 B | 46 | Umeyama similarity transform to `112×112`, Laplacian sharpness, `face_quality()` |
| `vcount/recognition.py` | 2,332 B | 44 | `Embedder` (512-d L2-normalized ArcFace) & `Gallery` (cosine similarity) |
| `vcount/tracker.py` | 2,199 B | 47 | Greedy IoU tracker (`iou_threshold=0.3`, `track_max_age_s=1.0`) |
| `vcount/visits.py` | 1,491 B | 36 | Per-`face_id` entry/exit state machine (`exit_grace_s=2.0`) |
| `vcount/pipeline.py` | 8,020 B | 176 | `Prefetcher` (`maxsize=48`), `Pipeline.process()`, `_recognise()`, `finish()`, `run()` |
| `vcount/store.py` | 5,317 B | 111 | SQLite (`visitors.db`), `events.jsonl` (`fsync`), `events.log`, JPEG crops, full-frame PNGs |

### 2.7 Default `config.json`

| Key | Value | Effect |
| --- | ---: | --- |
| `num_threads` | `0` | Resolves to all **12** logical processors |
| `detection_frame_skip` | `2` | Runs detection + recognition every 2nd frame |
| `det_input_size` | `640` | YOLOv8n-face square letterbox input (`640×640`) |
| `det_conf` | `0.5` | Confidence threshold |
| `min_face_px` | `32` | Minimum face bounding-box size |
| `track_max_age_s` | `1.0` | Track expiry in video seconds |
| `exit_grace_s` | `2.0` | Unseen time before emitting `exit` |
| `registration_min_quality` | `0.5` | Minimum `face_quality()` to register a new ID |
| `match_threshold` | `0.4` | Minimum cosine similarity for gallery match |

---

## 3. Architecture & Data Flow (How Video & Frames Are Processed)

```mermaid
flowchart LR
    V["Video File / RTSP<br/>(vcount/source.py)"] -->|"BGR frame + read_t"| Q["Prefetcher Thread<br/>queue.Queue(maxsize=48)<br/>~561 MiB (2.7K) / ~1.11 GiB (4K)"]
    Q -->|"Every frame"| SKIP{"frame_idx % 2 == 0?"}
    SKIP -->|"No (skipped)"| LAT["Record latency<br/>(now - read_t)"]
    SKIP -->|"Yes (det frame)"| DET["Detector.detect()<br/>RECREATES ONNX Session!<br/>(vcount/detector.py:51-52)"]
    DET -->|"if not dets"| MIR["Mirror full frame copy<br/>+ 2nd Detector.detect()<br/>(vcount/pipeline.py:58-62)"]
    DET --> TRK["Greedy IoU Tracker<br/>(vcount/tracker.py)"]
    MIR --> TRK
    TRK --> CROP["crop_face() EVERY frame<br/>(vcount/pipeline.py:75)"]
    CROP --> REC["Align + Sharpness +<br/>ArcFace Embedder + Gallery.match()<br/>+ duplicate Gallery.similarity()<br/>+ leaky Gallery.add()"]
    REC --> VIS["Visits State Machine<br/>(vcount/visits.py)"]
    VIS -->|"entry / exit"| STO["Store<br/>1) SQLite commit (before crop!)<br/>2) JSONL + os.fsync<br/>3) JPEG crop<br/>4) FULL-FRAME PNG (zlib!)"]
    STO --> LAT
```

---

## 4. Baseline Benchmark Data (Unmodified Code)

Three target videos from `Video Datasets/` (23 MP4s, 228.43 MB total) were benchmarked using `eval.py --config visitor-counter/config.json --save-baseline`:

- **Smallest file**: `record_20250620_184605.mp4` — **5.61 MB**, HEVC, `2688×1520`, `r_frame_rate=25/1` (`avg=25.033 fps`), 1,502 frames, 60.0 s.
- **Largest 60 s recording**: `record_20250620_183903.mp4` — **12.28 MB**, HEVC, `2688×1520`, `r_frame_rate=25/1` (`avg=25.033 fps`), 1,502 frames, 60.0 s.
- **Largest file & highest resolution (4K)**: `video_sample1.mp4` — **38.48 MB**, H.264, `3840×2160`, `29.97 fps` (`30000/1001`), 240 frames, 8.008 s.

### 4.1 Complete Metrics Table

| Metric | Smallest (`record_20250620_184605.mp4`) | Largest 60 s (`record_20250620_183903.mp4`) | Largest / 4K (`video_sample1.mp4`) |
| --- | ---: | ---: | ---: |
| **Frames read / processed** | 1,502 / 1,502 | 1,502 / 1,502 | 240 / 240 |
| **Wall time (`metrics.json`)** | 180.47 s | 162.69 s | 19.94 s |
| **Wall time end-to-end (`eval.py`)** | 180.93 s | 163.17 s | 20.43 s |
| **Throughput (FPS)** | **8.32 fps** | **9.23 fps** | **12.04 fps** |
| **Real-time factor** | **0.33× RT** | **0.37× RT** | **0.40× RT** |
| **Latency p50** | **6,088.2 ms** | **6,159.0 ms** | **3,973.8 ms** |
| **Latency p95** | **6,384.2 ms** | **6,642.2 ms** | **4,394.4 ms** |
| **Latency max (worst)** | **6,847.5 ms** | **6,903.2 ms** | **4,588.0 ms** |
| **CPU-seconds** | **718.1 s** | **766.2 s** | **95.8 s** |
| **Avg busy cores (% of 12)** | 3.97 (33.1%) | 4.70 (39.1%) | 4.69 (39.1%) |
| **Peak RSS memory** | **898 MB** | **909 MB** | **1,705 MB** |
| **Memory growth (rate)** | −3.3 MB (−1.55 MB/min) | +1.3 MB (+0.67 MB/min) | −751.9 MB (−3,162.28 MB/min)* |
| **Events / Unique visitors** | 0 / 0 | 12 / 6 | 12 / 6 |
| **Full-frame PNGs (`logs/frames/`)** | 0 (0.00 MB) | **11 (34.92 MB)** | **9 (67.23 MB)** |
| **Output integrity check** | **FAIL** (`no events in events.jsonl`) | **PASS** | **PASS** |

*\*Negative memory growth on the 8 s 4K clip occurs because the 48-frame queue fills immediately (~1.11 GiB) and then drains as EOF arrives.*

### 4.2 Throughput Profile Across the Run (`fps_by_tenth`)

| Video | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 | T1→T10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `record_184605` (0 visitors) | 7.63 | 8.24 | 8.20 | 8.23 | 8.77 | 8.10 | 8.04 | 8.43 | 8.37 | 9.44 | +24% (flat ~8.2 fps) |
| `record_183903` (6 visitors) | 9.31 | 8.03 | 10.84 | **13.33** | 12.07 | 9.74 | 7.96 | 8.00 | 7.78 | 8.38 | **−10%** |
| `video_sample1` (4K, 6 visitors) | 9.09 | 11.25 | 12.52 | 10.52 | 12.59 | 14.14 | 9.64 | 14.42 | 13.71 | 16.49 | +81% (queue drain) |

Notice **`record_183903` peaks at `13.33 fps` in T4** when faces are actively present (suppressing the mirror fallback), then **falls to `7.78–8.38 fps` in T7–T10** (mirror fallback resumes on empty frames + gallery leak/rebuild overhead grows).

### 4.3 Accuracy Metrics Caveat

`eval.py` **does not compute detection or re-ID accuracy** (no ground-truth labels exist in the repository). It only validates internal output consistency: every `entry` has an `exit`, and every event has a JPEG crop, a SQLite row, and a line in `events.log`. True accuracy metrics (**Precision, Recall, IDF1, MOTA, unique-count error**) require annotated ground truth for these videos.

---

## 5. Deep-Dive: Why Latency & Compute Power Are So High (Every Corner Explained)

Remember: **YOLOv8n-face itself is NOT changed.** Every item below explains *why* the current code burns excessive CPU, RAM, disk I/O, and latency.

### 5.1 Critical Bottlenecks

#### C1. ONNX `InferenceSession` Recreated on Every `detect()` Call
- **Where**: `vcount/detector.py:51-52` (and `vcount/models.py` fails to pass a session or `num_threads`).
- **What happens**: On every detection frame, `Detector.detect()` calls:
  - `ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])`
  - `session.get_inputs()[0].name`
- **Why it destroys latency & CPU**:
  - Reads `yolov8n-face.onnx` (12.3 MB), parses protobuf, runs ONNX Runtime graph optimization passes, and allocates execution arenas **from scratch on every detection frame** — ~751 times for a 60 s video (and **up to 1,502 times** on an empty video due to C2/H1!).
  - Completely ignores `vcount/models.py`'s `SessionOptions` and `num_threads`.
  - Explains why CPU usage sits at **718–766 CPU-seconds** for 60 s of video (~12× real-time CPU time spent just to run at 0.33×–0.37× real time!).

#### C2. Synchronous Full-Frame Zlib-Compressed PNG Writes on the Hot Thread
- **Where**: `vcount/store.py:123-126`, called at `vcount/pipeline.py:79, 82`.
- **What happens**: Every entry/exit triggers `cv2.imwrite(str(path), frame)` on the full **2688×1520** or **3840×2160** frame inside the main processing thread.
- **Measured evidence**:
  - `video_sample1.mp4` (38.48 MB, 8 s): **9 full-frame 4K PNGs = 67.23 MB** (**1.75× larger than the source video!**).
  - `record_20250620_183903.mp4` (12.28 MB, 60 s): **11 full-frame 2.7K PNGs = 34.92 MB** (**2.84× larger than the source video!**).
- **Hidden bug**: `README.md` never documents `logs/frames/`, `eval.py` never validates it, and `pipeline.finish()` omits `save_frame()` — so **3 of 12** events in `video_sample1.mp4` and **1 of 12** events in `record_183903` have no PNG.

#### C3. Unbounded Memory Leak & Progressive O(N) Slowdown in `Gallery.add()`
- **Where**: `vcount/recognition.py:33-38`, called at `vcount/pipeline.py:111`.
- **What happens**:
  ```python
  lst = self.embs.setdefault(face_id, [])
  lst.append(emb.astype(np.float32))
  if len(lst) > self.max_per_id:
      lst = lst[:1] + lst[2:]  # rebinds local variable; NEVER truncates self.embs[face_id]!
  self._matrix = None
  ```
- **Why it destroys long-run efficiency**:
  - Every matched detection frame with `own >= threshold` appends a 512-d `float32` vector forever.
  - Setting `self._matrix = None` forces a **full `np.stack` + `np.array` rebuild** on every subsequent `gallery.match()`.
  - Over hours or days of continuous CCTV operation, both RAM and per-frame dot-product cost grow **without bound**.

#### C4. Crash-Consistency Bug: DB Commit Before JPEG Crop Write
- **Where**: `vcount/store.py:98` (`self.db.commit()`) vs `vcount/store.py:113` (crop write in `flush()`).
- **What happens**: SQLite records the event and commits **before** the JPEG crop hits disk. A kill/power-loss right after commit leaves a dangling crop reference in `visitors.db` (failing `eval.py --kill-after`).

---

### 5.2 High Bottlenecks

#### H1. Mirrored Full-Frame Copy & Second Full `detect()` Pass on Empty Frames (+ Filter Bug)
- **Where**: `vcount/pipeline.py:58-62`.
- **What happens**: Whenever zero raw detections occur, the pipeline executes `np.ascontiguousarray(frame[:, ::-1])` — copying **~11.7 MiB** (2.7K) or **~23.7 MiB** (4K) — and runs a **second full `Detector.detect()`** (reloading ONNX a second time!).
- **Measured proof**: `record_20250620_184605.mp4` (0 visitors) ran at **8.32 fps** (avg 8.2 fps, flat), **slower** than `record_20250620_183903.mp4` (**9.23 fps**, peaking at **13.33 fps** when faces are visible).
- **Logic bug**: `if not dets:` executes *before* filtering by `d.size >= self.min_face_px`, so any sub-threshold false positive suppresses the mirror fallback even when zero valid faces remain.

#### H2. Redundant Alignment, Embedding & Duplicate Gallery Similarity Math
- **Where**: `vcount/pipeline.py:85-111`, `vcount/recognition.py:40-41`.
- **What happens**:
  - Every tracked face on every detection frame re-runs `align_face`, Laplacian `sharpness`, `embedder.embed`, and `gallery.match`.
  - For already-identified tracks, line 104 then calls `gallery.similarity(tr.face_id, emb)`, which re-runs `np.stack(self.embs[face_id]) @ emb` **even though `gallery.match(emb)` on line 91 already computed dot products against every embedding of every `face_id`.**

#### H3. 48-Frame Raw BGR Prefetch Queue: Memory Spike, Latency Inflation & RTSP Bug
- **Where**: `vcount/pipeline.py:120, 163`, `vcount/source.py:34, 40-88`.
- **Exact math**:
  - 2.7K (`2688×1520×3` B): `12.26 MB/frame × 48` = **588 MB (561.1 MiB)** of raw buffers. Measured peak RSS: **898–909 MB**.
  - 4K (`3840×2160×3` B): `24.88 MB/frame × 48` = **1,194 MB (1,139.1 MiB)** of raw buffers. Measured peak RSS: **1,705 MB**.
- **Latency illusion & real delay**: `read_t` is stamped inside the decoder thread (`vcount/source.py:34`). When processing (`8.3–12.0 fps`) is slower than decode, the queue stays **100% full (48 frames)**. Every frame sits in memory waiting for 48 frames ahead of it:
  - At `8.32 fps`: `48 / 8.32 = 5.77 s` queue dwell → measured `p50 = 6.09 s`!
  - At `12.04 fps`: `48 / 12.04 = 3.99 s` queue dwell → measured `p50 = 3.97 s`!
- **RTSP live-stream bug**: `pipeline.run()` unconditionally wraps `LiveSource` in this 48-frame FIFO `Prefetcher`, defeating `LiveSource`'s latest-frame-only design and feeding up to 48 stale frames into live streams.

#### H4. Thread Oversubscription on 6-Core CPU
- **Where**: `vcount/models.py:17-23`.
- **What happens**: With `num_threads: 0`, the code sets:
  - `ORT_PARALLEL` with `intra_op_num_threads = 12` **and** `inter_op_num_threads = 12`
  - `cv2.setNumThreads(12)`
  - Plus the `Prefetcher` decode thread (and OS scheduler threads)
- **Effect**: Dozens of runnable threads contend on **6 physical cores** (12 SMT threads). Yet average busy cores stayed at only **3.97–4.70 cores (33–39% of logical cores)** — classic lock/spin/session-init contention with low useful throughput.

---

### 5.3 Medium Bottlenecks & Edge-Case Flaws

| ID | File & Lines | Flaw | Impact |
| --- | --- | --- | --- |
| **M1** | `vcount/pipeline.py:75` | Calls `crop_face(frame, tr.det.bbox)` for **every tracked face on every detection frame**, even though crops are only written on `entry`/`exit`. | Wasted per-frame allocations & memcpy. |
| **M2** | `vcount/store.py:81, 98, 106, 110` | Individual SQLite `commit()` per `add_face()`/`add_event()` (no WAL mode), `os.fsync()` on `events.jsonl` inside `flush()`, and `path.parent.mkdir(parents=True, exist_ok=True)` on every event. | High disk-sync latency & syscall overhead under bursty crowds. |
| **M3** | `vcount/pipeline.py:113-117, 181-183` | `wall = time.perf_counter() - start` stops **before** `pipeline.finish()`. `finish()` also skips `save_frame()`. | EOF exit persistence excluded from `wall_s`; missing PNGs for EOF exits. |
| **M4** | `vcount/store.py:124` | `save_frame()` formats `{ev.video_time_s:.2f}` without `round(..., 2)` (unlike `add_event()` at line 85) and partitions folders by wall-clock `datetime.now():%Y-%m-%d`. | Filename/DB timestamp mismatch; midnight folder splits. |
| **M5** | `vcount/detector.py:56, 58` | Assumes square output grid (`self.size // out.shape[2]`); sigmoid lacks overflow clipping. | Breaks on non-square inputs; numerical warnings on extreme logits. |
| **M6** | `vcount/tracker.py:45, 47, 55` | Uses `sorted(np.argwhere(...))` and O(N²) identity membership checks (`tr in matched`, `tr not in removed`). | Minor now; scales poorly in dense scenes. |

---

## 6. Why CPU Compute Is So High Even Without Changing YOLOv8n-face

The math of the current pipeline's waste (per 60 s HEVC recording, 1,502 frames, `detection_frame_skip=2`):

1. **751 detection frames** (plus up to **751 mirror retries** on empty scenes = **1,502 ONNX model reloads + inferences**).
2. **4K/2.7K software video decode on CPU** (`cv2.VideoCapture` + FFmpeg software HEVC/H.264 decode, no hardware decode).
3. **Full-frame resize (`2688×1520` / `3840×2160` → `640×640`)** using `INTER_AREA` + RGB conversion on CPU every detection frame (and twice on empty frames).
4. **Thread contention** (`12` ORT intra + `12` ORT inter + `12` OpenCV threads on 6 physical cores).
5. **ArcFace re-embedding + duplicate `np.stack` similarity math** on already-identified tracks every detection frame.
6. **Synchronous zlib PNG compression** of full 2.7K/4K frames on the hot thread (35–67 MB per video).

Fixing **only the software plumbing around the unchanged `yolov8n-face.onnx`** (no model upgrade required) addresses every major driver of latency, CPU burn, and RAM usage.

---

## 7. Prioritized Optimization Roadmap (For Future Approved Work)

| Priority | Change (No YOLO Version Change) | Files | Expected Impact |
| --- | --- | --- | --- |
| **P0** | Reuse a single `ort.InferenceSession` + cached input name with `SessionOptions` in `Detector` | `vcount/detector.py`, `vcount/models.py` | Largest CPU & throughput win (eliminates 751–1,502 model reloads per minute) |
| **P0** | Fix `Gallery.add()` in-place truncation (`del self.embs[face_id][1]`) & reuse `gallery.match()` score instead of calling `similarity()` | `vcount/recognition.py`, `vcount/pipeline.py` | Eliminates unbounded RAM leak & O(N) slowdown |
| **P0** | Remove or make `save_frame()` optional/async (JPEG if kept) | `vcount/store.py`, `vcount/pipeline.py` | Cuts 35–67 MB synchronous zlib I/O per video |
| **P1** | Shrink `Prefetcher` queue (e.g. `4–8` frames) and bypass it for `LiveSource` | `vcount/pipeline.py` | Cuts peak RSS from 1.7 GB and slashes queue-dwell latency |
| **P1** | Fix `Store` write ordering (write crop before DB commit) + enable SQLite WAL + cache created dirs | `vcount/store.py` | Fixes crash-consistency bug & reduces disk-sync stalls |
| **P1** | Tune ORT/OpenCV threads (`ORT_SEQUENTIAL`, `intra=6` or `4`, `inter=1`, `cv2.setNumThreads(2–4)`) | `vcount/models.py` | Eliminates thread oversubscription on 6 physical cores |
| **P2** | Gate/remove mirror fallback & fix filter order (`min_face_px` before `if not dets:`) | `vcount/pipeline.py` | Removes 2× cost on empty frames |
| **P2** | Lazy `crop_face()` only on entry/exit; skip re-embedding high-confidence established tracks periodically; clean `tracker.py` sets | `vcount/pipeline.py`, `vcount/tracker.py` | Further CPU trimming in crowded scenes |

---

## 8. What Was Skipped / Risks to Know

- **Skipped**: No code changes were made, no `eval.py --kill-after` run was executed (deferred to optimization verification), and no `graphify-out/` graph was built in the repo root (to avoid adding extra files during a read-only evaluation).
- **Risks**:
  - Without ground-truth labels, future optimizations can prove **speedup + event consistency** via `eval.py --baseline`, but **not** true detection/re-ID accuracy regression.
  - Because `visitor-counter/` is not a git repository, initialize git (or snapshot `visitor-counter/`) before applying optimizations so diffs can be tracked and reverted cleanly.
