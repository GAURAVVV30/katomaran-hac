# YOLO-Katomaran — Unique Visitor Counter (Version 2)

CPU-first unique visitor counter for recorded video files and live RTSP camera streams. Each frame runs through **YOLOv8n-face** (5-landmark face detection) → **IoU tracking** (or optional ByteTrack/person-driven tracking) → **InsightFace ArcFace (`w600k_mbf`)** face embedding → cosine similarity gallery matching / registration → paired **entry / exit** events written atomically to SQLite, JSONL, human-readable logs, and JPEG face crops.

Includes:
- **`visitor-counter/`** — CLI pipeline (`run.py`), label-free scorecard & crash-recovery evaluator (`eval.py`), and ONNX Runtime CPU engine (`vcount/`).
- **`frontend/`** — Zero-build web studio (`server.py` + `static/`) with SSE live telemetry, video upload, RTSP stream controls, face-crop gallery, and SQLite ↔ JSONL ↔ log integrity indicators.
- **`live-streaming/`** — MediaMTX configuration (`mediamtx.yml`) and pure-Python RTSP/TCP fallback broker (`rtsp_server.py`) with a MediaMTX-compatible `/v3/paths/list` control API.

> **Default configuration (`visitor-counter/config.json`)** is face-only (`"person_tracking_enabled": false`). Optional person-driven tracking (`yolov8n.onnx`) and ByteTrack+torso fallback remain opt-in and off by default.

---

## Architecture

```mermaid
flowchart LR
    SRC["Video File / RTSP Stream<br/>(vcount/source.py)"] -->|"BGR frames + PTS<br/>(Prefetcher depth=2 for files;<br/>latest-frame only for RTSP)"| GATE{"Frame Skip (N=2)<br/>& Motion Gate<br/>(heartbeat 1.0s)"}
    GATE -->|"Detected frame"| DET["YOLOv8n-face<br/>(ONNX Runtime CPU)<br/>yolov8n-face.onnx"]
    DET --> TRK["IoU Tracker<br/>(vcount/tracker.py)"]
    TRK --> REC["5-pt Align → Quality Gate<br/>→ ArcFace w600k_mbf<br/>→ Gallery Match / Register"]
    REC --> VIS["Visits State Machine<br/>(entry / exit grace = 2.0s)"]
    VIS --> STO["Atomic Store<br/>1. Temp+fsync+rename JPEG<br/>2. SQLite WAL INSERT OR IGNORE<br/>3. fsync JSONL + events.log"]
    STO --> UI["Frontend Studio<br/>(frontend/server.py)<br/>HTTP + SSE Telemetry"]
    MTX["MediaMTX / Python<br/>RTSP/TCP Broker<br/>:8554 / API :9997"] -.->|"RTSP/TCP"| SRC
```

---

## Quick Start — Verified Fedora Live Webcam RTSP Workflow (3 Terminals)

This is the verified startup procedure for live webcam monitoring on Fedora Linux. **Keep all three terminals open and running** in the order shown below during live monitoring. `python start.py` does **not** start the FFmpeg webcam publisher automatically.

### Prerequisites

- Fedora / Linux environment.
- FFmpeg installed with V4L2 input support (`-f v4l2`) and the `libopenh264` encoder.
- Webcam available and accessible at `/dev/video0` *(note: the device path may differ on another machine, e.g., `/dev/video1` or `/dev/video2`; verify permissions and check available devices before running)*.
- Project Python dependencies and ONNX model files installed (see [Installation & Dependencies](#installation--dependencies) and [Model Setup & Licensing](#model-setup--licensing)).

### Startup Order

#### Terminal 1 — MediaMTX RTSP Server

Starts the MediaMTX RTSP broker using `live-streaming/mediamtx.yml` (RTSP on `:8554`, HTTP control API on `:9997`, RTP/RTCP UDP on `:8002`/`:8003`).

```bash
cd ~/Downloads/v2/YOLO-Katomaran
./live-streaming/mediamtx/mediamtx live-streaming/mediamtx.yml
```

#### Terminal 2 — FFmpeg Webcam Publisher

Captures `/dev/video0` at `1280x720` (`8 fps`), encodes the video as H.264 using `libopenh264` (`yuv420p`, `1000k`, GOP `16`), and publishes it over RTSP/TCP to `rtsp://127.0.0.1:8554/live`.

```bash
cd ~/Downloads/v2/YOLO-Katomaran
ffmpeg -f v4l2 \
  -framerate 8 \
  -video_size 1280x720 \
  -i /dev/video0 \
  -an \
  -c:v libopenh264 \
  -pix_fmt yuv420p \
  -b:v 1000k \
  -g 16 \
  -f rtsp \
  -rtsp_transport tcp \
  rtsp://127.0.0.1:8554/live
```

#### Terminal 3 — Application and Dashboard

Starts the web application and dashboard, which detects the running MediaMTX API on `:9997` and consumes `rtsp://127.0.0.1:8554/live` when live monitoring is selected. *(Note: this command does not launch the FFmpeg webcam publisher automatically.)*

```bash
cd ~/Downloads/v2/YOLO-Katomaran
python start.py
```

### Service Endpoints & Stream Verification

- **Dashboard:** http://127.0.0.1:8000
- **RTSP stream:** `rtsp://127.0.0.1:8554/live`
- **MediaMTX API:** http://127.0.0.1:9997/v3/paths/list

Verify that the live stream is published and active:

```bash
curl -s http://127.0.0.1:9997/v3/paths/list
```

Expected result: the `live` path appears in `items` with `"available": true` and `"online": true`.

### Shutdown

Stop each running service using `Ctrl+C` in its respective terminal:
1. Terminal 2 — FFmpeg webcam publisher.
2. Terminal 3 — Application and dashboard (`start.py`).
3. Terminal 1 — MediaMTX RTSP server.

---

## Quick Start (Universal Startup Command — Video Files & Dashboard)

For video file processing, testing, or starting the dashboard with `start.py` from `YOLO-Katomaron/` on **both Windows and Linux** *(for live webcam streaming on Fedora, use the three-terminal workflow above so FFmpeg publishes `/dev/video0` to MediaMTX)*:

```bash
python start.py
```

`start.py` is stdlib-only and orchestrates the full project automatically: checks/creates `visitor-counter/.venv` (preferring Python 3.11/3.12), installs pinned dependencies if missing, downloads missing ONNX models, detects native MediaMTX (`external-mediamtx` on `:9997`, bundled `live-streaming/mediamtx/mediamtx[.exe]`, or `mediamtx` on `PATH`; falls back to `rtsp_server.py` if unavailable), starts `frontend/server.py`, waits for health checks, and opens the browser.

*(If `python` is not aliased on your Linux distribution, use `python3 start.py`.)*

All underlying entry points (`visitor-counter/run.py`, `visitor-counter/eval.py`, `frontend/server.py`, and `live-streaming/rtsp_server.py`) remain intact and directly usable.

```bash
python start.py                 # Start full web app + RTSP broker + open browser
python start.py --no-browser    # Start full stack without opening the browser
python start.py --check         # Verify venv, dependencies, entry points, and models
python start.py --setup-only    # Prepare venv, dependencies, and models only
python start.py --test          # Run pytest frontend/tests -v
python start.py --source "video.mp4" --out out/                  # Orchestrates visitor-counter/run.py
python start.py --eval --source "video.mp4" --out out_eval/      # Orchestrates visitor-counter/eval.py
```

---

## Repository Structure

```text
YOLO-Katomaron/
├── start.py                        # Universal cross-platform launcher (stdlib-only orchestrator)
├── README.md                       # Root hackathon documentation (this file)
├── RESULTS.md                      # Baseline, final, 23-video & RTSP benchmark results
├── AGENTS.md                       # Repo conventions
├── visitor-counter/
│   ├── run.py                      # CLI entry point (video file or rtsp:// URL)
│   ├── eval.py                     # Label-free scorecard, baseline diff & crash-recovery harness
│   ├── config.json                 # Final default face-only config (person_tracking_enabled: false)
│   ├── requirements.txt            # Pinned Python dependencies
│   ├── scripts/download_models.py  # Downloads & SHA-256 verifies detector + recognizer
│   ├── models/                     # ONNX weights (yolov8n-face, w600k_mbf, optional yolov8n)
│   ├── vcount/                     # Core pipeline modules (source, models, detector, align,
│   │                               #   recognition, tracker, visits, pipeline, store, person_detector)
│   ├── report/                     # Detailed engineering & benchmark reports
│   └── README.md                   # Backend module reference
├── frontend/
│   ├── server.py                   # Stdlib ThreadingHTTPServer + SSE job manager
│   ├── live.py                     # MediaMTX / Python RTSP broker & FFmpeg test publisher manager
│   ├── telemetry.py                # Pure telemetry parser & consistency verifier
│   ├── static/                     # Zero-build HTML/CSS/ES6 UI (flat Lime palette)
│   ├── tests/                      # pytest unit/compliance tests + Playwright UI scripts
│   ├── runs/                       # Saved job outputs (contains verified sample runs)
│   └── README.md                   # Frontend reference
├── live-streaming/
│   ├── mediamtx.yml                # Local MediaMTX config (RTSP :8554, API :9997)
│   ├── rtsp_server.py              # Pure-Python RTSP/TCP fallback broker
│   └── mediamtx/                   # Place MediaMTX binary here (optional on Linux/Windows)
└── Video Datasets/                 # Place evaluation MP4 files here (not bundled / git-ignored)
```

---

## Installation & Dependencies

- **Python**: `3.11` or `3.12` recommended (`3.13` also verified on Windows in benchmark reports).
- **FFmpeg**: Optional for CLI file runs; required for `eval.py --repeat N` and the frontend's local RTSP test feed publisher.
- **Core Python packages** (`visitor-counter/requirements.txt`):
  - `numpy==2.3.5`
  - `onnx==1.23.2`
  - `onnxruntime==1.31.1` (CPU `CPUExecutionProvider`)
  - `opencv-python-headless==4.14.0.94`
  - `psutil==7.2.2`
  - `pytest==9.1.1`

> No extra packages are required for `frontend/server.py` or `live-streaming/rtsp_server.py` — both use the same `visitor-counter/.venv` plus Python stdlib.

### Linux / Fedora Setup

Run from the `YOLO-Katomaron/` directory:

```bash
# Install Python 3.11 and FFmpeg if not already installed
sudo dnf install python3.11 ffmpeg

# Create virtual environment and install pinned dependencies
python3.11 -m venv visitor-counter/.venv
source visitor-counter/.venv/bin/activate
pip install -r visitor-counter/requirements.txt

# Download & verify models (skip if visitor-counter/models/*.onnx are already present)
python visitor-counter/scripts/download_models.py
```

### Windows Setup (PowerShell)

Run from the `YOLO-Katomaron\` directory:

```powershell
python -m venv visitor-counter\.venv
.\visitor-counter\.venv\Scripts\Activate.ps1
pip install -r visitor-counter\requirements.txt

# Download & verify models (skip if visitor-counter\models\*.onnx are already present)
python visitor-counter\scripts\download_models.py
```

> If `ffmpeg` is not installed on Windows, install it with `winget install Gyan.FFmpeg` and reopen your terminal.

---

## Model Setup & Licensing

| File | Size | Purpose | Default Config | Source & License |
| --- | ---: | --- | :---: | --- |
| `visitor-counter/models/yolov8n-face.onnx` | `12,337,649` B | Face detection + 5 landmarks | **Enabled** | [hpc203/yolov8-face-landmarks-opencv-dnn](https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn) export of [derronqi/yolov8-face](https://github.com/derronqi/yolov8-face) (GPL-3.0, Ultralytics YOLOv8 AGPL-3.0). Dynamic H/W dims rewritten by `download_models.py`; weights untouched. Source SHA-256: `d22820ff...52afeb5`. |
| `visitor-counter/models/w600k_mbf.onnx` | `13,616,099` B | 512-d ArcFace face embeddings | **Enabled** | InsightFace `buffalo_s` v0.7. **Non-commercial research purposes only** — see [InsightFace license](https://github.com/deepinsight/insightface#license). Member SHA-256: `9cc6e4a7...9eb4f`. |
| `visitor-counter/models/yolov8n.onnx` | `12,809,106` B | Optional person detector | **Disabled** (`person_tracking_enabled: false`) | Loaded only when `person_tracking_enabled` is explicitly set to `true`. |

`visitor-counter/scripts/download_models.py` downloads and verifies the SHA-256 checksums for the two default models (`yolov8n-face.onnx` and `w600k_mbf.onnx`).

---

## CLI Video Execution

Run from `YOLO-Katomaron/visitor-counter/` with the venv activated:

```bash
# Process a video file
python run.py --source "data/record_20250620_190324.mp4" --config config.json --out out/

# Process a live RTSP stream (runs until Ctrl+C / SIGTERM or --stop-file)
python run.py --source "rtsp://127.0.0.1:8554/live" --config config.json --out out_live/
```

On Windows PowerShell without activating the venv:

```powershell
& ".\visitor-counter\.venv\Scripts\python.exe" visitor-counter\run.py --source "Video Datasets\record_20250620_190324.mp4" --config visitor-counter\config.json --out visitor-counter\out
```

Key behaviors:
- Re-running into an existing `--out` directory loads known embeddings from `visitors.db` so returning visitors retain their `face_id` (and idempotent `INSERT OR IGNORE` prevents duplicate event rows).
- Graceful stop (`Ctrl+C`, `SIGTERM`, `SIGBREAK`, or creating the `--stop-file` sentinel) flushes pending events and writes `metrics.json`.
- For **video files**: ending naturally closes open visits at their last observed timestamp (`last_t`). Mid-file interruption does not call `finish()`.
- For **live RTSP streams**: `LiveSource` decodes in a background thread keeping only the latest frame, maintains strictly monotonic `video_time_s` across stuck/NaN/looping PTS values, and auto-reconnects when the stream drops. On graceful stop, `pipeline.finish()` closes open visits stamped at each visitor's last observed timestamp (`last_t`) so every entry has a paired exit.

---

## Evaluator Commands (`eval.py`)

Run from `YOLO-Katomaron/visitor-counter/`:

```bash
# Standard scorecard + output integrity check
python eval.py --source "data/record_20250620_190324.mp4" --config config.json --out out_eval/

# Save a baseline scorecard and events list
python eval.py --source "data/record_20250620_190324.mp4" --config config.json --out out_eval/ --save-baseline baseline.json

# Compare a later run against a saved baseline (speedup + event parity within ±0.25 s)
python eval.py --source "data/record_20250620_190324.mp4" --config config.json --out out_eval/ --baseline baseline.json

# Loop video N times back-to-back without re-encoding (tests long-run drift/leaks; requires ffmpeg)
python eval.py --source "data/record_20250620_190324.mp4" --config config.json --out out_eval/ --repeat 3

# Crash-consistency test (SIGKILL / TerminateProcess right after a DB write, then rerun into --out)
python eval.py --source "data/record_20250620_190324.mp4" --config config.json --out out_eval/ --kill-after 5

# Allow clips with 0 detected visitors to pass structural checks
python eval.py --source "data/record_20250620_184605.mp4" --config config.json --out out_eval/ --allow-empty
```

> `eval.py` performs **structural validation** only (entry/exit pairing, decodable crops, DB ↔ JSONL ↔ `events.log` parity, throughput, latency, CPU, and RSS). It does **not** measure detection Precision/Recall/IDF1/MOTA because no ground-truth label annotations exist for the full dataset.

---

## Frontend Startup

Run from `YOLO-Katomaron/`:

```bash
# Linux / Fedora
visitor-counter/.venv/bin/python frontend/server.py --port 8000
```

```powershell
# Windows PowerShell
& ".\visitor-counter\.venv\Scripts\python.exe" frontend\server.py --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

Features:
- Drag-and-drop video upload (`MP4`, `MOV`, `AVI`, `MKV`, `WebM`, `M4V`) or sample selection from `Video Datasets/`.
- Live RTSP stream check/probe, local FFmpeg test feed publisher, and live monitoring status.
- Real-time SSE progress, CPU/RSS tracking, decile FPS chart, latency bars (`p50`/`p95`/`max`), face quality & cosine similarity histograms, and face-crop gallery.
- Integrity checks across `visitors.db`, `events.jsonl`, `events.log`, JPEG crops, and orphan/temp files.
- Honest accuracy panel explicitly showing `Precision`, `Recall`, `F1`, `IDF1`, `MOTA` as `N/A (needs labels)`.
- Reloadable job history from `frontend/runs/`.

---

## MediaMTX Setup & RTSP Execution

Ports configured in `live-streaming/mediamtx.yml`:
- **RTSP server**: `rtsp://127.0.0.1:8554/<path>` (TCP & UDP enabled; backend defaults to TCP)
- **Control API**: `http://127.0.0.1:9997` (`/v3/paths/list`)

### Option A — External MediaMTX (Recommended when available)

**Start MediaMTX before starting `frontend/server.py`** so the frontend detects it on `http://127.0.0.1:9997` as `external-mediamtx` and does not launch the fallback broker (zero port conflicts):

```bash
# Linux / Fedora: download the MediaMTX release tarball from https://github.com/bluenviron/mediamtx/releases
# and start it externally before launching frontend/server.py (detected automatically as external-mediamtx):
/path/to/mediamtx live-streaming/mediamtx.yml
```

```powershell
# Windows PowerShell
.\live-streaming\mediamtx\mediamtx.exe live-streaming\mediamtx.yml
```

### Option B — Automatic Built-in Python RTSP/TCP Fallback

If no external MediaMTX is already listening on port `9997` and no usable local `mediamtx` binary is found (or if OS policy blocks executing `mediamtx.exe`), `frontend/server.py` automatically launches `live-streaming/rtsp_server.py` on `127.0.0.1:8554` (RTSP/TCP) and `127.0.0.1:9997` (MediaMTX-compatible `/v3/paths/list` API).

### Publishing a Local Test RTSP Stream

With either broker running, publish a looping MP4 over RTSP/TCP using FFmpeg:

```bash
ffmpeg -re -stream_loop -1 -i "path/to/video.mp4" -c:v copy -an -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/live
```

Then run the CLI (`--source rtsp://127.0.0.1:8554/live`) or click **Use Live RTSP** in the frontend.

### Troubleshooting

Run these checks when diagnosing port conflicts or RTSP stream issues:

```bash
sudo ss -lunp | grep -E ':8000|:8002|:8003'
sudo ss -ltnp | grep -E ':8000|:8554|:9997'
curl -s http://127.0.0.1:9997/v3/paths/list
```

**Port reference:**
- **`8554` (TCP):** MediaMTX RTSP server.
- **`9997` (TCP):** MediaMTX HTTP control API.
- **`8000` (TCP):** Frontend dashboard (`frontend/server.py`).
- **`8002` / `8003` (UDP):** Configured MediaMTX RTP / RTCP ports (kept off `8000`/`8001` to avoid colliding with the dashboard).

**Common symptoms:**
- **Empty `items` array** from `/v3/paths/list`: no publisher is currently publishing to the configured RTSP path (verify Terminal 2 is running without errors).
- **`404` for `/live`**: the `live` path is not currently available/published in MediaMTX (confirm the FFmpeg publisher targets `rtsp://127.0.0.1:8554/live`).
- **Path is `online: true` but no frames are received**: check the FFmpeg publisher output and verify H.264 decoding (`libopenh264`, `-pix_fmt yuv420p`, `-rtsp_transport tcp`) and `/dev/video0` access.

---

## Configuration Reference (`visitor-counter/config.json`)

Default submitted configuration (**unchanged**):

| Key | Default | Meaning |
| --- | ---: | --- |
| `num_threads` | `0` | CPU threads for ONNX Runtime & OpenCV (`0` = `max(1, cpu_count // 2)` for ORT, `min(4, n)` for OpenCV). |
| `detection_frame_skip` | `2` | Run detection on every N-th frame (`1` = every frame; skipped video frames use `cap.grab()` only). |
| `det_input_size` | `640` | YOLOv8n-face square letterbox input size in pixels (multiple of 32). |
| `det_conf` | `0.5` | Minimum face detector confidence. |
| `min_face_px` | `32` | Faces whose shorter side is smaller than this are ignored. |
| `track_max_age_s` | `1.0` | Seconds a track is kept without a matching detection. |
| `exit_grace_s` | `2.0` | Unseen grace period in seconds before emitting an `exit`. |
| `registration_min_quality` | `0.5` | Minimum crop quality (`0–1`) required for embedding/registration (`min(det.score, size, sharpness, frontalness)`). |
| `match_threshold` | `0.4` | Minimum ArcFace cosine similarity to match an existing `face_id`. |
| `person_tracking_enabled` | `false` | Optional YOLOv8n person-driven tracking (kept `false` by default). |
| `models.detector` | `"models/yolov8n-face.onnx"` | Path to face detector ONNX file (relative to `config.json`). |
| `models.recognizer` | `"models/w600k_mbf.onnx"` | Path to ArcFace recognizer ONNX file (relative to `config.json`). |
| `models.person_detector` | `"models/yolov8n.onnx"` | Optional person detector ONNX file (used only when `person_tracking_enabled: true`). |

Additional code-defaulted optional flags (tunable per job via frontend or custom config JSON):
- `motion_skip` (`true`), `motion_pixel_thresh` (`15`), `motion_min_frac` (`0.005`), `motion_heartbeat_s` (`1.0`) — strided grayscale motion gate comparing against the last detected frame; bypassed whenever any track or open visit exists.
- `mirror_fallback` (`false`) — optional horizontal-flip retry when zero valid faces remain after `min_face_px` filtering.
- `save_full_frames` (`false`) — optional full-frame JPEG snapshots under `logs/frames/` (off by default to avoid disk bloat).
- `bytetrack_torso_enabled` (`false`) — optional ByteTrack + HSV torso fallback (off by default).

---

## Output Format

Each run writes to `--out`:

```text
out/
├── events.jsonl                              # One JSON object per entry/exit event (fsynced)
├── events.log                                # Human-readable tracking/embedding/event log
├── visitors.db                               # SQLite (WAL mode) with faces & events tables
├── metrics.json                              # FPS, wall time, p50/p95/max latency, fps_by_tenth
├── live_status.json                          # Written periodically for live RTSP runs
└── logs/
    ├── entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
    └── exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
```

Required `events.jsonl` schema (preserved identically):

```json
{"face_id": 7, "event": "entry", "video_time_s": 12.48, "bbox": [412, 188, 498, 290], "crop": "logs/entries/2026-12-01/7_entry_12.48.jpg"}
```

SQLite schema (`visitors.db`):

```sql
faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB, id_source TEXT DEFAULT 'arcface')
events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
       x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)
-- UNIQUE INDEX idx_events_unique ON events(face_id, event, video_time_s)
```

Write/recovery ordering (`vcount/store.py`):
1. Write JPEG crop atomically (temp file → `fsync` → retry rename).
2. Execute `INSERT OR IGNORE` and commit SQLite in a single transaction.
3. Append newly committed rows to `events.jsonl` (`fsync`) and `events.log`.
4. On reopen after a crash, drop torn JSONL lines, backfill missing JSONL/log lines from SQLite, and clean up orphaned `.jpg` / `.tmp.jpg` files.

---

## Testing

```bash
# Run unit, server, RTSP, durability & hackathon compliance tests (from YOLO-Katomaron/)
visitor-counter/.venv/bin/python -m pytest frontend/tests -v
```

```powershell
# Windows PowerShell
& ".\visitor-counter\.venv\Scripts\python.exe" -m pytest frontend\tests -v
```

---

## Benchmark Hardware Specifications

### Primary 23-Video Benchmark Machine (Windows — see `RESULTS.md` and `visitor-counter/report/`)
- **OS**: Windows 11 (`10.0.26300`)
- **CPU**: AMD Ryzen 5 5600H — 6 physical cores / 12 logical processors (CPU-only ONNX Runtime `1.31.1`)
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) + AMD Radeon Graphics (**unused** — pipeline runs CPU-only)
- **RAM**: 16 GB nominal (15.34 GiB usable)
- **Python**: `3.13.14`

### Linux Verification Machine (Fedora — live RTSP & `eval.py` re-verification)
- **OS**: Linux (Fedora)
- **CPU**: AMD Ryzen 7 7435HS — 8 physical cores / 16 logical processors (CPU-only ONNX Runtime `1.31.1`)
- **GPU**: NVIDIA GeForce RTX 2050 (**unused** — pipeline runs CPU-only)
- **RAM**: 15 GiB usable
- **Python**: `3.11.18`

---

## Known Limitations

- **Limited ground-truth labels**: Only 1 of 23 dataset videos (`record_20250620_190727.mp4`, visually confirmed as 4 people: 1 frontal/profile + 3 rear-view) has a human count. Supervised metrics (`Precision`, `Recall`, `F1`, `IDF1`, `MOTA`) are reported as `N/A (needs labels)` for the other 22 videos.
- **Rear-view faces in default mode**: Face-only detection misses visitors whose faces are never clearly visible (e.g., `1/4` detected on `record_20250620_190727.mp4` vs `4/4` with optional `person_tracking_enabled: true`).
- **Live session uniqueness scope**: `idx_events_unique(face_id, event, video_time_s)` guarantees exact idempotency per video/DB. Multiple independent RTSP sessions starting at `t=0.00` should use separate `--out` directories.
- **Hardcoded Playwright paths**: `frontend/tests/test_ui*.mjs` currently contain machine-specific Windows Playwright/Chromium paths and require editing before running on another host.
- **Videos not bundled**: `Video Datasets/` is excluded from packaging due to size; download the 23 videos from the link in `visitor-counter/README.md`.
- **MediaMTX binary**: `live-streaming/mediamtx/` is git-ignored; on Linux, either install the Linux `mediamtx` binary or rely on the automatic Python RTSP/TCP fallback.

---

## Sample Output Location

Verified sample outputs (passing `eval.py` `check_output()` with zero discrepancies) are preserved locally in `frontend/runs/` *(git-ignored runtime directory — not included in the Git repository; re-run `python start.py` or `python start.py --source ... --out ...` to generate fresh outputs)*:
- `frontend/runs/f95d9d92151c/` — 4K `video_sample1.mp4` (`6` visitors, `12` events: 6 entries + 6 exits)
- `frontend/runs/0bed8ca24630/` — 2.7K `record_20250620_190727.mp4` (`1` visitor, `2` events: 1 entry + 1 exit, `101.11 fps / 4.04× RT`)
- `frontend/runs/86a1c2b04409/` — Live RTSP stream (`rtsp://127.0.0.1:8554/live`, `2` visitors, `8` events: 4 entries + 4 exits, `764` reconnects)

---

## Hackathon Demonstration Video

[Watch the Project Demonstration](https://drive.google.com/drive/folders/1G75RLX3KDI1ouPNw0SforBkos980u_US?usp=sharing)

---

This project is a part of a hackathon run by https://katomaran.com
