# YOLO-Katomaron Frontend

Lightweight, decoupled web UI for running `visitor-counter/run.py` on uploaded or sample videos with real-time SSE telemetry, progress bars, face crop previews, latency charts, and honest accuracy reporting.

**Palette**: Obsidian `#0B0B0B` · Moss `#1C2A06` · Lime `#C9F31D` · Cream `#F6FFD9` (flat design, zero gradients)

## Quick Start

Uses the existing Python venv in `visitor-counter/.venv/` (no extra packages required):

```bash
# Linux / Fedora
visitor-counter/.venv/bin/python frontend/server.py --port 8000
```

```powershell
# Windows PowerShell
& ".\visitor-counter\.venv\Scripts\python.exe" frontend\server.py --port 8000
```

Open `http://127.0.0.1:8000`. Start any external MediaMTX server *before* launching `server.py` so the frontend detects it on `http://127.0.0.1:9997` without spawning the built-in Python RTSP/TCP fallback broker.

## Architecture

- `server.py` — stdlib `ThreadingHTTPServer` + Server-Sent Events (`/api/jobs/<id>/stream`) launching `visitor-counter/run.py` as a subprocess without modifying `visitor-counter/` or its ONNX models.
- `telemetry.py` — pure parser for `events.log`, `events.jsonl`, `visitors.db`, and `metrics.json`, plus integrity/consistency checks.
- `static/` — zero-build HTML/CSS/ES6 frontend with smooth inline SVG charts and real face crop galleries.
- `live.py` — detects an external MediaMTX server on `:9997`, launches a bundled `live-streaming/mediamtx/mediamtx.exe` on Windows when allowed by OS policy, or falls back transparently to `live-streaming/rtsp_server.py`, plus manages the FFmpeg local test feed publisher.
- `tests/` — pytest suites (`test_telemetry.py`, `test_server.py`, `test_live.py`, `test_compliance.py`) and Playwright UI scripts (`test_ui*.mjs`, `test_live_ui.mjs`).

## Tests

```bash
# Linux / Fedora
visitor-counter/.venv/bin/python -m pytest frontend/tests -v
```

```powershell
# Windows PowerShell
& ".\visitor-counter\.venv\Scripts\python.exe" -m pytest frontend\tests -v
```

> Note: `frontend/tests/test_ui*.mjs` currently contain Windows-specific Playwright/Chromium paths; edit those constants before running on another host.

## Notes on Accuracy Metrics

`visitor-counter/run.py` runs without ground-truth labels. The UI separates:
- **Live unlabeled telemetry**: `face_quality` (lower bound on YOLO `det.score`), ArcFace cosine similarity vs `match_threshold`, track/ID switch counts, and SQLite/JSONL/crop consistency checks.
- **Labeled ground-truth metrics** (`Precision`, `Recall`, `F1`, `IDF1`, `MOTA`): explicitly shown as `N/A (needs labels)`. Use `visitor-counter/eval.py` when annotated labels are available.
