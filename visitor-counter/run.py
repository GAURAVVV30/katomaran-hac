"""Unique visitor counter.

    python run.py --source <video file | rtsp://...> --config config.json --out <dir>
"""
import argparse
import json
import os
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

from vcount.models import load_models, load_person_detector
from vcount.pipeline import Pipeline, run
from vcount.source import LiveSource, open_source
from vcount.store import Store


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    base = Path(path).resolve().parent
    cfg["models"] = {k: str(base / v) for k, v in cfg["models"].items()}
    return cfg


def _watch_stop_file(stop_file, stop):
    path = Path(stop_file)
    while not stop.is_set():
        if path.exists():
            stop.set()
            return
        time.sleep(0.15)


def _write_json_atomic(path, payload, retries=12, base_delay=0.02):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps(payload, indent=2)
    try:
        tmp.write_text(data, encoding="utf-8")
        for attempt in range(retries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(min(0.1, base_delay * (attempt + 1)))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file or rtsp:// URL")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", required=True, help="output directory (rerunning into it continues it)")
    ap.add_argument("--stop-file", default=None, help="optional sentinel file; creating it stops the run gracefully")
    args = ap.parse_args()

    cfg = load_config(args.config)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: stop.set())
    if args.stop_file:
        threading.Thread(target=_watch_stop_file, args=(args.stop_file, stop), daemon=True).start()

    out_dir = Path(args.out)
    store = Store(out_dir)
    detector, embedder = load_models(cfg)
    person_detector = load_person_detector(cfg)
    pipeline = Pipeline(cfg, detector, embedder, store, person_detector=person_detector)
    source = open_source(args.source)
    live_status_path = out_dir / "live_status.json"

    def _write_live_status(payload):
        payload = {**payload, "updated_at": datetime.now().isoformat(timespec="seconds")}
        try:
            _write_json_atomic(live_status_path, payload)
        except PermissionError:
            pass

    try:
        metrics = run(
            pipeline,
            source,
            stop,
            status_callback=_write_live_status if isinstance(source, LiveSource) else None,
        )
    finally:
        source.close()
        visitors = store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        store.close()

    _write_json_atomic(out_dir / "metrics.json", metrics)
    print(f"{metrics['frames_processed']} frames at {metrics['fps']} fps, {visitors} unique visitors")


if __name__ == "__main__":
    main()
