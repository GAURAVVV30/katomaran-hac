"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from pathlib import Path

from .detector import Detector
from .person_detector import PersonDetector
from .recognition import Embedder


def set_threads(num_threads):
    n = num_threads if num_threads > 0 else max(1, (os.cpu_count() or 2) // 2)
    cv2.setNumThreads(min(4, n))
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    detector = Detector(_session(cfg["models"]["detector"], n), cfg["det_input_size"], cfg["det_conf"])
    embedder = Embedder(_session(cfg["models"]["recognizer"], n))
    return detector, embedder


def load_person_detector(cfg):
    if not cfg.get("person_tracking_enabled", False):
        return None
    models = cfg.get("models", {})
    raw_path = models.get("person_detector") or "models/yolov8n.onnx"
    path = Path(raw_path)
    if not path.is_absolute():
        path = (Path(__file__).resolve().parent.parent / raw_path).resolve()
    n = set_threads(cfg["num_threads"])
    low_thresh = float(cfg.get("person_det_low_thresh", 0.15))
    conf = min(float(cfg.get("person_det_conf", 0.45)), low_thresh)
    return PersonDetector(
        _session(path, n),
        conf=conf,
        nms_iou=float(cfg.get("person_nms_iou", 0.45)),
        input_size=int(cfg.get("person_det_input_size", 640)),
    )
