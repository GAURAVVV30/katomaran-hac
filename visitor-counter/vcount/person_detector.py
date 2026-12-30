"""Lightweight YOLOv8n ONNX person detector (COCO class 0 only)."""
import cv2
import numpy as np

from .detector import Detection

PERSON_CLASS_ID = 0


class PersonDetector:
    """YOLOv8 ONNX detector returning only COCO class 0 (person) detections."""

    def __init__(self, session, conf=0.45, nms_iou=0.45, input_size=640):
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            self.input_h, self.input_w = int(shape[2]), int(shape[3])
        else:
            self.input_h = self.input_w = int(input_size)
        if self.input_h % 32 or self.input_w % 32:
            raise ValueError("person detector input dimensions must be multiples of 32")
        self.conf = float(conf)
        self.nms_iou = float(nms_iou)
        self._canvas = np.full((self.input_h, self.input_w, 3), 114, np.uint8)

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        rw, rh = round(w * scale), round(h * scale)
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)

        canvas = self._canvas
        canvas.fill(114)
        canvas[:rh, :rw] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
        out = self.session.run(None, {self.input_name: blob})[0]

        # Standard Ultralytics YOLOv8 output: (1, 84, N) or (1, N, 84).
        pred = out[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # (N, 4 + num_classes)

        scores = pred[:, 4 + PERSON_CLASS_ID]
        keep = scores >= self.conf
        if not keep.any():
            return []

        cx, cy, bw, bh = pred[keep, 0], pred[keep, 1], pred[keep, 2], pred[keep, 3]
        scores = scores[keep].astype(np.float32)

        x1 = (cx - 0.5 * bw) / scale
        y1 = (cy - 0.5 * bh) / scale
        x2 = (cx + 0.5 * bw) / scale
        y2 = (cy + 0.5 * bh) / scale
        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)

        valid = (x2 > x1) & (y2 > y1)
        if not valid.any():
            return []

        boxes = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1).astype(np.float32)
        scores = scores[valid]
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.nms_iou)
        if len(idx) == 0:
            return []
        return [Detection(boxes[i], float(scores[i]), None) for i in np.array(idx).ravel()]
