"""IoU tracker run on detection cycles. Track lifetime is in seconds of video time."""
from dataclasses import dataclass
from itertools import count

import numpy as np


def iou(a, b):
    """IoU matrix between box arrays a (N, 4) and b (M, 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass(eq=False)
class Track:
    track_id: int
    det: object  # latest Detection
    first_t: float
    last_t: float
    first_bbox: np.ndarray
    face_id: int = None
    first_crop: np.ndarray = None
    id_source: str = None  # None | "arcface" | "torso" | "person_only"
    kf: object = None
    pred_bbox: np.ndarray = None
    torso_hist: np.ndarray = None
    hits: int = 1


def _bbox_to_cxcywh(bbox):
    x1, y1, x2, y2 = bbox
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def _cxcywh_to_bbox(state, frame_shape=None):
    cx, cy, w, h = state[:4]
    w = max(1.0, float(w))
    h = max(1.0, float(h))
    x1, y1, x2, y2 = cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h
    if frame_shape is not None:
        fh, fw = frame_shape[:2]
        x1, x2 = float(np.clip(x1, 0, fw)), float(np.clip(x2, 0, fw))
        y1, y2 = float(np.clip(y1, 0, fh)), float(np.clip(y2, 0, fh))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


class _KalmanBox:
    """Constant-velocity 8-state Kalman filter [cx, cy, w, h, vx, vy, vw, vh] in pure NumPy."""

    _H = np.eye(4, 8, dtype=np.float64)
    _I = np.eye(8, dtype=np.float64)

    def __init__(self, bbox):
        z = _bbox_to_cxcywh(bbox)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z
        s = max(z[2], z[3], 10.0)
        self.P = np.diag([
            (0.1 * s) ** 2, (0.1 * s) ** 2, (0.1 * s) ** 2, (0.1 * s) ** 2,
            (0.5 * s) ** 2, (0.5 * s) ** 2, (0.2 * s) ** 2, (0.2 * s) ** 2,
        ])

    def predict(self, dt):
        dt = float(np.clip(dt, 0.0, 1.0))
        if dt <= 0.0:
            return self.x
        F = self._I.copy()
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        s = max(self.x[2], self.x[3], 10.0)
        pos_var = (0.05 * s * max(dt, 0.04)) ** 2
        vel_var = (0.2 * s * max(dt, 0.04)) ** 2
        Q = np.diag([pos_var, pos_var, pos_var, pos_var, vel_var, vel_var, vel_var * 0.25, vel_var * 0.25])
        self.x = F @ self.x
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.P = F @ self.P @ F.T + Q
        return self.x

    def update(self, bbox):
        z = _bbox_to_cxcywh(bbox)
        s = max(z[2], z[3], 10.0)
        r = (0.05 * s) ** 2
        R = np.diag([r, r, r, r])
        y = z - self._H @ self.x
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        I_KH = self._I - K @ self._H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T


def _is_near_edge(bbox, frame_shape, margin_frac=0.03):
    if frame_shape is None:
        return False
    h, w = frame_shape[:2]
    margin = max(20.0, margin_frac * min(h, w))
    x1, y1, x2, y2 = bbox
    return x1 <= margin or y1 <= margin or x2 >= (w - margin) or y2 >= (h - margin)


class Tracker:
    def __init__(self, max_age_s, iou_threshold=0.3):
        self.max_age_s = max_age_s
        self.iou_threshold = iou_threshold
        self.tracks = []
        self._ids = count(1)

    def update(self, dets, t):
        """Associate detections with tracks. Returns (matched tracks, new tracks, removed tracks)."""
        matched, matched_ids, used = [], set(), set()
        if self.tracks and dets:
            m = iou([tr.det.bbox for tr in self.tracks], [d.bbox for d in dets])
            # ponytail: greedy matching by IoU; Hungarian only matters in dense crowds.
            for ti, di in sorted(np.argwhere(m >= self.iou_threshold), key=lambda p: -m[p[0], p[1]]):
                tr = self.tracks[ti]
                if di in used or tr.track_id in matched_ids:
                    continue
                tr.det, tr.last_t = dets[di], t
                tr.hits += 1
                matched.append(tr)
                matched_ids.add(tr.track_id)
                used.add(di)

        new = [Track(next(self._ids), d, t, t, d.bbox.copy()) for i, d in enumerate(dets) if i not in used]
        removed = [tr for tr in self.tracks if tr.track_id not in matched_ids and t - tr.last_t > self.max_age_s]
        removed_ids = {tr.track_id for tr in removed}
        self.tracks = [tr for tr in self.tracks if tr.track_id not in removed_ids] + new
        return matched, new, removed


class ByteTracker:
    """Two-stage ByteTrack (high-score then low-score IoU matching) with a pure-NumPy Kalman filter."""

    def __init__(
        self,
        max_age_s,
        iou_threshold=0.3,
        high_thresh=0.5,
        low_thresh=0.15,
        low_iou_threshold=0.35,
        edge_max_age_s=None,
    ):
        self.max_age_s = float(max_age_s)
        self.iou_threshold = float(iou_threshold)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.low_iou_threshold = float(low_iou_threshold)
        self.edge_max_age_s = float(edge_max_age_s) if edge_max_age_s is not None else max(float(max_age_s), 2.0)
        self.tracks = []
        self._ids = count(1)
        self._last_t = None

    def _match_stage(self, track_indices, dets, det_indices, thresh, matched, matched_ids):
        used_dets = set()
        if not track_indices or not det_indices:
            return used_dets
        tb = [self.tracks[ti].pred_bbox for ti in track_indices]
        db = [dets[di].bbox for di in det_indices]
        m = iou(tb, db)
        for ri, ci in sorted(np.argwhere(m >= thresh), key=lambda p: -m[p[0], p[1]]):
            ti, di = track_indices[ri], det_indices[ci]
            tr = self.tracks[ti]
            if di in used_dets or tr.track_id in matched_ids:
                continue
            d = dets[di]
            tr.kf.update(d.bbox)
            tr.det = d
            tr.pred_bbox = d.bbox.copy()
            tr.last_t = self._last_t
            tr.hits += 1
            matched.append(tr)
            matched_ids.add(tr.track_id)
            used_dets.add(di)
        return used_dets

    def update(self, dets, t, frame_shape=None):
        """Associate detections with tracks. Returns (matched tracks, new tracks, removed tracks)."""
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t

        for tr in self.tracks:
            tr.kf.predict(dt)
            tr.pred_bbox = _cxcywh_to_bbox(tr.kf.x, frame_shape)

        high_idx = [i for i, d in enumerate(dets) if d.score >= self.high_thresh]
        low_idx = [i for i, d in enumerate(dets) if self.low_thresh <= d.score < self.high_thresh]

        matched, matched_ids = [], set()
        # Stage 1: match all active tracks against high-score detections.
        all_t_idx = list(range(len(self.tracks)))
        used_high = self._match_stage(all_t_idx, dets, high_idx, self.iou_threshold, matched, matched_ids)

        # Stage 2: match remaining tracks against low-score detections (partial/edge/turned faces).
        rem_t_idx = [i for i in all_t_idx if self.tracks[i].track_id not in matched_ids]
        self._match_stage(rem_t_idx, dets, low_idx, self.low_iou_threshold, matched, matched_ids)

        # Only unmatched high-score detections start new tracks.
        new = []
        for i in high_idx:
            if i in used_high:
                continue
            d = dets[i]
            tr = Track(
                next(self._ids),
                d,
                t,
                t,
                d.bbox.copy(),
                kf=_KalmanBox(d.bbox),
                pred_bbox=d.bbox.copy(),
            )
            new.append(tr)

        removed = []
        kept = []
        for tr in self.tracks:
            if tr.track_id in matched_ids:
                kept.append(tr)
                continue
            age_limit = (
                self.edge_max_age_s
                if _is_near_edge(tr.pred_bbox if tr.pred_bbox is not None else tr.det.bbox, frame_shape)
                else self.max_age_s
            )
            if t - tr.last_t > age_limit:
                removed.append(tr)
            else:
                kept.append(tr)

        self.tracks = kept + new
        return matched, new, removed
