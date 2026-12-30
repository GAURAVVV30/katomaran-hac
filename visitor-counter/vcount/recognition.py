"""ArcFace embeddings and the per-visitor gallery they are matched against."""
import cv2
import numpy as np


class Embedder:
    """InsightFace ArcFace (w600k_mbf). Takes an aligned 112x112 BGR crop, as InsightFace does."""

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def embed(self, aligned_bgr):
        # Same preprocessing as insightface ArcFaceONNX: (x - 127.5) / 127.5, BGR -> RGB via swapRB.
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        v = out[0][0]
        # Unit length, so the dot product of two embeddings is their cosine similarity.
        return v / np.linalg.norm(v)


class Gallery:
    """A few embeddings per face_id; a query matches the id holding its most similar embedding."""

    def __init__(self, threshold, max_per_id=8):
        # match_threshold is a cosine similarity. The default in config.json is a round starting
        # value for w600k_mbf, not tuned on any dataset.
        self.threshold = threshold
        self.max_per_id = max_per_id
        self.embs = {}  # face_id -> list of embeddings; index 0 is the registration embedding
        self._matrix = None

    def add(self, face_id, emb):
        lst = self.embs.setdefault(face_id, [])
        lst.append(emb.astype(np.float32))
        if len(lst) > self.max_per_id:
            del lst[1]  # keep registration embedding at index 0, drop oldest extra in place
        self._matrix = None

    def similarity(self, face_id, emb):
        return float(np.max(np.stack(self.embs[face_id]) @ emb)) if face_id in self.embs else -1.0

    def match(self, emb, own_id=None):
        """Best (face_id, similarity) or (face_id, similarity, own_similarity) when own_id is given."""
        if not self.embs:
            return (None, -1.0, -1.0) if own_id is not None else (None, -1.0)
        if self._matrix is None:
            ids = [fid for fid, lst in self.embs.items() for _ in lst]
            self._matrix = (np.array(ids), np.stack([e for lst in self.embs.values() for e in lst]))
        ids, mat = self._matrix
        sims = mat @ emb
        i = int(np.argmax(sims))
        best_id, best = int(ids[i]), float(sims[i])
        out_id = best_id if best >= self.threshold else None
        if own_id is None:
            return out_id, best
        mask = ids == own_id
        own = float(np.max(sims[mask])) if mask.any() else -1.0
        return out_id, best, own


def extract_torso_hist(frame, bbox, bins=(16, 16), min_valid_frac=0.10):
    """L2-normalized HSV (H, S) torso histogram from the region below a face bbox, or None if unavailable."""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    fw, fh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    cx = 0.5 * (x1 + x2)
    tx1, tx2 = int(max(0, cx - fw)), int(min(w, cx + fw))
    ty1, ty2 = int(max(0, y2 + 0.2 * fh)), int(min(h, y2 + 2.7 * fh))
    if tx2 - tx1 < 10 or ty2 - ty1 < 10:
        return None
    hsv = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 25), (180, 255, 255))
    if int(cv2.countNonZero(mask)) < mask.size * min_valid_frac:
        return None
    hist = cv2.calcHist([hsv], [0, 1], mask, list(bins), [0, 180, 0, 256]).ravel().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return (hist / norm) if norm > 1e-6 else None


def extract_person_torso_hist(frame, person_bbox, bins=(16, 16), min_valid_frac=0.10):
    """L2-normalized HSV (H, S) torso histogram from a person bbox (20%-55% H, 20%-80% W), or None."""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = person_bbox
    pw, ph = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
    tx1, tx2 = int(max(0, x1 + 0.20 * pw)), int(min(w, x1 + 0.80 * pw))
    ty1, ty2 = int(max(0, y1 + 0.20 * ph)), int(min(h, y1 + 0.55 * ph))
    if tx2 - tx1 < 10 or ty2 - ty1 < 10:
        return None
    hsv = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 25), (180, 255, 255))
    if int(cv2.countNonZero(mask)) < mask.size * min_valid_frac:
        return None
    hist = cv2.calcHist([hsv], [0, 1], mask, list(bins), [0, 180, 0, 256]).ravel().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return (hist / norm) if norm > 1e-6 else None


def _bbox_center(bbox):
    return (0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3])))


class TorsoGallery:
    """Additive HSV torso histogram fallback gallery when no good face is visible."""

    def __init__(self, threshold=0.80, max_per_id=6, max_gap_s=2.5, max_dist_frac=0.20):
        self.threshold = float(threshold)
        self.max_per_id = max_per_id
        self.max_gap_s = float(max_gap_s)
        self.max_dist_frac = float(max_dist_frac)
        self.hists = {}  # face_id -> list of unit-norm histograms
        self.meta = {}  # face_id -> (last_t, (cx, cy))

    def touch(self, face_id, t, bbox):
        if t is not None and bbox is not None:
            self.meta[face_id] = (float(t), _bbox_center(bbox))

    def add(self, face_id, hist, t=None, bbox=None):
        self.touch(face_id, t, bbox)
        if hist is None:
            return
        lst = self.hists.setdefault(face_id, [])
        lst.append(hist)
        if len(lst) > self.max_per_id:
            del lst[1]

    def match(self, hist, t=None, bbox=None, frame_diag=None, exclude_ids=None):
        """Return (best_face_id or None, best_cosine_sim) respecting optional spatio-temporal gating."""
        if hist is None or not self.hists:
            return None, -1.0
        q_center = _bbox_center(bbox) if bbox is not None else None
        max_dist = (self.max_dist_frac * float(frame_diag)) if (frame_diag and q_center is not None) else None
        best_id, best_sim = None, -1.0
        for fid, lst in self.hists.items():
            if exclude_ids and fid in exclude_ids:
                continue
            if t is not None and fid in self.meta:
                last_t, last_c = self.meta[fid]
                if t - last_t > self.max_gap_s:
                    continue
                if max_dist is not None:
                    dx, dy = q_center[0] - last_c[0], q_center[1] - last_c[1]
                    if (dx * dx + dy * dy) > max_dist * max_dist:
                        continue
            sim = float(max(float(h @ hist) for h in lst))
            if sim > best_sim:
                best_id, best_sim = fid, sim
        return (best_id if best_sim >= self.threshold else None), best_sim
