"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import queue
import threading
import time

import cv2
import numpy as np

from .align import GOOD_FACE_PX, align_face, face_quality, frontalness
from .detector import Detection
from .recognition import Gallery, TorsoGallery, extract_person_torso_hist, extract_torso_hist
from .source import LiveSource, VideoSource
from .tracker import ByteTracker, Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store, person_detector=None):
        self.detector = detector
        self.embedder = embedder
        self.person_detector = person_detector
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.mirror_fallback = bool(cfg.get("mirror_fallback", False))
        self.save_full_frames = bool(cfg.get("save_full_frames", False))
        self.motion_skip = bool(cfg.get("motion_skip", True))
        self.motion_pixel_thresh = int(cfg.get("motion_pixel_thresh", 15))
        self.motion_min_frac = float(cfg.get("motion_min_frac", 0.005))
        self.motion_heartbeat_s = float(cfg.get("motion_heartbeat_s", 1.0))
        self._prev_gray = None
        self._last_det_t = None
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.person_tracking_enabled = bool(cfg.get("person_tracking_enabled", False)) and person_detector is not None
        self.bytetrack_torso_enabled = bool(cfg.get("bytetrack_torso_enabled", False))
        self.person_min_hits = max(1, int(cfg.get("person_min_hits", 5)))
        self.person_min_height_px = int(cfg.get("person_min_height_px", 80))
        self.person_face_every_n = max(1, int(cfg.get("person_face_every_n", 2)))
        self._person_face_cycle = 0
        if self.person_tracking_enabled:
            bt_high = float(cfg.get("person_det_conf", 0.45))
            bt_low = float(cfg.get("person_det_low_thresh", 0.15))
            bt_iou = float(cfg.get("bytetrack_iou_thresh", 0.30))
            bt_low_iou = float(cfg.get("bytetrack_low_iou_thresh", 0.30))
            bt_edge_age = float(cfg.get("bytetrack_edge_max_age_s", max(float(cfg["track_max_age_s"]), 2.0)))
            self.tracker = ByteTracker(
                cfg["track_max_age_s"],
                iou_threshold=bt_iou,
                high_thresh=bt_high,
                low_thresh=bt_low,
                low_iou_threshold=bt_low_iou,
                edge_max_age_s=bt_edge_age,
            )
            max_gap = min(
                float(cfg.get("person_torso_max_gap_s", 1.8)),
                max(0.2, float(cfg["exit_grace_s"]) - 0.1),
            )
            self.torso_gallery = TorsoGallery(
                cfg.get("person_torso_match_threshold", 0.80),
                max_gap_s=max_gap,
                max_dist_frac=cfg.get("person_torso_max_dist_frac", 0.25),
            )
        elif self.bytetrack_torso_enabled:
            bt_high = float(cfg.get("bytetrack_high_thresh", cfg["det_conf"]))
            bt_low = float(cfg.get("bytetrack_low_thresh", 0.15))
            bt_iou = float(cfg.get("bytetrack_iou_thresh", 0.3))
            bt_low_iou = float(cfg.get("bytetrack_low_iou_thresh", 0.35))
            bt_edge_age = float(cfg.get("bytetrack_edge_max_age_s", max(float(cfg["track_max_age_s"]), 2.0)))
            self.tracker = ByteTracker(
                cfg["track_max_age_s"],
                iou_threshold=bt_iou,
                high_thresh=bt_high,
                low_thresh=bt_low,
                low_iou_threshold=bt_low_iou,
                edge_max_age_s=bt_edge_age,
            )
            self.detector.conf = min(self.detector.conf, bt_low)
            self.torso_gallery = TorsoGallery(
                cfg.get("torso_match_threshold", 0.80),
                max_gap_s=cfg.get("torso_max_gap_s", 2.5),
                max_dist_frac=cfg.get("torso_max_dist_frac", 0.20),
            )
        else:
            self.tracker = Tracker(cfg["track_max_age_s"])
            self.torso_gallery = None
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0
        mode_note = (
            " (person-driven tracking enabled)"
            if self.person_tracking_enabled
            else (" (bytetrack+torso enabled)" if self.bytetrack_torso_enabled else "")
        )
        self.log.info("start: %d known faces%s", len(self.gallery.embs), mode_note)

    def _has_motion(self, frame, t):
        small = cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != small.shape:
            self._prev_gray = small
            return True
        if self._last_det_t is None or (t - self._last_det_t) >= self.motion_heartbeat_s:
            self._prev_gray = small
            return True
        changed = int(np.count_nonzero(cv2.absdiff(small, self._prev_gray) > self.motion_pixel_thresh))
        if changed >= small.size * self.motion_min_frac:
            self._prev_gray = small
            return True
        return False

    def process(self, frame, t):
        self.frame_idx += 1
        if (self.frame_idx - 1) % self.skip or frame is None:
            return  # detection runs on every `detection_frame_skip`-th frame

        if self.motion_skip and not self.tracker.tracks and not self.visits.open and not self._has_motion(frame, t):
            return
        self._last_det_t = t

        if self.person_tracking_enabled:
            self._process_person_driven(frame, t)
            return

        dets = [d for d in self.detector.detect(frame) if d.size >= self.min_face_px]
        if not dets and self.mirror_fallback:
            dets = [
                d
                for d in unmirror(self.detector.detect(np.ascontiguousarray(frame[:, ::-1])), frame.shape[1])
                if d.size >= self.min_face_px
            ]
        if self.bytetrack_torso_enabled:
            matched, new, removed = self.tracker.update(dets, t, frame_shape=frame.shape)
        else:
            matched, new, removed = self.tracker.update(dets, t)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        for tr in matched + new:
            self._recognise(tr, frame, t)
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                if self.save_full_frames:
                    self.store.save_frame(frame, ev)
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            if self.save_full_frames:
                self.store.save_frame(frame, ev)
        self.store.flush()

    def _match_faces_to_tracks(self, face_dets, tracks):
        """Assign each active person track its highest-scoring face whose center falls inside the person box."""
        assigned = {}
        for fd in sorted(face_dets, key=lambda d: -d.score):
            fcx = 0.5 * (fd.bbox[0] + fd.bbox[2])
            fcy = 0.5 * (fd.bbox[1] + fd.bbox[3])
            best_tr, best_area = None, float("inf")
            for tr in tracks:
                if tr.track_id in assigned:
                    continue
                x1, y1, x2, y2 = tr.det.bbox
                bw, bh = x2 - x1, y2 - y1
                # Face should sit inside the upper 80% of the person box (small margin for clipped edge boxes).
                if (x1 - 0.05 * bw) <= fcx <= (x2 + 0.05 * bw) and (y1 - 0.05 * bh) <= fcy <= y1 + 0.80 * bh:
                    area = bw * bh
                    if area < best_area:
                        best_area = area
                        best_tr = tr
            if best_tr is not None:
                assigned[best_tr.track_id] = fd
        return assigned

    def _recognise_person_face(self, tr, face_det, frame, t):
        if min(face_det.score, min(1.0, face_det.size / GOOD_FACE_PX), frontalness(face_det.kps)) < self.registration_min_quality:
            return
        aligned = align_face(frame, face_det)
        quality = face_quality(face_det, aligned)
        if quality < self.registration_min_quality:
            return
        emb = self.embedder.embed(aligned)
        if tr.face_id is None:
            best_id, sim = self.gallery.match(emb)
            self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.4f", t, tr.track_id, quality, best_id, sim)
            if best_id is not None:
                tr.face_id = best_id
                tr.id_source = "arcface"
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.4f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t, id_source="arcface")
                tr.id_source = "arcface"
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        if tr.id_source in ("person_only", "torso"):
            prev_id = tr.face_id
            prev_src = tr.id_source
            best_id, sim = self.gallery.match(emb)
            self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.4f", t, tr.track_id, quality, best_id, sim)
            if best_id is not None and best_id != prev_id:
                tr.face_id = best_id
                tr.id_source = "arcface"
                tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox, margin=0.05)
                self.log.info("t=%.2f %s_upgrade track=%d face_id=%d->%d sim=%.4f", t, prev_src, tr.track_id, prev_id, best_id, sim)
            elif best_id is not None:
                tr.id_source = "arcface"
                self.gallery.add(prev_id, emb)
                self.log.info("t=%.2f %s_upgrade track=%d face_id=%d sim=%.4f", t, prev_src, tr.track_id, prev_id, sim)
            elif prev_src == "person_only":
                # Upgrade provisional person_only row in-place so entry/exit stays continuous.
                self.store.update_face_embedding(prev_id, emb, id_source="arcface")
                self.gallery.add(prev_id, emb)
                tr.id_source = "arcface"
                self.log.info("t=%.2f person_upgrade face_id=%d track=%d quality=%.2f", t, prev_id, tr.track_id, quality)
            else:
                tr.id_source = "arcface"
                self.gallery.add(prev_id, emb)
                self.log.info("t=%.2f torso_upgrade track=%d face_id=%d sim=%.4f quality=%.2f", t, tr.track_id, prev_id, sim, quality)
            return

        best_id, sim, own = self.gallery.match(emb, own_id=tr.face_id)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.4f", t, tr.track_id, quality, best_id, sim)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.4f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.id_source = "arcface"
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox, margin=0.05)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)

    def _process_person_driven(self, frame, t):
        person_dets = [
            d for d in self.person_detector.detect(frame) if (d.bbox[3] - d.bbox[1]) >= self.person_min_height_px
        ]
        matched, new, removed = self.tracker.update(person_dets, t, frame_shape=frame.shape)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox, margin=0.05)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        active = matched + new
        face_by_track = {}
        needs_face = any(tr.id_source != "arcface" for tr in active)
        if active and needs_face and (self._person_face_cycle % self.person_face_every_n == 0):
            face_dets = [d for d in self.detector.detect(frame) if d.size >= self.min_face_px]
            if face_dets:
                face_by_track = self._match_faces_to_tracks(face_dets, active)
        if active:
            self._person_face_cycle += 1

        h, w = frame.shape[:2]
        frame_diag = float(np.hypot(w, h))
        for tr in active:
            hist = extract_person_torso_hist(frame, tr.det.bbox)
            if hist is not None:
                tr.torso_hist = hist

            face_det = face_by_track.get(tr.track_id)
            if face_det is not None:
                self._recognise_person_face(tr, face_det, frame, t)

            if tr.face_id is None and tr.hits >= self.person_min_hits:
                if tr.torso_hist is not None and self.torso_gallery.hists:
                    exclude_ids = {
                        other.face_id
                        for other in self.tracker.tracks
                        if other is not tr and other.face_id is not None
                    }
                    best_id, sim = self.torso_gallery.match(
                        tr.torso_hist, t=t, bbox=tr.det.bbox, frame_diag=frame_diag, exclude_ids=exclude_ids
                    )
                    if best_id is not None:
                        tr.face_id = best_id
                        tr.id_source = "torso"
                        self.log.info(
                            "t=%.2f torso_recognition track=%d face_id=%d sim=%.4f", t, tr.track_id, best_id, sim
                        )
                if tr.face_id is None:
                    tr.face_id = self.store.add_face(None, t, id_source="person_only")
                    tr.id_source = "person_only"
                    self.log.info("t=%.2f person_only_registration face_id=%d track=%d", t, tr.face_id, tr.track_id)

            if tr.face_id is None:
                continue
            self.torso_gallery.add(tr.face_id, tr.torso_hist, t=t, bbox=tr.det.bbox)
            ev = self.visits.seen(
                tr.face_id,
                t,
                tr.det.bbox.copy(),
                crop_face(frame, tr.det.bbox, margin=0.05),
                tr.first_t,
                tr.first_bbox,
                tr.first_crop,
            )
            if ev:
                self.store.add_event(ev)
                if self.save_full_frames:
                    self.store.save_frame(frame, ev)

        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            if self.save_full_frames:
                self.store.save_frame(frame, ev)
        self.store.flush()

    def _torso_fallback(self, tr, frame, t):
        if not self.bytetrack_torso_enabled:
            return
        hist = extract_torso_hist(frame, tr.det.bbox)
        if hist is not None:
            tr.torso_hist = hist
        if tr.face_id is not None:
            if tr.id_source == "arcface":
                self.torso_gallery.touch(tr.face_id, t, tr.det.bbox)
            return
        if tr.torso_hist is not None and self.torso_gallery.hists:
            h, w = frame.shape[:2]
            frame_diag = float(np.hypot(w, h))
            exclude_ids = {
                other.face_id
                for other in self.tracker.tracks
                if other is not tr and other.face_id is not None and other.id_source == "arcface"
            }
            best_id, sim = self.torso_gallery.match(
                tr.torso_hist, t=t, bbox=tr.det.bbox, frame_diag=frame_diag, exclude_ids=exclude_ids
            )
            if best_id is not None:
                tr.face_id = best_id
                tr.id_source = "torso"
                self.log.info("t=%.2f torso_recognition track=%d face_id=%d sim=%.4f", t, tr.track_id, best_id, sim)

    def _recognise(self, tr, frame, t):
        # Reject low-conf, small, or side-on faces before expensive warpAffine + ArcFace.
        if min(tr.det.score, min(1.0, tr.det.size / GOOD_FACE_PX), frontalness(tr.det.kps)) < self.registration_min_quality:
            self._torso_fallback(tr, frame, t)
            return
        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            self._torso_fallback(tr, frame, t)
            return  # blurry, small or side-on: wait for a better crop
        emb = self.embedder.embed(aligned)
        if tr.face_id is None or (self.bytetrack_torso_enabled and tr.id_source == "torso"):
            prev_id = tr.face_id
            best_id, sim = self.gallery.match(emb)
            self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.4f", t, tr.track_id, quality, best_id, sim)
            if best_id is not None:
                tr.face_id = best_id
                tr.id_source = "arcface"
                if prev_id is not None and prev_id != best_id:
                    tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
                    self.log.info("t=%.2f torso_upgrade track=%d face_id=%d->%d sim=%.4f", t, tr.track_id, prev_id, best_id, sim)
                elif prev_id is not None:
                    self.gallery.add(prev_id, emb)
                    self.log.info("t=%.2f torso_upgrade track=%d face_id=%d sim=%.4f", t, tr.track_id, prev_id, sim)
                else:
                    self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.4f", t, tr.track_id, best_id, sim)
            elif prev_id is not None:
                # Spatially-gated torso match found no competing ArcFace identity: enrich prev_id rather than splitting it.
                tr.id_source = "arcface"
                self.gallery.add(prev_id, emb)
                self.log.info("t=%.2f torso_upgrade track=%d face_id=%d sim=%.4f quality=%.2f", t, tr.track_id, prev_id, sim, quality)
            else:
                tr.face_id = self.store.add_face(emb, t)
                tr.id_source = "arcface"
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            if self.bytetrack_torso_enabled:
                hist = extract_torso_hist(frame, tr.det.bbox)
                if hist is not None:
                    tr.torso_hist = hist
                self.torso_gallery.add(tr.face_id, tr.torso_hist, t=t, bbox=tr.det.bbox)
            return

        best_id, sim, own = self.gallery.match(emb, own_id=tr.face_id)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.4f", t, tr.track_id, quality, best_id, sim)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.4f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.id_source = "arcface"
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
            if self.bytetrack_torso_enabled:
                hist = extract_torso_hist(frame, tr.det.bbox)
                if hist is not None:
                    tr.torso_hist = hist
                self.torso_gallery.add(tr.face_id, tr.torso_hist, t=t, bbox=tr.det.bbox)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)
            if self.bytetrack_torso_enabled:
                hist = extract_torso_hist(frame, tr.det.bbox)
                if hist is not None:
                    tr.torso_hist = hist
                    self.torso_gallery.add(tr.face_id, hist, t=t, bbox=tr.det.bbox)

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 2  # tiny buffer minimizes peak RSS on 4K/2.7K while overlapping decode and inference
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=PREFETCH_FRAMES):
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop, status_callback=None, status_interval_s=1.0):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = [], []  # per frame: read-to-finished in ms, finish time in s since start
    is_live = isinstance(source, LiveSource)
    if isinstance(source, VideoSource):
        source.skip = pipeline.skip
    frames = None if is_live else Prefetcher(source)
    ended = False
    start = time.perf_counter()
    last_status = 0.0

    def _emit_status(force=False):
        nonlocal last_status
        if status_callback is None:
            return
        now_s = time.perf_counter()
        if not force and (now_s - last_status) < status_interval_s:
            return
        last_status = now_s
        wall_now = max(0.0, now_s - start)
        payload = {
            "is_live": is_live,
            "frames_read": source.frames_read,
            "frames_processed": len(latencies),
            "wall_s": round(wall_now, 2),
            "fps": round(len(latencies) / wall_now, 2) if wall_now > 0 else 0.0,
        }
        if is_live and hasattr(source, "status"):
            payload.update(source.status())
        status_callback(payload)

    _emit_status(force=True)
    try:
        while not stop.is_set():
            if is_live:
                item = source.read(timeout=0.5)
            else:
                item = frames.get()
                if item is END:
                    ended = True
                    break
            if item is None:
                _emit_status()
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            done.append(now - start)
            _emit_status()
    finally:
        if frames is not None:
            frames.close()
    if ended or is_live:
        pipeline.finish()
    _emit_status(force=True)
    wall = time.perf_counter() - start

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
