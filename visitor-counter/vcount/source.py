"""Video input. Every frame comes with its video time in seconds."""
import math
import os
import threading
import time

import cv2


def open_source(src):
    return LiveSource(src) if "://" in src else VideoSource(src)


def open_stream(url, timeout_ms=5000):
    if url.lower().startswith(("rtsp://", "rtsps://")):
        # TCP transport avoids UDP packet loss/stalls with MediaMTX on localhost and LANs.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms]
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)


class VideoSource:
    """Reads every frame of a video in order."""

    def __init__(self, path, skip=1, decode_threads=4):
        params = [cv2.CAP_PROP_N_THREADS, max(1, int(decode_threads))] if decode_threads else []
        self.cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(path)
        if not self.cap.isOpened() and params:
            self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.skip = max(1, int(skip))
        self.frames_read = 0
        self.ended = False

    def read(self, timeout=None):
        """(frame, video_time_s, read_time) or None at the end of the file. Video time is the frame's PTS.
        For skipped frames (when skip > 1), uses grab() only to avoid YUV->BGR conversion and allocation."""
        if self.skip <= 1:
            ok, frame = self.cap.read()
            if not ok:
                self.ended = True
                return None
            self.frames_read += 1
            return frame, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.perf_counter()

        if not self.cap.grab():
            self.ended = True
            return None
        idx = self.frames_read
        self.frames_read += 1
        if idx % self.skip:
            return None, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.perf_counter()
        ok, frame = self.cap.retrieve()
        if not ok:
            self.ended = True
            return None
        return frame, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.perf_counter()

    def close(self):
        self.cap.release()


class LiveSource:
    """RTSP (or any live URL). A reader thread decodes continuously and keeps only the latest frame,
    so a slow pipeline skips frames instead of falling behind. Reconnects when the stream drops."""

    def __init__(self, url, open_capture=open_stream, reconnect_s=1.0):
        self.url = url
        self.open_capture = open_capture
        self.reconnect_s = reconnect_s
        self.frames_read = 0
        self.reconnects = 0
        self.connected = False
        self.last_video_t = 0.0
        self.last_error = None
        self.ended = False  # a live stream never ends on its own
        self._latest = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        offset = 0.0  # keeps video time increasing across reconnects
        last_t = 0.0
        first_attempt = True
        while not self._stop.is_set():
            cap = None
            try:
                cap = self.open_capture(self.url)
            except Exception as exc:
                self.connected = False
                self.last_error = str(exc)
                if not first_attempt:
                    self.reconnects += 1
                first_attempt = False
                self._stop.wait(self.reconnect_s)
                continue

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self.connected = False
                self.last_error = f"cannot open stream {self.url}"
                if not first_attempt:
                    self.reconnects += 1
                first_attempt = False
                self._stop.wait(self.reconnect_s)
                continue

            if not first_attempt:
                self.reconnects += 1
            first_attempt = False
            self.last_error = None
            first_pts = None
            last_raw_pts = None
            conn_start = time.monotonic()
            frames_in_conn = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.connected = False
                    self.last_error = "stream read interrupted"
                    break
                self.connected = True
                raw_pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                wall_elapsed = max(0.0, time.monotonic() - conn_start)
                if (
                    math.isfinite(raw_pts)
                    and raw_pts >= 0.0
                    and (
                        first_pts is None
                        or (last_raw_pts is not None and 0.0 < (raw_pts - last_raw_pts) < 10.0)
                    )
                ):
                    if first_pts is None:
                        first_pts = raw_pts
                    candidate_t = offset + (raw_pts - first_pts)
                    last_raw_pts = raw_pts
                else:
                    # Fallback when RTSP PTS is missing, stuck at 0, NaN, or jumps on loop/reconnect.
                    candidate_t = offset + wall_elapsed

                if frames_in_conn > 0 and candidate_t <= last_t:
                    candidate_t = max(last_t + 1e-3, offset + wall_elapsed)
                last_t = candidate_t
                frames_in_conn += 1
                with self._cond:
                    self.last_video_t = last_t
                    self._latest = (frame, last_t, time.perf_counter())
                    self.frames_read += 1
                    self._cond.notify()
            cap.release()
            self.connected = False
            offset = last_t + 1e-3
            self._stop.wait(self.reconnect_s)

    def read(self, timeout=0.5):
        """Latest frame not yet returned, or None if none arrived within timeout."""
        with self._cond:
            if self._latest is None:
                self._cond.wait(timeout)
            item, self._latest = self._latest, None
            return item

    def status(self):
        return {
            "connected": self.connected,
            "frames_read": self.frames_read,
            "reconnects": self.reconnects,
            "last_video_t": round(self.last_video_t, 2),
            "last_error": self.last_error,
        }

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)
