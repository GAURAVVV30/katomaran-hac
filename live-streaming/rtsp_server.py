"""Minimal pure-Python RTSP 1.0/TCP broker compatible with MediaMTX publisher/reader URLs.

Used as a transparent fallback when Windows Smart App Control / Application Control policy
blocks executing the unsigned `mediamtx.exe` binary.

Supports:
- RTSP/TCP on rtsp://127.0.0.1:8554/<path>
  - Publishers (FFmpeg `-f rtsp -rtsp_transport tcp`): OPTIONS, ANNOUNCE, SETUP, RECORD, TEARDOWN
  - Readers (OpenCV / ffprobe / VLC over TCP): OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN
- MediaMTX-compatible HTTP status API on http://127.0.0.1:9997/v3/paths/list
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import signal
import socket
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


def _parse_path(uri: str) -> str:
    if "://" in uri:
        path = urlparse(uri).path
    else:
        path = uri
    return path.strip("/").split("/")[0] if path.strip("/") else "live"


def _parse_control_track(uri: str) -> str:
    """Extract track identifier (e.g. 'streamid=0') from a SETUP URI."""
    p = urlparse(uri).path if "://" in uri else uri
    parts = [x for x in p.split("/") if x]
    if len(parts) >= 2:
        return parts[-1]
    return ""


def _parse_interleaved(transport: str) -> tuple[int, int]:
    m = re.search(r"interleaved=(\d+)-(\d+)", transport)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 0, 1


def _parse_sdp_tracks(sdp: str) -> list[str]:
    """Return ordered list of media control attributes from an SDP description."""
    tracks: list[str] = []
    in_media = False
    current_ctrl: str | None = None
    for raw in sdp.splitlines():
        line = raw.strip()
        if line.startswith("m="):
            if in_media:
                tracks.append(current_ctrl or f"streamid={len(tracks)}")
            in_media = True
            current_ctrl = None
        elif in_media and line.startswith("a=control:"):
            val = line.split(":", 1)[1].strip()
            current_ctrl = _parse_control_track(val) or val
    if in_media:
        tracks.append(current_ctrl or f"streamid={len(tracks)}")
    return tracks or ["streamid=0"]


def _read_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < n:
        try:
            data = sock.recv(n - len(chunks))
        except OSError:
            return None
        if not data:
            return None
        chunks.extend(data)
    return bytes(chunks)


def _read_rtsp_message(sock: socket.socket, first_byte: bytes | None = None) -> tuple[str, dict[str, str], bytes] | None:
    buf = bytearray()
    if first_byte:
        buf.extend(first_byte)
    while b"\r\n\r\n" not in buf and b"\n\n" not in buf:
        try:
            chunk = sock.recv(4096)
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
        if len(buf) > 65536:
            return None

    sep = b"\r\n\r\n" if b"\r\n\r\n" in buf else b"\n\n"
    head_bytes, rest = bytes(buf).split(sep, 1)
    lines = head_bytes.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    request_line = lines[0].strip()
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    content_len = int(headers.get("content-length", "0") or "0")
    body = bytearray(rest)
    if content_len > len(body):
        needed = _read_exact(sock, content_len - len(body))
        if needed is None:
            return None
        body.extend(needed)
    return request_line, headers, bytes(body[:content_len])


def _send_rtsp_response(
    sock: socket.socket,
    cseq: str,
    code: int = 200,
    reason: str = "OK",
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    lock: threading.Lock | None = None,
) -> bool:
    lines = [f"RTSP/1.0 {code} {reason}", f"CSeq: {cseq}"]
    if headers:
        for k, v in headers.items():
            lines.append(f"{k}: {v}")
    if body:
        lines.append(f"Content-Length: {len(body)}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    try:
        if lock:
            with lock:
                sock.sendall(raw)
        else:
            sock.sendall(raw)
        return True
    except OSError:
        return False


@dataclass
class ReaderSub:
    id: str
    channel_map: dict[int, int]  # pub_channel -> reader_channel
    q: queue.Queue[bytes | None] = field(default_factory=lambda: queue.Queue(maxsize=8192))
    active: bool = True


@dataclass
class StreamState:
    name: str
    sdp: bytes = b""
    tracks: list[str] = field(default_factory=list)
    pub_channels: dict[int, tuple[int, int]] = field(default_factory=dict)  # track_idx -> (rtp_ch, rtcp_ch)
    ready: bool = False
    ready_time: float | None = None
    bytes_received: int = 0
    bytes_sent: int = 0
    readers: dict[str, ReaderSub] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class RtspBroker:
    def __init__(self, rtsp_host: str = "127.0.0.1", rtsp_port: int = 8554, api_host: str = "127.0.0.1", api_port: int = 9997):
        self.rtsp_host = rtsp_host
        self.rtsp_port = rtsp_port
        self.api_host = api_host
        self.api_port = api_port
        self.streams: dict[str, StreamState] = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._rtsp_sock: socket.socket | None = None
        self._api_server: ThreadingHTTPServer | None = None

    def get_or_create_stream(self, name: str) -> StreamState:
        with self.lock:
            st = self.streams.get(name)
            if st is None:
                st = StreamState(name=name)
                self.streams[name] = st
            return st

    def api_paths_list(self) -> dict[str, Any]:
        items = []
        with self.lock:
            snapshot = list(self.streams.values())
        for st in snapshot:
            with st.lock:
                if not st.ready and not st.readers:
                    continue
                items.append(
                    {
                        "name": st.name,
                        "confName": "all_others",
                        "source": {"type": "rtspSession", "id": st.name} if st.ready else None,
                        "ready": st.ready,
                        "readyTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.ready_time)) if st.ready_time else None,
                        "bytesReceived": st.bytes_received,
                        "bytesSent": st.bytes_sent,
                        "readers": [{"type": "rtspSession", "id": rid} for rid in st.readers],
                    }
                )
        return {"itemCount": len(items), "pageCount": 1, "items": items}

    def start(self) -> None:
        self._rtsp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._rtsp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._rtsp_sock.bind((self.rtsp_host, self.rtsp_port))
        self._rtsp_sock.listen(64)
        self._rtsp_sock.settimeout(0.5)

        broker = self

        class ApiHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/v3/paths/list":
                    body = json.dumps(broker.api_paths_list()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/v3/config/global/get":
                    body = json.dumps({"api": True, "rtsp": True, "backend": "python-rtsp-fallback"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        self._api_server = ThreadingHTTPServer((self.api_host, self.api_port), ApiHandler)
        threading.Thread(target=self._api_server.serve_forever, daemon=True).start()
        print(
            f"RTSP broker listening on rtsp://{self.rtsp_host}:{self.rtsp_port} "
            f"(API http://{self.api_host}:{self.api_port}/v3/paths/list)",
            flush=True,
        )

        try:
            while not self.stop_event.is_set():
                try:
                    conn, _addr = self._rtsp_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()
        finally:
            self.stop()

    def stop(self) -> None:
        self.stop_event.set()
        if self._rtsp_sock is not None:
            try:
                self._rtsp_sock.close()
            except OSError:
                pass
            self._rtsp_sock = None
        if self._api_server is not None:
            try:
                self._api_server.shutdown()
                self._api_server.server_close()
            except OSError:
                pass
            self._api_server = None

    def _handle_client(self, sock: socket.socket) -> None:
        session_id = uuid.uuid4().hex[:12]
        stream: StreamState | None = None
        is_publisher = False
        pub_channel_map: dict[int, tuple[int, int]] = {}
        reader_channel_map: dict[int, int] = {}
        reader_sub: ReaderSub | None = None
        sock_lock = threading.Lock()
        sender_thread: threading.Thread | None = None

        try:
            while not self.stop_event.is_set():
                first = _read_exact(sock, 1)
                if first is None:
                    break
                if first == b"$":
                    hdr = _read_exact(sock, 3)
                    if hdr is None:
                        break
                    ch, length = struct.unpack("!BH", hdr)
                    payload = _read_exact(sock, length)
                    if payload is None:
                        break
                    if is_publisher and stream is not None:
                        pkt_len = 4 + length
                        with stream.lock:
                            stream.bytes_received += pkt_len
                            dead = []
                            for rid, sub in stream.readers.items():
                                if not sub.active:
                                    dead.append(rid)
                                    continue
                                r_ch = sub.channel_map.get(ch)
                                if r_ch is None:
                                    continue
                                frame = struct.pack("!BBH", 0x24, r_ch, length) + payload
                                try:
                                    sub.q.put_nowait(frame)
                                except queue.Full:
                                    # Drop oldest packet so live stream stays low-latency
                                    try:
                                        sub.q.get_nowait()
                                        sub.q.put_nowait(frame)
                                    except (queue.Empty, queue.Full):
                                        pass
                            for rid in dead:
                                stream.readers.pop(rid, None)
                    continue

                msg = _read_rtsp_message(sock, first_byte=first)
                if msg is None:
                    break
                req_line, headers, body = msg
                parts = req_line.split()
                if len(parts) < 2:
                    break
                method, uri = parts[0].upper(), parts[1]
                cseq = headers.get("cseq", "1")

                if method == "OPTIONS":
                    _send_rtsp_response(
                        sock,
                        cseq,
                        headers={"Public": "OPTIONS, ANNOUNCE, DESCRIBE, SETUP, RECORD, PLAY, TEARDOWN"},
                        lock=sock_lock,
                    )
                elif method == "ANNOUNCE":
                    name = _parse_path(uri)
                    stream = self.get_or_create_stream(name)
                    is_publisher = True
                    sdp_text = body.decode("utf-8", errors="replace")
                    with stream.lock:
                        stream.sdp = body
                        stream.tracks = _parse_sdp_tracks(sdp_text)
                        stream.pub_channels.clear()
                        stream.bytes_received = 0
                    _send_rtsp_response(sock, cseq, headers={"Session": session_id}, lock=sock_lock)
                elif method == "DESCRIBE":
                    name = _parse_path(uri)
                    stream = self.get_or_create_stream(name)
                    with stream.lock:
                        sdp = stream.sdp
                        ready = stream.ready
                    if not ready or not sdp:
                        _send_rtsp_response(sock, cseq, code=404, reason="Not Found", lock=sock_lock)
                    else:
                        _send_rtsp_response(
                            sock,
                            cseq,
                            headers={"Content-Type": "application/sdp", "Content-Base": uri.rstrip("/") + "/"},
                            body=sdp,
                            lock=sock_lock,
                        )
                elif method == "SETUP":
                    if stream is None:
                        stream = self.get_or_create_stream(_parse_path(uri))
                    transport = headers.get("transport", "RTP/AVP/TCP;unicast;interleaved=0-1")
                    ch_a, ch_b = _parse_interleaved(transport)
                    track = _parse_control_track(uri)
                    with stream.lock:
                        try:
                            t_idx = stream.tracks.index(track)
                        except ValueError:
                            t_idx = len(pub_channel_map) if is_publisher else len(reader_channel_map) // 2
                    if is_publisher or "mode=record" in transport.lower() or "mode=receive" in transport.lower():
                        is_publisher = True
                        pub_channel_map[t_idx] = (ch_a, ch_b)
                        with stream.lock:
                            stream.pub_channels[t_idx] = (ch_a, ch_b)
                        resp_t = f"RTP/AVP/TCP;unicast;interleaved={ch_a}-{ch_b};mode=record"
                    else:
                        with stream.lock:
                            p_chs = stream.pub_channels.get(t_idx)
                        if p_chs is not None:
                            reader_channel_map[p_chs[0]] = ch_a
                            reader_channel_map[p_chs[1]] = ch_b
                        else:
                            reader_channel_map[ch_a] = ch_a
                            reader_channel_map[ch_b] = ch_b
                        resp_t = f"RTP/AVP/TCP;unicast;interleaved={ch_a}-{ch_b}"
                    _send_rtsp_response(
                        sock,
                        cseq,
                        headers={"Transport": resp_t, "Session": session_id},
                        lock=sock_lock,
                    )
                elif method == "RECORD":
                    if stream is not None:
                        with stream.lock:
                            stream.ready = True
                            stream.ready_time = time.time()
                    _send_rtsp_response(sock, cseq, headers={"Session": session_id}, lock=sock_lock)
                elif method == "PLAY":
                    if stream is None:
                        _send_rtsp_response(sock, cseq, code=404, reason="Not Found", lock=sock_lock)
                        continue
                    _send_rtsp_response(
                        sock,
                        cseq,
                        headers={"Session": session_id, "Range": "npt=0.000-"},
                        lock=sock_lock,
                    )
                    if reader_sub is None:
                        reader_sub = ReaderSub(id=session_id, channel_map=dict(reader_channel_map))
                        with stream.lock:
                            stream.readers[session_id] = reader_sub

                        def _pump(sub: ReaderSub = reader_sub, st: StreamState = stream) -> None:
                            while sub.active and not self.stop_event.is_set():
                                try:
                                    frame = sub.q.get(timeout=0.5)
                                except queue.Empty:
                                    continue
                                if frame is None:
                                    break
                                try:
                                    with sock_lock:
                                        sock.sendall(frame)
                                    with st.lock:
                                        st.bytes_sent += len(frame)
                                except OSError:
                                    sub.active = False
                                    break

                        sender_thread = threading.Thread(target=_pump, daemon=True)
                        sender_thread.start()
                elif method == "TEARDOWN":
                    _send_rtsp_response(sock, cseq, headers={"Session": session_id}, lock=sock_lock)
                    break
                else:
                    _send_rtsp_response(sock, cseq, headers={"Session": session_id}, lock=sock_lock)
        finally:
            if reader_sub is not None:
                reader_sub.active = False
                try:
                    reader_sub.q.put_nowait(None)
                except queue.Full:
                    pass
                if stream is not None:
                    with stream.lock:
                        stream.readers.pop(session_id, None)
            if is_publisher and stream is not None:
                with stream.lock:
                    stream.ready = False
                    stream.ready_time = None
                    for sub in stream.readers.values():
                        sub.active = False
                        try:
                            sub.q.put_nowait(None)
                        except queue.Full:
                            pass
                    stream.readers.clear()
            if sender_thread is not None:
                sender_thread.join(timeout=1.0)
            try:
                sock.close()
            except OSError:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rtsp-host", default="127.0.0.1")
    ap.add_argument("--rtsp-port", type=int, default=8554)
    ap.add_argument("--api-host", default="127.0.0.1")
    ap.add_argument("--api-port", type=int, default=9997)
    args = ap.parse_args()

    broker = RtspBroker(args.rtsp_host, args.rtsp_port, args.api_host, args.api_port)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: broker.stop())
    broker.start()


if __name__ == "__main__":
    main()
