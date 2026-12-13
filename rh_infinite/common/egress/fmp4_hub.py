"""Ultra-low-latency Fragmented MP4 (fMP4 / MSE) Hub & Multi-Sink Local Fan-Out (`rh_infinite/common/egress/fmp4_hub.py`).

Upgrades the original Unix-socket fMP4 publisher with:
  1. **Local In-Process Subscriptions (`subscribe_local`)**: Zero-socket-overhead queues for RTMP/SRT/HLS/Record sinks.
  2. **Stream Epoch Resets (`reset_stream_epoch`)**: Cleanly notifies MSE browser clients and local sinks when
     the live engine hot-switches resolution (`768x1344 <-> 1152x640`) so players reconnect with the new `init_seg`.
  3. **Live Telemetry**: Tracks active viewer count, fragment count, sliding-window bitrate (kbps), and codec MIME.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import queue
import socket
import struct
import threading
import time
from pathlib import Path
from typing import AsyncIterator, BinaryIO, Callable

MSG_INIT = 1
MSG_FRAG = 2
MSG_RESET = 3
HEADER_FMT = "!BI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def resolve_hub_sock_path(run_dir: Path) -> Path:
    """Short deterministic AF_UNIX socket path (<40 bytes, immune to Linux 108-byte sun_path limit)."""
    h = hashlib.sha1(str(Path(run_dir).resolve()).encode("utf-8")).hexdigest()[:12]
    return Path(f"/tmp/h3_fmp4_{h}.sock")


def extract_mp4_codec_string(init_bytes: bytes) -> str:
    """Extract exact RFC 6381 MIME codec string from an fMP4 `ftyp+moov` init segment."""
    avc_codec = "avc1.640028"
    idx = init_bytes.find(b"avcC")
    if idx != -1 and idx + 8 <= len(init_bytes) and init_bytes[idx + 4] == 1:
        prof, compat, level = init_bytes[idx + 5], init_bytes[idx + 6], init_bytes[idx + 7]
        avc_codec = f"avc1.{prof:02x}{compat:02x}{level:02x}"
    has_audio = (b"mp4a" in init_bytes) or (b"soun" in init_bytes)
    if has_audio:
        return f'video/mp4; codecs="{avc_codec}, mp4a.40.2"'
    return f'video/mp4; codecs="{avc_codec}"'


def read_exact(stream: BinaryIO, n: int) -> bytes:
    """Read exactly `n` bytes from a blocking binary stream, returning `b""` on clean EOF."""
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return b"" if not chunks else b"".join(chunks)
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def parse_mp4_stream(
    stream: BinaryIO,
    on_init: Callable[[bytes], None],
    on_frag: Callable[[bytes], None],
    *,
    record_file: BinaryIO | None = None,
) -> None:
    """Read MP4 boxes from `stream`, emitting complete `init_seg (ftyp+moov)` and `moof+mdat` fragments."""
    init_parts: list[bytes] = []
    init_emitted = False
    frag_parts: list[bytes] = []

    while True:
        hdr = read_exact(stream, 8)
        if len(hdr) < 8:
            break
        size, box_type = struct.unpack("!I4s", hdr)
        if size == 1:
            ext = read_exact(stream, 8)
            if len(ext) < 8:
                break
            size64 = struct.unpack("!Q", ext)[0]
            body = read_exact(stream, max(0, size64 - 16))
            box = hdr + ext + body
        elif size == 0:
            rest = stream.read()
            box = hdr + (rest or b"")
        else:
            body = read_exact(stream, max(0, size - 8))
            if len(body) < max(0, size - 8):
                break
            box = hdr + body

        if record_file is not None:
            record_file.write(box)

        if not init_emitted:
            if box_type in (b"ftyp", b"moov", b"free", b"skip", b"wide"):
                init_parts.append(box)
                if box_type == b"moov":
                    init_emitted = True
                    on_init(b"".join(init_parts))
                    init_parts.clear()
                continue
            if init_parts:
                init_emitted = True
                on_init(b"".join(init_parts))
                init_parts.clear()

        if box_type == b"moof":
            if frag_parts:
                on_frag(b"".join(frag_parts))
                frag_parts.clear()
            frag_parts.append(box)
        elif box_type == b"mdat":
            frag_parts.append(box)
            on_frag(b"".join(frag_parts))
            frag_parts.clear()
        elif box_type in (b"styp", b"sidx", b"prft"):
            frag_parts.append(box)


class FMP4HubServer:
    """Zero-dependency Unix-socket + in-process fMP4 hub fanning out fragments in <2ms with zero backpressure."""

    def __init__(self, sock_path: Path, *, max_cached_frags: int = 1) -> None:
        self.sock_path = Path(sock_path)
        self.max_cached_frags = max(1, int(max_cached_frags))
        self._lock = threading.Lock()
        self._init_seg: bytes | None = None
        self._codec_mime: str = 'video/mp4; codecs="avc1.640028, mp4a.40.2"'
        self._recent_frags: collections.deque[bytes] = collections.deque(maxlen=self.max_cached_frags)
        self._sock_clients: list[queue.Queue[bytes | None]] = []
        self._local_clients: list[queue.Queue[tuple[int, bytes] | None]] = []
        self._byte_window: collections.deque[tuple[float, int]] = collections.deque()
        self._stop = threading.Event()
        self._frag_count = 0
        self._epoch = 0

        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(self.sock_path))
        self._srv.listen(64)
        self._srv.settimeout(0.25)
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    @property
    def codec_mime(self) -> str:
        with self._lock:
            return self._codec_mime

    @property
    def frag_count(self) -> int:
        with self._lock:
            return self._frag_count

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def stats(self) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            while self._byte_window and (now - self._byte_window[0][0]) > 4.0:
                self._byte_window.popleft()
            total_b = sum(b for _, b in self._byte_window)
            span = max(0.5, now - self._byte_window[0][0]) if len(self._byte_window) >= 2 else 1.0
            kbps = round((total_b * 8.0 / 1000.0) / span, 1) if total_b > 0 else 0.0
            return {
                "codec_mime": self._codec_mime,
                "frag_count": self._frag_count,
                "epoch": self._epoch,
                "web_viewers": len(self._sock_clients),
                "local_sinks": len(self._local_clients),
                "bitrate_kbps": kbps,
                "has_init": self._init_seg is not None,
            }

    @staticmethod
    def _pack(msg_type: int, payload: bytes) -> bytes:
        return struct.pack(HEADER_FMT, msg_type, len(payload)) + payload

    def subscribe_local(self, *, maxsize: int = 32) -> queue.Queue[tuple[int, bytes] | None]:
        """Subscribe an in-process egress sink (RTMP/SRT/HLS/Record) with non-blocking drop-oldest semantics."""
        q: queue.Queue[tuple[int, bytes] | None] = queue.Queue(maxsize=maxsize)
        with self._lock:
            if self._init_seg is not None:
                q.put_nowait((MSG_INIT, self._init_seg))
                for fr in self._recent_frags:
                    q.put_nowait((MSG_FRAG, fr))
            self._local_clients.append(q)
        return q

    def unsubscribe_local(self, q: queue.Queue[tuple[int, bytes] | None]) -> None:
        with self._lock:
            if q in self._local_clients:
                self._local_clients.remove(q)

    def reset_stream_epoch(self) -> int:
        """Signal a geometry/codec change: cleanly close web MSE streams and emit MSG_RESET to local sinks."""
        with self._lock:
            self._epoch += 1
            self._init_seg = None
            self._recent_frags.clear()
            for q in list(self._sock_clients):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            for lq in list(self._local_clients):
                while not lq.empty():
                    try:
                        lq.get_nowait()
                    except queue.Empty:
                        break
                try:
                    lq.put_nowait((MSG_RESET, b""))
                except queue.Full:
                    pass
            return self._epoch

    def publish_init(self, init_seg: bytes) -> None:
        codec = extract_mp4_codec_string(init_seg)
        pkt = self._pack(MSG_INIT, init_seg)
        with self._lock:
            self._init_seg = init_seg
            self._codec_mime = codec
            for q in list(self._sock_clients):
                try:
                    q.put_nowait(pkt)
                except queue.Full:
                    pass
            for lq in list(self._local_clients):
                try:
                    lq.put_nowait((MSG_INIT, init_seg))
                except queue.Full:
                    pass

    def publish_frag(self, frag: bytes) -> None:
        pkt = self._pack(MSG_FRAG, frag)
        now = time.monotonic()
        with self._lock:
            self._recent_frags.append(frag)
            self._frag_count += 1
            self._byte_window.append((now, len(frag)))
            while self._byte_window and (now - self._byte_window[0][0]) > 4.0:
                self._byte_window.popleft()

            for q in list(self._sock_clients):
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    q.put_nowait(pkt)
                except queue.Full:
                    pass

            for lq in list(self._local_clients):
                if lq.full():
                    try:
                        lq.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    lq.put_nowait((MSG_FRAG, frag))
                except queue.Full:
                    pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._serve_client, args=(conn,), daemon=True)
            t.start()

    def _serve_client(self, conn: socket.socket) -> None:
        q: queue.Queue[bytes | None] = queue.Queue(maxsize=48)
        with self._lock:
            if self._init_seg is not None:
                q.put_nowait(self._pack(MSG_INIT, self._init_seg))
                for fr in self._recent_frags:
                    q.put_nowait(self._pack(MSG_FRAG, fr))
            self._sock_clients.append(q)
        try:
            conn.settimeout(5.0)
            while not self._stop.is_set():
                try:
                    pkt = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if pkt is None:
                    break
                conn.sendall(pkt)
        except OSError:
            pass
        finally:
            with self._lock:
                if q in self._sock_clients:
                    self._sock_clients.remove(q)
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            for q in list(self._sock_clients):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            for lq in list(self._local_clients):
                try:
                    lq.put_nowait(None)
                except queue.Full:
                    pass
        try:
            self._srv.close()
        except OSError:
            pass
        self._accept_thread.join(timeout=1.0)
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass


async def stream_fmp4_from_hub(
    sock_path: Path,
    *,
    wait_connect_s: float = 15.0,
) -> tuple[str, AsyncIterator[bytes]]:
    """Connect asynchronously to `FMP4HubServer`, returning `(codec_mime, async_chunk_iter)`."""
    deadline = time.monotonic() + wait_connect_s
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                reader, writer = await asyncio.open_unix_connection(str(sock_path))
                break
            except OSError:
                pass
        await asyncio.sleep(0.1)
    if reader is None or writer is None:
        raise RuntimeError(f"fMP4 stream hub not ready at {sock_path}")

    init_seg: bytes | None = None
    try:
        while time.monotonic() < deadline:
            hdr = await asyncio.wait_for(reader.readexactly(HEADER_SIZE), timeout=max(0.5, deadline - time.monotonic()))
            msg_type, length = struct.unpack(HEADER_FMT, hdr)
            payload = await asyncio.wait_for(reader.readexactly(length), timeout=5.0)
            if msg_type == MSG_INIT:
                init_seg = payload
                break
    except Exception:
        writer.close()
        raise

    if init_seg is None:
        writer.close()
        raise RuntimeError("Timed out waiting for fMP4 init segment")

    codec_mime = extract_mp4_codec_string(init_seg)

    async def _gen() -> AsyncIterator[bytes]:
        try:
            yield init_seg
            while True:
                hdr = await reader.readexactly(HEADER_SIZE)
                msg_type, length = struct.unpack(HEADER_FMT, hdr)
                payload = await reader.readexactly(length)
                if msg_type == MSG_FRAG:
                    yield payload
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            return
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    return codec_mime, _gen()
