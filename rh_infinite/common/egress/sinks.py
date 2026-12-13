"""Fault-Isolated Zero-Re-Encode Egress Sinks (`rh_infinite/common/egress/sinks.py`).

Each sink consumes keyframe-aligned fMP4 packets from `FMP4HubServer.subscribe_local()` in its own
isolated thread + lightweight `ffmpeg -f mp4 -i pipe:0 -c copy` subprocess:
  - ZERO extra GPU or CPU video encoding cost (`-c copy`)!
  - Remote RTMP/SRT network drops NEVER backpressure or stall the live GPU inference engine!
  - Automatic exponential-backoff reconnect for network sinks (`rtmp`, `rtmps`, `srt`).
  - Automatic stream-key/passphrase redaction in telemetry & logs.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import redact_url
from .fmp4_hub import FMP4HubServer, MSG_FRAG, MSG_INIT, MSG_RESET


@dataclass
class SinkSpec:
    sink_id: str
    protocol: str  # "rtmp" | "srt" | "hls" | "record_mp4"
    target: str    # rtmp(s)://... | srt://... | output directory/file path
    auto_reconnect: bool = True


class BaseEgressSink:
    """Fault-isolated consumer reading `(MSG_INIT, MSG_FRAG, MSG_RESET)` from `FMP4HubServer`."""

    def __init__(self, spec: SinkSpec, hub: FMP4HubServer, *, log_dir: Path | None = None) -> None:
        self.spec = spec
        self.hub = hub
        self.log_dir = log_dir
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = "starting"  # starting | waiting_init | connected | reconnecting | stopped | error
        self._last_error = ""
        self._started_at = time.time()
        self._connected_at: float | None = None
        self._bytes_sent = 0
        self._frags_sent = 0
        self._reconnects = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._q = hub.subscribe_local(maxsize=32)
        self._thread = threading.Thread(target=self._run, name=f"egress-{spec.sink_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.hub.unsubscribe_local(self._q)
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._close_proc()
        self._thread.join(timeout=3.0)
        with self._lock:
            self._state = "stopped"

    def status(self) -> dict[str, Any]:
        with self._lock:
            uptime = round(time.time() - self._connected_at, 1) if (self._connected_at and self._state == "connected") else 0.0
            return {
                "sink_id": self.spec.sink_id,
                "protocol": self.spec.protocol,
                "target": redact_url(self.spec.target),
                "state": self._state,
                "uptime_s": uptime,
                "bytes_sent": self._bytes_sent,
                "frags_sent": self._frags_sent,
                "reconnects": self._reconnects,
                "last_error": self._last_error,
            }

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str) -> list[str]:
        raise NotImplementedError

    def _open_proc(self) -> subprocess.Popen[bytes]:
        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        cmd = self._build_ffmpeg_cmd(ffmpeg)
        stderr_target: Any = subprocess.DEVNULL
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_p = self.log_dir / f"egress_{self.spec.sink_id}.log"
            stderr_target = log_p.open("ab")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_target)
        proc._h3_log_f = stderr_target if hasattr(stderr_target, "close") else None  # type: ignore[attr-defined]
        return proc

    def _close_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        log_f = getattr(proc, "_h3_log_f", None)
        if log_f is not None:
            try:
                log_f.close()
            except OSError:
                pass

    def _run(self) -> None:
        init_seg: bytes | None = None
        backoff = 1.0

        with self._lock:
            self._state = "waiting_init"

        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break

            msg_type, payload = item
            if msg_type == MSG_RESET:
                self._close_proc()
                init_seg = None
                with self._lock:
                    self._state = "waiting_init"
                continue

            if msg_type == MSG_INIT:
                init_seg = payload
                self._close_proc()
                continue

            if msg_type == MSG_FRAG:
                if init_seg is None:
                    continue
                if self._proc is None or self._proc.poll() is not None:
                    try:
                        self._close_proc()
                        self._proc = self._open_proc()
                        assert self._proc.stdin is not None
                        self._proc.stdin.write(init_seg)
                        self._proc.stdin.flush()
                        with self._lock:
                            self._state = "connected"
                            self._connected_at = time.time()
                            self._last_error = ""
                        backoff = 1.0
                    except Exception as exc:
                        with self._lock:
                            self._state = "reconnecting" if self.spec.auto_reconnect else "error"
                            self._last_error = redact_url(str(exc))[:180]
                            self._reconnects += 1
                        self._close_proc()
                        if not self.spec.auto_reconnect:
                            break
                        time.sleep(min(backoff, 8.0))
                        backoff = min(backoff * 1.8, 8.0)
                        continue

                try:
                    assert self._proc is not None and self._proc.stdin is not None
                    self._proc.stdin.write(payload)
                    self._proc.stdin.flush()
                    with self._lock:
                        self._bytes_sent += len(payload)
                        self._frags_sent += 1
                except (BrokenPipeError, OSError) as exc:
                    self._close_proc()
                    with self._lock:
                        self._state = "reconnecting" if self.spec.auto_reconnect else "error"
                        self._last_error = f"pipe closed ({redact_url(str(exc))})"[:180]
                        self._reconnects += 1
                    if not self.spec.auto_reconnect:
                        break
                    time.sleep(min(backoff, 8.0))
                    backoff = min(backoff * 1.8, 8.0)

        self._close_proc()


class RTMPSink(BaseEgressSink):
    """Zero-re-encode RTMP / RTMPS push (`Douyin / Bilibili / YouTube / Twitch / OBS / MediaMTX`)."""

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str) -> list[str]:
        return [
            ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-fflags", "+nobuffer+genpts",
            "-f", "mp4", "-i", "pipe:0",
            "-c:v", "copy", "-c:a", "copy",
            "-f", "flv", "-flvflags", "no_duration_filesize",
            self.spec.target,
        ]


class SRTSink(BaseEgressSink):
    """Zero-re-encode SRT ultra-low-latency MPEG-TS push for broadcast WAN contribution."""

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str) -> list[str]:
        return [
            ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-fflags", "+nobuffer+genpts",
            "-f", "mp4", "-i", "pipe:0",
            "-c:v", "copy", "-c:a", "copy",
            "-f", "mpegts", "-mpegts_flags", "+resend_headers", "-flush_packets", "1",
            self.spec.target,
        ]


class HLSSink(BaseEgressSink):
    """Optional zero-re-encode 1-second HLS segmenter fallback (`/hls/live.m3u8`)."""

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str) -> list[str]:
        hls_dir = Path(self.spec.target)
        hls_dir.mkdir(parents=True, exist_ok=True)
        return [
            ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-f", "mp4", "-i", "pipe:0",
            "-c:v", "copy", "-c:a", "copy",
            "-f", "hls", "-hls_time", "1", "-hls_list_size", "16",
            "-hls_flags", "delete_segments+independent_segments+omit_endlist",
            "-hls_segment_filename", str(hls_dir / "seg_%06d.ts"),
            str(hls_dir / "live.m3u8"),
        ]


class RecordMP4Sink(BaseEgressSink):
    """Clean zero-re-encode MP4 clip recorder (`{host_id}_{W}x{H}_{ts}.mp4`), toggleable live."""

    def __init__(self, spec: SinkSpec, hub: FMP4HubServer, *, log_dir: Path | None = None) -> None:
        spec.auto_reconnect = False
        super().__init__(spec, hub, log_dir=log_dir)

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str) -> list[str]:
        out_path = Path(self.spec.target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return [
            ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-f", "mp4", "-i", "pipe:0",
            "-c:v", "copy", "-c:a", "copy",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
            str(out_path),
        ]
