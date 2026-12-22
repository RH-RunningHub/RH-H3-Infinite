"""Unified Production Multi-Sink Video Egress Manager (`rh_infinite/common/egress/manager.py`).

Replaces the legacy single-sink `RealtimeMPEGTSPipe` with a broadcast-grade pipeline:
  1. Async worker thread applies Causal17fDeflicker + Lookahead Audio Limiter (0.58 / -2.5 dBTP) +
     15ms equal-power cosine seam crossfade + `LiveAudioBedPolish` overlapped 100% with next DiT!
  2. Single GPU-2 `h264_nvenc` (0.5s IDR GOP, VBV ceiling, optional deband) + **48kHz AAC 192k**
     encoder streams keyframe-aligned fMP4 into `FMP4HubServer`.
  3. Independent zero-re-encode (`-c copy`) sinks (RTMP/RTMPS, SRT, HLS, MP4 Recording) attach/detach
     dynamically at runtime via `add_sink()` / `remove_sink()` / `start_recording()` / `stop_recording()`
     with ZERO GPU backpressure and ZERO stream interruption!
  4. `reconfigure(width, height, host_id=...)` seamlessly switches encoder resolution in-process when
     the engine hot-switches canvas aspect ratio!
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import EncoderConfig, redact_url
from .fmp4_hub import FMP4HubServer, parse_mp4_stream, resolve_hub_sock_path
from .ofa_interp import HardwareOFAInterpolator
from .sinks import BaseEgressSink, HLSSink, RecordMP4Sink, RTMPSink, SinkSpec, SRTSink


class EgressManager:
    """Single-encode -> fault-isolated multi-sink egress manager with dynamic resolution hot-switch."""

    def __init__(
        self,
        out_dir: Path,
        *,
        width: int,
        height: int,
        host_id: str = "host",
        encoder_cfg: EncoderConfig | None = None,
        audio_sr_in: int = 32000,
        audio_sr_out: int = 48000,
        limiter_target: float = 0.58,
        xfade_ms: int = 15,
        audio_polish: Any | None = None,
        enable_hls: bool = False,
        enable_record_mp4: bool = False,
        initial_rtmp_targets: list[dict[str, Any]] | None = None,
        initial_srt_targets: list[dict[str, Any]] | None = None,
    ) -> None:
        from ..physics import Causal17fDeflicker, LiveAudioBedPolish

        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.out_dir / "egress_logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir = self.out_dir / "recordings"
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.hls_dir = self.out_dir / "hls"
        self.hls_dir.mkdir(parents=True, exist_ok=True)

        self.width = int(width)
        self.height = int(height)
        self.host_id = str(host_id)
        self.encoder_cfg = encoder_cfg or EncoderConfig()
        self.audio_sr_in = int(audio_sr_in)
        self.audio_sr_out = int(audio_sr_out)
        self.limiter_target = float(limiter_target)
        self._audio_xfade_n = max(64, int(round(self.audio_sr_in * (xfade_ms / 1000.0))))

        self.audio_polish = audio_polish or LiveAudioBedPolish(sr=self.audio_sr_in, bed_db=-56.0, floor_db=-70.0)
        self.bypass_audio_polish: bool = False
        # Ultra-clean zero-ghosting OpenMP C++17 `libh3_deflicker_cpu.so`:
        # Preserves 2px 1080p glasses rims, eyelashes, silver hair strands, and fast speech lips
        # with ZERO EMA trail while still suppressing isolated 17f static-pixel micro-shimmer.
        self.deflicker = Causal17fDeflicker(
            damping=0.88,
            decay=0.90,
            active_mods=(0, 1, 2),
            spatial_stabilize=True,
            alpha_static=0.75,
            alpha_keyframe=0.58,
            tau_lo=0.8,
            tau_hi=2.4,
            impulse_protect_lo=2.8,
            impulse_protect_hi=7.0,
            enable_2f_impulse=False,
            bilat_sigma_r=2.0,
            bilat_coh_lo=0.8,
            bilat_coh_hi=2.4,
            device="cpu",
        )
        self._prev_audio_tail: Any = None

        self.hub = FMP4HubServer(resolve_hub_sock_path(self.out_dir), max_cached_frags=6)
        self._enc_lock = threading.Lock()
        self._sinks_lock = threading.Lock()
        self._sinks: dict[str, BaseEgressSink] = {}
        self._active_record_id: str | None = None
        self._active_record_path: Path | None = None

        self.proc: subprocess.Popen[bytes] | None = None
        self.audio_w: int = -1
        self.log_f: Any = None
        self._fmp4_reader: threading.Thread | None = None
        self.in_fps: int = 24
        self.out_fps: int = self.in_fps
        self.ofa_interp: HardwareOFAInterpolator | None = None
        self._init_ofa_interpolator()
        self._start_encoder_proc()

        # Async frame/audio post-processing worker (overlaps 100% with next DiT window!)
        self._q: queue.Queue[tuple[Any, Any, int, int, bool] | None] = queue.Queue(maxsize=3)
        self._err: list[BaseException] = []
        self._closed = False
        self._worker = threading.Thread(target=self._run_worker, name="egress-encoder-worker", daemon=True)
        self._worker.start()

        # Control-plane paths must exist BEFORE attaching initial sinks (`add_sink` writes status snapshot)
        self._ctrl_path = self.out_dir / "egress_control.jsonl"
        self._ctrl_offset = self._ctrl_path.stat().st_size if self._ctrl_path.exists() else 0
        self._status_path = self.out_dir / "egress_status.json"

        # Attach configured initial sinks
        if enable_hls:
            self.add_sink("hls", str(self.hls_dir), sink_id="hls_local")
        if enable_record_mp4:
            self.start_recording()
        for item in (initial_rtmp_targets or []):
            if item.get("enabled", True) and item.get("url"):
                self.add_sink("rtmp", str(item["url"]), sink_id=item.get("id"))
        for item in (initial_srt_targets or []):
            if item.get("enabled", True) and item.get("url"):
                self.add_sink("srt", str(item["url"]), sink_id=item.get("id"))

        # Background control-plane watcher (`egress_control.jsonl` + periodic `egress_status.json`)
        self._stop_ctrl = threading.Event()
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="egress-control", daemon=True)
        self._ctrl_thread.start()

    def _init_ofa_interpolator(self) -> None:
        if self.ofa_interp is not None:
            self.ofa_interp.close()
            self.ofa_interp = None
        req_fps = max(self.in_fps, int(getattr(self.encoder_cfg, "target_fps", self.in_fps) or self.in_fps))
        if req_fps > self.in_fps:
            try:
                self.ofa_interp = HardwareOFAInterpolator(
                    width=self.width,
                    height=self.height,
                    src_fps=self.in_fps,
                    dst_fps=req_fps,
                    gpu_index=int(self.encoder_cfg.gpu_index),
                    pref_grid=int(getattr(self.encoder_cfg, "ofa_grid", 2)),
                    perf_level=int(getattr(self.encoder_cfg, "ofa_perf_level", 1)),
                )
                self.out_fps = req_fps
                print(
                    f"[EgressManager] Hardware OFA frame interpolation enabled: "
                    f"{self.in_fps}fps -> {self.out_fps}fps (GPU:{self.encoder_cfg.gpu_index}, "
                    f"grid={self.ofa_interp.grid_size}x{self.ofa_interp.grid_size})",
                    flush=True,
                )
                return
            except Exception as exc:
                print(
                    f"[EgressManager] Hardware OFA {self.in_fps}->{req_fps}fps unavailable ({exc}); "
                    f"falling back to native {self.in_fps}fps",
                    flush=True,
                )
                self.ofa_interp = None
        self.out_fps = self.in_fps

    def _start_encoder_proc(self) -> None:
        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        ec = self.encoder_cfg
        audio_r, audio_w = os.pipe()

        vf_args: list[str] = []
        if ec.deband:
            vf_args = ["-vf", "deband=1thr=0.035:2thr=0.035:3thr=0.035:range=20:blur=1:coupling=1"]

        if ec.video_codec == "h264_nvenc":
            target_bv = f"{max(1500, int(ec.maxrate_kbps * 0.72))}k" if ec.maxrate_kbps > 0 else "0"
            v_args = [
                "-c:v", "h264_nvenc",
                "-preset", ec.preset,
                "-tune", ec.tune,
                "-rc", "vbr", "-cq", str(ec.cq), "-b:v", target_bv,
            ]
            if ec.tune in ("ull", "ll"):
                v_args += ["-zerolatency", "1", "-forced-idr", "1"]
            if ec.maxrate_kbps > 0:
                buf_k = ec.bufsize_kbps if ec.bufsize_kbps > 0 else ec.maxrate_kbps * 2
                v_args += ["-maxrate", f"{ec.maxrate_kbps}k", "-bufsize", f"{buf_k}k"]
            v_args += [
                "-spatial-aq", "1", "-aq-strength", str(ec.aq_strength),
            ]
            if ec.rc_lookahead > 0:
                v_args += ["-rc-lookahead", str(ec.rc_lookahead)]
            if ec.temporal_aq:
                v_args += ["-temporal-aq", "1"]
            v_args += [
                "-g", str(ec.gop_frames), "-bf", "0",
                "-pix_fmt", "yuv420p", "-gpu", str(ec.gpu_index),
            ]
        else:
            v_args = [
                "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                "-crf", "16",
                "-g", str(ec.gop_frames), "-bf", "0", "-pix_fmt", "yuv420p",
            ]
            if ec.maxrate_kbps > 0:
                buf_k = ec.bufsize_kbps if ec.bufsize_kbps > 0 else ec.maxrate_kbps * 2
                v_args += ["-maxrate", f"{ec.maxrate_kbps}k", "-bufsize", f"{buf_k}k"]

        cmd = [
            ffmpeg, "-y", "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-probesize", "32768", "-analyzeduration", "0", "-thread_queue_size", "512",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}", "-r", str(self.out_fps), "-i", "pipe:0",
            "-probesize", "32768", "-analyzeduration", "0", "-thread_queue_size", "512",
            "-f", "f32le", "-ar", str(self.audio_sr_in), "-ac", "2", "-channel_layout", "stereo", "-i", f"pipe:{audio_r}",
            "-map", "0:v:0", "-map", "1:a:0",
            *vf_args,
            *v_args,
            # Universal 48kHz AAC-LC ensures 100% spec compliance for RTMP/FLV, SRT/TS, fMP4/MSE, HLS, and WebRTC!
            "-c:a", "aac", "-ar", str(self.audio_sr_out), "-b:a", ec.audio_bitrate, "-profile:a", "aac_low",
            "-f", "mp4",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
            "-flush_packets", "1",
            "pipe:1",
        ]
        log_f = (self.out_dir / "ffmpeg_live.log").open("ab")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log_f,
            pass_fds=(audio_r,),
        )
        os.close(audio_r)
        assert proc.stdout is not None
        reader = threading.Thread(
            target=parse_mp4_stream,
            args=(proc.stdout, self.hub.publish_init, self.hub.publish_frag),
            name="egress-fmp4-reader",
            daemon=True,
        )
        reader.start()

        self.proc = proc
        self.audio_w = audio_w
        self.log_f = log_f
        self._fmp4_reader = reader

    def _stop_encoder_proc(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass
        if self.audio_w >= 0:
            try:
                os.close(self.audio_w)
            except OSError:
                pass
            self.audio_w = -1
        if self.proc is not None:
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)
            self.proc = None
        if self._fmp4_reader is not None:
            self._fmp4_reader.join(timeout=3.0)
            self._fmp4_reader = None
        if self.log_f is not None:
            try:
                self.log_f.close()
            except OSError:
                pass
            self.log_f = None

    def set_audio_polish_bypass(self, bypass: bool) -> None:
        """Toggle raw unprocessed audio passthrough (e.g. ASMR micro-foley) with zero stream interruption."""
        self.bypass_audio_polish = bool(bypass)

    def reconfigure(
        self,
        *,
        width: int,
        height: int,
        host_id: str | None = None,
        audio_polish: Any | None = None,
    ) -> None:
        """Hot-reconfigure output resolution `(width, height)` in-process (drains queue, restarts ONLY NVENC)."""
        # Drain pending async frames first
        while not self._q.empty():
            time.sleep(0.02)
        with self._enc_lock:
            if host_id:
                self.host_id = host_id
            if audio_polish is not None:
                self.audio_polish = audio_polish
            self.deflicker.reset()
            self._prev_audio_tail = None
            if int(width) == self.width and int(height) == self.height:
                if self.ofa_interp is not None:
                    self.ofa_interp.mark_cut()
                return
            self._stop_encoder_proc()
            self.width = int(width)
            self.height = int(height)
            self._init_ofa_interpolator()
            self.hub.reset_stream_epoch()
            self._start_encoder_proc()
        self._write_status_snapshot()

    # -- Dynamic Sink Management (Safe to call live!) ------------------------

    def add_sink(self, protocol: str, target: str, *, sink_id: str | None = None) -> dict[str, Any]:
        proto = protocol.strip().lower()
        if proto not in ("rtmp", "rtmps", "srt", "hls", "record_mp4"):
            raise ValueError(f"Unsupported egress protocol: {protocol!r}")
        norm_proto = "rtmp" if proto in ("rtmp", "rtmps") else proto
        sid = (sink_id or f"{norm_proto}_{uuid.uuid4().hex[:6]}").strip()
        spec = SinkSpec(sink_id=sid, protocol=norm_proto, target=target.strip())

        cls_map = {
            "rtmp": RTMPSink,
            "srt": SRTSink,
            "hls": HLSSink,
            "record_mp4": RecordMP4Sink,
        }
        sink = cls_map[norm_proto](spec, self.hub, log_dir=self.logs_dir)
        with self._sinks_lock:
            if sid in self._sinks:
                self._sinks[sid].stop()
            self._sinks[sid] = sink
        sink.start()
        self._write_status_snapshot()
        return sink.status()

    def remove_sink(self, sink_id: str) -> bool:
        with self._sinks_lock:
            sink = self._sinks.pop(sink_id, None)
            if sink_id == self._active_record_id:
                self._active_record_id = None
                self._active_record_path = None
        if sink is None:
            return False
        sink.stop()
        self._write_status_snapshot()
        return True

    def start_recording(self, *, filename: str | None = None) -> dict[str, Any]:
        with self._sinks_lock:
            if self._active_record_id and self._active_record_id in self._sinks:
                return self._sinks[self._active_record_id].status()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = filename or f"{self.host_id}_{self.width}x{self.height}_{ts}.mp4"
        out_path = self.recordings_dir / fname
        st = self.add_sink("record_mp4", str(out_path), sink_id="record_mp4")
        with self._sinks_lock:
            self._active_record_id = "record_mp4"
            self._active_record_path = out_path
        self._write_status_snapshot()
        return st

    def stop_recording(self) -> dict[str, Any]:
        rec_path = self._active_record_path
        removed = self.remove_sink("record_mp4")
        return {"stopped": removed, "path": str(rec_path) if rec_path else ""}

    def status(self) -> dict[str, Any]:
        with self._sinks_lock:
            sinks_list = [s.status() for s in self._sinks.values()]
            rec_active = self._active_record_id in self._sinks if self._active_record_id else False
            rec_path = str(self._active_record_path) if self._active_record_path else ""
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.out_fps,
            "in_fps": self.in_fps,
            "ofa_grid": self.ofa_interp.grid_size if self.ofa_interp is not None else 0,
            "audio_sr_out": self.audio_sr_out,
            "video_codec": self.encoder_cfg.video_codec,
            "hub": self.hub.stats(),
            "recording": {"active": rec_active, "path": rec_path},
            "sinks": sinks_list,
            "ts": round(time.time(), 2),
        }

    def _write_status_snapshot(self) -> None:
        try:
            tmp = self._status_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.status(), ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._status_path)
        except OSError:
            pass

    def _control_loop(self) -> None:
        last_snap = 0.0
        while not self._stop_ctrl.is_set():
            if self._ctrl_path.exists():
                try:
                    sz = self._ctrl_path.stat().st_size
                    if sz > self._ctrl_offset:
                        with self._ctrl_path.open("rb") as f:
                            f.seek(self._ctrl_offset)
                            chunk = f.read()
                            self._ctrl_offset = f.tell()
                        for line in chunk.decode("utf-8", errors="ignore").splitlines():
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                cmd = json.loads(line)
                                self._handle_control_cmd(cmd)
                            except Exception as exc:
                                print(f"[EgressManager] control cmd error: {redact_url(str(exc))}", flush=True)
                except OSError:
                    pass
            now = time.monotonic()
            if now - last_snap >= 1.0:
                self._write_status_snapshot()
                last_snap = now
            time.sleep(0.2)

    def _handle_control_cmd(self, cmd: dict[str, Any]) -> None:
        action = str(cmd.get("action", "")).strip().lower()
        if action == "add_sink":
            proto = str(cmd.get("protocol", "rtmp"))
            target = str(cmd.get("target", "")).strip()
            sid = cmd.get("sink_id")
            if target:
                self.add_sink(proto, target, sink_id=str(sid) if sid else None)
        elif action == "remove_sink":
            sid = str(cmd.get("sink_id", "")).strip()
            if sid:
                self.remove_sink(sid)
        elif action == "start_record":
            self.start_recording(filename=cmd.get("filename"))
        elif action == "stop_record":
            self.stop_recording()

    # -- Frame/Audio Submission (100% compatible with RealtimeMPEGTSPipe!) ----

    def _run_worker(self) -> None:
        import numpy as np
        import torch
        from ..physics import lookahead_audio_limiter, slice_window_audio

        while True:
            item = self._q.get()
            if item is None:
                break
            rgb_u8, wave_t, cur_f, cut, is_silent = item
            try:
                with self._enc_lock:
                    if self.proc is None or self.proc.stdin is None or self.audio_w < 0:
                        continue
                    rgb_u8 = self.deflicker.process_chunk(rgb_u8)
                    n_in_frames = len(rgb_u8)
                    rgb_out = (
                        self.ofa_interp.process_chunk(rgb_u8, reset=(cur_f == 0))
                        if self.ofa_interp is not None
                        else rgb_u8
                    )
                    wave_lim = lookahead_audio_limiter(wave_t, target=self.limiter_target)
                    pcm_lim, a_off, a_cnt = slice_window_audio(
                        wave_lim, cur_f, n_in_frames, cut, fps=self.in_fps, sr=self.audio_sr_in
                    )
                    xf = min(self._audio_xfade_n, pcm_lim.shape[1] // 4)
                    if self._prev_audio_tail is not None and xf > 0 and self._prev_audio_tail.shape[1] >= xf:
                        t_ramp = torch.linspace(0.0, 1.0, xf, dtype=torch.float32)
                        w_prev = 0.5 * (1.0 + torch.cos(t_ramp * 3.14159265))
                        w_curr = 1.0 - w_prev
                        pcm_lim[:, :xf] = (
                            self._prev_audio_tail[:, :xf] * w_prev[None, :] + pcm_lim[:, :xf] * w_curr[None, :]
                        )
                    tail_end = a_off + a_cnt + xf
                    if tail_end <= wave_lim.shape[-1]:
                        self._prev_audio_tail = (
                            wave_lim[0, :, a_off + a_cnt : tail_end].detach().cpu().float().clone()
                        )
                    else:
                        self._prev_audio_tail = None
                    pcm = pcm_lim if self.bypass_audio_polish else self.audio_polish.process(pcm_lim, is_silent=is_silent)
                    # Feed video (pipe:0) and stereo f32le audio (pipe:audio_r) CONCURRENTLY!
                    # Sequential writes deadlock FFmpeg at >=768p because 1 RGB24 frame (~3.1MB)
                    # exceeds the 64KB OS pipe buffer while FFmpeg probes the audio pipe first.
                    audio_bytes = pcm.T.contiguous().numpy().astype(np.float32, copy=False).tobytes()
                    aud_err: list[BaseException] = []

                    def _write_audio_all(fd: int, data: bytes) -> None:
                        try:
                            mv = memoryview(data)
                            off = 0
                            n = len(mv)
                            while off < n:
                                written = os.write(fd, mv[off : off + 65536])
                                if written <= 0:
                                    raise BrokenPipeError("audio pipe closed")
                                off += written
                        except BaseException as exc:
                            aud_err.append(exc)

                    at = threading.Thread(target=_write_audio_all, args=(self.audio_w, audio_bytes), daemon=True)
                    at.start()
                    try:
                        n_f = len(rgb_out)
                        for f0 in range(0, n_f, 4):
                            self.proc.stdin.write(np.ascontiguousarray(rgb_out[f0 : f0 + 4]).tobytes())
                        self.proc.stdin.flush()
                    finally:
                        at.join(timeout=15.0)
                    if aud_err:
                        raise aud_err[0]
            except BaseException as exc:
                self._err.append(exc)
                break

    def submit_async(self, rgb_u8: Any, wave_t: Any, cur_f: int, cut: int, *, is_silent: bool = False) -> None:
        if self._err:
            raise self._err[0]
        self._q.put((rgb_u8, wave_t, cur_f, cut, is_silent))

    def close(self, *, out_mp4: Path | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_ctrl.set()
        self._ctrl_thread.join(timeout=2.0)
        self._q.put(None)
        self._worker.join(timeout=15.0)
        with self._enc_lock:
            self._stop_encoder_proc()
            if self.ofa_interp is not None:
                self.ofa_interp.close()
                self.ofa_interp = None
        with self._sinks_lock:
            sinks = list(self._sinks.values())
            self._sinks.clear()
        for s in sinks:
            s.stop()
        self.hub.close()
        if out_mp4 is not None and self._active_record_path and self._active_record_path.is_file():
            if out_mp4 != self._active_record_path:
                try:
                    shutil.copy2(self._active_record_path, out_mp4)
                except OSError:
                    pass
        if self._err:
            raise self._err[0]
