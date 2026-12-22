"""Unified 4-GPU (TP4xCP1) & 8-GPU (TP4xCP2) SenseNova-Realita SM120 Live Studio Driver.

Supports:
  - 4x RTX 5090 (`--gpus 4`, `TP4xCP1`, ~25.1-26.3 fps real-time streaming)
  - 8x RTX 5090 (`--gpus 8`, `TP4xCP2` Switch-matched DiT + Switch-Aware 8-GPU VAE, ~32.8-35.0 fps)
  - Task modes: `Ref2VA` (image-only ref), `RefA2V` (image + driving audio), `RefA2VA` (image + voice ref)
  - Resolutions: `544x960`, `768x1344`, `1344x768`, or host default
  - Full `rh_infinite.agent` (`LiveAgentRuntime` + `RealitaPromptCompiler` + tiered mobility)
  - Broadcast `rh_infinite.common.egress.EgressManager` (fMP4/MSE hub, RTMP, SRT, HLS, MP4 recording)
  - Optional paired `rh_infinite.demo_web.app` launcher (`launch_realita_live_with_web`)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from rh_infinite.agent import SessionControlPoller, make_audio_polish
from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present
from rh_infinite.common.kernel_loader import resolve_output_dir
from rh_infinite.realita.core.compat import (
    install_torchaudio_shim,
    require_sensenova_realita,
    resolve_h3_model_dir,
    resolve_realita_transformer_dir,
)

if TYPE_CHECKING:
    import numpy as np
    import torch
    from rh_infinite.agent.schema.host import HostPackage
    from rh_infinite.common.config import StudioConfig
    from rh_infinite.common.physics import LiveAudioBedPolish


SUPPORTED_TASK_MODES: dict[str, str] = {
    "ref2va": "Ref2VA",
    "refa2v": "RefA2V",
    "refa2va": "RefA2VA",
}


def normalize_task_mode(mode: str) -> str:
    key = str(mode or "RefA2VA").strip().lower()
    if key not in SUPPORTED_TASK_MODES:
        raise ValueError(f"Unsupported task_mode={mode!r}; expected one of Ref2VA, RefA2V, RefA2VA")
    return SUPPORTED_TASK_MODES[key]


@dataclass
class RealitaLiveConfig:
    """Configuration for `RealitaLiveDriver` (4-GPU `TP4xCP1` or 8-GPU `TP4xCP2`)."""

    gpus: int = 4
    devs: tuple[int, ...] | None = None
    host: str = "chloe_neon_en_female"
    profile: str = "640p_9x16_rt"
    width: int = 0
    height: int = 0
    task_mode: str = "RefA2VA"  # Ref2VA | RefA2V | RefA2VA
    mode: str = "proactive"  # passive | proactive
    ref_image: str = ""
    ref_audio: str = ""
    drive_audio: str = ""
    out_dir: Path | str | None = None
    quant_dir: Path | str | None = None
    h3_root: Path | str | None = None
    attn: str = "deco_sparse"  # deco_sparse | deco_compact | deco_dense | sdpa
    dense_layers: tuple[int, ...] = (0, 49)
    step_mode: str = "b4_4fwd"  # b4_4fwd | 5fwd
    vae_precision: str = "nvfp4"  # nvfp4 | fp8
    vae_overlap: int = 32
    qwen_precision: str = "nvfp4"  # nvfp4 | fp8
    chunk_size: int = 5  # 5 (17f = 0.708s) | 10 (34f = 1.417s)
    action_tier: str = ""
    burst_action_tier: str = ""
    scene_tier: str = ""
    vocal_tier: str = ""
    governance: str = ""
    llm_base_url: str = ""
    llm_model: str = ""
    llm_thinking: str = "off"
    max_chunks: int = 0  # 0 = infinite live broadcast
    no_pace: bool = False
    record_mp4: bool = False
    hls: bool = False
    rtmp_urls: list[str] = field(default_factory=list)
    srt_urls: list[str] = field(default_factory=list)
    seed: int = 42

    def resolved_devs(self) -> tuple[int, ...]:
        if self.devs is not None and len(self.devs) > 0:
            ds = tuple(int(d) for d in self.devs)
            if len(ds) not in (4, 8):
                raise ValueError(f"RealitaLiveDriver requires 4 or 8 GPUs; got devs={ds}")
            return ds
        n = int(self.gpus)
        if n not in (4, 8):
            raise ValueError(f"RealitaLiveDriver requires gpus in (4, 8); got gpus={n}")
        return tuple(range(n))

    def resolved_out_dir(self) -> Path:
        if self.out_dir is not None and str(self.out_dir).strip():
            return Path(self.out_dir).expanduser().resolve()
        n = len(self.resolved_devs())
        return (resolve_output_dir() / f"live_realita_{n}gpu").resolve()

    def resolved_quant_dir(self) -> Path:
        if self.quant_dir is not None and str(self.quant_dir).strip():
            return Path(self.quant_dir).expanduser().resolve()
        return resolve_realita_transformer_dir()

    def resolved_h3_root(self) -> Path:
        if self.h3_root is not None and str(self.h3_root).strip():
            return Path(self.h3_root).expanduser().resolve()
        return resolve_h3_model_dir()

    def resolved_llm_base_url(self, studio_fallback: str = "") -> str:
        if self.llm_base_url and self.llm_base_url.strip():
            return self.llm_base_url.strip()
        env_url = get_llm_env().get("base_url", "").strip()
        if env_url:
            return env_url
        return studio_fallback.strip()

    def normalized_task_mode(self) -> str:
        return normalize_task_mode(self.task_mode)


def _load_audio_32k_stereo(path: Path, max_seconds: float = 8.0) -> tuple[torch.Tensor, np.ndarray]:
    """Load audio file -> `(tensor [2, 1, S] float32, ndarray [2, S] float32)` at 32kHz."""
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [S, C]
    if wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    else:
        wav = wav[:, :2]
    sr_i = int(sr)
    if sr_i != 32000:
        g = math.gcd(sr_i, 32000)
        wav = resample_poly(wav, 32000 // g, sr_i // g, axis=0).astype(np.float32)
    if max_seconds > 0:
        max_s = int(round(max_seconds * 32000))
        if wav.shape[0] > max_s:
            wav = wav[:max_s]
    pcm_2s = wav.T.copy()  # [2, S]
    return torch.from_numpy(pcm_2s).unsqueeze(1).contiguous(), pcm_2s


def _slice_cyclic_rows(rows: torch.Tensor, start: int, length: int) -> torch.Tensor:
    """Slice `[1, total, C]` cleanly starting at `start` for `length` rows (wrapping smoothly)."""
    total = int(rows.shape[1])
    if total <= 0:
        return rows.new_zeros((1, length, rows.shape[-1]))
    s0 = start % total
    if s0 + length <= total:
        return rows[:, s0 : s0 + length].contiguous()
    import torch

    parts = [rows[:, s0:]]
    rem = length - (total - s0)
    while rem > 0:
        take = min(rem, total)
        parts.append(rows[:, :take])
        rem -= take
    return torch.cat(parts, dim=1).contiguous()


def _slice_cyclic_pcm(pcm_2s: np.ndarray, start: int, length: int) -> np.ndarray:
    """Slice `[2, S]` float32 PCM cleanly starting at `start` for `length` samples (wrapping smoothly)."""
    import numpy as np

    total = int(pcm_2s.shape[1])
    if total <= 0:
        return np.zeros((2, length), dtype=np.float32)
    s0 = start % total
    if s0 + length <= total:
        return pcm_2s[:, s0 : s0 + length].copy()
    parts = [pcm_2s[:, s0:]]
    rem = length - (total - s0)
    while rem > 0:
        take = min(rem, total)
        parts.append(pcm_2s[:, :take])
        rem -= take
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


class RealitaLiveDriver:
    """Unified 4-GPU (`TP4xCP1`) and 8-GPU (`TP4xCP2`) SenseNova-Realita SM120 Live Driver."""

    def __init__(self, config: RealitaLiveConfig) -> None:
        self.config = config
        self._stopping = False

    def stop(self) -> None:
        self._stopping = True

    def run(self) -> dict[str, Any]:
        load_dotenv_if_present()
        from rh_infinite.common.kernel_loader import configure_persistent_jit_cache

        configure_persistent_jit_cache()
        install_torchaudio_shim()

        import torch
        from PIL import Image

        from rh_infinite.agent import (
            AgentHyperparams,
            LiveAgentRuntime,
            RealitaPromptCompiler,
            RealitaSegment,
            compile_realita_global_text,
            load_host_package,
            resolve_host_asset,
        )
        from rh_infinite.common.config import load_studio_config
        from rh_infinite.common.egress import EgressManager
        from rh_infinite.realita.core.adaln_cache import B4_AUDIO_SIGMAS, B4_VIDEO_SIGMAS
        from rh_infinite.realita.core.live_plan import REF_VIDEO_KEY, LiveStreamingPlan
        from rh_infinite.realita.core.qwen_encoder import create_realita_qwen_encoder
        from rh_infinite.realita.core.unified_engine import UnifiedRealitaSM120Engine
        from rh_infinite.realita.core.vae_parallel import LiveAVDecoder, RealitaParallelVAE

        cfg_mod = require_sensenova_realita("config")
        ref_img_mod = require_sensenova_realita("models.reference_image")
        pack_mod = require_sensenova_realita("packing")
        sched_mod = require_sensenova_realita("scheduler")
        stream_mod = require_sensenova_realita("streaming")

        AttentionConfig = cfg_mod.AttentionConfig
        prepare_reference_image = ref_img_mod.prepare_reference_image
        build_row_timesteps = pack_mod.build_row_timesteps
        H3Sigma = sched_mod.H3Sigma
        H3State = sched_mod.H3State
        RenoiseScheduler = sched_mod.RenoiseScheduler
        GLOBAL_KEY = stream_mod.GLOBAL_KEY
        REFERENCE_KEY = stream_mod.REFERENCE_KEY
        chunk_key = stream_mod.chunk_key
        prompt_key = stream_mod.prompt_key

        rcfg = self.config
        devs = rcfg.resolved_devs()
        n_gpus = len(devs)
        tp_size = 4
        cp_size = 2 if n_gpus == 8 else 1
        topology = "8gpu_tp4_cp2" if n_gpus == 8 else "4gpu_tp4_cp1"
        task_mode = rcfg.normalized_task_mode()
        d0 = torch.device(f"cuda:{devs[0]}")

        out_dir = rcfg.resolved_out_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        quant_dir = rcfg.resolved_quant_dir()
        h3_root = rcfg.resolved_h3_root()

        inbox_path = out_dir / "live_inbox.jsonl"
        ctrl_path = out_dir / "session_control.jsonl"
        log_path = out_dir / "live_log.jsonl"
        ready_path = out_dir / "ready.json"

        studio_cfg = load_studio_config(profile=rcfg.profile)
        studio_cfg.encoder.gpu_index = devs[2] if n_gpus == 4 else devs[6]

        chunk_size = int(rcfg.chunk_size)
        if chunk_size not in (5, 10):
            raise ValueError(f"Supported chunk_size: 5 (17f) or 10 (34f); got {chunk_size}")
        clips_per_chunk = chunk_size // 5
        frames_per_chunk = 17 * clips_per_chunk
        chunk_dur_s = frames_per_chunk / 24.0
        chunk_dur_ms = chunk_dur_s * 1000.0
        pcm_samples_per_chunk = int(round(chunk_dur_s * 32000.0))

        studio_cfg.encoder.gop_frames = frames_per_chunk
        studio_cfg.encoder.rc_lookahead = 0
        studio_cfg.encoder.tune = "ull"
        studio_cfg.encoder.cq = 18
        studio_cfg.encoder.maxrate_kbps = 5000
        studio_cfg.encoder.bufsize_kbps = 10000

        llm_url = rcfg.resolved_llm_base_url(studio_cfg.agent.llm_base_url)
        if llm_url:
            studio_cfg.agent.llm_base_url = llm_url
        if rcfg.mode:
            studio_cfg.agent.mode = rcfg.mode

        host_pkg = load_host_package(rcfg.host)
        live_width = int(rcfg.width) if int(rcfg.width) > 0 else int(host_pkg.visual.width)
        live_height = int(rcfg.height) if int(rcfg.height) > 0 else int(host_pkg.visual.height)
        if live_width * live_height >= 900_000:
            studio_cfg.encoder.maxrate_kbps = 8000
            studio_cfg.encoder.bufsize_kbps = 14000

        ref_img_ov = Path(rcfg.ref_image) if rcfg.ref_image else None
        ref_aud_ov = Path(rcfg.ref_audio) if rcfg.ref_audio else None
        drive_aud_ov = Path(rcfg.drive_audio) if rcfg.drive_audio else None
        dense_ls = tuple(int(x) for x in rcfg.dense_layers)

        print(
            f"[Realita-{n_gpus}GPU-Live] Booting {topology} on GPUs {devs} | host={host_pkg.host_id} "
            f"{live_width}x{live_height} | task={task_mode} | attn={rcfg.attn} dense={dense_ls} "
            f"| step_mode={rcfg.step_mode} | vae={rcfg.vae_precision} ov={rcfg.vae_overlap} "
            f"| quant_dir={quant_dir}",
            flush=True,
        )
        t_boot = time.perf_counter()

        # 1. Load co-resident DiT (TP4xCP1 or TP4xCP2), Qwen3-VL (on devs[:4]), and Parallel VAE (4 or 8 GPUs)
        max_m_need = 5632 if chunk_size == 5 else 10496
        max_kv_need = 18432 if chunk_size == 5 else 33280

        eng = UnifiedRealitaSM120Engine(
            quant_dir,
            devs=devs,
            tp_size=tp_size,
            cp_size=cp_size,
            do_rht=True,
            max_m=max_m_need,
            step_mode=rcfg.step_mode,
        )
        qwen_devs = devs[:4]
        qwen = create_realita_qwen_encoder(
            devs=qwen_devs,
            h3_root=h3_root,
            quant_root=quant_dir,
            precision=rcfg.qwen_precision,
        )
        vae = RealitaParallelVAE(
            h3_root=h3_root,
            devs=devs,
            precision=rcfg.vae_precision,
            tile_overlap=int(rcfg.vae_overlap),
            init_resolution=(live_width, live_height),
        )

        sched = RenoiseScheduler(video_shift=5.0, audio_shift=3.0).set_timesteps(4, d0)
        b4_v_sigmas = torch.tensor(list(B4_VIDEO_SIGMAS), device=d0, dtype=torch.float32)
        b4_a_sigmas = torch.tensor(list(B4_AUDIO_SIGMAS), device=d0, dtype=torch.float32)

        base_pol = AttentionConfig()
        policy = SimpleNamespace(
            chunk_size=chunk_size,
            sink_chunk_num=int(base_pol.sink_chunk_num),
            latest_chunk_num=int(base_pol.latest_chunk_num),
            audio_latest_chunk_num=4,
            media_rope_max_chunk_offset=(int(base_pol.media_rope_max_chunk_offset) if chunk_size == 5 else 4),
            sink_text_condition=bool(base_pol.sink_text_condition),
            sink_ref_condition=bool(base_pol.sink_ref_condition),
            motion_prompt_origin=int(base_pol.motion_prompt_origin),
            media_origin=int(base_pol.media_origin),
        )
        empty_prompt = torch.empty((1, 0, 5120), device=d0, dtype=torch.bfloat16)

        print(
            f"[Realita-{n_gpus}GPU-Live] All models loaded in {time.perf_counter() - t_boot:.2f}s | "
            f"VRAM={[round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in devs]} GiB",
            flush=True,
        )

        # 2. Initialize Unified Single-Track LiveAgentRuntime + RealitaPromptCompiler
        hp_raw = dict(getattr(studio_cfg.agent, "hyperparams", None) or {})
        hp_llm = dict(hp_raw.get("llm") or {})
        hp_llm.setdefault("timeout_s", float(getattr(studio_cfg.agent, "llm_timeout_s", 8.5)))
        hp_llm.setdefault("max_retries", int(getattr(studio_cfg.agent, "max_retries", 2)))
        hp_llm["thinking_mode"] = str(rcfg.llm_thinking or getattr(studio_cfg.agent, "llm_thinking", "off") or "off")
        hp_raw["llm"] = hp_llm
        hp_rt = dict(hp_raw.get("runtime") or {})
        hp_rt.setdefault("seed", int(rcfg.seed))
        hp_raw["runtime"] = hp_rt
        agent_hp = AgentHyperparams.from_dict(hp_raw)

        compiler = RealitaPromptCompiler(
            host_pkg,
            chunk_dur_s=chunk_dur_s,
            action_tier=(rcfg.action_tier or "A1"),
            scene_tier=(rcfg.scene_tier or "S1"),
            vocal_tier=(rcfg.vocal_tier or "V1"),
        )
        brain = LiveAgentRuntime(
            host_pkg,
            mode=studio_cfg.agent.mode,
            governance=(rcfg.governance or studio_cfg.agent.governance_preset),
            hyperparams=agent_hp,
            compiler=compiler,
            relay_url=studio_cfg.agent.llm_base_url,
            api_key=(studio_cfg.agent.llm_api_key or ""),
            model=(rcfg.llm_model or studio_cfg.agent.llm_model or "gpt-4o-mini"),
            inbox_path=inbox_path,
            trace_path=out_dir / "agent_trace.jsonl",
            audience_persist_path=None,
            window_s=3.54,
            idle_window_s=5.67,
        )
        pending_stage_segs: deque[RealitaSegment] = deque()

        def _mobility_dict() -> dict[str, str]:
            return {
                "action_tier": compiler.action_tier,
                "scene_tier": compiler.scene_tier,
                "vocal_tier": compiler.vocal_tier,
            }

        def _static_prompts_to_warm(pkg: HostPackage) -> list[str]:
            return [
                f"Silent portrait presence with lips softly closed: {pkg.persona.name} breathes calmly with steady gaze.",
            ]

        def _plan_to_segment(plan_obj: Any) -> RealitaSegment:
            d = plan_obj.to_engine_dict()
            ex = dict(getattr(plan_obj, "engine_extra", None) or {})
            is_silent = not bool(d.get("uses_audio_ref"))
            kind_raw = str(ex.get("kind") or ("idle" if is_silent else "speech")).upper()
            n_ch = max(2, int(ex.get("n_chunks") or (4 if not is_silent else 6)))
            return RealitaSegment(
                is_silent=is_silent,
                kind=kind_raw,
                n_chunks=n_ch,
                motion_text=str(d.get("prompt") or ""),
                spoken_line=str(d.get("spoken_line") or ""),
                action_id=str(d.get("prompt_state") or ""),
                action_tier=str(ex.get("action_tier") or compiler.action_tier),
                scene_tier=str(ex.get("scene_tier") or compiler.scene_tier),
                vocal_tier=str(ex.get("vocal_tier") or compiler.vocal_tier),
                song_title="",
                meta=d,
            )

        # 3. Initialize EgressManager (h264_nvenc -> fMP4/MSE hub -> optional RTMP/SRT/HLS/MP4)
        audio_polish = make_audio_polish(host_pkg, studio_cfg)
        egress = EgressManager(
            out_dir,
            width=live_width,
            height=live_height,
            host_id=host_pkg.host_id,
            encoder_cfg=studio_cfg.encoder,
            audio_sr_in=studio_cfg.audio.sample_rate_in,
            audio_sr_out=studio_cfg.audio.sample_rate_out,
            limiter_target=studio_cfg.audio.limiter_target,
            xfade_ms=studio_cfg.audio.xfade_ms,
            audio_polish=audio_polish,
            enable_hls=bool(rcfg.hls),
            enable_record_mp4=bool(rcfg.record_mp4),
            initial_rtmp_targets=[
                {"id": f"rtmp_{i}", "url": u, "enabled": True} for i, u in enumerate(rcfg.rtmp_urls)
            ],
            initial_srt_targets=[
                {"id": f"srt_{i}", "url": u, "enabled": True} for i, u in enumerate(rcfg.srt_urls)
            ],
        )

        ctrl_poller = SessionControlPoller(ctrl_path)
        session_version = 1
        self._stopping = False

        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _sig_handler(_sig: int, _frame: Any) -> None:
            self._stopping = True

        try:
            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)
        except ValueError:
            # Running in a non-main thread (e.g., embedded web server worker)
            pass

        kv_cache: Any = None
        plan: LiveStreamingPlan | None = None
        av_dec: LiveAVDecoder | None = None
        gen = torch.Generator(device=d0).manual_seed(int(rcfg.seed))
        chunk_idx = 0
        seg_chunks_left = 0
        active_seg: RealitaSegment | None = None
        active_m_text = ""
        cur_f = 0
        emit_meta_q: deque[tuple[bool, dict[str, Any], str, str, str, str, str, str, str]] = deque()
        cached_ref_bundle: dict[str, Any] = {}
        has_ref_audio = False
        drive_a_rows: torch.Tensor | None = None
        drive_pcm_2s: np.ndarray | None = None
        drive_row_cursor = 0
        drive_pcm_cursor = 0

        def _prefill_condition(
            key: tuple[str, int],
            pkeys: tuple[tuple[str, int], ...],
            lay: Any,
            prompt_emb: torch.Tensor,
            cond_v: torch.Tensor | None = None,
            cond_a: torch.Tensor | None = None,
            cond_vt: float = 1.0,
        ) -> None:
            assert kv_cache is not None
            ts, ti = build_row_timesteps(
                lay,
                video_timestep=1.0,
                audio_timestep=1.0,
                condition_video_timestep=cond_vt,
                condition_audio_timestep=1.0,
            )
            kv_cache.prepare(key, pkeys, persist=True)
            eng(
                None,
                prompt_emb.to(d0, dtype=torch.bfloat16),
                ts.to(d0),
                ti.to(d0),
                lay.token_tags,
                lay.position_ids,
                lay.video_indices,
                lay.audio_indices,
                lay.text_indices,
                condition_video_states=cond_v,
                condition_audio_states=cond_a,
                kv_cache=kv_cache,
                streaming_mode="condition",
            )

        def _init_session(
            pkg: HostPackage,
            w: int,
            h: int,
            img_ov: Path | None,
            aud_ov: Path | None,
            drv_ov: Path | None,
        ) -> float:
            nonlocal kv_cache, plan, av_dec, chunk_idx, seg_chunks_left, active_seg, active_m_text
            nonlocal has_ref_audio, drive_a_rows, drive_pcm_2s, drive_row_cursor, drive_pcm_cursor

            t_s = time.perf_counter()
            if kv_cache is not None:
                kv_cache.clear()
                del kv_cache
                kv_cache = None
                gc.collect()
                for d in devs:
                    with torch.cuda.device(d):
                        torch.cuda.empty_cache()

            ref_img_p = Path(img_ov) if img_ov else resolve_host_asset(pkg.visual.ref_image_path)
            if not ref_img_p.is_file():
                raise FileNotFoundError(
                    f"Reference image not found for host '{pkg.host_id}': {ref_img_p}. "
                    "Pass --ref-image or install host assets via `rh-infinite download --target assets`."
                )
            pil_raw = Image.open(ref_img_p).convert("RGB")
            pil_ref = prepare_reference_image(pil_raw, w, h)

            ref_a_rows = None
            n_ref_a_lat = 0
            has_ref_audio = False
            drive_a_rows = None
            drive_pcm_2s = None
            drive_row_cursor = 0
            drive_pcm_cursor = 0

            if task_mode == "RefA2VA":
                ref_aud_p = Path(aud_ov) if aud_ov else resolve_host_asset(pkg.vocal.ref_audio_path)
                if ref_aud_p.is_file():
                    ref_wav, _ = _load_audio_32k_stereo(ref_aud_p, max_seconds=8.0)
                    ref_a_rows = vae.encode_reference_audio(ref_wav)
                    n_ref_a_lat = int(ref_a_rows.shape[1]) // 2
                    has_ref_audio = True
                else:
                    print(
                        f"[Realita-{n_gpus}GPU-Live] Warning: ref_audio not found ({ref_aud_p}); "
                        "continuing without audio timbre reference (Ref2VA behavior).",
                        flush=True,
                    )
            elif task_mode == "RefA2V":
                drv_p = Path(drv_ov) if drv_ov else (Path(aud_ov) if aud_ov else resolve_host_asset(pkg.vocal.ref_audio_path))
                if not drv_p.is_file():
                    raise FileNotFoundError(
                        f"RefA2V mode requires --drive-audio (or valid host ref_audio), missing: {drv_p}"
                    )
                drv_wav, drv_pcm = _load_audio_32k_stereo(drv_p, max_seconds=600.0)
                drive_a_rows = vae.encode_reference_audio(drv_wav)
                drive_pcm_2s = drv_pcm

            num_audio_refs = 1 if has_ref_audio else 0
            g_text = compile_realita_global_text(pkg, width=w, height=h)
            g_emb, g_tags = qwen.encode_reference_prompt(g_text, [pil_ref], num_audio_refs)
            ref_v_rows, ref_geom = vae.encode_reference_image(pil_ref)

            plan = LiveStreamingPlan(
                global_token_tags=g_tags,
                references=[ref_geom],
                num_reference_audio_latents=n_ref_a_lat,
                latent_height=h // 16,
                latent_width=w // 16,
                policy=policy,
            )
            kv_cache = eng.create_kv_cache(
                plan,
                attn_backend=rcfg.attn,
                dense_layers=dense_ls,
                latest_history_frames=2,
                max_kv=max_kv_need,
            )
            av_dec = LiveAVDecoder(vae, width=w, height=h, chunk_size=chunk_size)

            _prefill_condition(GLOBAL_KEY, (), plan.global_layout(), g_emb)
            ref_noise = torch.randn(ref_v_rows.shape, generator=gen, device=d0, dtype=torch.float32)
            cond_v_aug = (0.999 * ref_v_rows.float() + 0.001 * ref_noise).to(torch.bfloat16)
            _prefill_condition(
                REFERENCE_KEY,
                (GLOBAL_KEY,),
                plan.reference_layout(),
                empty_prompt,
                cond_v=cond_v_aug,
                cond_a=ref_a_rows,
                cond_vt=0.999,
            )
            kv_cache.register_ref_video_view(REFERENCE_KEY, REF_VIDEO_KEY, plan.num_reference_video_rows)
            cached_ref_bundle.clear()
            cached_ref_bundle.update(
                {
                    "pil_ref": pil_ref,
                    "cond_v_aug": cond_v_aug,
                    "ref_a_rows": ref_a_rows,
                    "num_audio_refs": num_audio_refs,
                }
            )

            for sp in _static_prompts_to_warm(pkg):
                qwen.encode_text(sp, bucket_len=128)
            eng.synchronize_all()

            chunk_idx = 0
            seg_chunks_left = 0
            active_seg = None
            active_m_text = ""
            emit_meta_q.clear()
            dt_s = time.perf_counter() - t_s
            print(
                f"[Realita-{n_gpus}GPU-Live] Session initialized ({pkg.host_id}, {w}x{h}, task={task_mode}, "
                f"ref_img={pil_ref.size}, ref_a_lat={n_ref_a_lat}, mobility={_mobility_dict()}) "
                f"in {dt_s:.2f}s | VRAM={[round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in devs]} GiB",
                flush=True,
            )
            return dt_s

        def _reanchor_global_live() -> None:
            if not cached_ref_bundle or kv_cache is None or plan is None:
                return
            t_r = time.perf_counter()
            g_text = compile_realita_global_text(host_pkg, width=live_width, height=live_height)
            g_emb, g_tags = qwen.encode_reference_prompt(
                g_text,
                [cached_ref_bundle["pil_ref"]],
                int(cached_ref_bundle.get("num_audio_refs", 0)),
            )
            plan.update_global_prompt(g_tags)
            for cp_b in kv_cache._buffers:
                for t_b in cp_b:
                    for ek in (GLOBAL_KEY, REFERENCE_KEY, REF_VIDEO_KEY):
                        t_b.pop(ek, None)
            kv_cache._prefix_sig = None
            _prefill_condition(GLOBAL_KEY, (), plan.global_layout(), g_emb)
            _prefill_condition(
                REFERENCE_KEY,
                (GLOBAL_KEY,),
                plan.reference_layout(),
                empty_prompt,
                cond_v=cached_ref_bundle["cond_v_aug"],
                cond_a=cached_ref_bundle["ref_a_rows"],
                cond_vt=0.999,
            )
            kv_cache.register_ref_video_view(REFERENCE_KEY, REF_VIDEO_KEY, plan.num_reference_video_rows)
            for sp in _static_prompts_to_warm(host_pkg):
                qwen.encode_text(sp, bucket_len=128)
            eng.synchronize_all()
            print(
                f"[Realita-{n_gpus}GPU-Live] Hot-reanchored GLOBAL+REF for mobility={_mobility_dict()} "
                f"in {(time.perf_counter() - t_r) * 1000.0:.1f}ms",
                flush=True,
            )

        def _write_ready() -> None:
            pui = host_pkg.effective_presence_ui()
            payload = {
                "ready": True,
                "live_agent": True,
                "engine": f"realita_sm120_{n_gpus}gpu",
                "topology": topology,
                "task_mode": task_mode,
                "attn_backend": rcfg.attn,
                "step_mode": rcfg.step_mode,
                "vae_precision": rcfg.vae_precision,
                "vae_overlap": int(rcfg.vae_overlap),
                "qwen_precision": rcfg.qwen_precision,
                "devs": list(devs),
                "ts": time.time(),
                "session_version": session_version,
                "stream_epoch": egress.hub.epoch,
                "num_windows": 0,
                "width": live_width,
                "height": live_height,
                "aspect": f"{live_width}:{live_height}",
                "host_id": host_pkg.host_id,
                "host_name": host_pkg.persona.name,
                "display_title": host_pkg.display_title,
                "language": host_pkg.persona.language,
                "gender": host_pkg.persona.gender,
                "style": host_pkg.visual.style,
                "role_summary": host_pkg.persona.role_summary,
                "background": host_pkg.persona.background,
                "scene": host_pkg.host_id,
                "presence_ui": pui.to_dict(),
                "quick_actions": list(host_pkg.quick_actions),
                "broadcast_mode": brain.mode.value,
                "governance": brain.governance_dict(),
                "agent_hyperparams": brain.hp.to_dict(),
                "transport": "fmp4",
                "lead_s": round(chunk_dur_s, 2),
                "idle_abort": True,
                "latent_frames": chunk_size,
                "idle_latent_frames": chunk_size,
                "window_s": round(chunk_dur_s, 3),
                "idle_window_s": round(chunk_dur_s, 3),
                "sparse_attn": {"enabled": rcfg.attn in ("deco_compact", "deco_sparse"), "mode": rcfg.attn},
                "mobility": _mobility_dict(),
            }
            tmp = ready_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(ready_path)
            studio_cfg.engine.host = host_pkg.host_id
            studio_cfg.engine.width = live_width
            studio_cfg.engine.height = live_height
            studio_cfg.save_effective_config(out_dir)

        _init_session(host_pkg, live_width, live_height, ref_img_ov, ref_aud_ov, drive_aud_ov)
        _write_ready()

        steady_dit_ms: list[float] = []
        steady_vae_ms: list[float] = []
        steady_e2e_ms: list[float] = []
        playback_origin_wall: float | None = None
        playback_origin_f = 0
        total_chunks_done = 0

        try:
            while not self._stopping and (rcfg.max_chunks <= 0 or total_chunks_done < rcfg.max_chunks):
                # 1. Poll WebUI live session control commands
                for cmd in ctrl_poller.poll_all():
                    act = str(cmd.get("action", "")).strip().lower()
                    if act == "reload_persona":
                        try:
                            host_pkg = host_pkg.with_persona_patch(cmd)
                            brain.reload_host(host_pkg, reset_timeline=False)
                            session_version += 1
                            brain.set_session_version(session_version)
                            _write_ready()
                            print(f"[Realita-{n_gpus}GPU-Live] Persona hot-reloaded -> {host_pkg.persona.name}", flush=True)
                        except Exception as exc:
                            print(f"[Realita-{n_gpus}GPU-Live] reload_persona failed ({exc!r})", flush=True)
                    elif act == "set_governance":
                        try:
                            preset = cmd.get("preset")
                            patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else None
                            gov_d = brain.reload_governance(preset=preset, patch=patch)
                            session_version += 1
                            brain.set_session_version(session_version)
                            _write_ready()
                            print(
                                f"[Realita-{n_gpus}GPU-Live] Governance updated -> preset={gov_d.get('preset_id')} (v{session_version})",
                                flush=True,
                            )
                        except Exception as exc:
                            print(f"[Realita-{n_gpus}GPU-Live] set_governance failed ({exc!r})", flush=True)
                    elif act == "set_agent_config":
                        try:
                            patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else {}
                            brain.reload_hyperparams(patch)
                            session_version += 1
                            brain.set_session_version(session_version)
                            _write_ready()
                            print(f"[Realita-{n_gpus}GPU-Live] Agent hyperparams updated (v{session_version})", flush=True)
                        except Exception as exc:
                            print(f"[Realita-{n_gpus}GPU-Live] set_agent_config failed ({exc!r})", flush=True)
                    elif act == "switch_session":
                        req_host = str(cmd.get("host") or host_pkg.host_id)
                        new_host = load_host_package(req_host)
                        if isinstance(cmd.get("persona_patch"), dict):
                            new_host = new_host.with_persona_patch(cmd["persona_patch"])
                        new_w = int(cmd.get("width") or 0) or new_host.visual.width
                        new_h = int(cmd.get("height") or 0) or new_host.visual.height
                        new_img = Path(cmd["ref_image"]) if cmd.get("ref_image") else None
                        new_aud = Path(cmd["ref_audio"]) if cmd.get("ref_audio") else None
                        new_drv = Path(cmd["drive_audio"]) if cmd.get("drive_audio") else drive_aud_ov
                        host_pkg = new_host
                        live_width, live_height = new_w, new_h
                        brain.reload_host(host_pkg, reset_timeline=True)
                        pending_stage_segs.clear()
                        _init_session(host_pkg, live_width, live_height, new_img, new_aud, new_drv)
                        egress.reconfigure(
                            width=live_width,
                            height=live_height,
                            host_id=host_pkg.host_id,
                            audio_polish=make_audio_polish(host_pkg, studio_cfg),
                        )
                        cur_f = 0
                        playback_origin_wall = None
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                    elif act == "set_mobility":
                        prev_st = compiler.scene_tier
                        compiler.set_tiers(
                            action_tier=cmd.get("action_tier"),
                            scene_tier=cmd.get("scene_tier"),
                            vocal_tier=cmd.get("vocal_tier"),
                        )
                        need_re = compiler.scene_tier != prev_st
                        if need_re:
                            _reanchor_global_live()
                        active_m_text = ""
                        if active_seg is not None and active_seg.is_silent:
                            seg_chunks_left = 0
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                        print(
                            f"[Realita-{n_gpus}GPU-Live] Mobility updated -> {_mobility_dict()} (reanchor={need_re})",
                            flush=True,
                        )
                    elif act == "trigger_action":
                        aid = str(cmd.get("action_id") or "heart_gesture").strip()
                        say_ov = str(cmd.get("spoken_line") or "").strip()
                        nc_ov = max(2, int(cmd.get("n_chunks") or 4))
                        act_desc = aid.replace("_", " ")
                        m_txt = (
                            f"{host_pkg.persona.name} performs {act_desc} warmly toward the camera"
                            + (f" while speaking naturally: {say_ov}" if say_ov else " with a soft smile and closed lips.")
                        )
                        tseg = RealitaSegment(
                            is_silent=(not bool(say_ov)),
                            kind="ACTION",
                            n_chunks=nc_ov,
                            motion_text=m_txt,
                            spoken_line=say_ov,
                            action_id=aid,
                            action_tier=compiler.action_tier,
                            scene_tier=compiler.scene_tier,
                            vocal_tier=compiler.vocal_tier,
                            meta={"broadcast_state": "stage_action", "chapter": aid},
                        )
                        pending_stage_segs.append(tseg)
                        if active_seg is not None and active_seg.is_silent:
                            seg_chunks_left = 0
                        print(
                            f"[Realita-{n_gpus}GPU-Live] Queued FAST_ACTION -> {tseg.action_id} "
                            f"({tseg.action_tier}, {tseg.n_chunks}ch)",
                            flush=True,
                        )
                    elif act == "trigger_sing":
                        if compiler.vocal_tier == "V0":
                            print(f"[Realita-{n_gpus}GPU-Live] Queued SING -> BLOCKED_BY_V0", flush=True)
                        else:
                            title = str(cmd.get("title") or "Live Melody").strip()
                            raw_lyrics = cmd.get("lyrics")
                            lines = (
                                [str(x).strip() for x in raw_lyrics if str(x).strip()]
                                if isinstance(raw_lyrics, list)
                                else ([ln.strip() for ln in str(raw_lyrics or "").splitlines() if ln.strip()])
                            )
                            if not lines:
                                lines = [host_pkg.default_opening_line()]
                            style = str(cmd.get("style") or "warm melodic vocal").strip()
                            for ln in lines:
                                pending_stage_segs.append(
                                    RealitaSegment(
                                        is_silent=False,
                                        kind="SING",
                                        n_chunks=5,
                                        motion_text=f"{host_pkg.persona.name} sways gently and sings in a {style}: {ln}",
                                        spoken_line=ln,
                                        action_id="sing_phrase",
                                        action_tier=compiler.action_tier,
                                        scene_tier=compiler.scene_tier,
                                        vocal_tier=compiler.vocal_tier,
                                        song_title=title,
                                        meta={"broadcast_state": "singing", "chapter": title},
                                    )
                                )
                            if active_seg is not None and active_seg.is_silent:
                                seg_chunks_left = 0
                            print(f"[Realita-{n_gpus}GPU-Live] Queued SING -> {title} ({len(lines)} lines)", flush=True)
                    elif act == "stop_sing":
                        pending_stage_segs = deque(s for s in pending_stage_segs if s.kind != "SING")
                        if active_seg is not None and active_seg.kind == "SING":
                            seg_chunks_left = 0
                        print(f"[Realita-{n_gpus}GPU-Live] Stopped singing -> settling cleanly", flush=True)

                # 2. Switch motion segment at chunk boundary or preempt silent IDLE on urgent danmaku
                need_new_seg = (chunk_idx == 0) or (active_seg is None) or (seg_chunks_left <= 0)
                if not need_new_seg and active_seg.is_silent and (bool(pending_stage_segs) or brain.has_urgent_event()):
                    need_new_seg = True

                assert plan is not None and kv_cache is not None and av_dec is not None
                dt_qwen_ms = 0.0
                if need_new_seg:
                    if pending_stage_segs:
                        active_seg = pending_stage_segs.popleft()
                    else:
                        active_seg = _plan_to_segment(brain.next_plan(max_wait_s=0.05))
                    seg_chunks_left = int(active_seg.n_chunks)
                    m_text = active_seg.motion_text
                    if chunk_idx == 0 or m_text != active_m_text:
                        tq0 = time.perf_counter()
                        m_emb, m_tags = qwen.encode_text(m_text, bucket_len=128)
                        use_ra = bool(has_ref_audio and (not active_seg.is_silent))
                        seg_id = plan.add_motion_segment(chunk_idx, m_tags, use_ref_audio=use_ra, kv_bucket_len=128)
                        _prefill_condition(
                            prompt_key(seg_id),
                            plan.fixed_keys(use_ref_audio=use_ra),
                            plan.prompt_layout(seg_id),
                            m_emb,
                        )
                        kv_cache.pad_prompt_entry(prompt_key(seg_id), 128)
                        eng.synchronize_all()
                        dt_qwen_ms = (time.perf_counter() - tq0) * 1000.0
                        active_m_text = m_text

                # 3. Denoise 1 causal chunk (b4_4fwd or 5fwd)
                t_c0 = time.perf_counter()
                c_lay = plan.chunk_layout(chunk_idx)
                n_v = int(c_lay.video_indices.numel())
                n_a = int(c_lay.audio_indices.numel())
                v_state = torch.randn((1, n_v, 96), generator=gen, device=d0, dtype=torch.float32)

                is_refa2v = (task_mode == "RefA2V") and (drive_a_rows is not None)
                ext_pcm_chunk: torch.Tensor | None = None
                if is_refa2v:
                    assert drive_a_rows is not None and drive_pcm_2s is not None
                    a_drive = _slice_cyclic_rows(drive_a_rows, drive_row_cursor, n_a).to(d0, dtype=torch.float32)
                    drive_row_cursor += n_a
                    pcm_np = _slice_cyclic_pcm(drive_pcm_2s, drive_pcm_cursor, pcm_samples_per_chunk)
                    drive_pcm_cursor += pcm_samples_per_chunk
                    ext_pcm_chunk = torch.from_numpy(pcm_np)
                    state = H3State(v_state, a_drive)
                else:
                    a_state = torch.randn((1, n_a, 32), generator=gen, device=d0, dtype=torch.float32)
                    state = H3State(v_state, a_state)

                use_b4 = rcfg.step_mode == "b4_4fwd"
                do_clean = (not use_b4) or (chunk_idx == 0)
                for step_i in range(4):
                    if use_b4:
                        sig = H3Sigma(video=b4_v_sigmas[step_i : step_i + 1], audio=b4_a_sigmas[step_i : step_i + 1])
                        next_sig = H3Sigma(
                            video=b4_v_sigmas[step_i + 1 : step_i + 2],
                            audio=b4_a_sigmas[step_i + 1 : step_i + 2],
                        )
                    else:
                        sig = sched.sigma_at(step_i, 1)
                        next_sig = sched.sigma_at(step_i + 1, 1)

                    is_last = step_i == 3
                    persist_now = (not do_clean) and is_last
                    aud_ts = 1.0 if is_refa2v else (1.0 - float(sig.audio[0]))
                    ts, ti = build_row_timesteps(
                        c_lay,
                        video_timestep=1.0 - float(sig.video[0]),
                        audio_timestep=aud_ts,
                    )
                    kv_cache.prepare(
                        chunk_key(chunk_idx) if persist_now else ("noisy", chunk_idx),
                        plan.noisy_prefix_keys(chunk_idx),
                        persist=persist_now,
                    )
                    out = eng(
                        state.video.to(torch.bfloat16),
                        empty_prompt,
                        ts.to(d0),
                        ti.to(d0),
                        c_lay.token_tags,
                        c_lay.position_ids,
                        c_lay.video_indices,
                        c_lay.audio_indices,
                        c_lay.text_indices,
                        audio_hidden_states=state.audio.to(torch.bfloat16),
                        kv_cache=kv_cache,
                        streaming_mode="chunk",
                        chunk_index=chunk_idx,
                    )
                    pred = H3State(-out.sample.float(), -out.audio_sample.float())
                    if not is_last:
                        step_noise = H3State(
                            torch.randn(state.video.shape, generator=gen, device=d0, dtype=torch.float32),
                            torch.randn(state.audio.shape, generator=gen, device=d0, dtype=torch.float32),
                        )
                        next_state = sched.step(state, pred, sig, next_sig, step_noise)
                    else:
                        next_state = sched._step_to(state, pred, sig, sig.zeros_like())
                    state = H3State(next_state.video, state.audio) if is_refa2v else next_state

                if do_clean:
                    ts_c, ti_c = build_row_timesteps(c_lay, video_timestep=1.0, audio_timestep=1.0)
                    kv_cache.prepare(chunk_key(chunk_idx), plan.clean_prefix_keys(chunk_idx), persist=True)
                    eng(
                        state.video.to(torch.bfloat16),
                        empty_prompt,
                        ts_c.to(d0),
                        ti_c.to(d0),
                        c_lay.token_tags,
                        c_lay.position_ids,
                        c_lay.video_indices,
                        c_lay.audio_indices,
                        c_lay.text_indices,
                        audio_hidden_states=state.audio.to(torch.bfloat16),
                        kv_cache=kv_cache,
                        streaming_mode="chunk",
                        chunk_index=chunk_idx,
                    )
                kv_cache.finish_chunk(chunk_idx)
                plan.prune_old_chunks(chunk_idx)
                eng.synchronize_all()
                dt_dit_ms = (time.perf_counter() - t_c0) * 1000.0

                # 4. 4-GPU / 8-GPU Switch-Aware Parallel VAE decode (0.0ms A/V sync)
                assert active_seg is not None
                emit_meta_q.append(
                    (
                        active_seg.is_silent,
                        dict(active_seg.meta),
                        active_seg.spoken_line,
                        active_seg.kind,
                        active_seg.action_id,
                        active_seg.action_tier,
                        active_seg.scene_tier,
                        active_seg.vocal_tier,
                        active_seg.song_title,
                    )
                )
                t_v0 = time.perf_counter()
                emitted = av_dec.push_chunk(state.video, state.audio, external_audio_pcm=ext_pcm_chunk)
                dt_vae_ms = (time.perf_counter() - t_v0) * 1000.0
                dt_e2e_ms = dt_qwen_ms + dt_dit_ms + dt_vae_ms

                if emitted is not None:
                    rgb_u8, wave_t = emitted
                    (
                        emit_is_silent,
                        emit_meta,
                        emit_say,
                        emit_kind,
                        emit_act,
                        emit_at,
                        emit_st,
                        emit_vt,
                        emit_song,
                    ) = (
                        emit_meta_q.popleft()
                        if emit_meta_q
                        else (
                            active_seg.is_silent,
                            active_seg.meta,
                            active_seg.spoken_line,
                            active_seg.kind,
                            active_seg.action_id,
                            active_seg.action_tier,
                            active_seg.scene_tier,
                            active_seg.vocal_tier,
                            active_seg.song_title,
                        )
                    )
                    if playback_origin_wall is None:
                        playback_origin_wall = time.perf_counter()
                        playback_origin_f = cur_f

                    # Zero-contention wall-clock pacing slack (pre-warm next queued stage segment if any)
                    if not rcfg.no_pace and playback_origin_wall is not None:
                        aired_s = (cur_f - playback_origin_f) / 24.0
                        wall_s = time.perf_counter() - playback_origin_wall
                        ahead_s = aired_s - wall_s
                        if ahead_s > 0.35 and pending_stage_segs:
                            next_mt = pending_stage_segs[0].motion_text
                            if next_mt:
                                qwen.encode_text(next_mt, bucket_len=128)
                                wall_s = time.perf_counter() - playback_origin_wall
                                ahead_s = aired_s - wall_s
                        if ahead_s > 2.1:
                            time.sleep(min(0.4, ahead_s - 2.1))

                    aud_rms = float(torch.sqrt(torch.mean(wave_t.float() ** 2)).item())
                    if is_refa2v:
                        gate_silent = False
                    else:
                        gate_silent = True if emit_kind == "IDLE" else bool(emit_is_silent and aud_rms < 0.020)

                    egress.submit_async(rgb_u8, wave_t.unsqueeze(0), cur_f, 0, is_silent=gate_silent)
                    luma_m = float(rgb_u8.mean())
                    rtf = dt_e2e_ms / chunk_dur_ms
                    brain.report_feedback(
                        window_id=chunk_idx,
                        aired_text=emit_say,
                        audio_rms=aud_rms,
                        rtf=rtf,
                        window_s=chunk_dur_s,
                    )

                    rec = {
                        "window": chunk_idx,
                        "session_version": session_version,
                        "topology": topology,
                        "task_mode": task_mode,
                        "host_id": host_pkg.host_id,
                        "width": live_width,
                        "height": live_height,
                        "t_stream_s": round(cur_f / 24.0, 2),
                        "window_s": round(chunk_dur_s, 3),
                        "latent_frames": chunk_size,
                        "kind": emit_kind,
                        "mode": ("sing" if emit_kind == "SING" else ("silent" if emit_is_silent else "speech")),
                        "action_id": emit_act,
                        "action_tier": emit_at,
                        "scene_tier": emit_st,
                        "vocal_tier": emit_vt,
                        "song_title": emit_song,
                        "broadcast_mode": brain.mode.value,
                        "broadcast_state": emit_meta.get("broadcast_state", ""),
                        "chapter": emit_meta.get("chapter", ""),
                        "say": emit_say,
                        "event": emit_meta.get("event"),
                        "qwen_s": round(dt_qwen_ms / 1000.0, 3),
                        "dit_s": round(dt_dit_ms / 1000.0, 3),
                        "vae_s": round(dt_vae_ms / 1000.0, 3),
                        "e2e_s": round(dt_e2e_ms / 1000.0, 3),
                        "rtf": round(rtf, 3),
                        "luma": round(luma_m, 1),
                        "audio_rms": round(aud_rms, 4),
                    }
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cur_f += int(rgb_u8.shape[0])

                    if chunk_idx >= 5:
                        steady_dit_ms.append(dt_dit_ms)
                        steady_vae_ms.append(dt_vae_ms)
                        steady_e2e_ms.append(dt_e2e_ms)
                    fps_now = frames_per_chunk * 1000.0 / max(dt_e2e_ms, 1.0)
                    print(
                        f"[c={chunk_idx:4d} t={cur_f / 24.0:6.1f}s] qwen={dt_qwen_ms:4.0f}ms dit={dt_dit_ms:5.1f}ms "
                        f"vae={dt_vae_ms:5.1f}ms e2e={dt_e2e_ms:5.1f}ms (RTF={rtf:.3f}, {fps_now:4.1f}fps) "
                        f"| {emit_kind}[{emit_act}/{emit_at}/{emit_st}] {(emit_say[:24] if not emit_is_silent else '')}",
                        flush=True,
                    )
                else:
                    print(
                        f"[c={chunk_idx:4d} prebuf] qwen={dt_qwen_ms:4.0f}ms dit={dt_dit_ms:5.1f}ms "
                        "(buffering 0ms A/V lookahead)",
                        flush=True,
                    )

                chunk_idx += 1
                seg_chunks_left -= 1
                total_chunks_done += 1
        finally:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
            egress.close()
            brain.close()
            if kv_cache is not None:
                kv_cache.clear()
            if hasattr(qwen, "close"):
                qwen.close()
            vae.close()
            eng.close()

        peak_vram = [round(torch.cuda.max_memory_allocated(d) / (1024**3), 2) for d in devs]
        mean_e2e = sum(steady_e2e_ms) / max(len(steady_e2e_ms), 1)
        summary = {
            "topology": topology,
            "gpus": n_gpus,
            "task_mode": task_mode,
            "chunks": total_chunks_done,
            "frames_emitted": cur_f,
            "steady_dit_ms": round(sum(steady_dit_ms) / max(len(steady_dit_ms), 1), 1),
            "steady_vae_ms": round(sum(steady_vae_ms) / max(len(steady_vae_ms), 1), 1),
            "steady_e2e_ms": round(mean_e2e, 1),
            "steady_fps": round(frames_per_chunk * 1000.0 / max(mean_e2e, 1.0), 2) if steady_e2e_ms else 0.0,
            "peak_vram_gb": peak_vram,
            "out_dir": str(out_dir),
        }
        print(f"[Realita-{n_gpus}GPU-Live SUMMARY] {summary}", flush=True)
        return summary


def run_realita_live(config: RealitaLiveConfig) -> dict[str, Any]:
    """Convenience entrypoint to execute a `RealitaLiveConfig`."""
    return RealitaLiveDriver(config).run()


def launch_realita_live_with_web(
    config: RealitaLiveConfig,
    *,
    web_host: str = "0.0.0.0",
    web_port: int = 7860,
) -> int:
    """Launch `rh_infinite.demo_web.app` paired with `rh_infinite.realita.live.driver`."""
    out_dir = config.resolved_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("ready.json", "live_log.jsonl", "egress_status.json"):
        p = out_dir / fn
        if p.exists():
            p.unlink()

    py = sys.executable
    env = os.environ.copy()
    web_cmd = [
        py,
        "-u",
        "-m",
        "rh_infinite.demo_web.app",
        "--run_dir",
        str(out_dir),
        "--host",
        str(web_host),
        "--port",
        str(web_port),
    ]
    devs = config.resolved_devs()
    drv_cmd = [
        py,
        "-u",
        "-m",
        "rh_infinite.realita.live.driver",
        "--gpus",
        str(len(devs)),
        "--devs",
        ",".join(map(str, devs)),
        "--host",
        str(config.host),
        "--profile",
        str(config.profile),
        "--task-mode",
        str(config.normalized_task_mode()),
        "--attn",
        str(config.attn),
        "--dense-layers",
        ",".join(map(str, config.dense_layers)),
        "--step-mode",
        str(config.step_mode),
        "--vae-precision",
        str(config.vae_precision),
        "--vae-overlap",
        str(config.vae_overlap),
        "--qwen-precision",
        str(config.qwen_precision),
        "--chunk-size",
        str(config.chunk_size),
        "--mode",
        str(config.mode),
        "--out-dir",
        str(out_dir),
        "--seed",
        str(config.seed),
    ]
    if config.quant_dir is not None and str(config.quant_dir).strip():
        drv_cmd += ["--quant-dir", str(config.quant_dir)]
    if config.h3_root is not None and str(config.h3_root).strip():
        drv_cmd += ["--h3-root", str(config.h3_root)]
    if config.width > 0:
        drv_cmd += ["--width", str(config.width)]
    if config.height > 0:
        drv_cmd += ["--height", str(config.height)]
    if config.ref_image:
        drv_cmd += ["--ref-image", str(config.ref_image)]
    if config.ref_audio:
        drv_cmd += ["--ref-audio", str(config.ref_audio)]
    if config.drive_audio:
        drv_cmd += ["--drive-audio", str(config.drive_audio)]
    if config.action_tier:
        drv_cmd += ["--action-tier", str(config.action_tier)]
    if config.burst_action_tier:
        drv_cmd += ["--burst-action-tier", str(config.burst_action_tier)]
    if config.scene_tier:
        drv_cmd += ["--scene-tier", str(config.scene_tier)]
    if config.vocal_tier:
        drv_cmd += ["--vocal-tier", str(config.vocal_tier)]
    if config.llm_base_url:
        drv_cmd += ["--llm-base-url", str(config.llm_base_url)]
    if config.max_chunks > 0:
        drv_cmd += ["--max-chunks", str(config.max_chunks)]
    if config.no_pace:
        drv_cmd.append("--no-pace")
    if config.record_mp4:
        drv_cmd.append("--record-mp4")
    if config.hls:
        drv_cmd.append("--hls")
    for u in config.rtmp_urls:
        drv_cmd += ["--rtmp-url", u]
    for u in config.srt_urls:
        drv_cmd += ["--srt-url", u]

    print(
        f"[Realita-Launcher] Starting Demo Web Studio -> http://{web_host}:{web_port} (run_dir={out_dir})",
        flush=True,
    )
    web_proc = subprocess.Popen(web_cmd, env=env)
    print(f"[Realita-Launcher] Starting {len(devs)}-GPU Realita Live Driver (GPUs {devs})...", flush=True)
    drv_proc = subprocess.Popen(drv_cmd, env=env)

    stopping = False

    def _handle(_sig: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    rc = 0
    try:
        while not stopping:
            if web_proc.poll() is not None:
                rc = int(web_proc.returncode or 0)
                print(f"[Realita-Launcher] Web Studio exited ({rc})", flush=True)
                break
            if drv_proc.poll() is not None:
                rc = int(drv_proc.returncode or 0)
                print(f"[Realita-Launcher] Live Driver exited ({rc})", flush=True)
                break
            time.sleep(0.5)
    finally:
        for p in (drv_proc, web_proc):
            if p.poll() is None:
                p.terminate()
        for p in (drv_proc, web_proc):
            try:
                p.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                p.kill()
    return rc


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SenseNova-Realita SM120 4/8-GPU Real-Time Live Driver")
    ap.add_argument("--gpus", type=int, default=4, choices=(4, 8), help="4 (TP4xCP1) or 8 (TP4xCP2 Switch-matched)")
    ap.add_argument("--devs", type=str, default="", help="Optional explicit GPU indices, e.g. '0,1,2,3' or '0,1,2,3,4,5,6,7'")
    ap.add_argument(
        "--quant-dir",
        type=Path,
        default=None,
        help="Override REALITA_NVFP4_PATH (single .safetensors) or legacy REALITA_NVFP4_DIR",
    )
    ap.add_argument("--h3-root", type=Path, default=None, help="Override H3_MODEL_DIR")
    ap.add_argument("--host", type=str, default="chloe_neon_en_female")
    ap.add_argument("--profile", type=str, default="640p_9x16_rt")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--task-mode", type=str, default="RefA2VA", help="Ref2VA | RefA2V | RefA2VA")
    ap.add_argument("--attn", type=str, default="deco_sparse", choices=("deco_sparse", "deco_compact", "deco_dense", "sdpa"))
    ap.add_argument("--dense-layers", type=str, default="0,49")
    ap.add_argument("--step-mode", type=str, default="b4_4fwd", choices=("b4_4fwd", "5fwd"))
    ap.add_argument("--vae-precision", type=str, default="nvfp4", choices=("nvfp4", "fp8"))
    ap.add_argument("--vae-overlap", type=int, default=32)
    ap.add_argument("--qwen-precision", type=str, default="nvfp4", choices=("nvfp4", "fp8"))
    ap.add_argument("--chunk-size", type=int, default=5, choices=(5, 10))
    ap.add_argument("--ref-image", type=str, default="")
    ap.add_argument("--ref-audio", type=str, default="")
    ap.add_argument("--drive-audio", type=str, default="")
    ap.add_argument("--mode", type=str, default="proactive", choices=("passive", "proactive"))
    ap.add_argument("--action-tier", type=str, default="", choices=("", "A0", "A1", "A2", "A3"))
    ap.add_argument("--burst-action-tier", type=str, default="", choices=("", "A0", "A1", "A2", "A3"))
    ap.add_argument("--scene-tier", type=str, default="", choices=("", "S0", "S1", "S2", "S3"))
    ap.add_argument("--vocal-tier", type=str, default="", choices=("", "V0", "V1", "V2"))
    ap.add_argument("--llm-base-url", type=str, default="", help="Override H3_LLM_BASE_URL")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--record-mp4", action="store_true")
    ap.add_argument("--hls", action="store_true")
    ap.add_argument("--rtmp-url", action="append", default=[])
    ap.add_argument("--srt-url", action="append", default=[])
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = infinite live; >0 = run N chunks")
    ap.add_argument("--no-pace", action="store_true", help="Disable wall-clock pacing (benchmark mode)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with-web", action="store_true", help="Also launch Demo Web Studio UI paired with this run_dir")
    ap.add_argument("--web-host", type=str, default="0.0.0.0")
    ap.add_argument("--web-port", type=int, default=7860)
    return ap


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    devs = tuple(int(x) for x in args.devs.split(",") if x.strip()) if args.devs.strip() else None
    dense_ls = tuple(int(x) for x in args.dense_layers.split(",") if x.strip())
    cfg = RealitaLiveConfig(
        gpus=len(devs) if devs else int(args.gpus),
        devs=devs,
        host=args.host,
        profile=args.profile,
        width=int(args.width),
        height=int(args.height),
        task_mode=args.task_mode,
        mode=args.mode,
        ref_image=args.ref_image,
        ref_audio=args.ref_audio,
        drive_audio=args.drive_audio,
        out_dir=args.out_dir,
        quant_dir=args.quant_dir,
        h3_root=args.h3_root,
        attn=args.attn,
        dense_layers=dense_ls,
        step_mode=args.step_mode,
        vae_precision=args.vae_precision,
        vae_overlap=int(args.vae_overlap),
        qwen_precision=args.qwen_precision,
        chunk_size=int(args.chunk_size),
        action_tier=args.action_tier,
        burst_action_tier=args.burst_action_tier,
        scene_tier=args.scene_tier,
        vocal_tier=args.vocal_tier,
        llm_base_url=args.llm_base_url,
        max_chunks=int(args.max_chunks),
        no_pace=bool(args.no_pace),
        record_mp4=bool(args.record_mp4),
        hls=bool(args.hls),
        rtmp_urls=list(args.rtmp_url or []),
        srt_urls=list(args.srt_url or []),
        seed=int(args.seed),
    )
    if args.with_web:
        return launch_realita_live_with_web(cfg, web_host=args.web_host, web_port=int(args.web_port))
    run_realita_live(cfg)
    return 0


__all__ = [
    "RealitaLiveConfig",
    "RealitaLiveDriver",
    "SessionControlPoller",
    "launch_realita_live_with_web",
    "main",
    "normalize_task_mode",
    "run_realita_live",
]

if __name__ == "__main__":
    raise SystemExit(main())
