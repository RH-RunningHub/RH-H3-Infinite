"""Single-GPU (1x RTX 5090) 1-Pass SenseNova-Realita SM120 Generator (`5s / 15s / 30s / 60s`).

Three-stage low-VRAM sequential pipeline (fits comfortably within 32 GiB VRAM across 5s-60s):
  - Stage 0 (Encode): `Qwen3VLSingleGPUEncoder` (stage-streaming NVFP4-PP4 ~3.8 GiB or FP8 ~6.5 GiB,
                      with automatic CPU `PromptEncoder` fallback) + Video/Audio VAE ref encoders -> freed.
  - Stage 1 (DiT):    1-GPU `UnifiedRealitaSM120Engine` (`TP1xCP1`, `b4_4fwd` or `5fwd`, `deco_compact`
                      or `cpu_stream`, 1-6 ref adaptive budget) saving chunk latents to CPU FP16 -> swapped/freed.
  - Stage 2 (Decode): 1-GPU `RealitaParallelVAE` (batched NVFP4/FP8 Video VAE + FP32 Audio VAE,
                      0.0ms A/V sync lookahead) -> WAV + H.264/AAC MP4!

Supports `Ref2VA`, `RefA2V`, and `RefA2VA` across `544x960`, `768x1024`, `768x1344`, `1344x768`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from rh_infinite.common.env_loader import load_dotenv_if_present, resolve_repo_root
from rh_infinite.common.kernel_loader import resolve_output_dir
from rh_infinite.realita.core.compat import (
    install_torchaudio_shim,
    require_sensenova_realita,
    resolve_h3_model_dir,
    resolve_realita_model_dir,
    resolve_realita_nvfp4_dir,
)
from rh_infinite.realita.live.driver import (
    _load_audio_32k_stereo,
    _slice_cyclic_pcm,
    _slice_cyclic_rows,
    normalize_task_mode,
)

if TYPE_CHECKING:
    import numpy as np
    import torch


def _build_default_global_prompt(
    user_prompt: str,
    n_ref_images: int,
    has_ref_audio: bool,
    width: int,
    height: int,
) -> str:
    """Ensure `<Picture 1..K>` and optional `<Audio 1>` tags are anchored for SenseNova-Realita."""
    raw = (user_prompt or "").strip()
    if "<Picture 1>" in raw:
        return raw

    orient = "Vertical" if height >= width else "Horizontal"
    pic_defs = "\n".join(
        f"<Picture {i}> serves as visual reference #{i} for [Shot 1] ({orient} framing, subject appearance, lighting, and environment)."
        for i in range(1, max(1, n_ref_images) + 1)
    )
    aud_def = (
        "\n<Audio 1> provides <Subject 1>'s reference vocal timbre and natural cadence; the original signal is not copied."
        if has_ref_audio
        else ""
    )
    desc = raw or "A person smiles warmly toward the camera in natural lighting."
    return (
        "subject_definitions:\n"
        f"{pic_defs}\n"
        "<Subject 1> is the person depicted in <Picture 1>."
        f"{aud_def}\n\n"
        "summary:\n"
        f"{desc}\n\n"
        "detailed_description:\n"
        f"[Shot 1] {orient} framing matching <Picture 1>. {desc}\n\n"
        "overall_soundscape:\n"
        + (
            "Natural clean voice matching <Audio 1> with realistic subtle ambient room tone."
            if has_ref_audio
            else "Clean natural speech and subtle realistic environment ambience matching the scene."
        )
    )


def _write_mp4_and_wav(
    rgb_frames: np.ndarray,
    audio_2s: np.ndarray,
    mp4_path: Path,
    wav_path: Path | None,
    *,
    fps: int = 24,
    sample_rate: int = 32000,
) -> tuple[Path, Path | None]:
    """Encode `(N, H, W, 3)` uint8 RGB + `(2, S)` float32 audio -> H.264/AAC MP4 (+ optional WAV)."""
    import numpy as np
    import soundfile as sf

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames, height, width, _ = rgb_frames.shape
    pcm_s2 = np.clip(audio_2s.T, -1.0, 1.0).astype(np.float32, copy=False)  # [S, 2]

    tmp_wav_created = False
    actual_wav = wav_path
    if actual_wav is None:
        actual_wav = mp4_path.with_suffix(".tmp_audio.wav")
        tmp_wav_created = True
    actual_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(actual_wav), pcm_s2, sample_rate, subtype="PCM_16")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(actual_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-shortest",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                proc.stdin.write(np.ascontiguousarray(rgb_frames[i]).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr is not None else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg mux failed (rc={rc}): {stderr.strip()}")
    else:
        # Clean PyAV fallback when system ffmpeg CLI is absent
        import av

        with av.open(str(mp4_path), mode="w") as container:
            vstream = container.add_stream("h264", rate=fps)
            vstream.width = width
            vstream.height = height
            vstream.pix_fmt = "yuv420p"
            astream = container.add_stream("aac", rate=sample_rate)
            astream.layout = "stereo"
            for i in range(n_frames):
                vf = av.VideoFrame.from_ndarray(rgb_frames[i], format="rgb24")
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
            for pkt in vstream.encode():
                container.mux(pkt)

            audio_fltp = np.ascontiguousarray(np.clip(audio_2s, -1.0, 1.0), dtype=np.float32)
            chunk_s = 1024
            for off in range(0, audio_fltp.shape[1], chunk_s):
                sub = audio_fltp[:, off : off + chunk_s]
                af = av.AudioFrame.from_ndarray(sub, format="fltp", layout="stereo")
                af.sample_rate = sample_rate
                for pkt in astream.encode(af):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)

    if tmp_wav_created and actual_wav.exists():
        actual_wav.unlink(missing_ok=True)
        return mp4_path, None
    return mp4_path, actual_wav


@dataclass
class RealitaSingleGPUConfig:
    """Configuration for 1x RTX 5090 1-Pass SenseNova-Realita SM120 generation (`5s-60s`)."""

    duration_s: float = 5.0
    width: int = 544
    height: int = 960
    task_mode: str = "Ref2VA"  # Ref2VA | RefA2V | RefA2VA
    prompt: str = "A person smiling warmly toward the camera in soft natural lighting."
    global_prompt: str = ""
    ref_images: list[Path] = field(default_factory=list)
    ref_audio: Path | None = None
    drive_audio: Path | None = None
    out_path: Path | str | None = None
    step_mode: str = "b4_4fwd"  # b4_4fwd | 5fwd
    attn_backend: str = "deco_compact"  # deco_compact | cpu_stream | deco_dense | deco_sparse | sdpa
    vae_precision: str = "nvfp4"  # nvfp4 | fp8
    device: int = 0
    seed: int = 42
    quant_dir: Path | str | None = None
    h3_root: Path | str | None = None
    realita_model_dir: Path | str | None = None
    prepared_pt: Path | str | None = None
    dense_layers: tuple[int, ...] = (0,)
    chunk_size: int = 5
    keep_wav: bool = True
    budgeted_refs: bool | None = None

    def normalized_task_mode(self) -> str:
        return normalize_task_mode(self.task_mode)

    def resolved_out_path(self) -> Path:
        if self.out_path is not None and str(self.out_path).strip():
            return Path(self.out_path).expanduser().resolve()
        out_dir = resolve_output_dir() / "generate"
        out_dir.mkdir(parents=True, exist_ok=True)
        return (out_dir / f"realita_{self.width}x{self.height}_{int(self.duration_s)}s_{int(time.time())}.mp4").resolve()

    def resolved_quant_dir(self) -> Path:
        if self.quant_dir is not None and str(self.quant_dir).strip():
            return Path(self.quant_dir).expanduser().resolve()
        return resolve_realita_nvfp4_dir()

    def resolved_h3_root(self) -> Path:
        if self.h3_root is not None and str(self.h3_root).strip():
            return Path(self.h3_root).expanduser().resolve()
        return resolve_h3_model_dir()

    def resolved_realita_model_dir(self) -> Path:
        if self.realita_model_dir is not None and str(self.realita_model_dir).strip():
            return Path(self.realita_model_dir).expanduser().resolve()
        return resolve_realita_model_dir()


class RealitaSingleGPURunner:
    """Clean 1x RTX 5090 1-Pass SenseNova-Realita SM120 generator (`5s / 15s / 30s / 60s`)."""

    def __init__(self, config: RealitaSingleGPUConfig) -> None:
        self.config = config

    def _encode_stage0(
        self,
        *,
        dev_idx: int,
        quant_dir: Path,
        h3_root: Path,
        realita_model_dir: Path,
        width: int,
        height: int,
        task_mode: str,
    ) -> dict[str, Any]:
        """Stage 0: Encode text, 1-6 adaptive reference images, and optional audio -> CPU tensors."""
        import numpy as np
        import torch
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from PIL import Image

        from rh_infinite.realita.core.qwen_encoder import Qwen3VLSingleGPUEncoder
        from rh_infinite.realita.core.unified_engine import build_adaptive_ref_geoms

        pack_mod = require_sensenova_realita("packing")
        ref_img_mod = require_sensenova_realita("models.reference_image")

        rcfg = self.config
        dev = torch.device(f"cuda:{dev_idx}")

        # Fast-path: pre-encoded prepared `.pt` bundle (from `run_sm120_e2e` workflows)
        if rcfg.prepared_pt is not None and str(rcfg.prepared_pt).strip():
            prep_p = Path(rcfg.prepared_pt).expanduser().resolve()
            prep_d = torch.load(prep_p, map_location="cpu", weights_only=False)
            tags = list(prep_d["tag_blocks"])
            g_len = int(tags[0].numel())
            pe = prep_d["prompt_embeds"].to(torch.bfloat16)
            g_emb = pe[:, :g_len].contiguous()
            m_embs = []
            m_tags = []
            off = g_len
            for tb in tags[1:]:
                ln = int(tb.numel())
                m_embs.append(pe[:, off : off + ln].contiguous())
                m_tags.append(tb.long().cpu())
                off += ln
            seg_starts = list(prep_d.get("segment_starts") or [0])
            ref_a = prep_d.get("reference_audio")
            tgt_a = prep_d.get("target_audio")
            return {
                "g_emb_cpu": g_emb.cpu(),
                "g_tags_cpu": tags[0].long().cpu(),
                "m_embs_cpu": m_embs,
                "m_tags_cpu": m_tags,
                "segment_starts": seg_starts,
                "ref_geoms": list(prep_d["references"]),
                "ref_v_rows_cpu": prep_d["clean_reference_video"].to(torch.bfloat16).cpu(),
                "ref_a_rows_cpu": ref_a.to(torch.bfloat16).cpu() if ref_a is not None else None,
                "n_ref_a_lat": (int(ref_a.shape[1]) // 2) if ref_a is not None else 0,
                "drive_a_rows_cpu": tgt_a.to(torch.bfloat16).cpu() if (task_mode == "RefA2V" and tgt_a is not None) else None,
                "drive_pcm_2s": None,
                "num_frames_override": int(prep_d.get("num_frames") or 0),
            }

        ref_paths = [Path(p).expanduser().resolve() for p in rcfg.ref_images if str(p).strip()]
        if not ref_paths:
            raise ValueError(
                "RealitaSingleGPURunner requires at least 1 reference image (`ref_images`) or `prepared_pt`."
            )
        if len(ref_paths) > 6:
            raise ValueError(f"RealitaSingleGPURunner supports 1-6 reference images; got {len(ref_paths)}")
        for rp in ref_paths:
            if not rp.is_file():
                raise FileNotFoundError(f"Reference image not found: {rp}")

        # Adaptive multi-ref spatial budget (1 ref -> full WxH; 2..6 refs -> token-budget-matched)
        target_whs = build_adaptive_ref_geoms(len(ref_paths), width, height, budgeted=rcfg.budgeted_refs)
        pil_refs: list[Any] = []
        for rp, (tw, th) in zip(ref_paths, target_whs):
            pil_raw = Image.open(rp).convert("RGB")
            pil_refs.append(ref_img_mod.prepare_reference_image(pil_raw, int(tw), int(th)))

        has_ref_audio = (
            task_mode == "RefA2VA"
            and rcfg.ref_audio is not None
            and Path(rcfg.ref_audio).expanduser().is_file()
        )
        g_prompt_raw = (rcfg.global_prompt or "").strip() or rcfg.prompt
        g_prompt = _build_default_global_prompt(g_prompt_raw, len(pil_refs), has_ref_audio, width, height)
        m_prompt = (rcfg.prompt or "").strip() or "A person smiles naturally while facing the camera."

        # 0A. Qwen3-VL 50-layer text + vision prompt encoding (stage-streaming NVFP4/FP8 preferred, CPU fallback)
        pp4_ok = (quant_dir / "qwen3vl_50l_nvfp4_pp4" / "qwen_nvfp4_pp4_manifest.json").is_file()
        fp8_ok = (quant_dir / "qwen3vl_50l_fp8" / "qwen_fp8_manifest.json").is_file()
        if pp4_ok or fp8_ok:
            qwen = Qwen3VLSingleGPUEncoder(quant_root=quant_dir, h3_root=h3_root, device=dev_idx)
            try:
                g_emb, g_tags = qwen.encode_reference_prompt(g_prompt, pil_refs, 1 if has_ref_audio else 0)
                m_emb, m_tags = qwen.encode_text(m_prompt)
                g_emb_cpu = g_emb.to(torch.bfloat16).cpu()
                g_tags_cpu = g_tags.long().cpu()
                m_emb_cpu = m_emb.to(torch.bfloat16).cpu()
                m_tags_cpu = m_tags.long().cpu()
            finally:
                qwen.close()
                del qwen
                gc.collect()
                torch.cuda.empty_cache()
        else:
            # Safe CPU fallback using upstream SenseNova-Realita PromptEncoder (avoids 65GB BF16 GPU OOM)
            te_mod = require_sensenova_realita("models.text_encoder")
            pe_src = realita_model_dir if (realita_model_dir / "text_encoder").is_dir() else h3_root
            enc = te_mod.PromptEncoder(str(pe_src), device=torch.device("cpu"))
            try:
                g_emb, g_tags = enc.encode_reference_prompt(g_prompt, pil_refs, 1 if has_ref_audio else 0)
                m_emb, m_tags = enc.encode_text(m_prompt)
                g_emb_cpu = g_emb.to(torch.bfloat16).cpu()
                g_tags_cpu = g_tags.long().cpu()
                m_emb_cpu = m_emb.to(torch.bfloat16).cpu()
                m_tags_cpu = m_tags.long().cpu()
            finally:
                del enc
                gc.collect()

        # 0B. Encode reference images (Video VAE encoder only) & optional audio (Audio VAE encoder only)
        ref_v_chunks: list[torch.Tensor] = []
        ref_geoms: list[Any] = []
        with torch.inference_mode(), torch.cuda.device(dev):
            vae_cpu = AutoencoderKLMiniMaxH3.from_pretrained(
                h3_root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
            ).eval()
            vae_cpu.decoder = None
            vae_cpu.post_quant_conv = None
            v_mean = torch.tensor(vae_cpu.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
            v_std = torch.tensor(vae_cpu.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)
            px_mean = torch.tensor(pack_mod.PIXEL_MEAN, device=dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
            px_std = torch.tensor(pack_mod.PIXEL_STD, device=dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
            vae_cpu.encoder.to(dev)
            vae_cpu.quant_conv.to(dev)
            enc_dt = (
                vae_cpu.encoder.conv_in.bias.dtype
                if vae_cpu.encoder.conv_in.bias is not None
                else next(vae_cpu.encoder.parameters()).dtype
            )
            try:
                for pil_img in pil_refs:
                    pixels = torch.from_numpy(np.asarray(pil_img.convert("RGB")).copy()).to(dev)
                    pixels = pixels.permute(2, 0, 1)[None, :, None].float().div(255.0)
                    x = ((pixels - px_mean) / px_std).to(dtype=enc_dt)
                    moments = vae_cpu._encode_clip(x)
                    lat = (
                        DiagonalGaussianDistribution(moments.float())
                        .sample(generator=torch.Generator().manual_seed(42))
                        .to(torch.float16)
                        .float()
                        .cpu()
                    )
                    ref_geoms.append(
                        pack_mod.ImageReferenceGeometry(latent_height=int(lat.shape[3]), latent_width=int(lat.shape[4]))
                    )
                    rows = pack_mod.patchify_video_latents((lat - v_mean) / v_std)[None].to(torch.bfloat16).cpu()
                    ref_v_chunks.append(rows)
            finally:
                del vae_cpu
                gc.collect()
                torch.cuda.empty_cache()

            ref_v_rows_cpu = torch.cat(ref_v_chunks, dim=1).contiguous()

            ref_a_rows_cpu = None
            n_ref_a_lat = 0
            drive_a_rows_cpu = None
            drive_pcm_2s = None

            need_aud_enc = has_ref_audio or (task_mode == "RefA2V")
            if need_aud_enc:
                aud_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
                    h3_root / "audio_vae", torch_dtype=torch.float32, local_files_only=True
                ).to(dev).eval()
                a_mean = torch.tensor(aud_vae.config.latents_mean, device=dev, dtype=torch.float32).view(1, -1, 1)
                a_std = torch.tensor(aud_vae.config.latents_std, device=dev, dtype=torch.float32).view(1, -1, 1)
                try:
                    if has_ref_audio and rcfg.ref_audio is not None:
                        wav_t, _ = _load_audio_32k_stereo(Path(rcfg.ref_audio).expanduser().resolve(), max_seconds=8.0)
                        lat = aud_vae.encode(wav_t.to(dev), return_dict=False)[0].mode().float()
                        lat = (lat - a_mean) / a_std
                        ref_a_rows_cpu = lat.transpose(1, 2).reshape(1, -1, lat.shape[1]).to(torch.bfloat16).cpu()
                        n_ref_a_lat = int(ref_a_rows_cpu.shape[1]) // 2

                    if task_mode == "RefA2V":
                        drv_src = rcfg.drive_audio or rcfg.ref_audio
                        if drv_src is None or not Path(drv_src).expanduser().is_file():
                            raise FileNotFoundError(
                                "RefA2V mode requires a valid `drive_audio` (or `ref_audio`) file."
                            )
                        wav_t, pcm_2s = _load_audio_32k_stereo(
                            Path(drv_src).expanduser().resolve(),
                            max_seconds=max(float(rcfg.duration_s) + 10.0, 60.0),
                        )
                        lat = aud_vae.encode(wav_t.to(dev), return_dict=False)[0].mode().float()
                        lat = (lat - a_mean) / a_std
                        drive_a_rows_cpu = lat.transpose(1, 2).reshape(1, -1, lat.shape[1]).to(torch.bfloat16).cpu()
                        drive_pcm_2s = pcm_2s
                finally:
                    del aud_vae
                    gc.collect()
                    torch.cuda.empty_cache()

        return {
            "g_emb_cpu": g_emb_cpu,
            "g_tags_cpu": g_tags_cpu,
            "m_embs_cpu": [m_emb_cpu],
            "m_tags_cpu": [m_tags_cpu],
            "segment_starts": [0],
            "ref_geoms": ref_geoms,
            "ref_v_rows_cpu": ref_v_rows_cpu,
            "ref_a_rows_cpu": ref_a_rows_cpu,
            "n_ref_a_lat": n_ref_a_lat,
            "drive_a_rows_cpu": drive_a_rows_cpu,
            "drive_pcm_2s": drive_pcm_2s,
            "num_frames_override": 0,
        }

    def run(self) -> dict[str, Any]:
        """Run complete 3-stage 1-GPU 1-Pass generation -> MP4 (+ optional WAV) & metrics."""
        load_dotenv_if_present()
        from rh_infinite.common.kernel_loader import configure_persistent_jit_cache

        configure_persistent_jit_cache()
        install_torchaudio_shim()

        import numpy as np
        import torch

        from rh_infinite.realita.core.adaln_cache import B4_AUDIO_SIGMAS, B4_VIDEO_SIGMAS
        from rh_infinite.realita.core.live_plan import REF_VIDEO_KEY, LiveStreamingPlan
        from rh_infinite.realita.core.unified_engine import UnifiedRealitaSM120Engine
        from rh_infinite.realita.core.vae_parallel import LiveAVDecoder, RealitaParallelVAE

        cfg_mod = require_sensenova_realita("config")
        pack_mod = require_sensenova_realita("packing")
        sched_mod = require_sensenova_realita("scheduler")
        stream_mod = require_sensenova_realita("streaming")

        AttentionConfig = cfg_mod.AttentionConfig
        build_row_timesteps = pack_mod.build_row_timesteps
        H3Sigma = sched_mod.H3Sigma
        H3State = sched_mod.H3State
        RenoiseScheduler = sched_mod.RenoiseScheduler
        GLOBAL_KEY = stream_mod.GLOBAL_KEY
        REFERENCE_KEY = stream_mod.REFERENCE_KEY
        chunk_key = stream_mod.chunk_key
        prompt_key = stream_mod.prompt_key

        t_wall0 = time.perf_counter()
        rcfg = self.config
        dev_idx = int(rcfg.device)
        dev = torch.device(f"cuda:{dev_idx}")
        torch.backends.cuda.matmul.allow_tf32 = False

        task_mode = rcfg.normalized_task_mode()
        width = int(rcfg.width)
        height = int(rcfg.height)
        chunk_size = int(rcfg.chunk_size)
        frames_per_chunk = 17 * (chunk_size // 5)
        chunk_dur_s = frames_per_chunk / 24.0
        pcm_per_chunk = int(round(chunk_dur_s * 32000.0))

        quant_dir = rcfg.resolved_quant_dir()
        h3_root = rcfg.resolved_h3_root()
        realita_model_dir = rcfg.resolved_realita_model_dir()
        out_mp4 = rcfg.resolved_out_path()
        out_wav = out_mp4.with_suffix(".wav") if rcfg.keep_wav else None

        print(
            f"[Realita-1GPU] Starting 1-Pass generation | {width}x{height} | target={rcfg.duration_s:.1f}s "
            f"| mode={task_mode} | step={rcfg.step_mode} | attn={rcfg.attn_backend} | vae={rcfg.vae_precision} "
            f"| gpu={dev_idx}",
            flush=True,
        )

        # ===== STAGE 0: Encode Prompts & References =====
        t_enc0 = time.perf_counter()
        enc_bundle = self._encode_stage0(
            dev_idx=dev_idx,
            quant_dir=quant_dir,
            h3_root=h3_root,
            realita_model_dir=realita_model_dir,
            width=width,
            height=height,
            task_mode=task_mode,
        )
        encode_s = time.perf_counter() - t_enc0

        if enc_bundle["num_frames_override"] > 0:
            n_emit_chunks = max(1, int(math.ceil(enc_bundle["num_frames_override"] / frames_per_chunk)))
        else:
            n_emit_chunks = max(1, int(round(float(rcfg.duration_s) / chunk_dur_s)))
        n_dit_chunks = n_emit_chunks + 1  # +1 chunk causal lookahead for 7-latent VAE window

        # ===== STAGE 1: 1-GPU NVFP4 DiT Rollout =====
        max_m_need = 5632 if chunk_size == 5 else 10496
        max_kv_need = 18432 if chunk_size == 5 else 33280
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

        eng = UnifiedRealitaSM120Engine(
            quant_dir,
            devs=(dev_idx,),
            tp_size=1,
            cp_size=1,
            do_rht=True,
            max_m=max_m_need,
            step_mode=rcfg.step_mode,
        )
        plan = LiveStreamingPlan(
            global_token_tags=enc_bundle["g_tags_cpu"],
            references=enc_bundle["ref_geoms"],
            num_reference_audio_latents=int(enc_bundle["n_ref_a_lat"]),
            latent_height=height // 16,
            latent_width=width // 16,
            policy=policy,
        )
        kv = eng.create_kv_cache(
            plan,
            attn_backend=rcfg.attn_backend,
            dense_layers=tuple(int(x) for x in rcfg.dense_layers),
            latest_history_frames=2,
            max_kv=max_kv_need,
        )
        sched = RenoiseScheduler(video_shift=5.0, audio_shift=3.0).set_timesteps(4, dev)
        b4_v = torch.tensor(list(B4_VIDEO_SIGMAS), device=dev, dtype=torch.float32)
        b4_a = torch.tensor(list(B4_AUDIO_SIGMAS), device=dev, dtype=torch.float32)
        empty_p = torch.empty((1, 0, 5120), device=dev, dtype=torch.bfloat16)
        gen = torch.Generator(device=dev).manual_seed(int(rcfg.seed))

        use_b4 = rcfg.step_mode == "b4_4fwd"
        is_refa2v = (task_mode == "RefA2V") and (enc_bundle["drive_a_rows_cpu"] is not None)
        drive_a_rows_cpu = enc_bundle["drive_a_rows_cpu"]
        drive_pcm_2s = enc_bundle["drive_pcm_2s"]
        seg_starts: list[int] = list(enc_bundle["segment_starts"])
        m_embs_cpu: list[torch.Tensor] = list(enc_bundle["m_embs_cpu"])
        m_tags_cpu: list[torch.Tensor] = list(enc_bundle["m_tags_cpu"])
        seg_by_chunk = {int(sc): idx for idx, sc in enumerate(seg_starts)}

        saved_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        ext_pcm_chunks: list[torch.Tensor | None] = []

        with torch.inference_mode(), torch.cuda.device(dev):
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
            t_dit0 = time.perf_counter()

            # Prefill GLOBAL & REFERENCE KV
            g_lay = plan.global_layout()
            ts, ti = build_row_timesteps(
                g_lay, video_timestep=1.0, audio_timestep=1.0, condition_video_timestep=1.0, condition_audio_timestep=1.0
            )
            kv.prepare(GLOBAL_KEY, (), persist=True)
            eng(
                None,
                enc_bundle["g_emb_cpu"].to(dev, dtype=torch.bfloat16),
                ts.to(dev),
                ti.to(dev),
                g_lay.token_tags,
                g_lay.position_ids,
                g_lay.video_indices,
                g_lay.audio_indices,
                g_lay.text_indices,
                kv_cache=kv,
                streaming_mode="condition",
            )

            ref_lay = plan.reference_layout()
            ts, ti = build_row_timesteps(
                ref_lay, video_timestep=1.0, audio_timestep=1.0, condition_video_timestep=0.999, condition_audio_timestep=1.0
            )
            kv.prepare(REFERENCE_KEY, (GLOBAL_KEY,), persist=True)
            ref_v_gpu = enc_bundle["ref_v_rows_cpu"].to(dev, dtype=torch.float32)
            ref_noise = torch.randn(ref_v_gpu.shape, generator=gen, device=dev, dtype=torch.float32)
            cond_v_aug = (0.999 * ref_v_gpu + 0.001 * ref_noise).to(torch.bfloat16)
            cond_a_gpu = (
                enc_bundle["ref_a_rows_cpu"].to(dev, dtype=torch.bfloat16)
                if enc_bundle["ref_a_rows_cpu"] is not None
                else None
            )
            eng(
                None,
                empty_p,
                ts.to(dev),
                ti.to(dev),
                ref_lay.token_tags,
                ref_lay.position_ids,
                ref_lay.video_indices,
                ref_lay.audio_indices,
                ref_lay.text_indices,
                condition_video_states=cond_v_aug,
                condition_audio_states=cond_a_gpu,
                kv_cache=kv,
                streaming_mode="condition",
            )
            kv.register_ref_video_view(REFERENCE_KEY, REF_VIDEO_KEY, plan.num_reference_video_rows)

            drive_row_cursor = 0
            drive_pcm_cursor = 0

            for c in range(n_dit_chunks):
                if c in seg_by_chunk:
                    si = seg_by_chunk[c]
                    seg_id = plan.add_motion_segment(c, m_tags_cpu[si], use_ref_audio=(cond_a_gpu is not None))
                    p_lay = plan.prompt_layout(seg_id)
                    ts, ti = build_row_timesteps(
                        p_lay, video_timestep=1.0, audio_timestep=1.0, condition_video_timestep=1.0, condition_audio_timestep=1.0
                    )
                    kv.prepare(prompt_key(seg_id), plan.fixed_keys(use_ref_audio=(cond_a_gpu is not None)), persist=True)
                    eng(
                        None,
                        m_embs_cpu[si].to(dev, dtype=torch.bfloat16),
                        ts.to(dev),
                        ti.to(dev),
                        p_lay.token_tags,
                        p_lay.position_ids,
                        p_lay.video_indices,
                        p_lay.audio_indices,
                        p_lay.text_indices,
                        kv_cache=kv,
                        streaming_mode="condition",
                    )

                c_lay = plan.chunk_layout(c)
                n_v = int(c_lay.video_indices.numel())
                n_a = int(c_lay.audio_indices.numel())
                v_state = torch.randn((1, n_v, 96), generator=gen, device=dev, dtype=torch.float32)

                if is_refa2v and drive_a_rows_cpu is not None:
                    a_drive = _slice_cyclic_rows(drive_a_rows_cpu, drive_row_cursor, n_a).to(dev, dtype=torch.float32)
                    drive_row_cursor += n_a
                    state = H3State(v_state, a_drive)
                    if drive_pcm_2s is not None:
                        pcm_np = _slice_cyclic_pcm(drive_pcm_2s, drive_pcm_cursor, pcm_per_chunk)
                        drive_pcm_cursor += pcm_per_chunk
                        ext_pcm_chunks.append(torch.from_numpy(pcm_np))
                    else:
                        ext_pcm_chunks.append(None)
                else:
                    a_state = torch.randn((1, n_a, 32), generator=gen, device=dev, dtype=torch.float32)
                    state = H3State(v_state, a_state)
                    ext_pcm_chunks.append(None)

                do_clean = (not use_b4) or (c == 0)
                for step_i in range(4):
                    if use_b4:
                        sig = H3Sigma(video=b4_v[step_i : step_i + 1], audio=b4_a[step_i : step_i + 1])
                        nsig = H3Sigma(video=b4_v[step_i + 1 : step_i + 2], audio=b4_a[step_i + 1 : step_i + 2])
                    else:
                        sig = sched.sigma_at(step_i, 1)
                        nsig = sched.sigma_at(step_i + 1, 1)
                    is_last = step_i == 3
                    persist_now = (not do_clean) and is_last
                    aud_ts = 1.0 if is_refa2v else (1.0 - float(sig.audio[0]))
                    ts, ti = build_row_timesteps(
                        c_lay, video_timestep=1.0 - float(sig.video[0]), audio_timestep=aud_ts
                    )
                    kv.prepare(
                        chunk_key(c) if persist_now else ("noisy", c),
                        plan.noisy_prefix_keys(c),
                        persist=persist_now,
                    )
                    out = eng(
                        state.video.to(torch.bfloat16),
                        empty_p,
                        ts.to(dev),
                        ti.to(dev),
                        c_lay.token_tags,
                        c_lay.position_ids,
                        c_lay.video_indices,
                        c_lay.audio_indices,
                        c_lay.text_indices,
                        audio_hidden_states=state.audio.to(torch.bfloat16),
                        kv_cache=kv,
                        streaming_mode="chunk",
                        chunk_index=c,
                    )
                    pred = H3State(-out.sample.float(), -out.audio_sample.float())
                    if not is_last:
                        sn = H3State(
                            torch.randn(state.video.shape, generator=gen, device=dev, dtype=torch.float32),
                            torch.randn(state.audio.shape, generator=gen, device=dev, dtype=torch.float32),
                        )
                        next_st = sched.step(state, pred, sig, nsig, sn)
                    else:
                        next_st = sched._step_to(state, pred, sig, sig.zeros_like())
                    state = H3State(next_st.video, state.audio) if is_refa2v else next_st

                if do_clean:
                    ts_c, ti_c = build_row_timesteps(c_lay, video_timestep=1.0, audio_timestep=1.0)
                    kv.prepare(chunk_key(c), plan.clean_prefix_keys(c), persist=True)
                    eng(
                        state.video.to(torch.bfloat16),
                        empty_p,
                        ts_c.to(dev),
                        ti_c.to(dev),
                        c_lay.token_tags,
                        c_lay.position_ids,
                        c_lay.video_indices,
                        c_lay.audio_indices,
                        c_lay.text_indices,
                        audio_hidden_states=state.audio.to(torch.bfloat16),
                        kv_cache=kv,
                        streaming_mode="chunk",
                        chunk_index=c,
                    )
                kv.finish_chunk(c)
                plan.prune_old_chunks(c)
                saved_chunks.append((state.video.to(torch.float16).cpu(), state.audio.to(torch.float16).cpu()))
                if c == 0 or (c + 1) % 10 == 0 or (c + 1) == n_dit_chunks:
                    elapsed = time.perf_counter() - t_dit0
                    pk_now = torch.cuda.max_memory_allocated(dev) / (1024**3)
                    print(
                        f"  [Realita-1GPU DiT {c + 1:3d}/{n_dit_chunks}] elapsed={elapsed:6.2f}s | peakVRAM={pk_now:.2f} GiB",
                        flush=True,
                    )

            torch.cuda.synchronize(dev)
            dit_s = time.perf_counter() - t_dit0
            peak_dit_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

        # Swap / Release DiT Engine cleanly before VAE decode
        t_sw0 = time.perf_counter()
        kv.clear()
        del kv, cond_v_aug, cond_a_gpu, empty_p, ref_v_gpu
        eng.close()
        del eng
        gc.collect()
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()
            torch.cuda.synchronize(dev)
        swap_s = time.perf_counter() - t_sw0

        # ===== STAGE 2: 1-GPU NVFP4/FP8 Video VAE + FP32 Audio VAE Decode =====
        vae = RealitaParallelVAE(
            h3_root=h3_root,
            devs=(dev_idx,),
            precision=rcfg.vae_precision,
            init_resolution=(width, height),
        )
        av_dec = LiveAVDecoder(vae, width=width, height=height, chunk_size=chunk_size)
        rgb_parts: list[np.ndarray] = []
        wav_parts: list[np.ndarray] = []

        try:
            with torch.inference_mode(), torch.cuda.device(dev):
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)
                t_vae0 = time.perf_counter()
                for c, (v_cpu, a_cpu) in enumerate(saved_chunks):
                    emitted = av_dec.push_chunk(
                        v_cpu.to(dev, dtype=torch.bfloat16),
                        a_cpu.to(dev, dtype=torch.bfloat16),
                        external_audio_pcm=ext_pcm_chunks[c],
                    )
                    if emitted is not None:
                        rgb_u8, wave_t = emitted
                        rgb_parts.append(rgb_u8.copy())
                        wav_parts.append(wave_t.numpy().copy())
                torch.cuda.synchronize(dev)
                vae_s = time.perf_counter() - t_vae0
                peak_vae_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
        finally:
            vae.close()
            del vae, av_dec
            gc.collect()
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()

        rgb_full = np.concatenate(rgb_parts, axis=0) if rgb_parts else np.zeros((frames_per_chunk, height, width, 3), dtype=np.uint8)
        wav_full = np.concatenate(wav_parts, axis=1) if wav_parts else np.zeros((2, pcm_per_chunk), dtype=np.float32)

        if enc_bundle["num_frames_override"] > 0 and rgb_full.shape[0] > enc_bundle["num_frames_override"]:
            nf_tgt = int(enc_bundle["num_frames_override"])
            rgb_full = rgb_full[:nf_tgt]
            wav_full = wav_full[:, : int(round(nf_tgt / 24.0 * 32000.0))]

        t_mux0 = time.perf_counter()
        mp4_final, wav_final = _write_mp4_and_wav(rgb_full, wav_full, out_mp4, out_wav, fps=24, sample_rate=32000)
        mux_s = time.perf_counter() - t_mux0

        total_frames = int(rgb_full.shape[0])
        dur_actual_s = round(total_frames / 24.0, 3)
        total_e2e_s = round(dit_s + swap_s + vae_s, 3)
        wall_s = round(time.perf_counter() - t_wall0, 3)

        result = {
            "ok": True,
            "mp4_path": str(mp4_final),
            "wav_path": str(wav_final) if wav_final else "",
            "width": width,
            "height": height,
            "task_mode": task_mode,
            "step_mode": rcfg.step_mode,
            "attn_backend": rcfg.attn_backend,
            "vae_precision": rcfg.vae_precision,
            "dit_chunks": n_dit_chunks,
            "emitted_chunks": len(rgb_parts),
            "frames": total_frames,
            "duration_s": dur_actual_s,
            "encode_s": round(encode_s, 3),
            "dit_s": round(dit_s, 3),
            "swap_s": round(swap_s, 3),
            "vae_s": round(vae_s, 3),
            "mux_s": round(mux_s, 3),
            "total_e2e_s": total_e2e_s,
            "wall_s": wall_s,
            "dit_fps": round(total_frames / max(dit_s, 1e-6), 2),
            "vae_fps": round(total_frames / max(vae_s, 1e-6), 2),
            "e2e_fps": round(total_frames / max(total_e2e_s, 1e-6), 2),
            "e2e_rtf": round(total_e2e_s / max(dur_actual_s, 1e-6), 3),
            "peak_dit_vram_gib": peak_dit_vram_gib,
            "peak_vae_vram_gib": peak_vae_vram_gib,
        }
        print(
            f"[Realita-1GPU DONE] {total_frames}f ({dur_actual_s:.2f}s) -> {mp4_final} | "
            f"dit={dit_s:.2f}s vae={vae_s:.2f}s e2e={total_e2e_s:.2f}s ({result['e2e_fps']:.2f} fps) | "
            f"peakDiT={peak_dit_vram_gib:.2f}G peakVAE={peak_vae_vram_gib:.2f}G",
            flush=True,
        )
        return result


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="1x RTX 5090 SenseNova-Realita SM120 1-Pass Offline Generator (5s-60s)")
    ap.add_argument("--duration", type=float, default=5.0, help="Target duration in seconds (e.g. 5, 15, 30, 60)")
    ap.add_argument("--res", type=str, default="544x960", help="WxH resolution (544x960, 768x1024, 768x1344, 1344x768)")
    ap.add_argument("--mode", type=str, default="Ref2VA", help="Ref2VA | RefA2V | RefA2VA")
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--global-prompt", type=str, default="")
    ap.add_argument("--ref-image", action="append", default=[], help="1-6 reference image path(s)")
    ap.add_argument("--ref-audio", type=str, default="")
    ap.add_argument("--drive-audio", type=str, default="")
    ap.add_argument("--demo-json", type=str, default="", help="Optional starter demo JSON (defaults to examples/prompts/realita_demo.json)")
    ap.add_argument("--prepared", type=str, default="", help="Optional pre-encoded prepared_*.pt bundle")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--step-mode", type=str, default="b4_4fwd", choices=("b4_4fwd", "5fwd"))
    ap.add_argument("--attn-backend", type=str, default="deco_compact", choices=("deco_compact", "cpu_stream", "deco_dense", "deco_sparse", "sdpa"))
    ap.add_argument("--vae-precision", type=str, default="nvfp4", choices=("nvfp4", "fp8"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quant-dir", type=Path, default=None)
    ap.add_argument("--h3-root", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    w_s, h_s = args.res.strip().lower().replace("*", "x").split("x", 1)
    width, height = int(w_s), int(h_s)

    prompt = (args.prompt or "").strip()
    ref_images = [Path(p) for p in (args.ref_image or []) if p]
    ref_audio = Path(args.ref_audio) if args.ref_audio else None
    drive_audio = Path(args.drive_audio) if args.drive_audio else None

    if not args.prepared and (not prompt or not ref_images):
        demo_p = Path(args.demo_json) if args.demo_json else (resolve_repo_root() / "examples" / "prompts" / "realita_demo.json")
        if demo_p.is_file():
            demo = json.loads(demo_p.read_text(encoding="utf-8"))
            if not prompt:
                prompt = str(demo.get("prompt", "")).strip()
            if not ref_images and demo.get("ref_images"):
                repo = resolve_repo_root()
                for rp in demo["ref_images"]:
                    cand = Path(rp) if Path(rp).is_absolute() else (repo / rp)
                    if cand.is_file():
                        ref_images.append(cand)
            if ref_audio is None and normalize_task_mode(args.mode) == "RefA2VA" and demo.get("ref_audio"):
                cand = resolve_repo_root() / demo["ref_audio"]
                if cand.is_file():
                    ref_audio = cand

    cfg = RealitaSingleGPUConfig(
        duration_s=float(args.duration),
        width=width,
        height=height,
        task_mode=normalize_task_mode(args.mode),
        prompt=prompt or "A person smiling warmly toward the camera in soft natural lighting.",
        global_prompt=(args.global_prompt or "").strip(),
        ref_images=ref_images,
        ref_audio=ref_audio,
        drive_audio=drive_audio,
        out_path=args.out,
        step_mode=args.step_mode,
        attn_backend=args.attn_backend,
        vae_precision=args.vae_precision,
        device=int(args.device),
        seed=int(args.seed),
        quant_dir=args.quant_dir,
        h3_root=args.h3_root,
        prepared_pt=args.prepared or None,
    )
    res = RealitaSingleGPURunner(cfg).run()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "RealitaSingleGPUConfig",
    "RealitaSingleGPURunner",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
