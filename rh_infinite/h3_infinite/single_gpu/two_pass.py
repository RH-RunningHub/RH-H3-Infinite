"""Seam-Zero Two-Pass (`2+2` / `3+3` / `4+4`) & Constant-VRAM 1-Pass Single-GPU Engine (`two_pass.py`).

Unifies:
  - `SingleGPUHybridExp4c` (Curve-AdaLN + release LoRA + SM120 NVFP4-RHT16 + DeCo-FP8 + Gen5 swap)
  - `lbh_upscaler_2d` (pure PyTorch `VideoLatentResizer` with verified double-normalization contract)
  - `SingleGPURowwiseFP8VAE` (CUDA-Graph Rowwise-FP8 Video + FP32 Audio VAE)
  - `SingleGPUQwenTextEncoder` (~2.5 GiB layer-streamed BF16 Qwen3-VL encoder)

Preserves exact **Fix A** (`fix_hist_euler=True` history row pinning before LBH-2D temporal convs)
and **Fix B** (`p1_mild_steps`, `p2_mild_steps` dual-sigma history ramps) so multi-window `CONTINUE`
seams achieve `< 2.5` luminance delta across `2+2`, `3+3`, and `4+4` (including `1056x1920` 1080p)
while keeping peak VRAM strictly `< 24 GiB` on a single RTX 5090.
"""

from __future__ import annotations

import gc
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image

from rh_infinite.common.kernel_loader import resolve_model_root
from rh_infinite.common.physics import lookahead_audio_limiter, slice_window_audio

from ..core.dit.h3_workflow_clock import euler
from ..core.dit.live_engine_helpers import (
    AUDIO_SHIFT,
    DECODE_CUT,
    GRAD_BASE,
    HISTORY_AUDIO,
    HISTORY_VIDEO,
    SAMPLE_RATE,
    VIDEO_SHIFT,
    shifted_sigmas,
)
from ..core.encoder import ENCODE_SEED, PIXEL_MEAN, PIXEL_STD, decode_audio_wav_32k_stereo
from ..core.omni_ref import KNOTS_4STEP, OmniRefSlotSetup, h3_window_spec, two_pass_tier_spec
from ..core.vae_fp8_official import SingleGPURowwiseFP8VAE
from .hybrid_engine import SingleGPUHybridExp4c, SingleGPUQwenTextEncoder
from .lbh_upscaler_2d import VideoLatentResizer, load_lbh_2d, upscale_latent_2d

_AUDIO_TARGET: float = 0.891
_TAIL_W_PREV = np.array([1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float32).reshape(5, 1, 1, 1)
_TAIL_W_CURR = (1.0 - _TAIL_W_PREV).astype(np.float32)


def fit_aspect_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Aspect-preserving center/upper-portrait crop + Lanczos resize to `(target_w, target_h)`."""
    w, h = img.size
    tar = float(target_w) / float(target_h)
    car = float(w) / float(h)
    if car > tar:
        nw = int(round(h * tar))
        x0 = (w - nw) // 2
        img = img.crop((x0, 0, x0 + nw, h))
    elif car < tar:
        nh = int(round(w / tar))
        y0 = max(0, int((h - nh) * 0.22))
        img = img.crop((0, y0, w, min(h, y0 + nh)))
    return img.resize((int(target_w), int(target_h)), Image.Resampling.LANCZOS)


def pass1_resolution(width: int, height: int) -> tuple[int, int]:
    """Compute canonical 32-aligned Pass-1 base resolution (~1.5x below target `(width, height)`)."""
    w, h = int(width), int(height)
    exact_map: dict[tuple[int, int], tuple[int, int]] = {
        (768, 1344): (512, 896),
        (1344, 768): (896, 512),
        (960, 1728): (640, 1152),
        (1728, 960): (1152, 640),
        (1056, 1920): (704, 1280),
        (1920, 1056): (1280, 704),
        (768, 1024): (512, 672),
        (1024, 768): (672, 512),
    }
    if (w, h) in exact_map:
        return exact_map[(w, h)]
    p1w = max(256, min(w, int(round((w / 1.5) / 32.0)) * 32))
    p1h = max(256, min(h, int(round((h / 1.5) / 32.0)) * 32))
    return p1w, p1h


def _pack_v_5d(v_5d: torch.Tensor) -> torch.Tensor:
    _, c, t, lh, lw = v_5d.shape
    return (
        v_5d.reshape(c, t, lh // 2, 2, lw // 2, 2)
        .permute(1, 2, 4, 0, 3, 5)
        .reshape(t * (lh // 2) * (lw // 2), c * 4)
        .contiguous()
    )


def _unpack_v_rows(v_rows: torch.Tensor, t: int, lh: int, lw: int) -> torch.Tensor:
    return (
        v_rows.view(t, lh // 2, lw // 2, 24, 2, 2)
        .permute(3, 0, 1, 4, 2, 5)
        .reshape(1, 24, t, lh, lw)
        .contiguous()
    )


def mux_rgb_wav_to_mp4(
    rgb: np.ndarray,
    wav: np.ndarray,
    out_mp4: str | Path,
    *,
    fps: int = 24,
    sr: int = SAMPLE_RATE,
    crf: int = 16,
) -> Path:
    """Mux `(F, H, W, 3)` uint8 RGB frames and `(2, N)` float32 stereo WAV into H.264/AAC MP4."""
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    wav_p = out_p.with_suffix(".wav")
    w = np.asarray(wav, dtype=np.float32)
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 1:
        w = np.stack([w, w], axis=0)
    elif w.shape[0] != 2 and w.shape[1] == 2:
        w = w.T
    sf.write(str(wav_p), np.clip(w.T, -1.0, 1.0), sr, subtype="PCM_16")

    h, wid = int(rgb.shape[1]), int(rgb.shape[2])
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{wid}x{h}",
        "-r",
        str(int(fps)),
        "-i",
        "pipe:0",
        "-i",
        str(wav_p),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-crf",
        str(int(crf)),
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_p),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mux failed (exit={rc}) for {out_p}")
    return out_p


class H3TwoPassEngine:
    """Unified 1-GPU Seam-Zero Two-Pass (`2+2`/`3+3`/`4+4`) & 1-Pass Rollout Engine (< 24 GiB VRAM)."""

    def __init__(
        self,
        *,
        model_root: str | Path | None = None,
        fp4_path: str | Path | None = None,
        hybrid_path: str | Path | None = None,
        adapter_dir: str | Path | None = None,
        upscaler_path: str | Path | None = None,
        device: int = 0,
        max_m: int = 56320,
        dit_engine: SingleGPUHybridExp4c | None = None,
    ) -> None:
        self.model_root = Path(model_root) if model_root is not None else resolve_model_root()
        self.fp4_path = fp4_path
        self.hybrid_path = hybrid_path
        self.adapter_dir = adapter_dir
        self.upscaler_path = upscaler_path
        self.device_idx = int(device)
        self.device = torch.device(f"cuda:{self.device_idx}" if torch.cuda.is_available() else "cpu")
        self.max_m = int(max_m)

        self._dit: SingleGPUHybridExp4c | None = dit_engine
        self._owns_dit: bool = dit_engine is None
        self._upscaler_cpu: VideoLatentResizer | None = None
        self._qwen: SingleGPUQwenTextEncoder | None = None
        self._vae: SingleGPURowwiseFP8VAE | None = None
        self._vae_hw: tuple[int, int] | None = None
        self._ref_img_cache: dict[tuple[str, int, int], torch.Tensor] = {}
        self._ref_vid_cache: dict[tuple[str, int, int], tuple[np.ndarray, torch.Tensor]] = {}
        self._ref_aud_cache: dict[str, torch.Tensor] = {}

    def _ensure_qwen(self) -> SingleGPUQwenTextEncoder:
        if self._qwen is None:
            self._qwen = SingleGPUQwenTextEncoder(self.model_root, device=self.device_idx)
        return self._qwen

    def _ensure_dit_on_gpu(self) -> SingleGPUHybridExp4c:
        self._release_vae()
        if self._dit is None:
            self._dit = SingleGPUHybridExp4c(
                self.hybrid_path,
                self.adapter_dir,
                fp4_path=self.fp4_path,
                model_root=self.model_root,
                max_m=self.max_m,
                device=self.device_idx,
            )
            self._owns_dit = True
        else:
            self._dit.reload_from_pinned_cpu()
        return self._dit

    def _ensure_dit_offloaded(self) -> float:
        if self._dit is not None:
            return self._dit.offload_to_pinned_cpu()
        return 0.0

    def _ensure_upscaler_cpu(self) -> VideoLatentResizer:
        if self._upscaler_cpu is None:
            self._upscaler_cpu = load_lbh_2d(self.upscaler_path, device="cpu", dtype=torch.float16)
        return self._upscaler_cpu

    def _ensure_vae_on_gpu(self, width: int, height: int) -> SingleGPURowwiseFP8VAE:
        del width, height
        self._ensure_dit_offloaded()
        if self._vae is None:
            self._vae = SingleGPURowwiseFP8VAE(
                self.model_root,
                device=self.device_idx,
                with_audio=True,
                use_graphs=True,
            )
        return self._vae

    def _release_vae(self) -> None:
        if self._vae is not None:
            self._vae.close()
            self._vae = None
            self._vae_hw = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_ref_images(
        self,
        ref_images: list[str | Path | Image.Image],
        width: int,
        height: int,
        *,
        preserve_aspect: bool = True,
    ) -> list[torch.Tensor]:
        """Encode reference images via official `encode_vae_condition` (`sample -> fp16 -> norm`, aspect-preserving)."""
        if not ref_images:
            return []
        from diffusers import AutoencoderKLMiniMaxH3
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
        from rh_infinite.serve.omni_ref_prefix import resize_32_aspect

        n_img = len(ref_images)
        canvas_short = min(int(width), int(height))
        canvas_long = max(int(width), int(height))
        if n_img <= 2:
            t_short, m_long = min(896, max(768, canvas_short)), min(1280, max(1024, canvas_long))
        elif n_img <= 5:
            t_short, m_long = 768, 1024
        else:
            t_short, m_long = 640, 896

        results: list[torch.Tensor | None] = [None] * n_img
        missing_idx: list[int] = []
        pil_list: list[Image.Image] = []
        keys: list[tuple[str, int, int] | None] = []
        for idx, item in enumerate(ref_images):
            if isinstance(item, Image.Image):
                im = item.convert("RGB")
                if preserve_aspect:
                    if im.width % 32 != 0 or im.height % 32 != 0:
                        im = resize_32_aspect(im, t_short, m_long)
                else:
                    im = fit_aspect_crop(im, width, height)
                pil_list.append(im)
                keys.append(None)
                missing_idx.append(idx)
            else:
                p = Path(item).resolve()
                st = p.stat()
                ck = (f"{p}:{st.st_size}:{st.st_mtime_ns}:{preserve_aspect}", t_short if preserve_aspect else int(width), m_long if preserve_aspect else int(height))
                if ck in self._ref_img_cache:
                    results[idx] = self._ref_img_cache[ck]
                    pil_list.append(Image.new("RGB", (1, 1)))
                    keys.append(ck)
                else:
                    raw_im = Image.open(p).convert("RGB")
                    im = resize_32_aspect(raw_im, t_short, m_long) if preserve_aspect else fit_aspect_crop(raw_im, width, height)
                    pil_list.append(im)
                    keys.append(ck)
                    missing_idx.append(idx)

        if missing_idx:
            self._ensure_dit_offloaded()
            vae = AutoencoderKLMiniMaxH3.from_pretrained(
                self.model_root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
            ).eval()
            vae.encoder.to(self.device)
            vae.quant_conv.to(self.device)
            try:
                for idx in missing_idx:
                    arr = np.asarray(pil_list[idx], dtype=np.uint8).copy()
                    px = torch.from_numpy(arr).to(self.device).permute(2, 0, 1)[None, :, None]
                    z_norm = (
                        encode_vae_condition(vae, px, PIXEL_MEAN, PIXEL_STD, encode_seed=ENCODE_SEED)
                        .float()
                        .cpu()
                        .contiguous()
                    )
                    results[idx] = z_norm
                    if keys[idx] is not None:
                        self._ref_img_cache[keys[idx]] = z_norm  # type: ignore[index]
            finally:
                del vae
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        return [r for r in results if r is not None]

    @torch.inference_mode()
    def encode_ref_videos(
        self,
        ref_videos: list[tuple[str | Path, bool]],
        *,
        n_images: int = 0,
        max_frames: int = 73,
    ) -> tuple[list[tuple[np.ndarray, bool]], list[torch.Tensor]]:
        """Decode and VAE-encode 0..3 reference videos (`encode_vae_condition`), returning `(qwen_vids, vid_lats)`."""
        if not ref_videos:
            return [], []
        from diffusers import AutoencoderKLMiniMaxH3
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
        from rh_infinite.serve.omni_ref_prefix import decode_video_24fps_rgb

        n_vid = len(ref_videos)
        t_short, m_long = (352, 640) if (n_vid >= 2 or n_images >= 5) else (448, 768)
        frames_out: list[tuple[np.ndarray, bool]] = []
        lats_out: list[torch.Tensor | None] = [None] * n_vid
        missing_idx: list[int] = []
        keys: list[tuple[str, int, int]] = []
        for idx, (vpath, has_aud) in enumerate(ref_videos):
            p = Path(vpath).resolve()
            st = p.stat()
            ck = (f"{p}:{st.st_size}:{st.st_mtime_ns}:{max_frames}", t_short, m_long)
            keys.append(ck)
            if ck in self._ref_vid_cache:
                fr, lat = self._ref_vid_cache[ck]
                frames_out.append((fr, bool(has_aud)))
                lats_out[idx] = lat
            else:
                fr = decode_video_24fps_rgb(p, target_short=t_short, max_long=m_long, max_frames=max_frames)
                frames_out.append((fr, bool(has_aud)))
                missing_idx.append(idx)

        if missing_idx:
            self._ensure_dit_offloaded()
            vae = AutoencoderKLMiniMaxH3.from_pretrained(
                self.model_root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
            ).eval()
            vae.encoder.to(self.device)
            vae.quant_conv.to(self.device)
            try:
                for idx in missing_idx:
                    fr = frames_out[idx][0]
                    pix = torch.from_numpy(fr.copy()).to(self.device).permute(3, 0, 1, 2)[None]
                    lat = (
                        encode_vae_condition(vae, pix, PIXEL_MEAN, PIXEL_STD, encode_seed=ENCODE_SEED)
                        .float()
                        .cpu()
                        .contiguous()
                    )
                    lats_out[idx] = lat
                    self._ref_vid_cache[keys[idx]] = (fr, lat)
            finally:
                del vae
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        return frames_out, [r for r in lats_out if r is not None]

    @torch.inference_mode()
    def encode_ref_audios(self, ref_audios: list[str | Path], *, max_sec: float = 4.0) -> list[torch.Tensor]:
        """Encode reference audio files via official `AutoencoderKLMiniMaxH3Audio` posterior mode normalization."""
        if not ref_audios:
            return []
        from diffusers import AutoencoderKLMiniMaxH3Audio

        results: list[torch.Tensor | None] = [None] * len(ref_audios)
        missing_idx: list[int] = []
        keys: list[str] = []
        for idx, item in enumerate(ref_audios):
            p = Path(item).resolve()
            st = p.stat()
            ck = f"{p}:{st.st_size}:{st.st_mtime_ns}:{max_sec}"
            keys.append(ck)
            if ck in self._ref_aud_cache:
                results[idx] = self._ref_aud_cache[ck]
            else:
                missing_idx.append(idx)

        if missing_idx:
            self._ensure_dit_offloaded()
            audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
                self.model_root / "audio_vae", torch_dtype=torch.float32, local_files_only=True
            ).to(self.device).eval()
            a_mean = torch.tensor(audio_vae.config.latents_mean, dtype=torch.float32).view(1, 1, -1)
            a_std = torch.tensor(audio_vae.config.latents_std, dtype=torch.float32).view(1, 1, -1)
            try:
                for idx in missing_idx:
                    wav = torch.from_numpy(decode_audio_wav_32k_stereo(ref_audios[idx], max_sec=max_sec)).to(
                        device=self.device, dtype=torch.float32
                    )
                    post = audio_vae.encode(wav[:, None], return_dict=False)[0]
                    # Official MiniMaxH3Ref2VAReferenceEncoderStep: stereo channels as batch -> posterior.mode() -> norm
                    lat = post.mode().float().cpu().transpose(1, 2)
                    norm = ((lat - a_mean) / a_std).reshape(-1, lat.shape[-1]).float().contiguous()
                    results[idx] = norm
                    self._ref_aud_cache[keys[idx]] = norm
            finally:
                del audio_vae
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        return [r for r in results if r is not None]

    @torch.inference_mode()
    def _upscale_2d(self, z_norm_5d: torch.Tensor, target_hw: tuple[int, int]) -> tuple[torch.Tensor, float]:
        up = self._ensure_upscaler_cpu()
        up.to(self.device, non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device_idx)
        t0 = time.perf_counter()
        out = upscale_latent_2d(up, z_norm_5d, target_hw, double_norm=True, tier=1, enable_chunking=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device_idx)
        up_ms = (time.perf_counter() - t0) * 1000.0
        out_cpu = out.cpu().contiguous()
        up.to("cpu", non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return out_cpu, up_ms

    @torch.inference_mode()
    def _run_steps(
        self,
        dit: SingleGPUHybridExp4c,
        setup: OmniRefSlotSetup,
        v_init: torch.Tensor,
        a_init: torch.Tensor,
        v_sigs: list[float],
        a_sigs: list[float],
        *,
        seed: int,
        hist_v_rows: torch.Tensor | None = None,
        hist_a_rows: torch.Tensor | None = None,
        mild_steps: set[int] | tuple[int, ...] = (),
        fix_hist_euler: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        dit.bind_deco_for_seq(setup.meta["token_tags"])
        anc = setup.make_anchor_rows(device=self.device_idx)
        vr = setup.vr.to(self.device)
        tv = v_init.to(self.device).clone()
        ta = a_init.to(self.device).clone()
        n_steps = len(v_sigs) - 1
        gen_s = torch.Generator(device="cpu").manual_seed(int(seed))
        rpf = setup.rpf
        mild_set = set(mild_steps)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device_idx)
            torch.cuda.synchronize(self.device_idx)
        t0 = time.perf_counter()

        for si in range(n_steps):
            vc, vn = float(v_sigs[si]), float(v_sigs[si + 1])
            ac, an = float(a_sigs[si]), float(a_sigs[si + 1])
            if hist_v_rows is not None and hist_a_rows is not None:
                tv_in = tv.clone()
                ta_in = ta.view(2, setup.AT, 32).clone()
                mild = si in mild_set
                v_label_sigs: list[float] = []
                for ti_f in range(HISTORY_VIDEO):
                    g = float(GRAD_BASE[ti_f])
                    s_act = max(g, 0.28) if mild else g
                    s_lbl = max(g, 0.35) if mild else g
                    v_label_sigs.append(s_lbl)
                    nv = torch.randn((rpf, 96), generator=gen_s, dtype=torch.float32).to(self.device)
                    tv_in[ti_f * rpf : (ti_f + 1) * rpf] = (
                        (1.0 - s_act) * hist_v_rows[ti_f * rpf : (ti_f + 1) * rpf] + s_act * nv
                    )
                a_s_act = 0.28 if mild else 0.15
                a_s_lbl = 0.35 if mild else 0.15
                na = torch.randn((2, HISTORY_AUDIO, 32), generator=gen_s, dtype=torch.float32).to(self.device)
                ta_in[:, :HISTORY_AUDIO] = (1.0 - a_s_act) * hist_a_rows + a_s_act * na
                tv_step = tv_in
                ta_step = ta_in.reshape(2 * setup.AT, 32)
                ts, ti = setup.build_labels(vc, ac, None)
                t_vals = list(ts.tolist())
                ti_cpu = ti.cpu().clone()
                v_idxs_cpu = setup.meta["video_indices"].detach().cpu().tolist()
                a_idxs_cpu = setup.meta["audio_indices"].detach().cpu().tolist()
                for ti_f, sl in enumerate(v_label_sigs):
                    mt = round(1.0 - sl, 6)
                    if mt not in t_vals:
                        t_vals.append(mt)
                    idx_t = t_vals.index(mt)
                    v0_i = int(v_idxs_cpu[setup.ncv + ti_f * rpf])
                    v1_i = int(v_idxs_cpu[setup.ncv + (ti_f + 1) * rpf - 1])
                    ti_cpu[v0_i : v1_i + 1] = idx_t
                mt_a = round(1.0 - a_s_lbl, 6)
                if mt_a not in t_vals:
                    t_vals.append(mt_a)
                idx_a = t_vals.index(mt_a)
                for ch in range(2):
                    off_ch = setup.nca + ch * setup.AT
                    ti_cpu[int(a_idxs_cpu[off_ch]) : int(a_idxs_cpu[off_ch + HISTORY_AUDIO - 1]) + 1] = idx_a
                ts = torch.tensor(t_vals, dtype=torch.float32, device=self.device)
                ti = ti_cpu.to(self.device)
            else:
                tv_step, ta_step = tv, ta
                ts, ti = setup.build_labels(vc, ac, None)
                ts = ts.to(self.device)
                ti = ti.to(self.device)

            li = (
                torch.cat([anc, tv_step], dim=0).unsqueeze(0).to(torch.bfloat16)
                if anc.shape[0] > 0
                else tv_step.unsqueeze(0).to(torch.bfloat16)
            )
            ai = (
                torch.cat([vr, ta_step], dim=0).unsqueeze(0).to(torch.bfloat16)
                if vr.shape[0] > 0
                else ta_step.unsqueeze(0).to(torch.bfloat16)
            )
            pv, pa = dit.forward(
                hidden_states=li,
                audio_hidden_states=ai,
                encoder_hidden_states=setup.meta["prompt_embeds"].to(self.device),
                timestep=ts,
                timestep_indices=ti,
                token_tags=setup.meta["token_tags"].to(self.device),
                position_ids=setup.meta["position_ids"].to(self.device),
                video_indices=setup.meta["video_indices"].to(self.device),
                audio_indices=setup.meta["audio_indices"].to(self.device),
                text_indices=setup.meta["text_indices"].to(self.device),
            )
            _, cv = euler(tv, pv[0, setup.ncv :].float(), vc, vn)
            _, ca = euler(ta, pa[0, setup.nca :].float(), ac, an)

            # Fix A: pin history rows after Euler so Pass-1 never feeds amplified noise into LBH-2D temporal convs
            if fix_hist_euler and hist_v_rows is not None and hist_a_rows is not None:
                cv[: HISTORY_VIDEO * rpf] = hist_v_rows
                ca_v = ca.view(2, setup.AT, 32)
                ca_v[:, :HISTORY_AUDIO] = hist_a_rows
                ca = ca_v.reshape(2 * setup.AT, 32)

            if si < n_steps - 1:
                nv = torch.randn(cv.shape, generator=gen_s, dtype=torch.float32).to(self.device)
                na = torch.randn(ca.shape, generator=gen_s, dtype=torch.float32).to(self.device)
                tv = ((1.0 - vn) * cv + vn * nv).contiguous()
                ta = ((1.0 - an) * ca + an * na).contiguous()
            else:
                tv, ta = cv, ca

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device_idx)
        dt = time.perf_counter() - t0
        pk = round(torch.cuda.max_memory_allocated(self.device_idx) / (1024**3), 3) if self.device.type == "cuda" else 0.0
        v_5d = _unpack_v_rows(tv, setup.T, setup.lh, setup.lw).cpu()
        a_3d = ta.view(2, setup.AT, 32).permute(0, 2, 1).cpu().contiguous()
        return v_5d, a_3d, dt, pk

    @torch.inference_mode()
    def render_window(
        self,
        *,
        prompt: str,
        width: int = 768,
        height: int = 1344,
        latent_frames: int = 37,
        seed: int = 42,
        ref_images: list[str | Path | Image.Image] | None = None,
        ref_videos: list[tuple[str | Path, bool] | str | Path] | None = None,
        ref_audios: list[str | Path] | None = None,
        tier: str = "3+3",
        two_pass: bool = True,
        with_hist: bool = False,
        history_video: torch.Tensor | None = None,
        history_audio: torch.Tensor | None = None,
        prev_tail_rgb: np.ndarray | None = None,
        decode_pixels: bool = True,
        is_last: bool = True,
        next_is_continue: bool = False,
        uses_audio_ref: bool | None = None,
        precomputed_prompt_embeds: torch.Tensor | None = None,
        precomputed_text_tags: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Render one window via Seam-Zero Two-Pass (`2+2`/`3+3`/`4+4`) or 1-Pass on 1 GPU (`< 24 GiB`)."""
        from rh_infinite.serve.omni_ref_prefix import resize_32_aspect

        t_all = time.perf_counter()
        w, h = int(width), int(height)
        wspec = h3_window_spec(latent_frames)
        t_lat = int(wspec["latent_frames"])
        at_lat = int(wspec["audio_frames"])
        r_imgs = list(ref_images or [])
        r_vids_norm: list[tuple[str | Path, bool]] = []
        for rv in ref_videos or []:
            if isinstance(rv, tuple):
                r_vids_norm.append((rv[0], bool(rv[1])))
            else:
                r_vids_norm.append((rv, False))
        r_auds = list(ref_audios or [])
        has_any_aud = bool(r_auds) or any(has_a for _, has_a in r_vids_norm)
        use_aud = bool(uses_audio_ref) if uses_audio_ref is not None else has_any_aud
        if not use_aud:
            r_auds = []
            r_vids_norm = [(vp, False) for vp, _ in r_vids_norm]

        # Pre-resize reference images ONCE (aspect-preserving) so Qwen3-VL & Video VAE see identical framing!
        n_img = len(r_imgs)
        c_short, c_long = min(w, h), max(w, h)
        if n_img <= 2 and not r_vids_norm:
            im_s, im_l = min(896, max(768, c_short)), min(1280, max(1024, c_long))
        elif n_img <= 5 and not r_vids_norm:
            im_s, im_l = 768, 1024
        else:
            im_s, im_l = 640, 896
        qwen_imgs: list[Image.Image] = []
        for item in r_imgs:
            raw_im = item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB")
            qwen_imgs.append(resize_32_aspect(raw_im, im_s, im_l))

        # Decode/encode video refs first so Qwen3-VL & Video VAE share identical 24fps aspect-preserved frames!
        qwen_vids, vid_lats = self.encode_ref_videos(r_vids_norm, n_images=n_img)
        vid_aud_paths = [vp for vp, has_a in r_vids_norm if has_a] if use_aud else []

        # 1. Encode prompt + multimodal refs BEFORE loading DiT (keeps peak VRAM < 21 GiB!)
        swap_s = 0.0
        qwen_s = 0.0
        if precomputed_prompt_embeds is not None and precomputed_text_tags is not None:
            p_emb = precomputed_prompt_embeds
            p_tags = precomputed_text_tags
        else:
            swap_s += self._ensure_dit_offloaded()
            p_emb, p_tags, qwen_s = self._ensure_qwen().encode(
                prompt,
                ref_images=qwen_imgs,
                ref_videos=qwen_vids,
                has_audio_refs=len(r_auds),
            )

        img_lats = self.encode_ref_images(r_imgs, w, h, preserve_aspect=True)
        # Packed order: images -> videos (with optional embedded audio) -> standalone audios (matches `_build_presentation`)
        ref_lats = img_lats + vid_lats
        aud_lats = (self.encode_ref_audios(vid_aud_paths) + self.encode_ref_audios(r_auds)) if use_aud else []
        refs_meta = (
            [SimpleNamespace(kind="image", has_audio=False) for _ in img_lats]
            + [SimpleNamespace(kind="video", has_audio=bool(has_a and use_aud)) for _, has_a in r_vids_norm]
            + [SimpleNamespace(kind="audio", has_audio=True) for _ in r_auds]
        )

        # 2. Bring NVFP4 DiT onto GPU 0
        dit = self._ensure_dit_on_gpu()

        hist_v = history_video.float().cpu() if (with_hist and history_video is not None) else None
        hist_a = history_audio.float().cpu() if (with_hist and history_audio is not None) else None
        if hist_v is not None and hist_v.shape[2] > HISTORY_VIDEO:
            hist_v = hist_v[:, :, -HISTORY_VIDEO:].contiguous()
        if hist_a is not None and hist_a.shape[2] > HISTORY_AUDIO:
            hist_a = hist_a[:, :, -HISTORY_AUDIO:].contiguous()

        p1_s = up_ms = p2_s = 0.0
        peak_vram = 0.0
        if two_pass:
            tspec = two_pass_tier_spec(tier)
            knots = tspec["knots"]
            sp = int(tspec["split_idx"])
            p1_mild = set(tspec["p1_mild_steps"])
            p2_mild = set(tspec["p2_mild_steps"])
            fix_hist = bool(tspec["fix_hist_euler"])

            vs = [float(x) for x in shifted_sigmas(VIDEO_SHIFT, knots)]
            as_ = [float(x) for x in shifted_sigmas(AUDIO_SHIFT, knots)]
            p1_vs, p1_as = vs[: sp + 1], as_[: sp + 1]
            p2_vs, p2_as = vs[sp:], as_[sp:]

            p1w, p1h = pass1_resolution(w, h)
            s1 = OmniRefSlotSetup(
                text_token_tags=p_tags,
                prompt_embeds=p_emb,
                references=refs_meta,
                condition_latents=ref_lats,
                audio_condition_latents=aud_lats,
                width=p1w,
                height=p1h,
                latent_frames=t_lat,
                audio_frames=at_lat,
                uses_audio_ref=use_aud,
                device=self.device_idx,
            )
            gen0 = torch.Generator(device="cpu").manual_seed(int(seed))
            v0 = torch.randn((t_lat * s1.rpf, 96), generator=gen0, dtype=torch.float32)
            a0 = torch.randn((2 * at_lat, 32), generator=gen0, dtype=torch.float32)

            hv1_r = ha1_r = hv_lo = None
            if hist_v is not None and hist_a is not None:
                hv_lo = F.interpolate(hist_v, size=(HISTORY_VIDEO, p1h // 16, p1w // 16), mode="trilinear", align_corners=False)
                hv1_r = _pack_v_5d(hv_lo).to(self.device)
                ha1_r = hist_a.permute(0, 2, 1).to(self.device).contiguous()

            v1, a1, p1_s, pk1 = self._run_steps(
                dit,
                s1,
                v0,
                a0,
                p1_vs,
                p1_as,
                seed=int(seed) + 10,
                hist_v_rows=hv1_r,
                hist_a_rows=ha1_r,
                mild_steps=p1_mild,
                fix_hist_euler=fix_hist,
            )
            if fix_hist and hv_lo is not None:
                v1[:, :, :HISTORY_VIDEO] = hv_lo

            # Free Pass-1 DeCo workspace before brief LBH-2D GPU forward (peak VRAM < 18 GiB!)
            dit.release_deco()
            v1_up, up_ms = self._upscale_2d(v1, (h // 16, w // 16))
            if hist_v is not None:
                v1_up[:, :, :HISTORY_VIDEO] = hist_v

            s2 = OmniRefSlotSetup(
                text_token_tags=p_tags,
                prompt_embeds=p_emb,
                references=refs_meta,
                condition_latents=ref_lats,
                audio_condition_latents=aud_lats,
                width=w,
                height=h,
                latent_frames=t_lat,
                audio_frames=at_lat,
                uses_audio_ref=use_aud,
                device=self.device_idx,
            )
            gen2 = torch.Generator(device="cpu").manual_seed(int(seed) + 500)
            v2_cr = _pack_v_5d(v1_up)
            a2_cr = a1.permute(0, 2, 1).reshape(2 * at_lat, 32).contiguous()
            sv0, sa0 = float(p2_vs[0]), float(p2_as[0])
            v2_in = ((1.0 - sv0) * v2_cr + sv0 * torch.randn(v2_cr.shape, generator=gen2, dtype=torch.float32)).contiguous()
            a2_in = ((1.0 - sa0) * a2_cr + sa0 * torch.randn(a2_cr.shape, generator=gen2, dtype=torch.float32)).contiguous()
            hv2_r = _pack_v_5d(hist_v).to(self.device) if hist_v is not None else None
            ha2_r = hist_a.permute(0, 2, 1).to(self.device).contiguous() if hist_a is not None else None

            v_out, a_out, p2_s, pk2 = self._run_steps(
                dit,
                s2,
                v2_in,
                a2_in,
                p2_vs,
                p2_as,
                seed=int(seed) + 600,
                hist_v_rows=hv2_r,
                hist_a_rows=ha2_r,
                mild_steps=p2_mild,
                fix_hist_euler=fix_hist,
            )
            peak_vram = max(pk1, pk2)
        else:
            vs4 = [float(x) for x in shifted_sigmas(VIDEO_SHIFT, KNOTS_4STEP)]
            as4 = [float(x) for x in shifted_sigmas(AUDIO_SHIFT, KNOTS_4STEP)]
            s_full = OmniRefSlotSetup(
                text_token_tags=p_tags,
                prompt_embeds=p_emb,
                references=refs_meta,
                condition_latents=ref_lats,
                audio_condition_latents=aud_lats,
                width=w,
                height=h,
                latent_frames=t_lat,
                audio_frames=at_lat,
                uses_audio_ref=use_aud,
                device=self.device_idx,
            )
            gen0 = torch.Generator(device="cpu").manual_seed(int(seed))
            v0 = torch.randn((t_lat * s_full.rpf, 96), generator=gen0, dtype=torch.float32)
            a0 = torch.randn((2 * at_lat, 32), generator=gen0, dtype=torch.float32)
            hv_r = _pack_v_5d(hist_v).to(self.device) if hist_v is not None else None
            ha_r = hist_a.permute(0, 2, 1).to(self.device).contiguous() if hist_a is not None else None
            v_out, a_out, p2_s, peak_vram = self._run_steps(
                dit,
                s_full,
                v0,
                a0,
                vs4,
                as4,
                seed=int(seed) + 10,
                hist_v_rows=hv_r,
                hist_a_rows=ha_r,
                mild_steps=(1, 2),
                fix_hist_euler=True,
            )

        if hist_v is not None:
            v_pub = torch.cat([hist_v, v_out[:, :, HISTORY_VIDEO:]], dim=2).contiguous()
        else:
            v_pub = v_out.contiguous()
        a_pub = a_out.contiguous()
        dit_s = p1_s + (up_ms / 1000.0) + p2_s

        # 3. Optional immediate 1-GPU Rowwise-FP8 VAE decode (swaps DiT to pinned CPU first!)
        rgb_np = None
        wav_np = None
        next_tail_rgb: np.ndarray | None = None
        vae_s = 0.0
        if decode_pixels:
            swap_s += self._ensure_dit_offloaded()
            vae = self._ensure_vae_on_gpu(w, h)
            is_cut = not (with_hist and hist_v is not None)
            if is_cut:
                vae.reset()
                lo = 0
                emit_f = wspec["w0_emit_frames"] if (next_is_continue and not is_last) else wspec["total_frames"]
            else:
                lo = 5
                emit_f = wspec["emit_frames"] if (next_is_continue and not is_last) else (wspec["emit_frames"] + 5)
            # Decode full trailing latent chunk so we capture the 5-frame cross-fade tail for seamless CONTINUE!
            raw_t, wave_t, vrec = vae.decode_window(v_pub[:, :, lo:t_lat].float(), a_pub.float(), denorm=True)
            vae.reset()
            vae_s = float(vrec.get("total_s", 0.0))
            if self.device.type == "cuda":
                peak_vram = max(peak_vram, round(torch.cuda.max_memory_allocated(self.device_idx) / (1024**3), 3))
            raw_np = raw_t.numpy()
            if next_is_continue and not is_last and len(raw_np) >= emit_f + 5:
                next_tail_rgb = raw_np[emit_f : emit_f + 5].astype(np.float32).copy()
            rgb_np = raw_np[:emit_f].copy()
            if (not is_cut) and prev_tail_rgb is not None and len(rgb_np) >= 5:
                blended = prev_tail_rgb * _TAIL_W_PREV + rgb_np[:5].astype(np.float32) * _TAIL_W_CURR
                rgb_np[:5] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
            w3 = wave_t.unsqueeze(0) if wave_t.ndim == 2 else wave_t
            wlim = lookahead_audio_limiter(w3.clone(), target=_AUDIO_TARGET)
            wav_np = wlim[0].cpu().numpy()

        total_s = time.perf_counter() - t_all
        return {
            "video_latent": v_pub,
            "audio_latent": a_pub,
            "history_video_dit": v_pub[:, :, -HISTORY_VIDEO:].clone(),
            "history_video_pub": v_pub[:, :, -HISTORY_VIDEO:].clone(),
            "history_audio_raw": a_pub[:, :, -HISTORY_AUDIO:].clone(),
            "vae_tail_rgb": next_tail_rgb,
            "rgb": rgb_np,
            "wav": wav_np,
            "sample_rate": SAMPLE_RATE,
            "peak_vram_gib": round(peak_vram, 3),
            "timing": {
                "qwen_s": round(qwen_s, 3),
                "p1_s": round(p1_s, 3),
                "up_ms": round(up_ms, 1),
                "p2_s": round(p2_s, 3),
                "dit_s": round(dit_s, 3),
                "swap_s": round(swap_s, 3),
                "vae_s": round(vae_s, 3),
                "total_s": round(total_s, 3),
            },
        }

    @torch.inference_mode()
    def render_one_pass_rollout(
        self,
        *,
        prompt: str,
        width: int = 768,
        height: int = 1344,
        duration_s: float = 15.0,
        ref_images: list[str | Path] | None = None,
        ref_audio: str | Path | None = None,
        out_path: str | Path | None = None,
        tier: str = "3+3",
        seed: int = 42,
        two_pass: bool = True,
    ) -> dict[str, Any]:
        """Run uninterrupted 5s-60s constant-VRAM rollout on 1 GPU, swapping DiT->CPU once before VAE decode."""
        t0 = time.perf_counter()
        w, h = int(width), int(height)
        n_windows = max(1, int(math.ceil(float(duration_s) / 5.0)))
        r_imgs = [Path(p) for p in (ref_images or []) if p]
        r_auds = [Path(ref_audio)] if ref_audio else []

        # Encode prompt ONCE before DiT loads!
        p_emb, p_tags, qwen_s = self._ensure_qwen().encode(
            prompt, ref_images=r_imgs, has_audio_refs=len(r_auds)
        )

        win_latents: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        win_logs: list[dict[str, Any]] = []
        prev_v: torch.Tensor | None = None
        prev_a: torch.Tensor | None = None
        max_vram = 0.0
        dit_total = 0.0

        for wi in range(n_windows):
            is_w0 = wi == 0
            lt = 37 if is_w0 else 42
            res = self.render_window(
                prompt=prompt,
                width=w,
                height=h,
                latent_frames=lt,
                seed=int(seed) + wi * 1000,
                ref_images=r_imgs,
                ref_audios=r_auds,
                tier=tier,
                two_pass=two_pass,
                with_hist=(not is_w0),
                history_video=prev_v,
                history_audio=prev_a,
                decode_pixels=False,
                is_last=(wi == n_windows - 1),
                next_is_continue=(wi < n_windows - 1),
                uses_audio_ref=bool(r_auds),
                precomputed_prompt_embeds=p_emb,
                precomputed_text_tags=p_tags,
            )
            prev_v = res["history_video_pub"]
            prev_a = res["history_audio_raw"]
            win_latents.append((res["video_latent"], res["audio_latent"], lt))
            max_vram = max(max_vram, float(res["peak_vram_gib"]))
            dit_total += float(res["timing"]["dit_s"])
            win_logs.append({"window": wi, "latent_frames": lt, **res["timing"], "peak_vram_gib": res["peak_vram_gib"]})
            print(
                f"  [H3-1GPU W{wi + 1:02d}/{n_windows}] T={lt} | dit={res['timing']['dit_s']:.2f}s | "
                f"peakVRAM={res['peak_vram_gib']:.2f} GiB",
                flush=True,
            )

        # Single Gen5 pinned offload of DiT -> uninterrupted 1-GPU Rowwise-FP8 VAE decode!
        swap_s = self._ensure_dit_offloaded()
        vae = self._ensure_vae_on_gpu(w, h)
        raw_parts: list[np.ndarray] = []
        pcm_parts: list[torch.Tensor] = []
        cur_f = 0
        vae_total = 0.0
        target_frames = int(round(float(duration_s) * 24.0))

        prev_tail_roll: np.ndarray | None = None
        for wi, (vl, al, lt) in enumerate(win_latents):
            is_w0 = wi == 0
            is_last = wi == n_windows - 1
            wspec = h3_window_spec(lt)
            if is_w0:
                vae.reset()
                lo = 0
                ef = wspec["total_frames"] if is_last else wspec["w0_emit_frames"]
                cut = 0
            else:
                lo = 5
                ef = (wspec["emit_frames"] + 5) if is_last else wspec["emit_frames"]
                cut = DECODE_CUT
            raw_t, wave_t, vrec = vae.decode_window(vl[:, :, lo:lt].float(), al.float(), denorm=True)
            vae.reset()
            vae_total += float(vrec.get("total_s", 0.0))
            raw_np = raw_t.numpy()
            seg_rgb = raw_np[:ef].copy()
            if (not is_w0) and prev_tail_roll is not None and len(seg_rgb) >= 5:
                blended = prev_tail_roll * _TAIL_W_PREV + seg_rgb[:5].astype(np.float32) * _TAIL_W_CURR
                seg_rgb[:5] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
            prev_tail_roll = None if is_last else (raw_np[ef : ef + 5].astype(np.float32).copy() if len(raw_np) >= ef + 5 else None)
            raw_parts.append(seg_rgb)
            w3 = wave_t.unsqueeze(0) if wave_t.ndim == 2 else wave_t
            wlim = lookahead_audio_limiter(w3.clone(), target=_AUDIO_TARGET)
            pcm, _, _ = slice_window_audio(wlim, cur_f, ef, cut)
            pcm_parts.append(pcm)
            cur_f += ef

        if self.device.type == "cuda":
            max_vram = max(max_vram, round(torch.cuda.max_memory_allocated(self.device_idx) / (1024**3), 3))

        frames = np.concatenate(raw_parts, axis=0)
        if target_frames > 0 and len(frames) > target_frames:
            frames = frames[:target_frames]
        wav_np = torch.cat(pcm_parts, dim=1).cpu().numpy()
        mp4_str = ""
        if out_path is not None:
            mp4_str = str(mux_rgb_wav_to_mp4(frames, wav_np, out_path, fps=24, sr=SAMPLE_RATE))

        e2e_s = round(time.perf_counter() - t0, 2)
        return {
            "engine": "h3_1gpu_twopass" if two_pass else "h3_1gpu_onepass",
            "tier": tier if two_pass else "1pass_4nfe",
            "width": w,
            "height": h,
            "windows": n_windows,
            "frames": int(len(frames)),
            "duration_s": round(len(frames) / 24.0, 2),
            "qwen_s": round(qwen_s, 3),
            "dit_s": round(dit_total, 2),
            "swap_s": round(swap_s, 3),
            "vae_s": round(vae_total, 2),
            "e2e_s": e2e_s,
            "peak_vram_gib": round(max_vram, 3),
            "mp4_path": mp4_str,
            "window_logs": win_logs,
        }

    def close(self) -> None:
        self._release_vae()
        if self._upscaler_cpu is not None:
            self._upscaler_cpu = None
        if self._qwen is not None:
            self._qwen.close()
            self._qwen = None
        if self._dit is not None and self._owns_dit:
            self._dit.close()
            self._dit = None
        self._ref_img_cache.clear()
        self._ref_vid_cache.clear()
        self._ref_aud_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = [
    "H3TwoPassEngine",
    "fit_aspect_crop",
    "mux_rgb_wav_to_mp4",
    "pass1_resolution",
]
