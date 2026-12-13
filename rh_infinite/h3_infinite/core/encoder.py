"""Official Condition Encoder for RH-H3 Infinite (Qwen3-VL-32B + Video/Audio VAE Refs) (`encoder.py`)."""

from __future__ import annotations

import gc
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rh_infinite.common.config import BUCKET_SPECS
from rh_infinite.common.kernel_loader import ensure_runtime_paths, resolve_model_root

from .dit.h3_frontend_memory import feature50_only
from .dit.tensor_utils import subset

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
ENCODE_SEED = 42
AUDIO_SR = 32000


def decode_audio_wav_32k_stereo(path: str | Path, max_sec: float = 4.0) -> np.ndarray:
    """Decode any audio/video file to `(2, N)` float32 32kHz stereo waveform (capped to `max_sec`)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "2",
        "-ar",
        str(AUDIO_SR),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.float32)
    n = len(arr) // 2
    if n <= 0:
        raise RuntimeError(f"Empty audio decoded from {path}")
    wav = arr[: n * 2].reshape(n, 2).T.copy()
    target = int(round(max_sec * AUDIO_SR))
    if wav.shape[1] >= target:
        return wav[:, :target]
    return np.pad(wav, ((0, 0), (0, target - wav.shape[1])))


class H3ConditionEncoder:
    """Lazy-loading official condition encoder (`Qwen3-VL-32B` + Image/Audio Ref VAEs)."""

    def __init__(self, h3_model_root: Path | str | None = None) -> None:
        self.h3_model_root = Path(h3_model_root) if h3_model_root is not None else resolve_model_root()
        self._rf_text: Any = None
        self._qwen: Any = None
        self._vae: Any = None
        self._audio_vae: Any = None

    def _load_vaes(self, device: str = "cuda:0") -> None:
        if self._vae is not None:
            return
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        self._vae = AutoencoderKLMiniMaxH3.from_pretrained(
            self.h3_model_root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device).eval()
        self._vae.enable_tiling(256, 256, 64, 64)
        self._audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            self.h3_model_root / "audio_vae", torch_dtype=torch.float32, local_files_only=True
        ).to(device).eval()

    def unload_vaes(self) -> None:
        self._vae = None
        self._audio_vae = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_text_encoder(self, max_memory_gib: int = 24) -> None:
        if self._rf_text is not None:
            return
        ensure_runtime_paths()
        from transformers import Qwen3VLForConditionalGeneration

        num_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
        t0 = time.perf_counter()
        self._qwen = Qwen3VLForConditionalGeneration.from_pretrained(
            self.h3_model_root / "text_encoder",
            dtype=torch.bfloat16,
            device_map="balanced" if num_gpus > 1 else "auto",
            max_memory={i: f"{max_memory_gib}GiB" for i in range(num_gpus)},
            local_files_only=True,
            attn_implementation="sdpa",
        ).eval()
        feature50_only(self._qwen)

        rf_text = subset(
            "ref2va",
            lambda name: not name.startswith(("denoise.", "decode.", "vae_encoder")),
            model_dir=self.h3_model_root,
        )
        rf_names = {comp.name for comp in rf_text.blocks.expected_components}
        rf_text.load_components(
            names=[n for n in ("tokenizer", "processor", "image_processor", "video_processor") if n in rf_names],
            local_files_only=True,
        )
        rf_text.update_components(**{k: v for k, v in dict(text_encoder=self._qwen).items() if k in rf_names})
        self._rf_text = rf_text
        print(f"[H3ConditionEncoder] Qwen3-VL-32B ready across {num_gpus} GPU(s) in {time.perf_counter() - t0:.1f}s", flush=True)

    def unload_text_encoder(self) -> None:
        self._rf_text = None
        self._qwen = None
        gc.collect()
        if torch.cuda.is_available():
            for d in range(torch.cuda.device_count()):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_image_ref(self, image_path: str | Path, bucket: str, device: str = "cuda:0") -> torch.Tensor:
        """Encode a single `<Picture K>` reference image into `(1, 24, 1, lh, lw)` bf16 latent."""
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

        self._load_vaes(device)
        spec = BUCKET_SPECS[bucket]
        img = Image.open(image_path).convert("RGB").resize((spec["width"], spec["height"]), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.uint8)
        pix = torch.from_numpy(arr.copy()).to(device).permute(2, 0, 1)[None, :, None]
        cond = encode_vae_condition(self._vae, pix, PIXEL_MEAN, PIXEL_STD, encode_seed=ENCODE_SEED)
        return cond.to(torch.bfloat16).cpu().contiguous()

    @torch.inference_mode()
    def encode_audio_ref(self, audio_path: str | Path, device: str = "cuda:0", max_sec: float = 4.0) -> torch.Tensor:
        """Encode a `<Audio 1>` voice timbre reference WAV into `(2*AT_ref, 32)` bf16 rows."""
        self._load_vaes(device)
        wav = decode_audio_wav_32k_stereo(audio_path, max_sec=max_sec)
        wav_t = torch.from_numpy(np.ascontiguousarray(wav)).to(device=device, dtype=torch.float32)
        post = self._audio_vae.encode(wav_t[:, None], return_dict=False)[0]
        lat = post.mode().float().cpu()
        a_mean = torch.tensor(self._audio_vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1)
        a_std = torch.tensor(self._audio_vae.config.latents_std, dtype=torch.float32).view(1, -1, 1)
        lat_norm = (lat - a_mean) / a_std
        return lat_norm.transpose(1, 2).reshape(-1, lat_norm.shape[1]).to(torch.bfloat16).contiguous()

    @torch.inference_mode()
    def encode_windows(
        self,
        window_specs: list[dict[str, Any]],
        *,
        bucket: str,
        out_dir: str | Path,
        device: str = "cuda:0",
        target_text_tokens: int | None = None,
    ) -> list[Path]:
        from diffusers.modular_pipelines.minimax_h3.references import (
            MiniMaxH3AudioReference,
            MiniMaxH3ImageReference,
        )

        spec = BUCKET_SPECS[bucket]
        w, h, se, mp = spec["width"], spec["height"], spec["short_edge"], spec["max_pixels"]
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        img_cache: dict[str, torch.Tensor] = {}
        aud_cache: dict[str, torch.Tensor] = {}
        for ws in window_specs:
            for ip in ws["image_paths"]:
                if ip not in img_cache:
                    img_cache[ip] = self.encode_image_ref(ip, bucket, device=device)
            ap = ws.get("audio_ref_path")
            if ap and ap not in aud_cache:
                aud_cache[ap] = self.encode_audio_ref(ap, device=device)
        self.unload_vaes()

        self._load_text_encoder()
        self._rf_text.register_to_config(
            canvas_short_edge=se, canvas_max_pixels=mp, reference_image_short_edge=se
        )
        dummy_audio_ref = MiniMaxH3AudioReference(
            audio=torch.zeros((2, AUDIO_SR), dtype=torch.float32), sample_rate=AUDIO_SR
        )

        saved_paths: list[Path] = []
        for idx, ws in enumerate(window_specs):
            imgs = [
                Image.open(ip).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                for ip in ws["image_paths"]
            ]
            refs: list[Any] = [MiniMaxH3ImageReference(image=im) for im in imgs]
            has_aud = bool(ws.get("audio_ref_path"))
            if has_aud:
                refs.append(dummy_audio_ref)

            prompt_text = ws["prompt"]
            res = self._rf_text(prompt=prompt_text, height=h, width=w, num_frames=124, references=refs)
            if target_text_tokens is not None:
                t0_len = int(res.get("prompt_embeds").shape[1])
                if t0_len != target_text_tokens:
                    if t0_len > target_text_tokens:
                        raise ValueError(
                            f"Window {idx} prompt length {t0_len} exceeds target_text_tokens={target_text_tokens}"
                        )
                    tok = self._rf_text.tokenizer
                    fill_words = (
                        "Maintain authentic real-time handheld framing, crisp natural lighting, realistic motion, and vivid expression."
                    ).split()

                    def _ntok(s: str) -> int:
                        return len(tok(s, add_special_tokens=False)["input_ids"])

                    want = _ntok(prompt_text) + (target_text_tokens - t0_len)
                    marker = "\n\noverall_soundscape:"
                    if marker in prompt_text:
                        head, tail = prompt_text.split(marker, 1)
                    else:
                        head, tail = prompt_text, ""
                    p_cur = head
                    kk, guard = 0, 0
                    while _ntok(p_cur + (marker + tail if tail else "")) < want and guard < 2000:
                        guard += 1
                        cand = p_cur + " " + fill_words[kk % len(fill_words)]
                        kk += 1
                        cur_full = cand + (marker + tail if tail else "")
                        if _ntok(cur_full) <= want:
                            p_cur = cand
                        elif _ntok(p_cur + (marker + tail if tail else "")) == want - 1:
                            p_cur = p_cur + " natural"
                    prompt_text = p_cur + (marker + tail if tail else "")
                    res = self._rf_text(prompt=prompt_text, height=h, width=w, num_frames=124, references=refs)
                    t_final = int(res.get("prompt_embeds").shape[1])
                    if t_final != target_text_tokens:
                        pe_raw = res.get("prompt_embeds").detach()
                        tt_raw = res.get("text_token_tags").detach()
                        if t_final < target_text_tokens:
                            diff = target_text_tokens - t_final
                            pe = torch.cat([pe_raw, pe_raw[:, -1:, :].repeat(1, diff, 1)], dim=1)
                            tt = torch.cat([tt_raw, tt_raw[-1:].repeat(diff)], dim=0)
                        else:
                            pe = pe_raw[:, :target_text_tokens, :]
                            tt = tt_raw[:target_text_tokens]
                    else:
                        pe = res.get("prompt_embeds").detach()
                        tt = res.get("text_token_tags").detach()
                else:
                    pe = res.get("prompt_embeds").detach()
                    tt = res.get("text_token_tags").detach()
            else:
                pe = res.get("prompt_embeds").detach()
                tt = res.get("text_token_tags").detach()
            lang = ws.get("lang", "en")
            cond_obj = {
                "window_id": int(ws.get("window_id", idx)),
                "bucket": bucket,
                "width": w,
                "height": h,
                "lh": spec["lh"],
                "lw": spec["lw"],
                "transition": ws.get("transition", "CUT" if idx == 0 else "CONTINUE"),
                "lang": lang,
                "prompt": ws["prompt"],
                "prompt_embeds": pe.to(torch.bfloat16).cpu().contiguous(),
                "text_token_tags": tt.cpu().contiguous(),
                f"prompt_embeds_{lang}": pe.to(torch.bfloat16).cpu().contiguous(),
                f"text_token_tags_{lang}": tt.cpu().contiguous(),
                "condition_latents": [img_cache[ip] for ip in ws["image_paths"]],
                "audio_condition_latents": [aud_cache[ws["audio_ref_path"]]] if has_aud else [],
            }
            dst = out_p / f"cond_w{idx:03d}.pt"
            torch.save(cond_obj, dst)
            saved_paths.append(dst)

        self.unload_text_encoder()
        return saved_paths


__all__ = ["AUDIO_SR", "ENCODE_SEED", "H3ConditionEncoder", "PIXEL_MEAN", "PIXEL_STD", "decode_audio_wav_32k_stereo"]
