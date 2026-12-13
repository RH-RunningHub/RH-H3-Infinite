"""Single-GPU RH-H3 Infinite Engine (`rh_infinite/h3_infinite/single_gpu`).

Includes:
  - `lbh_upscaler_2d`: Pure PyTorch + `einops` 2D latent spatial upscaler (`VideoLatentResizer`,
    `load_lbh_2d`, `upscale_latent_2d`) with verified double-normalization contract (zero ComfyUI deps).
  - `hybrid_engine`: `SingleGPUHybridExp4c` (Curve-AdaLN 74 MiB + release LoRA merge + SM120 NVFP4-RHT16
    + DeCo-FP8 + Gen5 pinned CPU swap), `SingleGPUQwenTextEncoder` (~2.5 GiB layer-streamed BF16), and
    `SingleGPUFP8VAE` (`SingleGPURowwiseFP8VAE`).
  - `two_pass`: `H3TwoPassEngine` implementing Seam-Zero Fix A+B Two-Pass tiers (`2+2`, `3+3`, `4+4`,
    including true 1080p `1056x1920`) and constant-VRAM 1-pass `5s-60s` rollouts (`ΔVRAM = 0.000 GiB`).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CudaNVFP4Linear",
    "H3TwoPassEngine",
    "LATENTS_MEAN",
    "LATENTS_STD",
    "SharedScratch",
    "SingleGPUFP8VAE",
    "SingleGPUHybridExp4c",
    "SingleGPUQwenTextEncoder",
    "SwitchableAttnProcessor",
    "VideoLatentResizer",
    "load_lbh_2d",
    "make_norm_tensors",
    "mux_rgb_wav_to_mp4",
    "upscale_latent_2d",
]


def __getattr__(name: str) -> Any:
    if name in ("LATENTS_MEAN", "LATENTS_STD", "VideoLatentResizer", "load_lbh_2d", "make_norm_tensors", "upscale_latent_2d"):
        from . import lbh_upscaler_2d

        return getattr(lbh_upscaler_2d, name)
    if name in (
        "CudaNVFP4Linear",
        "SharedScratch",
        "SingleGPUFP8VAE",
        "SingleGPUHybridExp4c",
        "SingleGPUQwenTextEncoder",
        "SwitchableAttnProcessor",
    ):
        from . import hybrid_engine

        return getattr(hybrid_engine, name)
    if name in ("H3TwoPassEngine", "mux_rgb_wav_to_mp4"):
        from . import two_pass

        return getattr(two_pass, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
