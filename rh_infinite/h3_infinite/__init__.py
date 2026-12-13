"""RH-H3 Infinite Pillar (`rh_infinite/h3_infinite`).

Provides:
  - `core`: Active H3 DiT runtime, 8/4-GPU Qwen3-VL encoders, 8/4/1-GPU Rowwise-FP8 VAE decoders,
    and 9+3 Omni-Ref / Two-Pass tier math.
  - `live`: Unified Live Stream Driver supporting 8-GPU (`TP4xCP2`), 4-GPU (`TP4xCP1`), and
    1-GPU (`buffered_streaming`).
  - `single_gpu`: Pure PyTorch LBH-2D latent upscaler (`lbh_upscaler_2d`), `SingleGPUHybridExp4c`
    (Curve-AdaLN + NVFP4-RHT16 + Gen5 swap), and `H3TwoPassEngine` (`2+2`/`3+3`/`4+4` Seam-Zero).
  - `cinema`: MasterDirector v4.1 (`<5ms` firewall, Cross-`CUT` 2-Ref closed-loop `AnchorHarvester`,
    `1gpu` direct & `serve` thin-client `CinemaRunner`, nonlinear J/L-Cut mastering).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CinemaDirector",
    "CinemaLLMClient",
    "CinemaRunner",
    "H3DirectLiveEngine",
    "H3LiveDriver",
    "H3TwoPassEngine",
    "HardwareTopology",
    "SingleGPUHybridExp4c",
    "StoryboardPlan",
    "TWO_PASS_TIERS",
    "load_lbh_2d",
    "resolve_topology",
    "run_live_driver",
    "two_pass_tier_spec",
    "upscale_latent_2d",
]


def __getattr__(name: str) -> Any:
    if name in ("TWO_PASS_TIERS", "two_pass_tier_spec"):
        from .core import omni_ref

        return getattr(omni_ref, name)
    if name in ("H3DirectLiveEngine", "H3LiveDriver", "HardwareTopology", "resolve_topology", "run_live_driver"):
        from . import live

        return getattr(live, name)
    if name in ("H3TwoPassEngine", "SingleGPUHybridExp4c", "load_lbh_2d", "upscale_latent_2d"):
        from . import single_gpu

        return getattr(single_gpu, name)
    if name in ("CinemaDirector", "CinemaLLMClient", "CinemaRunner", "StoryboardPlan"):
        from . import cinema

        return getattr(cinema, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
