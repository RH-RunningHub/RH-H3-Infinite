"""Core RH-H3 Infinite DiT, encoders, FP8 VAE, and Omni-Ref modules (`rh_infinite.h3_infinite.core`)."""

from __future__ import annotations

__all__ = [
    "H3_SINGLE_FP4_FORMAT",
    "H3ConditionEncoder",
    "H3SingleFP4Resident",
    "LiveQwen4GPUEncoder",
    "LiveQwenTPEncoder",
    "MergedLoRAAdapterStub",
    "Official8GPUFP8LivestreamDecoder",
    "OfficialFP8LivestreamDecoder",
    "OmniRefSlotSetup",
    "OnlinePrefixEngine",
    "RowwiseFP8VAEBlock",
    "SingleGPURowwiseFP8VAE",
    "TWO_PASS_TIERS",
    "export_h3_single_fp4",
    "h3_window_spec",
    "is_h3_single_fp4",
    "load_h3_single_fp4_multi_gpu",
    "resolve_h3_single_fp4_file",
    "sample_omni_window",
    "slice_nvfp4_gather",
    "slice_nvfp4_row",
    "two_pass_tier_spec",
]


def __getattr__(name: str):
    if name in (
        "H3_SINGLE_FP4_FORMAT",
        "H3SingleFP4Resident",
        "MergedLoRAAdapterStub",
        "export_h3_single_fp4",
        "is_h3_single_fp4",
        "load_h3_single_fp4_multi_gpu",
        "resolve_h3_single_fp4_file",
        "slice_nvfp4_gather",
        "slice_nvfp4_row",
    ):
        from . import fp4_checkpoint as _m

        return getattr(_m, name)
    if name == "H3ConditionEncoder":
        from .encoder import H3ConditionEncoder

        return H3ConditionEncoder
    if name in ("LiveQwenTPEncoder", "LiveQwen4GPUEncoder"):
        from . import qwen_live_encoder as _m

        return getattr(_m, name)
    if name == "OnlinePrefixEngine":
        from .prefix_engine import OnlinePrefixEngine

        return OnlinePrefixEngine
    if name in (
        "OfficialFP8LivestreamDecoder",
        "Official8GPUFP8LivestreamDecoder",
        "RowwiseFP8VAEBlock",
        "SingleGPURowwiseFP8VAE",
    ):
        from . import vae_fp8_official as _m

        return getattr(_m, name)
    if name in (
        "OmniRefSlotSetup",
        "TWO_PASS_TIERS",
        "two_pass_tier_spec",
        "h3_window_spec",
        "sample_omni_window",
    ):
        from . import omni_ref as _m

        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
