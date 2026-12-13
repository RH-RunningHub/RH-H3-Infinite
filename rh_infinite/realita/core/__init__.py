"""Core SM120 runtime primitives for SenseNova-Realita."""
from __future__ import annotations

from typing import Any

__all__ = [
    "B4_AUDIO_SIGMAS",
    "B4_VIDEO_SIGMAS",
    "LiveAVDecoder",
    "LiveStreamingPlan",
    "Qwen3VLFP8Encoder4GPU",
    "Qwen3VLNVFP4PP4Encoder4GPU",
    "Qwen3VLNVFP4TP4Encoder",
    "Qwen3VLSingleGPUEncoder",
    "RealitaAdaLNCache",
    "RealitaFP8VAE4GPU",
    "RealitaParallelVAE",
    "UnifiedRealitaSM120Engine",
    "UnifiedSM120KVCache",
    "build_adaptive_ref_geoms",
    "resolve_mesh",
]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "B4_AUDIO_SIGMAS": (".adaln_cache", "B4_AUDIO_SIGMAS"),
    "B4_VIDEO_SIGMAS": (".adaln_cache", "B4_VIDEO_SIGMAS"),
    "RealitaAdaLNCache": (".adaln_cache", "RealitaAdaLNCache"),
    "LiveStreamingPlan": (".live_plan", "LiveStreamingPlan"),
    "UnifiedRealitaSM120Engine": (".unified_engine", "UnifiedRealitaSM120Engine"),
    "UnifiedSM120KVCache": (".unified_engine", "UnifiedSM120KVCache"),
    "build_adaptive_ref_geoms": (".unified_engine", "build_adaptive_ref_geoms"),
    "resolve_mesh": (".unified_engine", "resolve_mesh"),
    "RealitaParallelVAE": (".vae_parallel", "RealitaParallelVAE"),
    "RealitaFP8VAE4GPU": (".vae_parallel", "RealitaFP8VAE4GPU"),
    "LiveAVDecoder": (".vae_parallel", "LiveAVDecoder"),
    "Qwen3VLNVFP4PP4Encoder4GPU": (".qwen_encoder", "Qwen3VLNVFP4PP4Encoder4GPU"),
    "Qwen3VLNVFP4TP4Encoder": (".qwen_encoder", "Qwen3VLNVFP4TP4Encoder"),
    "Qwen3VLFP8Encoder4GPU": (".qwen_encoder", "Qwen3VLFP8Encoder4GPU"),
    "Qwen3VLSingleGPUEncoder": (".qwen_encoder", "Qwen3VLSingleGPUEncoder"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        import importlib

        mod_rel, attr = _LAZY_MAP[name]
        mod = importlib.import_module(mod_rel, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
