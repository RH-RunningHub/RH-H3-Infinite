"""Core SM120 runtime primitives for SenseNova-Realita."""
from __future__ import annotations

from typing import Any

__all__ = [
    "B4_AUDIO_SIGMAS",
    "B4_VIDEO_SIGMAS",
    "DEFAULT_REALITA_NVFP4_FILENAME",
    "LiveAVDecoder",
    "LiveStreamingPlan",
    "Qwen3VLBF16FallbackEncoder",
    "Qwen3VLFP8Encoder4GPU",
    "Qwen3VLNVFP4PP4Encoder4GPU",
    "Qwen3VLNVFP4TP4Encoder",
    "Qwen3VLSingleGPUEncoder",
    "REALITA_SINGLE_FP4_FORMAT",
    "RealitaAdaLNCache",
    "RealitaFP8VAE4GPU",
    "RealitaNVFP4WeightStore",
    "RealitaParallelVAE",
    "UnifiedRealitaSM120Engine",
    "UnifiedSM120KVCache",
    "build_adaptive_ref_geoms",
    "create_realita_qwen_encoder",
    "export_realita_single_fp4",
    "is_realita_single_fp4",
    "read_realita_transformer_config",
    "resolve_mesh",
    "resolve_realita_single_fp4_file",
    "slice_realita_nvfp4_gather",
    "slice_realita_nvfp4_row",
]

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "B4_AUDIO_SIGMAS": (".adaln_cache", "B4_AUDIO_SIGMAS"),
    "B4_VIDEO_SIGMAS": (".adaln_cache", "B4_VIDEO_SIGMAS"),
    "DEFAULT_REALITA_NVFP4_FILENAME": (".compat", "DEFAULT_REALITA_NVFP4_FILENAME"),
    "REALITA_SINGLE_FP4_FORMAT": (".nvfp4_ops", "REALITA_SINGLE_FP4_FORMAT"),
    "RealitaAdaLNCache": (".adaln_cache", "RealitaAdaLNCache"),
    "RealitaNVFP4WeightStore": (".nvfp4_ops", "RealitaNVFP4WeightStore"),
    "LiveStreamingPlan": (".live_plan", "LiveStreamingPlan"),
    "UnifiedRealitaSM120Engine": (".unified_engine", "UnifiedRealitaSM120Engine"),
    "UnifiedSM120KVCache": (".unified_engine", "UnifiedSM120KVCache"),
    "build_adaptive_ref_geoms": (".unified_engine", "build_adaptive_ref_geoms"),
    "resolve_mesh": (".unified_engine", "resolve_mesh"),
    "RealitaParallelVAE": (".vae_parallel", "RealitaParallelVAE"),
    "RealitaFP8VAE4GPU": (".vae_parallel", "RealitaFP8VAE4GPU"),
    "LiveAVDecoder": (".vae_parallel", "LiveAVDecoder"),
    "Qwen3VLBF16FallbackEncoder": (".qwen_encoder", "Qwen3VLBF16FallbackEncoder"),
    "Qwen3VLNVFP4PP4Encoder4GPU": (".qwen_encoder", "Qwen3VLNVFP4PP4Encoder4GPU"),
    "Qwen3VLNVFP4TP4Encoder": (".qwen_encoder", "Qwen3VLNVFP4TP4Encoder"),
    "Qwen3VLFP8Encoder4GPU": (".qwen_encoder", "Qwen3VLFP8Encoder4GPU"),
    "Qwen3VLSingleGPUEncoder": (".qwen_encoder", "Qwen3VLSingleGPUEncoder"),
    "create_realita_qwen_encoder": (".qwen_encoder", "create_realita_qwen_encoder"),
    "export_realita_single_fp4": (".quantize", "export_realita_single_fp4"),
    "is_realita_single_fp4": (".nvfp4_ops", "is_realita_single_fp4"),
    "read_realita_transformer_config": (".nvfp4_ops", "read_realita_transformer_config"),
    "resolve_realita_single_fp4_file": (".nvfp4_ops", "resolve_realita_single_fp4_file"),
    "slice_realita_nvfp4_gather": (".nvfp4_ops", "slice_realita_nvfp4_gather"),
    "slice_realita_nvfp4_row": (".nvfp4_ops", "slice_realita_nvfp4_row"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        import importlib

        mod_rel, attr = _LAZY_MAP[name]
        mod = importlib.import_module(mod_rel, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
