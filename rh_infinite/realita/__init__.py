"""SenseNova-Realita SM120 Acceleration Stack (`rh_infinite.realita`).

Public entrypoints (lazy-imported so CPU-only diagnostics & CI remain lightweight):
  - `UnifiedRealitaSM120Engine`, `UnifiedSM120KVCache` (`TP1xCP1` / `TP4xCP1` / `TP4xCP2` / `TP8xCP1`)
  - `RealitaParallelVAE`, `RealitaFP8VAE4GPU`, `LiveAVDecoder` (1-GPU / 4-GPU / Switch-Aware 8-GPU VAE)
  - `Qwen3VLNVFP4PP4Encoder4GPU`, `Qwen3VLNVFP4TP4Encoder`, `Qwen3VLFP8Encoder4GPU`, `Qwen3VLSingleGPUEncoder`
  - `RealitaLiveConfig`, `RealitaLiveDriver`, `run_realita_live`, `launch_realita_live_with_web`
  - `RealitaSingleGPUConfig`, `RealitaSingleGPURunner`
  - `ActionScenePlanner`, `MobilityProfile`, `ActionTier`, `SceneTier`, `VocalTier`
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "UnifiedRealitaSM120Engine": (".core.unified_engine", "UnifiedRealitaSM120Engine"),
    "UnifiedSM120KVCache": (".core.unified_engine", "UnifiedSM120KVCache"),
    "RealitaParallelVAE": (".core.vae_parallel", "RealitaParallelVAE"),
    "RealitaFP8VAE4GPU": (".core.vae_parallel", "RealitaFP8VAE4GPU"),
    "LiveAVDecoder": (".core.vae_parallel", "LiveAVDecoder"),
    "Qwen3VLBF16FallbackEncoder": (".core.qwen_encoder", "Qwen3VLBF16FallbackEncoder"),
    "Qwen3VLNVFP4PP4Encoder4GPU": (".core.qwen_encoder", "Qwen3VLNVFP4PP4Encoder4GPU"),
    "Qwen3VLNVFP4TP4Encoder": (".core.qwen_encoder", "Qwen3VLNVFP4TP4Encoder"),
    "Qwen3VLNVFP4Encoder4GPU": (".core.qwen_encoder", "Qwen3VLNVFP4Encoder4GPU"),
    "Qwen3VLFP8Encoder4GPU": (".core.qwen_encoder", "Qwen3VLFP8Encoder4GPU"),
    "Qwen3VLSingleGPUEncoder": (".core.qwen_encoder", "Qwen3VLSingleGPUEncoder"),
    "create_realita_qwen_encoder": (".core.qwen_encoder", "create_realita_qwen_encoder"),
    "export_realita_single_fp4": (".core.quantize", "export_realita_single_fp4"),
    "is_realita_single_fp4": (".core.nvfp4_ops", "is_realita_single_fp4"),
    "RealitaLiveConfig": (".live.driver", "RealitaLiveConfig"),
    "RealitaLiveDriver": (".live.driver", "RealitaLiveDriver"),
    "run_realita_live": (".live.driver", "run_realita_live"),
    "launch_realita_live_with_web": (".live.driver", "launch_realita_live_with_web"),
    "RealitaSingleGPUConfig": (".single_gpu.runner", "RealitaSingleGPUConfig"),
    "RealitaSingleGPURunner": (".single_gpu.runner", "RealitaSingleGPURunner"),
    "ActionScenePlanner": (".live.mobility_planner", "ActionScenePlanner"),
    "MobilityProfile": (".live.mobility_planner", "MobilityProfile"),
    "ActionTier": (".live.mobility_planner", "ActionTier"),
    "SceneTier": (".live.mobility_planner", "SceneTier"),
    "VocalTier": (".live.mobility_planner", "VocalTier"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
