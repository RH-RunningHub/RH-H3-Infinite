"""RH-H3 Infinite Live Broadcast Engine (`rh_infinite/h3_infinite/live`).

Supports all 3 hardware topologies through one clean unified interface:
  - **8-GPU (`TP4xCP2`)**: Production 768p real-time (`RTF < 1.0`, `768x1344` sparse / `768x1024` dense).
  - **4-GPU (`TP4xCP1`)**: Single PCIe Switch GPUs 0–3 (`CP1DeCoAttention`, zero CP2 ring comm,
    4-GPU Rowwise-FP8 PP4 Qwen + 4-GPU Rowwise-FP8 VAE).
  - **1-GPU (`buffered_streaming`)**: Honest single-GPU 24–32 GiB buffered streaming wrapping
    `SingleGPUHybridExp4c` + `H3TwoPassEngine` (explicitly marked `realtime_capable=False`).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "H3DirectLiveEngine",
    "H3LiveDriver",
    "HardwareTopology",
    "resolve_topology",
    "run_live_driver",
]


def __getattr__(name: str) -> Any:
    if name in ("H3DirectLiveEngine", "HardwareTopology", "resolve_topology"):
        from . import topologies

        return getattr(topologies, name)
    if name in ("H3LiveDriver", "run_live_driver"):
        from . import driver

        return getattr(driver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
