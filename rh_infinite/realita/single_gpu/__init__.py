"""Single-GPU (1x RTX 5090) 1-Pass SenseNova-Realita SM120 Offline Generation (`5s-60s`)."""
from __future__ import annotations

from .runner import RealitaSingleGPUConfig, RealitaSingleGPURunner

__all__ = [
    "RealitaSingleGPUConfig",
    "RealitaSingleGPURunner",
]
