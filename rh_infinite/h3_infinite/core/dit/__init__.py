"""Active H3 DiT native CUDA, NVFP4, INT8c, and parallel VAE runtime modules (`rh_infinite.h3_infinite.core.dit`)."""

from __future__ import annotations

__all__ = [
    "CP1DeCoAttention",
    "DistributedBlock",
    "NVFP4CanvasStack",
    "Native",
    "ResidentBlock",
    "ResidentDiT",
    "load_weights",
    "shard_weights",
    "subset",
    "unpack",
]


def __getattr__(name: str):
    if name in ("DistributedBlock", "load_weights", "shard_weights"):
        from . import distributed_block as _m

        return getattr(_m, name)
    if name in ("unpack", "subset"):
        from . import tensor_utils as _m

        return getattr(_m, name)
    if name == "Native":
        from .native_h3 import Native

        return Native
    if name in ("ResidentBlock", "ResidentDiT"):
        from . import resident_dit as _m

        return getattr(_m, name)
    if name == "NVFP4CanvasStack":
        from .live_engine_helpers import NVFP4CanvasStack

        return NVFP4CanvasStack
    if name == "CP1DeCoAttention":
        from .cp1_deco_attn import CP1DeCoAttention

        return CP1DeCoAttention
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
