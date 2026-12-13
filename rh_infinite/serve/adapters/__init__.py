"""Engine adapter registry for the Unified Decoupled Model Server (`rh_infinite/serve/adapters`)."""

from __future__ import annotations

from typing import Any

from .base import AbortCheckFn, EngineAdapter, ShmWriter
from .h3_adapter import H3EngineAdapter
from .realita_adapter import RealitaEngineAdapter


def normalize_engine_name(engine: str) -> str:
    key = str(engine or "h3").strip().lower()
    if key in ("h3", "h3_infinite", "rh-h3", "rh_h3", "infinite"):
        return "h3"
    if key in ("realita", "sensenova", "sensenova-realita", "realita_sm120"):
        return "realita"
    raise ValueError(f"Unsupported engine {engine!r}; expected 'h3' or 'realita'")


def create_engine_adapter(
    engine: str,
    *,
    cfg: Any | None = None,
    n_gpus: int = 8,
    **kwargs: Any,
) -> EngineAdapter:
    """Instantiate the requested resident engine adapter (`h3` or `realita`)."""
    norm = normalize_engine_name(engine)
    if norm == "h3":
        return H3EngineAdapter(cfg=cfg, n_gpus=int(n_gpus), **kwargs)
    return RealitaEngineAdapter(cfg=cfg, n_gpus=int(n_gpus), **kwargs)


__all__ = [
    "AbortCheckFn",
    "EngineAdapter",
    "H3EngineAdapter",
    "RealitaEngineAdapter",
    "ShmWriter",
    "create_engine_adapter",
    "normalize_engine_name",
]
