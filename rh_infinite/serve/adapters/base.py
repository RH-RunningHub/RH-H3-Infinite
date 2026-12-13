"""Abstract EngineAdapter interface for the Unified Decoupled Model Server (`rh_infinite/serve/adapters/base.py`).

Every resident engine backend (`H3EngineAdapter` for RH-H3 Infinite, `RealitaEngineAdapter` for
SenseNova-Realita SM120) implements this contract so `rh_infinite/serve/daemon.py` can serve
both engines across `8 / 4 / 1` GPU topologies over the identical `/v1/*` HTTP + `/dev/shm` IPC
+ `HandleStore` + `CooperativeLease` protocol.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from ..handle_store import HandleStore
from ..lease import LeaseManager
from ..protocol import (
    PrefixEncodeRequest,
    PrefixEncodeResponse,
    ShmArrayRef,
    WindowGenerateRequest,
    WindowGenerateResponse,
)

ShmWriter = Callable[[np.ndarray], ShmArrayRef]
AbortCheckFn = Callable[[int], bool]


class EngineAdapter(ABC):
    """Unified resident-engine adapter contract for `rh_infinite.serve.daemon`."""

    engine_name: str = "base"

    def __init__(self, *, n_gpus: int = 8, qwen_max_len: int = 6144) -> None:
        self.n_gpus = int(n_gpus)
        self.qwen_max_len = int(qwen_max_len)
        self.ready: bool = False
        self.load_seconds: float = 0.0

    @property
    @abstractmethod
    def topology(self) -> str:
        """Human-readable active hardware topology badge (e.g. '8gpu_tp4_cp2', '4gpu_tp4_cp1', '1gpu_hybrid')."""

    def capabilities(self) -> dict[str, Any]:
        """Return engine capabilities advertised via `GET /v1/health`."""
        return {
            "engine": self.engine_name,
            "n_gpus": self.n_gpus,
            "topology": self.topology,
            "supports_9plus3": False,
            "supports_live_streaming": True,
            "supports_two_pass": False,
            "modes": ["ref2va"],
        }

    def active_canvases(self) -> list[str]:
        return []

    def cached_prefixes(self) -> int:
        return 0

    @abstractmethod
    def load_models(self) -> None:
        """Load resident weights once on the dedicated CUDA OS thread."""

    @abstractmethod
    def encode_prefix(self, req: PrefixEncodeRequest) -> PrefixEncodeResponse:
        """Encode or fetch a cached multimodal reference prefix."""

    @abstractmethod
    def generate_window(
        self,
        req: WindowGenerateRequest,
        *,
        handles: HandleStore,
        lease: LeaseManager,
        write_rgb_shm: ShmWriter,
        write_wav_shm: ShmWriter,
        abort_check: AbortCheckFn | None = None,
    ) -> WindowGenerateResponse:
        """Run one window/chunk generation + VAE decode, writing RGB/WAV into zero-copy `/dev/shm`."""

    def shutdown(self) -> None:
        """Release adapter resources on server shutdown."""
        self.ready = False
