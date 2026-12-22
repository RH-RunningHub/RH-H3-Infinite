"""Immutable Latent Handle Store (`rh_infinite/serve/handle_store.py`).

Stores compact per-window continuation state in host CPU RAM (~17 MB per 768p H3 window, or
lightweight KV/carry metadata for SenseNova-Realita sessions):
  - `history_video_dit`  : (1, 24, 7, lh, lw) float32 (~1.3 MB)
  - `history_video_pub`  : (1, 24, 7, lh, lw) float32 (~1.3 MB)
  - `history_audio_raw`  : (2, 32, AT) float32        (~0.04 MB)
  - `vae_tail_rgb`       : (5, H, W, 3) float32       (~15 MB)
  - `ref_stats`          : optional spectral cov anchor dict
  - `extra_state`        : optional adapter-specific continuation metadata (e.g. Realita KV cursor)

Because handles are immutable, both Live Studio (linear chain, releasing old handles every
window -> O(1) RAM) AND Cinema Engine (tree branching for Best-of-2 Hero Shots & O(1) 4s
single-shot reroll) work identically with zero hidden mutable state.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only minimal environments
    torch = None  # type: ignore[assignment]


def _detach_cpu(obj: Any) -> Any:
    if obj is None:
        return None
    if torch is not None and torch.is_tensor(obj):
        return obj.detach().cpu().contiguous()
    if isinstance(obj, np.ndarray):
        return np.array(obj, copy=True)
    return obj


def _tensor_nbytes(obj: Any) -> int:
    if obj is None:
        return 0
    if torch is not None and torch.is_tensor(obj):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    return 0


@dataclass(frozen=True)
class WindowHandle:
    handle_id: str
    parent_handle_id: str | None
    owner: str
    width: int
    height: int
    latent_frames: int
    history_video_dit: Any = None
    history_video_pub: Any = None
    history_audio_raw: Any = None
    vae_tail_rgb: np.ndarray | None = None
    ref_stats: dict[str, Any] | None = None
    audio_idle_ref: dict[str, Any] | None = None
    was_speech: bool = True
    was_stunt: bool = False
    deflicker_state: dict[str, Any] | None = None
    extra_state: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)

    def estimated_bytes(self) -> int:
        n = (
            _tensor_nbytes(self.history_video_dit)
            + _tensor_nbytes(self.history_video_pub)
            + _tensor_nbytes(self.history_audio_raw)
        )
        if self.vae_tail_rgb is not None:
            n += int(self.vae_tail_rgb.nbytes)
        return n


class HandleStore:
    """Thread-safe LRU-bounded immutable handle registry."""

    def __init__(self, *, max_handles: int = 256) -> None:
        self._lock = threading.Lock()
        self._max_handles = max(8, int(max_handles))
        self._handles: OrderedDict[str, WindowHandle] = OrderedDict()

    def put(
        self,
        *,
        owner: str,
        parent_handle_id: str | None,
        width: int,
        height: int,
        latent_frames: int,
        history_video_dit: Any = None,
        history_video_pub: Any = None,
        history_audio_raw: Any = None,
        vae_tail_rgb: np.ndarray | None = None,
        ref_stats: dict[str, Any] | None = None,
        audio_idle_ref: dict[str, Any] | None = None,
        was_speech: bool = True,
        was_stunt: bool = False,
        deflicker_state: dict[str, Any] | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> WindowHandle:
        hid = f"h_{uuid.uuid4().hex[:14]}"
        handle = WindowHandle(
            handle_id=hid,
            parent_handle_id=parent_handle_id,
            owner=owner,
            width=int(width),
            height=int(height),
            latent_frames=int(latent_frames),
            history_video_dit=_detach_cpu(history_video_dit),
            history_video_pub=_detach_cpu(history_video_pub),
            history_audio_raw=_detach_cpu(history_audio_raw),
            vae_tail_rgb=np.array(vae_tail_rgb, copy=True) if vae_tail_rgb is not None else None,
            ref_stats=ref_stats,
            audio_idle_ref=audio_idle_ref,
            was_speech=bool(was_speech),
            was_stunt=bool(was_stunt),
            deflicker_state=deflicker_state,
            extra_state=dict(extra_state) if extra_state is not None else None,
        )
        with self._lock:
            self._handles[hid] = handle
            while len(self._handles) > self._max_handles:
                self._handles.popitem(last=False)
        return handle

    def get(self, handle_id: str) -> WindowHandle | None:
        with self._lock:
            h = self._handles.get(handle_id)
            if h is not None:
                self._handles.move_to_end(handle_id)
            return h

    def release(self, handle_ids: list[str]) -> int:
        removed = 0
        with self._lock:
            for hid in handle_ids:
                if self._handles.pop(hid, None) is not None:
                    removed += 1
        return removed

    def release_owner(self, owner: str) -> int:
        removed = 0
        with self._lock:
            kill = [hid for hid, h in self._handles.items() if h.owner == owner]
            for hid in kill:
                self._handles.pop(hid, None)
                removed += 1
        return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_b = sum(h.estimated_bytes() for h in self._handles.values())
            return {
                "count": len(self._handles),
                "ram_mb": round(total_b / (1024 * 1024), 2),
                "max_handles": self._max_handles,
            }
