"""Zero-Recompile Dynamic Canvas Manager (`rh_infinite/serve/dynamic_canvas.py`).

Caches active `NVFP4CanvasStack` + `OmniRefSlotSetup` workspaces keyed by exact layout signature
`(width, height, T, n_text, ncv, nca, vis_shapes, aud_shapes, use_sparse)` while sharing ONE
resident `NVFP4WeightStore` (supporting both 8-GPU `TP4xCP2` and 4-GPU `TP4xCP1` topologies).

  - Live Studio steady state uses 2 slots (`speech: nca=320`, `silent: nca=0`) -> `max_cached_stacks=2`
    keeps BOTH CUDA Graphs permanently hot (0ms switch overhead -> preserves `RTF < 1.0`).
  - Cinema mode switches arbitrarily across 0-Ref / 2-Ref / 9+3 / variable T (`17..37`) / aspect
    ratios -> cleanly calls `end_request()` on LRU eviction before building a new workspace ->
    zero OOM, zero CUDA/Triton recompile, zero weight reload.
"""

from __future__ import annotations

import gc
import inspect
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .omni_ref_setup import OmniRefSlotSetup


@dataclass
class CachedCanvasEntry:
    key: str
    setup: OmniRefSlotSetup
    stack: Any
    use_sparse: bool


class DynamicCanvasManager:
    """LRU manager of zero-recompile `NVFP4CanvasStack` workspaces sharing ONE resident `NVFP4WeightStore`."""

    def __init__(
        self,
        *,
        dit: Any,
        wstore: Any,
        n_gpus: int = 8,
        max_cached_stacks: int = 3,
        sparse_dense_layers: set[int] | None = None,
        sparse_win_frames: int = 4,
        sparse_halo_frames: int = 4,
        sparse_anchor_frames: int = 1,
        sparse_sink_video_stride: int = 2,
    ) -> None:
        self.dit = dit
        self.wstore = wstore
        self.n_gpus = int(n_gpus)
        self.max_cached_stacks = max(1, int(max_cached_stacks))
        self.sparse_dense_layers = set(sparse_dense_layers if sparse_dense_layers is not None else {0, 49})
        self.sparse_win_frames = int(sparse_win_frames)
        self.sparse_halo_frames = int(sparse_halo_frames)
        self.sparse_anchor_frames = int(sparse_anchor_frames)
        self.sparse_sink_video_stride = int(sparse_sink_video_stride)
        self._cache: OrderedDict[tuple[Any, ...], CachedCanvasEntry] = OrderedDict()

    @staticmethod
    def resolve_sparse(sparse_mode: str, width: int, height: int) -> bool:
        m = str(sparse_mode).strip().lower()
        if m == "on":
            return True
        if m == "off":
            return False
        return (int(width) * int(height)) >= 900_000

    def _evict_oldest(self) -> None:
        if not self._cache:
            return
        try:
            import torch

            if torch.cuda.is_available():
                for d in range(min(self.n_gpus, torch.cuda.device_count())):
                    torch.cuda.synchronize(d)
        except Exception:
            pass
        _, entry = self._cache.popitem(last=False)
        entry.stack.end_request()
        del entry
        gc.collect()
        # Intentionally do NOT call `torch.cuda.empty_cache()` after boot-time CUDAGraphs
        # (`QwenTP` + `DecodeGraph`) are captured so allocator keeps mapped pools valid.

    def clear_all(self) -> None:
        while self._cache:
            self._evict_oldest()

    def evict_stack(self, stack: Any) -> bool:
        """Evict a specific stack (e.g., if initial forward OOMs) so failed canvases never leak VRAM."""
        for sig, entry in list(self._cache.items()):
            if entry.stack is stack:
                try:
                    import torch

                    if torch.cuda.is_available():
                        for d in range(min(self.n_gpus, torch.cuda.device_count())):
                            torch.cuda.synchronize(d)
                except Exception:
                    pass
                self._cache.pop(sig, None)
                try:
                    entry.stack.end_request()
                except Exception:
                    pass
                del entry
                gc.collect()
                return True
        return False

    def acquire(
        self,
        *,
        text_token_tags: Any,
        prompt_embeds: Any,
        references: list[Any],
        condition_latents: list[Any],
        audio_condition_latents: list[Any],
        width: int,
        height: int,
        latent_frames: int,
        uses_audio_ref: bool,
        sparse_mode: str = "auto",
        max_resident: int | None = None,
        use_cuda_graphs: bool = True,
    ) -> tuple[OmniRefSlotSetup, Any, bool]:
        """Return `(setup, stack, cache_hit)` for the requested shape & ref layout."""
        from rh_infinite.h3_infinite.core.dit.live_engine_helpers import NVFP4CanvasStack

        use_sparse = self.resolve_sparse(sparse_mode, width, height)
        use_cg = bool(use_cuda_graphs)
        base_fast_sig = OmniRefSlotSetup.compute_layout_signature(
            text_token_tags=text_token_tags,
            condition_latents=condition_latents,
            audio_condition_latents=audio_condition_latents,
            width=width,
            height=height,
            latent_frames=latent_frames,
            uses_audio_ref=uses_audio_ref,
            references=references,
        )
        # Guard CP2 Sparse Attention against heavy 9+3 reference prefixes crowding/overflowing Half-0!
        if use_sparse and self.n_gpus >= 8:
            # Fast conservative check before constructing OmniRefSlotSetup
            _, _, t_val, n_text_f, ncv_f, nca_f, _, _, _, _ = base_fast_sig
            rpf_f = (int(height) // 32) * (int(width) // 32)
            at_f = int(round((((t_val - 2) // 5) * 17 + 5) / 24.0 * 40.0))
            vstart_est = n_text_f + ncv_f + nca_f + 2 * at_f
            seq_est = vstart_est + t_val * rpf_f
            t0_tiles = (((seq_est + 1) // 2) + 127) // 128
            sink_tiles = (vstart_est + 127) // 128
            anc_tiles = max(2, self.sparse_anchor_frames * max(1, (rpf_f + 127) // 128))
            if sink_tiles + anc_tiles > t0_tiles - 4:
                use_sparse = False

        fast_sig = (*base_fast_sig, use_sparse, use_cg)
        existing = self._cache.get(fast_sig)
        if existing is not None:
            self._cache.move_to_end(fast_sig)
            existing.setup.update_in_place(
                prompt_embeds=prompt_embeds,
                condition_latents=condition_latents,
                audio_condition_latents=audio_condition_latents if uses_audio_ref else None,
            )
            return existing.setup, existing.stack, True

        setup = OmniRefSlotSetup(
            text_token_tags=text_token_tags,
            prompt_embeds=prompt_embeds,
            references=references,
            condition_latents=condition_latents,
            audio_condition_latents=audio_condition_latents,
            width=width,
            height=height,
            latent_frames=latent_frames,
            uses_audio_ref=uses_audio_ref,
        )
        # Exact post-layout guard: ensure CP2 Sparse never truncates reference sink tokens across Half-0/Half-1
        if use_sparse and self.n_gpus >= 8:
            vstart_exact = int(setup.meta["video_indices"][setup.ncv].item())
            t0_tiles = (((setup.seq_len + 1) // 2) + 127) // 128
            sink_tiles = (vstart_exact + 127) // 128
            anc_tiles = max(2, self.sparse_anchor_frames * max(1, (setup.rpf + 127) // 128))
            if sink_tiles + anc_tiles > t0_tiles - 4:
                use_sparse = False

        sig = (*setup.layout_signature(), use_sparse, use_cg)
        existing = self._cache.get(sig)
        if existing is not None:
            self._cache.move_to_end(sig)
            existing.setup.update_in_place(
                prompt_embeds=prompt_embeds,
                condition_latents=condition_latents,
                audio_condition_latents=audio_condition_latents if uses_audio_ref else None,
            )
            return existing.setup, existing.stack, True

        eff_max = self.max_cached_stacks if max_resident is None else max(1, int(max_resident))
        # Guard OOM on heavy DENSE canvases (Cinema 1344x768) while allowing Live's lightweight
        # CP2-sparse canvases to stay co-resident:
        #   - Compact 640-class sparse (S<=26k, ncv<=1024): allow up to 4 slots (Base T27/T22_a0 + Ref2 T27/T22_a0)
        #   - Larger 768x1344 sparse (S~40k): cap at 3 slots (Speech + Idle + onset)
        #   - Heavy dense (S>36k) or S>52k or ncv>1600: keep_limit=0 (single active stack)
        is_compact_sparse = use_sparse and setup.seq_len <= 26000 and setup.ncv <= 1024
        if not is_compact_sparse and eff_max > 3:
            eff_max = 3
        is_heavy = (
            (not use_sparse and setup.seq_len > 36000)
            or setup.seq_len > 52000
            or setup.ncv > 1600
            or eff_max <= 1
        )
        keep_limit = 0 if is_heavy else (eff_max - 1)
        while len(self._cache) > keep_limit:
            self._evict_oldest()

        stack_kwargs: dict[str, Any] = {
            "use_sparse_attn": use_sparse,
            "sparse_dense_layers": self.sparse_dense_layers,
            "sparse_win_frames": self.sparse_win_frames,
            "sparse_halo_frames": self.sparse_halo_frames,
            "sparse_anchor_frames": self.sparse_anchor_frames,
            "sparse_sink_video_stride": self.sparse_sink_video_stride,
            "use_cuda_graphs": use_cg,
        }
        try:
            params = inspect.signature(NVFP4CanvasStack.__init__).parameters
            if "n_gpus" in params:
                stack_kwargs["n_gpus"] = self.n_gpus
        except Exception:
            pass

        stack = NVFP4CanvasStack(self.dit, self.wstore, setup, **stack_kwargs)
        key_str = f"{width}x{height}_T{latent_frames}_txt{setup.n_text}_v{setup.ncv}_a{setup.nca}_{'sp' if use_sparse else 'dn'}"
        self._cache[sig] = CachedCanvasEntry(key=key_str, setup=setup, stack=stack, use_sparse=use_sparse)
        return setup, stack, False

    def active_keys(self) -> list[str]:
        return [e.key for e in self._cache.values()]
