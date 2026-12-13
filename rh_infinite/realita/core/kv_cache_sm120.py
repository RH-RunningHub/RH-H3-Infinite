"""SM120 Per-Rank Stacked-Layer KVCache & 2-Graph 1-Pass DecoAsym FP8 Attention."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import fused_ops
from .compat import require_sensenova_realita
from .deco_asym_kv import DecoAsymWorkspace


class SM120KVCache:
    def __init__(
        self,
        *,
        num_blocks: int,
        plan: Any,
        devs: tuple[int, ...],
        heads_local: int,
        attn_backend: str = "sdpa",
        max_kv: int = 24576,
        max_sq: int = 6144,
    ):
        assert attn_backend in ("sdpa", "deco_fp8"), f"Unknown attn_backend={attn_backend}"
        self.num_blocks = int(num_blocks)
        self.plan = plan
        self.devs = tuple(int(d) for d in devs)
        self.tp_size = len(self.devs)
        self.heads_local = int(heads_local)
        self.attn_backend = attn_backend
        self.max_kv = int(max_kv)
        self.max_sq = int(max_sq)

        self._buffers: list[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]] = [
            {} for _ in range(self.tp_size)
        ]
        self._prefix_keys: tuple[tuple[str, int], ...] = ()
        self._entry_key: tuple[str, int] | None = None
        self._persist: bool = False
        self._chunk_index: int | None = None

        self._prefix_sig: Any = None
        self._prefix_len: int = 0
        self._recompute_basis: bool = True
        self._k_work: list[torch.Tensor] = []
        self._v_work: list[torch.Tensor] = []
        self._deco_ws: list[DecoAsymWorkspace | None] = [None] * self.tp_size

        for t, dev in enumerate(self.devs):
            with torch.cuda.device(dev):
                self._k_work.append(
                    torch.empty((self.num_blocks, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev)
                )
                self._v_work.append(
                    torch.empty((self.num_blocks, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev)
                )
                if self.attn_backend == "deco_fp8":
                    self._deco_ws[t] = DecoAsymWorkspace(
                        torch.device(f"cuda:{dev}"),
                        H=self.heads_local,
                        max_sq=self.max_sq,
                        max_skv=self.max_kv,
                        num_layers=self.num_blocks,
                        use_cuda_graph=True,
                    )

    def prepare(
        self,
        entry_key: tuple[str, int],
        prefix_keys: tuple[tuple[str, int], ...],
        *,
        persist: bool,
    ) -> None:
        is_prompt = entry_key[0] == "prompt"
        if persist and is_prompt:
            for t in range(self.tp_size):
                for k in tuple(self._buffers[t]):
                    if k[0] == "prompt":
                        del self._buffers[t][k]
            self._prefix_sig = None
        self._prefix_keys = tuple(prefix_keys)
        self._entry_key = entry_key
        self._persist = bool(persist)

    def begin_condition(self) -> None:
        self._chunk_index = None

    def begin_chunk(self, chunk_index: int) -> None:
        self._chunk_index = int(chunk_index)

    def finalize_condition(self) -> None:
        pass

    def prefix_cache_is_valid(self) -> bool:
        return bool(self._prefix_keys) and self._prefix_sig == (self._prefix_keys, self._chunk_index)

    def prefix_position_ids(self, current_chunk_index: int) -> torch.Tensor:
        return self.plan.prefix_position_ids(self._prefix_keys, current_chunk_index)

    def condition_prefix_position_ids(self) -> torch.Tensor:
        positions = [self.plan.entry_position_ids(key) for key in self._prefix_keys]
        return torch.cat(positions) if positions else self.plan.global_position_ids.new_empty((0, 3))

    def finish_chunk(self, chunk_index: int) -> None:
        audio_chunk_key = require_sensenova_realita("streaming").audio_chunk_key

        next_chunk = chunk_index + 1
        if next_chunk >= self.plan.num_chunks:
            return
        keep_full = set(self.plan.cached_history_indices(next_chunk))
        keep_audio = set(self.plan.recent_audio_indices(next_chunk))
        for t in range(self.tp_size):
            buf = self._buffers[t]
            for k in tuple(buf):
                kind, idx = k
                if kind == "chunk" and idx not in keep_full:
                    if idx in keep_audio:
                        aslice = self.plan.chunk_audio_row_slice(idx)
                        k_old, v_old = buf.pop(k)
                        buf[audio_chunk_key(idx)] = (
                            k_old[:, aslice].contiguous(),
                            v_old[:, aslice].contiguous(),
                        )
                    else:
                        del buf[k]
                elif kind == "audio_chunk" and idx not in keep_audio:
                    del buf[k]
        self._prefix_sig = None

    def prepare_prefix_cache_if_needed(
        self,
        cos_prefix_by_rank: list[torch.Tensor],
        sin_prefix_by_rank: list[torch.Tensor],
        streams: list[torch.cuda.Stream],
        Sq: int,
    ) -> None:
        sig = (self._prefix_keys, self._chunk_index)
        if not self._prefix_keys:
            self._prefix_sig = sig
            self._prefix_len = 0
            self._recompute_basis = True
            return
        if self._prefix_sig == sig:
            self._recompute_basis = False
            return

        S_pref = sum(int(self._buffers[0][k][0].shape[1]) for k in self._prefix_keys)
        assert S_pref + Sq <= self.max_kv, f"Prefix {S_pref} + Sq {Sq} exceeds max_kv={self.max_kv}"
        self._prefix_len = S_pref
        self._recompute_basis = True

        for t, dev in enumerate(self.devs):
            st = streams[t]
            with torch.cuda.device(dev), torch.cuda.stream(st):
                kw = self._k_work[t]
                vw = self._v_work[t]
                buf = self._buffers[t]
                off = 0
                for k in self._prefix_keys:
                    kp, vp = buf[k]
                    L = int(kp.shape[1])
                    kw[:, off : off + L].copy_(kp)
                    vw[:, off : off + L].copy_(vp)
                    off += L
                fused_ops.rope_k_layers_nhd(
                    dev, kw, cos_prefix_by_rank[t], sin_prefix_by_rank[t], kw,
                    self.num_blocks, self.max_kv, S_pref, self.heads_local, st.cuda_stream,
                )

        self._prefix_sig = sig

    def ensure_persist_buffers(self, Sq: int) -> None:
        if not self._persist:
            return
        assert self._entry_key is not None
        for t, dev in enumerate(self.devs):
            with torch.cuda.device(dev):
                self._buffers[t][self._entry_key] = (
                    torch.empty((self.num_blocks, Sq, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    torch.empty((self.num_blocks, Sq, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                )

    def attend_layer(
        self,
        t: int,
        layer: int,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        k_pre: torch.Tensor | None,
        v_curr: torch.Tensor,
        out_flat: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> None:
        dev = self.devs[t]
        Sq = int(q_rot.shape[1])
        S_pref = self._prefix_len
        S_tot = S_pref + Sq

        with torch.cuda.device(dev), torch.cuda.stream(stream):
            if self._persist:
                assert self._entry_key is not None and k_pre is not None
                kb, vb = self._buffers[t][self._entry_key]
                kb[layer].copy_(k_pre[0])
                vb[layer].copy_(v_curr[0])

            kw_l = self._k_work[t][layer]
            vw_l = self._v_work[t][layer]

            if self.attn_backend == "deco_fp8" and Sq >= 128 and S_tot >= 128:
                ws = self._deco_ws[t]
                assert ws is not None
                ws.run_kv_step(
                    layer=layer,
                    q_rot=q_rot,
                    k_rot=k_rot,
                    v_curr=v_curr,
                    kw_layer=kw_l,
                    vw_layer=vw_l,
                    S_pref=S_pref,
                    out=out_flat.view(1, Sq, self.heads_local, 128),
                    recompute_basis=self._recompute_basis,
                    stream=stream,
                )
            else:
                kw_l[S_pref:S_tot].copy_(k_rot[0])
                vw_l[S_pref:S_tot].copy_(v_curr[0])
                q_bhsd = q_rot.transpose(1, 2)
                k_bhsd = kw_l[:S_tot].unsqueeze(0).transpose(1, 2)
                v_bhsd = vw_l[:S_tot].unsqueeze(0).transpose(1, 2)
                attn_out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd)
                out_flat.copy_(attn_out.transpose(1, 2).reshape(Sq, self.heads_local * 128))

    def clear(self) -> None:
        for t in range(self.tp_size):
            self._buffers[t].clear()
            if self._deco_ws[t] is not None:
                self._deco_ws[t].clear_graphs()
        self._prefix_sig = None
        self._prefix_len = 0
        self._recompute_basis = True


ShardedRealitaKVCache = SM120KVCache
