"""8x RTX 5090 TP4 x CP2 SM120 Causal Transformer for SenseNova-Realita.

Architecture matched to dual-PCIe-5.0-switch 8x5090 topology (0..3 PIX | 4..7 PIX | cross SYS):
  - Switch 0 (GPUs 0,1,2,3) = CP0: runs TP4 100% PIX linear + fused block ops on M0 = M // 2
  - Switch 1 (GPUs 4,5,6,7) = CP1: runs TP4 100% PIX linear + fused block ops on M1 = M - M0
  - Both switches launch simultaneously via `gather_dual` / `row_project_dual`
  - Overlapped CP2 Ring Attention across 0<->4, 1<->5, 2<->6, 3<->7 with `DecoAsymWorkspace`
    and fused Triton `merge_lse_bf16`.
"""
from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fused_ops
from .adaln_cache import RealitaAdaLNCache
from .compat import require_sensenova_realita, resolve_realita_transformer_dir
from .deco_asym_kv import DecoAsymWorkspace
from .nvfp4_ops import (
    RealitaNVFP4WeightStore,
    RealitaTPPipeline,
    _check,
    _lib,
    gather_dual,
    row_project_dual,
)
from .transformer_sm120 import _import_minimax_h3_blocks

_PEER_COPY = None


def _load_peer_copy():
    global _PEER_COPY
    if _PEER_COPY is not None:
        return _PEER_COPY
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            fn = lib.cudaMemcpyPeerAsync
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_size_t, ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            _PEER_COPY = fn
            return fn
        except OSError:
            continue
    raise RuntimeError("Could not load cudaMemcpyPeerAsync from libcudart.so")


def _peer_copy_async(
    dst: torch.Tensor, dst_dev: int, src: torch.Tensor, src_dev: int, nbytes: int, stream: torch.cuda.Stream
) -> None:
    rc = _load_peer_copy()(dst.data_ptr(), dst_dev, src.data_ptr(), src_dev, nbytes, stream.cuda_stream)
    if rc != 0:
        raise RuntimeError(f"cudaMemcpyPeerAsync({src_dev}->{dst_dev}, {nbytes}B) failed: rc={rc}")


class CP2SM120KVCache:
    """Synchronized dual-switch (CP0 + CP1) stacked KV cache with overlapped Ring DecoAsym FP8."""

    def __init__(
        self,
        *,
        num_blocks: int,
        plan: Any,
        sw_devs: tuple[tuple[int, ...], tuple[int, ...]],
        heads_local: int,
        attn_backend: str = "deco_fp8",
        max_kv: int = 24576,
        max_sq_full: int = 6144,
        max_sq_cp: int = 3200,
    ):
        assert attn_backend == "deco_fp8", "CP2SM120KVCache currently uses deco_fp8"
        self.num_blocks = int(num_blocks)
        self.plan = plan
        self.sw_devs = sw_devs
        self.tp_size = len(sw_devs[0])
        self.heads_local = int(heads_local)
        self.attn_backend = attn_backend
        self.max_kv = int(max_kv)
        self.max_sq_full = int(max_sq_full)
        self.max_sq_cp = int(max_sq_cp)

        self._buffers: list[list[dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]]]] = [
            [{} for _ in range(self.tp_size)] for _ in range(2)
        ]
        self._prefix_keys: tuple[tuple[str, int], ...] = ()
        self._entry_key: tuple[str, int] | None = None
        self._persist: bool = False
        self._chunk_index: int | None = None
        self._prefix_sig: Any = None
        self._prefix_len: int = 0
        self._recompute_basis: bool = True

        self._k_work: list[list[torch.Tensor]] = [[], []]
        self._v_work: list[list[torch.Tensor]] = [[], []]
        self.ws_loc: list[list[DecoAsymWorkspace]] = [[], []]
        self.ws_rem: list[list[DecoAsymWorkspace]] = [[], []]
        self.o_loc: list[list[torch.Tensor]] = [[], []]
        self.o_rem: list[list[torch.Tensor]] = [[], []]
        self.rem_k: list[list[torch.Tensor]] = [[], []]
        self.rem_v: list[list[torch.Tensor]] = [[], []]
        self.rem_k_pre: list[list[torch.Tensor]] = [[], []]
        self.kv_copy_streams: list[list[torch.cuda.Stream]] = [[], []]
        self.ev_qkv_ready: list[list[torch.cuda.Event]] = [[], []]
        self.ev_rem_ready: list[list[torch.cuda.Event]] = [[], []]
        self.ev_rem_consumed: list[list[torch.cuda.Event]] = [[], []]
        self.ev_peer_read_done: list[list[torch.cuda.Event]] = [[], []]

        for cp in range(2):
            for _, dev in enumerate(self.sw_devs[cp]):
                with torch.cuda.device(dev):
                    self._k_work[cp].append(
                        torch.empty((self.num_blocks, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev)
                    )
                    self._v_work[cp].append(
                        torch.empty((self.num_blocks, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev)
                    )
                    max_sq_here = self.max_sq_full if cp == 0 else self.max_sq_cp
                    self.ws_loc[cp].append(
                        DecoAsymWorkspace(
                            torch.device(f"cuda:{dev}"), H=self.heads_local,
                            max_sq=max_sq_here, max_skv=self.max_kv, num_layers=self.num_blocks, use_cuda_graph=True,
                        )
                    )
                    self.ws_rem[cp].append(
                        DecoAsymWorkspace(
                            torch.device(f"cuda:{dev}"), H=self.heads_local,
                            max_sq=self.max_sq_cp, max_skv=self.max_sq_cp, num_layers=self.num_blocks, use_cuda_graph=True,
                        )
                    )
                    self.o_loc[cp].append(torch.empty((1, self.max_sq_cp, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                    self.o_rem[cp].append(torch.empty((1, self.max_sq_cp, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                    self.rem_k[cp].append(torch.empty((1, self.max_sq_cp, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                    self.rem_v[cp].append(torch.empty((1, self.max_sq_cp, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                    self.rem_k_pre[cp].append(torch.empty((1, self.max_sq_cp, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                    self.kv_copy_streams[cp].append(torch.cuda.Stream(device=dev))
                    self.ev_qkv_ready[cp].append(torch.cuda.Event())
                    self.ev_rem_ready[cp].append(torch.cuda.Event())
                    self.ev_rem_consumed[cp].append(torch.cuda.Event())
                    self.ev_peer_read_done[cp].append(torch.cuda.Event())

    def prepare(self, entry_key: tuple[str, int], prefix_keys: tuple[tuple[str, int], ...], *, persist: bool) -> None:
        is_prompt = entry_key[0] == "prompt"
        if persist and is_prompt:
            for cp in range(2):
                for t in range(self.tp_size):
                    for k in tuple(self._buffers[cp][t]):
                        if k[0] == "prompt":
                            del self._buffers[cp][t][k]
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

    def prefix_cache_is_valid(self, both_switches: bool = True) -> bool:
        return bool(self._prefix_keys) and self._prefix_sig == (self._prefix_keys, self._chunk_index, both_switches)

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
        for cp in range(2):
            for t in range(self.tp_size):
                buf = self._buffers[cp][t]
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

    def prepare_prefix_cache(
        self,
        cos_p_by_sw: list[list[torch.Tensor]],
        sin_p_by_sw: list[list[torch.Tensor]],
        streams_by_sw: list[list[torch.cuda.Stream]],
        Sq: int,
        *,
        both_switches: bool,
    ) -> None:
        sig = (self._prefix_keys, self._chunk_index, both_switches)
        if not self._prefix_keys:
            self._prefix_sig = sig
            self._prefix_len = 0
            self._recompute_basis = True
            return
        if self._prefix_sig == sig:
            self._recompute_basis = False
            return

        S_pref = sum(int(self._buffers[0][0][k][0].shape[1]) for k in self._prefix_keys)
        assert S_pref + Sq <= self.max_kv, f"Prefix {S_pref} + Sq {Sq} exceeds max_kv={self.max_kv}"
        self._prefix_len = S_pref
        self._recompute_basis = True

        cps = (0, 1) if both_switches else (0,)
        for cp in cps:
            for t, dev in enumerate(self.sw_devs[cp]):
                st = streams_by_sw[cp][t]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    kw = self._k_work[cp][t]
                    vw = self._v_work[cp][t]
                    buf = self._buffers[cp][t]
                    off = 0
                    for k in self._prefix_keys:
                        kp, vp = buf[k]
                        L = int(kp.shape[1])
                        kw[:, off : off + L].copy_(kp)
                        vw[:, off : off + L].copy_(vp)
                        off += L
                    fused_ops.rope_k_layers_nhd(
                        dev, kw, cos_p_by_sw[cp][t], sin_p_by_sw[cp][t], kw,
                        self.num_blocks, self.max_kv, S_pref, self.heads_local, st.cuda_stream,
                    )
        self._prefix_sig = sig

    def ensure_persist_buffers(self, M_full: int, *, both_switches: bool) -> None:
        if not self._persist:
            return
        assert self._entry_key is not None
        cps = (0, 1) if both_switches else (0,)
        for cp in cps:
            for t, dev in enumerate(self.sw_devs[cp]):
                with torch.cuda.device(dev):
                    self._buffers[cp][t][self._entry_key] = (
                        torch.empty((self.num_blocks, M_full, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        torch.empty((self.num_blocks, M_full, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    )

    def broadcast_condition_entry_to_cp1(self, streams_cp0: list[torch.cuda.Stream]) -> None:
        if not self._persist or self._entry_key is None:
            return
        key = self._entry_key
        for t in range(self.tp_size):
            streams_cp0[t].synchronize()
            dev0 = self.sw_devs[0][t]
            dev1 = self.sw_devs[1][t]
            k0, v0 = self._buffers[0][t][key]
            with torch.cuda.device(dev1):
                k1 = torch.empty_like(k0, device=dev1)
                v1 = torch.empty_like(v0, device=dev1)
                nbytes = k0.numel() * k0.element_size()
                st = self.kv_copy_streams[1][t]
                _peer_copy_async(k1, dev1, k0, dev0, nbytes, st)
                _peer_copy_async(v1, dev1, v0, dev0, nbytes, st)
                self._buffers[1][t][key] = (k1, v1)
        for t in range(self.tp_size):
            self.kv_copy_streams[1][t].synchronize()

    def attend_condition_layer(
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
        dev = self.sw_devs[0][t]
        Sq = int(q_rot.shape[1])
        S_pref = self._prefix_len
        S_tot = S_pref + Sq
        with torch.cuda.device(dev), torch.cuda.stream(stream):
            if self._persist:
                assert self._entry_key is not None and k_pre is not None
                kb, vb = self._buffers[0][t][self._entry_key]
                kb[layer].copy_(k_pre[0])
                vb[layer].copy_(v_curr[0])
            kw_l = self._k_work[0][t][layer]
            vw_l = self._v_work[0][t][layer]
            kw_l[S_pref:S_tot].copy_(k_rot[0])
            vw_l[S_pref:S_tot].copy_(v_curr[0])
            q_bhsd = q_rot.transpose(1, 2)
            k_bhsd = kw_l[:S_tot].unsqueeze(0).transpose(1, 2)
            v_bhsd = vw_l[:S_tot].unsqueeze(0).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd)
            out_flat.copy_(attn_out.transpose(1, 2).reshape(Sq, self.heads_local * 128))

    def attend_cp2_layer(
        self,
        layer: int,
        M_cp: tuple[int, int],
        attn_scratch: list[list[dict[str, torch.Tensor]]],
        pipes: tuple[RealitaTPPipeline, RealitaTPPipeline],
    ) -> None:
        S_pref = self._prefix_len
        persist = self._persist
        recompute = self._recompute_basis
        M0, M1 = M_cp
        elem_per_tok_bytes = self.heads_local * 128 * 2

        for cp in range(2):
            for t, dev in enumerate(self.sw_devs[cp]):
                with torch.cuda.device(dev):
                    self.ev_qkv_ready[cp][t].record(pipes[cp].compute_streams[t])

        for cp in range(2):
            peer_cp = 1 - cp
            nbytes_peer = M_cp[peer_cp] * elem_per_tok_bytes
            for t in range(self.tp_size):
                dev = self.sw_devs[cp][t]
                peer_dev = self.sw_devs[peer_cp][t]
                c_st = self.kv_copy_streams[cp][t]
                with torch.cuda.device(dev):
                    c_st.wait_event(self.ev_qkv_ready[peer_cp][t])
                    if layer > 0:
                        c_st.wait_event(self.ev_rem_consumed[cp][t])
                    p_asc = attn_scratch[peer_cp][t]
                    _peer_copy_async(self.rem_k[cp][t], dev, p_asc["k_rot"], peer_dev, nbytes_peer, c_st)
                    _peer_copy_async(self.rem_v[cp][t], dev, p_asc["v"], peer_dev, nbytes_peer, c_st)
                    if persist:
                        _peer_copy_async(self.rem_k_pre[cp][t], dev, p_asc["k_pre"], peer_dev, nbytes_peer, c_st)
                    self.ev_rem_ready[cp][t].record(c_st)
                    self.ev_peer_read_done[peer_cp][t].record(c_st)

        for cp in range(2):
            Mc = M_cp[cp]
            for t, dev in enumerate(self.sw_devs[cp]):
                st = pipes[cp].compute_streams[t]
                asc = attn_scratch[cp][t]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    self.ws_loc[cp][t].run_kv_step(
                        layer=layer,
                        q_rot=asc["q_rot"][:, :Mc],
                        k_rot=asc["k_rot"][:, :Mc],
                        v_curr=asc["v"][:, :Mc],
                        kw_layer=self._k_work[cp][t][layer],
                        vw_layer=self._v_work[cp][t][layer],
                        S_pref=S_pref,
                        out=self.o_loc[cp][t][:, :Mc],
                        recompute_basis=recompute,
                        stream=st,
                    )

        for cp in range(2):
            peer_cp = 1 - cp
            Mc = M_cp[cp]
            Mp = M_cp[peer_cp]
            for t, dev in enumerate(self.sw_devs[cp]):
                st = pipes[cp].compute_streams[t]
                asc = attn_scratch[cp][t]
                out_flat = pipes[cp].bufs[t]["packed_attention"][:Mc]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    st.wait_event(self.ev_rem_ready[cp][t])
                    self.ws_rem[cp][t].run_remote_and_merge(
                        layer=layer,
                        q_rot=asc["q_rot"][:, :Mc],
                        rem_k=self.rem_k[cp][t][:, :Mp],
                        rem_v=self.rem_v[cp][t][:, :Mp],
                        ut_shared=self.ws_loc[cp][t].ut_stage,
                        o_loc=self.o_loc[cp][t][:, :Mc],
                        stats_loc=self.ws_loc[cp][t].stats[:, :Mc],
                        o_rem=self.o_rem[cp][t][:, :Mc],
                        out_merged=out_flat.view(1, Mc, self.heads_local, 128),
                        stream=st,
                    )
                    if persist:
                        assert self._entry_key is not None
                        kb, vb = self._buffers[cp][t][self._entry_key]
                        if cp == 0:
                            kb[layer, :M0].copy_(asc["k_pre"][0, :M0])
                            kb[layer, M0 : M0 + M1].copy_(self.rem_k_pre[0][t][0, :M1])
                            vb[layer, :M0].copy_(asc["v"][0, :M0])
                            vb[layer, M0 : M0 + M1].copy_(self.rem_v[0][t][0, :M1])
                        else:
                            kb[layer, :M0].copy_(self.rem_k_pre[1][t][0, :M0])
                            kb[layer, M0 : M0 + M1].copy_(asc["k_pre"][0, :M1])
                            vb[layer, :M0].copy_(self.rem_v[1][t][0, :M0])
                            vb[layer, M0 : M0 + M1].copy_(asc["v"][0, :M1])
                    self.ev_rem_consumed[cp][t].record(st)

    def clear(self) -> None:
        for cp in range(2):
            for t in range(self.tp_size):
                self._buffers[cp][t].clear()
                self.ws_loc[cp][t].clear_graphs()
                self.ws_rem[cp][t].clear_graphs()
        self._prefix_sig = None
        self._prefix_len = 0
        self._recompute_basis = True


class RealitaSM120CP2Transformer(nn.Module):
    """8x RTX 5090 TP4xCP2 SM120 Causal Transformer drop-in compatible with SenseNovaRealitaPipeline."""

    def __init__(
        self,
        transformer_dir: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7),
        *,
        do_rht: bool = True,
        keep_bf16_layers: set[int] | None = None,
        max_m: int = 6144,
        step_mode: str = "all",
    ):
        super().__init__()
        MiniMaxH3RotaryPosEmbed, MiniMaxH3TokenRefiner, MiniMaxH3TransformerOutput = _import_minimax_h3_blocks()
        self._output_cls = MiniMaxH3TransformerOutput

        assert len(devs) == 8, f"CP2 requires 8 GPUs, got {devs}"
        assert not keep_bf16_layers, "CP2 fast path currently requires all-NVFP4 layers"
        self.tr_dir = Path(transformer_dir) if transformer_dir is not None else resolve_realita_transformer_dir()
        self.devs = tuple(int(d) for d in devs)
        self.sw_devs = (self.devs[:4], self.devs[4:])
        self.tp_size = 4
        self.lead_dev = self.devs[0]
        self.max_m = int(max_m)
        self.max_m_cp = (self.max_m + 1) // 2 + 128

        dev_arr = (ctypes.c_int * 8)(*self.devs)
        _check(_lib().realita_enable_p2p(8, dev_arr), "realita_enable_p2p(8)")

        self.store0 = RealitaNVFP4WeightStore(self.tr_dir, devs=self.sw_devs[0], do_rht=do_rht)
        self.store1 = self.store0.clone_to_devs(self.sw_devs[1])
        self.stores = (self.store0, self.store1)

        self.num_layers = self.store0.num_layers
        self.hidden_size = self.store0.hidden_size
        self.heads_local = self.store0.heads_local
        self.inner_local = self.store0.inner_local
        self.ffn_local = self.store0.ffn_local

        self.pipe0 = RealitaTPPipeline(self.store0, max_m=self.max_m)
        self.pipe1 = RealitaTPPipeline(self.store1, max_m=self.max_m_cp)
        self.pipes = (self.pipe0, self.pipe1)
        self.pipe = self.pipe0

        cfg = json.loads((self.tr_dir / "config.json").read_text())
        self.norm_eps = float(cfg["norm_eps"])
        self.qk_norm_eps = float(cfg["qk_norm_eps"])
        self.final_norm_eps = float(cfg["final_norm_eps"])
        video_patch_dim = int(self.store0.non_block_sd["proj_in.weight"].shape[1])
        audio_dim = int(self.store0.non_block_sd["audio_proj_in.weight"].shape[1])
        text_dim = int(self.store0.non_block_sd["context_embedder.weight"].shape[1])

        self.adaln_cache = RealitaAdaLNCache.build_or_load(self.tr_dir, step_mode=step_mode)
        self.adaln_by_sw = [
            [self.adaln_cache.to_device(d) for d in self.sw_devs[cp]] for cp in range(2)
        ]

        sd = self.store0.non_block_sd
        with torch.cuda.device(self.lead_dev):
            self.proj_in = nn.Linear(video_patch_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.audio_proj_in = nn.Linear(audio_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.context_embedder = nn.Linear(text_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.token_refiner = MiniMaxH3TokenRefiner(
                hidden_size=self.hidden_size,
                num_attention_heads=self.store0.num_heads,
                attention_head_dim=self.store0.head_dim,
                ffn_dim=int(cfg["ffn_dim"]),
                num_layers=int(cfg["num_refiner_layers"]),
                norm_eps=self.norm_eps,
                qk_norm_eps=self.qk_norm_eps,
                final_norm_eps=self.final_norm_eps,
            ).to(device=self.lead_dev, dtype=torch.bfloat16).eval()
            self.rope = MiniMaxH3RotaryPosEmbed(
                rope_freq_dim=int(cfg["rope_freq_dim"]),
                rope_theta=float(cfg["rope_theta"]),
            ).to(device=self.lead_dev)
            self.norm_out_weight = nn.Parameter(
                torch.empty(self.hidden_size, device=self.lead_dev, dtype=torch.bfloat16), requires_grad=False
            )
            self.proj_out = nn.Linear(self.hidden_size, video_patch_dim, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.audio_proj_out = nn.Linear(self.hidden_size, audio_dim, bias=True, device=self.lead_dev, dtype=torch.bfloat16)

            self.proj_in.weight.data.copy_(sd["proj_in.weight"])
            self.proj_in.bias.data.copy_(sd["proj_in.bias"])
            self.audio_proj_in.weight.data.copy_(sd["audio_proj_in.weight"])
            self.audio_proj_in.bias.data.copy_(sd["audio_proj_in.bias"])
            self.context_embedder.weight.data.copy_(sd["context_embedder.weight"])
            self.context_embedder.bias.data.copy_(sd["context_embedder.bias"])
            self.norm_out_weight.data.copy_(sd["norm_out.norm.weight"])
            self.proj_out.weight.data.copy_(sd["proj_out.weight"])
            self.proj_out.bias.data.copy_(sd["proj_out.bias"])
            self.audio_proj_out.weight.data.copy_(sd["audio_proj_out.weight"])
            self.audio_proj_out.bias.data.copy_(sd["audio_proj_out.bias"])
            ref_sd = {k[len("token_refiner."):]: v for k, v in sd.items() if k.startswith("token_refiner.")}
            self.token_refiner.load_state_dict(ref_sd, strict=True)
            self.store0.non_block_sd.clear()

        self.attn_scratch: list[list[dict[str, torch.Tensor]]] = [[], []]
        for cp in range(2):
            m_cap = self.max_m if cp == 0 else self.max_m_cp
            for dev in self.sw_devs[cp]:
                with torch.cuda.device(dev):
                    self.attn_scratch[cp].append({
                        "q_rot": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        "k_rot": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        "k_pre": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        "v": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    })

        self.transformer_blocks = [None] * self.num_layers
        self.stage_timings_ms: dict[str, float] = {}
        self._init_batch_ptrs()

    def _init_batch_ptrs(self) -> None:
        VP8 = ctypes.c_void_p * 8
        I8 = ctypes.c_int * 8
        self._devs8 = I8(*self.devs)
        self._streams8 = VP8(*[self.pipes[cp].compute_streams[t].cuda_stream for cp in range(2) for t in range(4)])
        self._x8 = VP8(*[self.pipes[cp].bufs[t]["x"].data_ptr() for cp in range(2) for t in range(4)])
        self._proj8 = VP8(*[self.pipes[cp].bufs[t]["local_projection"].data_ptr() for cp in range(2) for t in range(4)])
        self._lnorm8 = VP8(*[self.pipes[cp].bufs[t]["local_norm"].data_ptr() for cp in range(2) for t in range(4)])
        self._qkv8 = VP8(*[self.pipes[cp].bufs[t]["qkv"].data_ptr() for cp in range(2) for t in range(4)])
        self._up8 = VP8(*[self.pipes[cp].bufs[t]["up"].data_ptr() for cp in range(2) for t in range(4)])
        self._act8 = VP8(*[self.pipes[cp].bufs[t]["act"].data_ptr() for cp in range(2) for t in range(4)])
        self._qrot8 = VP8(*[self.attn_scratch[cp][t]["q_rot"].data_ptr() for cp in range(2) for t in range(4)])
        self._krot8 = VP8(*[self.attn_scratch[cp][t]["k_rot"].data_ptr() for cp in range(2) for t in range(4)])
        self._kpre8 = VP8(*[self.attn_scratch[cp][t]["k_pre"].data_ptr() for cp in range(2) for t in range(4)])
        self._null8 = VP8(0, 0, 0, 0, 0, 0, 0, 0)
        self._v8 = VP8(*[self.attn_scratch[cp][t]["v"].data_ptr() for cp in range(2) for t in range(4)])
        self._L_ptrs = []
        for li in range(self.num_layers):
            d = {
                "nq": VP8(*[self.stores[cp].norms[li, t]["norm_q"].data_ptr() for cp in range(2) for t in range(4)]),
                "nk": VP8(*[self.stores[cp].norms[li, t]["norm_k"].data_ptr() for cp in range(2) for t in range(4)]),
                "n2": VP8(*[self.stores[cp].norms[li, t]["norm2"].data_ptr() for cp in range(2) for t in range(4)]),
                "g_msa": VP8(*[self.adaln_by_sw[cp][t]["layers"][li][2].data_ptr() for cp in range(2) for t in range(4)]),
                "sh_mlp": VP8(*[self.adaln_by_sw[cp][t]["layers"][li][3].data_ptr() for cp in range(2) for t in range(4)]),
                "sc_mlp": VP8(*[self.adaln_by_sw[cp][t]["layers"][li][4].data_ptr() for cp in range(2) for t in range(4)]),
                "g_mlp": VP8(*[self.adaln_by_sw[cp][t]["layers"][li][5].data_ptr() for cp in range(2) for t in range(4)]),
            }
            if li + 1 < self.num_layers:
                d["n1_next"] = VP8(*[self.stores[cp].norms[li + 1, t]["norm1"].data_ptr() for cp in range(2) for t in range(4)])
                d["sh_next"] = VP8(*[self.adaln_by_sw[cp][t]["layers"][li + 1][0].data_ptr() for cp in range(2) for t in range(4)])
                d["sc_next"] = VP8(*[self.adaln_by_sw[cp][t]["layers"][li + 1][1].data_ptr() for cp in range(2) for t in range(4)])
            self._L_ptrs.append(d)

    def synchronize_all(self) -> None:
        self.pipe0.synchronize()
        self.pipe1.synchronize()

    def create_kv_cache(self, plan, *, attn_backend: str = "deco_fp8", max_kv: int = 24576) -> CP2SM120KVCache:
        return CP2SM120KVCache(
            num_blocks=self.num_layers,
            plan=plan,
            sw_devs=self.sw_devs,
            heads_local=self.heads_local,
            attn_backend=attn_backend,
            max_kv=max_kv,
            max_sq_full=self.max_m,
            max_sq_cp=self.max_m_cp,
        )

    @torch.inference_mode()
    def forward(
        self,
        hidden_states: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        audio_hidden_states: torch.Tensor | None = None,
        *,
        kv_cache: CP2SM120KVCache,
        streaming_mode: Literal["condition", "chunk"],
        chunk_index: int | None = None,
        condition_video_states: torch.Tensor | None = None,
        condition_audio_states: torch.Tensor | None = None,
        return_dict: bool = True,
        profile: bool = False,
        **kwargs,
    ) -> Any:
        t_all0 = time.perf_counter() if profile else 0.0
        M = int(position_ids.shape[0])
        assert M <= self.max_m

        with torch.cuda.device(self.lead_dev):
            position_ids = position_ids.to(self.lead_dev)
            token_tags = token_tags.to(self.lead_dev)
            timestep_indices = timestep_indices.to(self.lead_dev)
            video_indices = video_indices.to(self.lead_dev)
            audio_indices = audio_indices.to(self.lead_dev)
            text_indices = text_indices.to(self.lead_dev)

            if streaming_mode == "condition":
                text_embeds = video_embeds = audio_embeds = None
                if text_indices.numel():
                    text_embeds = self.context_embedder(encoder_hidden_states.to(self.lead_dev, dtype=torch.bfloat16))
                    text_embeds = self.token_refiner(text_embeds)
                if video_indices.numel():
                    assert condition_video_states is not None
                    video_embeds = self.proj_in(condition_video_states.to(self.lead_dev, dtype=torch.bfloat16))
                if audio_indices.numel():
                    assert condition_audio_states is not None
                    audio_embeds = self.audio_proj_in(condition_audio_states.to(self.lead_dev, dtype=torch.bfloat16))
                packed = torch.zeros((1, M, self.hidden_size), dtype=torch.bfloat16, device=self.lead_dev)
                if text_embeds is not None:
                    packed.index_copy_(1, text_indices, text_embeds)
                if video_embeds is not None:
                    packed.index_copy_(1, video_indices, video_embeds)
                if audio_embeds is not None:
                    packed.index_copy_(1, audio_indices, audio_embeds)
                prefix_pos = kv_cache.condition_prefix_position_ids().to(self.lead_dev)
                kv_cache.begin_condition()
            else:
                assert hidden_states is not None and audio_hidden_states is not None and chunk_index is not None
                video_embeds = self.proj_in(hidden_states.to(self.lead_dev, dtype=torch.bfloat16))
                audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.lead_dev, dtype=torch.bfloat16))
                packed = torch.zeros((1, M, self.hidden_size), dtype=torch.bfloat16, device=self.lead_dev)
                packed.index_copy_(1, video_indices, video_embeds)
                packed.index_copy_(1, audio_indices, audio_embeds)
                prefix_pos = kv_cache.prefix_position_ids(chunk_index).to(self.lead_dev)
                kv_cache.begin_chunk(chunk_index)

            cos_q_0, sin_q_0 = self.rope(position_ids)
            cos_q_0 = cos_q_0.float().contiguous()
            sin_q_0 = sin_q_0.float().contiguous()
            if prefix_pos.numel() > 0 and not kv_cache.prefix_cache_is_valid(streaming_mode == "chunk"):
                cos_p_0, sin_p_0 = self.rope(prefix_pos)
                cos_p_0 = cos_p_0.float().contiguous()
                sin_p_0 = sin_p_0.float().contiguous()
            else:
                cos_p_0 = sin_p_0 = None

            adaln_idx_0, t_idx_0 = self.adaln_cache.map_timesteps(timestep, timestep_indices, token_tags)

        torch.cuda.current_stream(self.lead_dev).synchronize()
        packed_2d = packed[0]

        if streaming_mode == "condition":
            rows, offs = self.pipe0.split_rows(M)
            adaln_r, cos_qr, sin_qr, cos_pr, sin_pr = [], [], [], [], []
            for t, dev in enumerate(self.sw_devs[0]):
                st = self.pipe0.compute_streams[t]
                r0, r1 = offs[t], offs[t] + rows[t]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    self.pipe0.bufs[t]["x"][: rows[t]].copy_(packed_2d[r0:r1], non_blocking=True)
                    adaln_r.append(adaln_idx_0[r0:r1].to(dev, non_blocking=True).contiguous())
                    cos_qr.append(cos_q_0.to(dev, non_blocking=True).contiguous())
                    sin_qr.append(sin_q_0.to(dev, non_blocking=True).contiguous())
                    if cos_p_0 is not None:
                        cos_pr.append(cos_p_0.to(dev, non_blocking=True).contiguous())
                        sin_pr.append(sin_p_0.to(dev, non_blocking=True).contiguous())

            kv_cache.prepare_prefix_cache([cos_pr, []], [sin_pr, []], [self.pipe0.compute_streams, []], M, both_switches=False)
            kv_cache.ensure_persist_buffers(M, both_switches=False)
            for t, dev in enumerate(self.sw_devs[0]):
                st = self.pipe0.compute_streams[t]
                sh_msa, sc_msa = self.adaln_by_sw[0][t]["layers"][0][0], self.adaln_by_sw[0][t]["layers"][0][1]
                fused_ops.rmsnorm_adaln(
                    dev, self.pipe0.bufs[t]["x"], self.store0.norms[0, t]["norm1"],
                    sh_msa, sc_msa, adaln_r[t],
                    self.pipe0.bufs[t]["local_norm"], rows[t], self.hidden_size, self.norm_eps, st.cuda_stream,
                )

            need_k_pre = kv_cache._persist
            for layer in range(self.num_layers):
                self.pipe0.gather(layer, 0, rows, offs)
                for t, dev in enumerate(self.sw_devs[0]):
                    st = self.pipe0.compute_streams[t]
                    asc = self.attn_scratch[0][t]
                    nrm = self.store0.norms[layer, t]
                    fused_ops.qkv_qknorm_rope_nhd(
                        dev, self.pipe0.bufs[t]["qkv"], nrm["norm_q"], nrm["norm_k"],
                        cos_qr[t], sin_qr[t],
                        asc["q_rot"], asc["k_rot"], asc["k_pre"] if need_k_pre else None, asc["v"],
                        M, self.heads_local, self.qk_norm_eps, st.cuda_stream,
                    )
                for t in range(self.tp_size):
                    asc = self.attn_scratch[0][t]
                    kv_cache.attend_condition_layer(
                        t, layer, asc["q_rot"][:, :M], asc["k_rot"][:, :M],
                        asc["k_pre"][:, :M] if need_k_pre else None, asc["v"][:, :M],
                        self.pipe0.bufs[t]["packed_attention"][:M], self.pipe0.compute_streams[t],
                    )
                self.pipe0.row_project(layer, 0, rows, offs)
                for t, dev in enumerate(self.sw_devs[0]):
                    st = self.pipe0.compute_streams[t]
                    _, _, g_msa, sh_mlp, sc_mlp, _ = self.adaln_by_sw[0][t]["layers"][layer]
                    fused_ops.residual_rmsnorm_adaln(
                        dev, self.pipe0.bufs[t]["x"], self.pipe0.bufs[t]["local_projection"], g_msa,
                        self.store0.norms[layer, t]["norm2"], sh_mlp, sc_mlp, adaln_r[t],
                        self.pipe0.bufs[t]["local_norm"], rows[t], self.hidden_size, self.norm_eps, st.cuda_stream,
                    )
                self.pipe0.gather(layer, 1, rows, offs)
                for t, dev in enumerate(self.sw_devs[0]):
                    st = self.pipe0.compute_streams[t]
                    fused_ops.swiglu(dev, self.pipe0.bufs[t]["up"], self.pipe0.bufs[t]["act"], M, self.ffn_local, st.cuda_stream)
                self.pipe0.row_project(layer, 1, rows, offs)
                for t, dev in enumerate(self.sw_devs[0]):
                    st = self.pipe0.compute_streams[t]
                    g_mlp = self.adaln_by_sw[0][t]["layers"][layer][5]
                    if layer + 1 < self.num_layers:
                        sh_n, sc_n = self.adaln_by_sw[0][t]["layers"][layer + 1][0], self.adaln_by_sw[0][t]["layers"][layer + 1][1]
                        fused_ops.residual_rmsnorm_adaln(
                            dev, self.pipe0.bufs[t]["x"], self.pipe0.bufs[t]["local_projection"], g_mlp,
                            self.store0.norms[layer + 1, t]["norm1"], sh_n, sc_n, adaln_r[t],
                            self.pipe0.bufs[t]["local_norm"], rows[t], self.hidden_size, self.norm_eps, st.cuda_stream,
                        )
                    else:
                        fused_ops.residual_only(
                            dev, self.pipe0.bufs[t]["x"], self.pipe0.bufs[t]["local_projection"], g_mlp,
                            adaln_r[t], rows[t], self.hidden_size, st.cuda_stream,
                        )

            self.pipe0.synchronize()
            kv_cache.broadcast_condition_entry_to_cp1(self.pipe0.compute_streams)
            return None

        M0 = M // 2
        M1 = M - M0
        M_cp = (M0, M1)
        cp_base = (0, M0)
        rows0, offs0 = self.pipe0.split_rows(M0)
        rows1, offs1 = self.pipe1.split_rows(M1)
        rows_sw = (rows0, rows1)
        offs_sw = (offs0, offs1)

        adaln_sw: list[list[torch.Tensor]] = [[], []]
        cos_q_sw: list[list[torch.Tensor]] = [[], []]
        sin_q_sw: list[list[torch.Tensor]] = [[], []]
        cos_p_sw: list[list[torch.Tensor]] = [[], []]
        sin_p_sw: list[list[torch.Tensor]] = [[], []]

        for cp in range(2):
            base = cp_base[cp]
            Mc = M_cp[cp]
            cq_slice = cos_q_0[base : base + Mc]
            sq_slice = sin_q_0[base : base + Mc]
            for t, dev in enumerate(self.sw_devs[cp]):
                st = self.pipes[cp].compute_streams[t]
                r0 = base + offs_sw[cp][t]
                r1 = r0 + rows_sw[cp][t]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    self.pipes[cp].bufs[t]["x"][: rows_sw[cp][t]].copy_(packed_2d[r0:r1], non_blocking=True)
                    adaln_sw[cp].append(adaln_idx_0[r0:r1].to(dev, non_blocking=True).contiguous())
                    cos_q_sw[cp].append(cq_slice.to(dev, non_blocking=True).contiguous())
                    sin_q_sw[cp].append(sq_slice.to(dev, non_blocking=True).contiguous())
                    if cos_p_0 is not None:
                        cos_p_sw[cp].append(cos_p_0.to(dev, non_blocking=True).contiguous())
                        sin_p_sw[cp].append(sin_p_0.to(dev, non_blocking=True).contiguous())

        t_pref0 = time.perf_counter() if profile else 0.0
        kv_cache.prepare_prefix_cache(
            cos_p_sw, sin_p_sw,
            [self.pipe0.compute_streams, self.pipe1.compute_streams],
            M, both_switches=True,
        )
        kv_cache.ensure_persist_buffers(M, both_switches=True)
        if profile:
            self.synchronize_all()
            t_pref_ms = (time.perf_counter() - t_pref0) * 1000.0
        else:
            t_pref_ms = 0.0

        for cp in range(2):
            for t, dev in enumerate(self.sw_devs[cp]):
                st = self.pipes[cp].compute_streams[t]
                sh_msa, sc_msa = self.adaln_by_sw[cp][t]["layers"][0][0], self.adaln_by_sw[cp][t]["layers"][0][1]
                fused_ops.rmsnorm_adaln(
                    dev, self.pipes[cp].bufs[t]["x"], self.stores[cp].norms[0, t]["norm1"],
                    sh_msa, sc_msa, adaln_sw[cp][t],
                    self.pipes[cp].bufs[t]["local_norm"], rows_sw[cp][t], self.hidden_size, self.norm_eps, st.cuda_stream,
                )

        prof = {"gather": 0.0, "qkv_rope": 0.0, "attn": 0.0, "row_proj": 0.0, "elem": 0.0}
        need_k_pre = kv_cache._persist
        VP8 = ctypes.c_void_p * 8
        I8 = ctypes.c_int * 8
        m_full8 = I8(M0, M0, M0, M0, M1, M1, M1, M1)
        m_rows8 = I8(*(rows0 + rows1))
        cq8 = VP8(*[cos_q_sw[cp][t].data_ptr() for cp in range(2) for t in range(4)])
        sq8 = VP8(*[sin_q_sw[cp][t].data_ptr() for cp in range(2) for t in range(4)])
        idx8 = VP8(*[adaln_sw[cp][t].data_ptr() for cp in range(2) for t in range(4)])
        kpre_ptr8 = self._kpre8 if need_k_pre else self._null8

        for layer in range(self.num_layers):
            lp = self._L_ptrs[layer]
            if profile:
                self.synchronize_all()
                _t = time.perf_counter()
            gather_dual(self.pipe0, self.pipe1, layer, 0, rows0, offs0, rows1, offs1)
            if profile:
                self.synchronize_all()
                prof["gather"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if layer > 0:
                for cp in range(2):
                    for t, dev in enumerate(self.sw_devs[cp]):
                        with torch.cuda.device(dev):
                            self.pipes[cp].compute_streams[t].wait_event(kv_cache.ev_peer_read_done[cp][t])
            fused_ops.qkv_qknorm_rope_batch(
                8, self._devs8, self._qkv8, lp["nq"], lp["nk"], cq8, sq8,
                self._qrot8, self._krot8, kpre_ptr8, self._v8,
                m_full8, self.heads_local, self.qk_norm_eps, self._streams8,
            )
            if profile:
                self.synchronize_all()
                prof["qkv_rope"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            kv_cache.attend_cp2_layer(layer, M_cp, self.attn_scratch, self.pipes)
            if profile:
                self.synchronize_all()
                prof["attn"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            row_project_dual(self.pipe0, self.pipe1, layer, 0, rows0, offs0, rows1, offs1)
            if profile:
                self.synchronize_all()
                prof["row_proj"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            fused_ops.residual_rmsnorm_adaln_batch(
                8, self._devs8, self._x8, self._proj8, lp["g_msa"], lp["n2"],
                lp["sh_mlp"], lp["sc_mlp"], idx8, self._lnorm8,
                m_rows8, self.hidden_size, self.norm_eps, self._streams8,
            )
            if profile:
                self.synchronize_all()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            gather_dual(self.pipe0, self.pipe1, layer, 1, rows0, offs0, rows1, offs1)
            if profile:
                self.synchronize_all()
                prof["gather"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            fused_ops.swiglu_batch(8, self._devs8, self._up8, self._act8, m_full8, self.ffn_local, self._streams8)
            if profile:
                self.synchronize_all()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            row_project_dual(self.pipe0, self.pipe1, layer, 1, rows0, offs0, rows1, offs1)
            if profile:
                self.synchronize_all()
                prof["row_proj"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if layer + 1 < self.num_layers:
                fused_ops.residual_rmsnorm_adaln_batch(
                    8, self._devs8, self._x8, self._proj8, lp["g_mlp"], lp["n1_next"],
                    lp["sh_next"], lp["sc_next"], idx8, self._lnorm8,
                    m_rows8, self.hidden_size, self.norm_eps, self._streams8,
                )
            else:
                for cp in range(2):
                    for t, dev in enumerate(self.sw_devs[cp]):
                        st = self.pipes[cp].compute_streams[t]
                        g_mlp = self.adaln_by_sw[cp][t]["layers"][layer][5]
                        fused_ops.residual_only(
                            dev, self.pipes[cp].bufs[t]["x"], self.pipes[cp].bufs[t]["local_projection"], g_mlp,
                            adaln_sw[cp][t], rows_sw[cp][t], self.hidden_size, st.cuda_stream,
                        )
            if profile:
                self.synchronize_all()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

        self.synchronize_all()
        if profile:
            prof["prefix_prep"] = t_pref_ms
            prof["total"] = (time.perf_counter() - t_all0) * 1000.0
            self.stage_timings_ms = prof

        with torch.cuda.device(self.lead_dev):
            parts = []
            for cp in range(2):
                for t in range(self.tp_size):
                    parts.append(self.pipes[cp].bufs[t]["x"][: rows_sw[cp][t]].to(self.lead_dev))
            out_x = torch.cat(parts, dim=0).unsqueeze(0)
            out_shift = self.adaln_by_sw[0][0]["out_shift"].index_select(0, t_idx_0.long())
            out_scale = self.adaln_by_sw[0][0]["out_scale"].index_select(0, t_idx_0.long())
            normed = F.rms_norm(out_x, (self.hidden_size,), self.norm_out_weight, self.final_norm_eps)
            normed = (normed * (1.0 + out_scale.unsqueeze(0)) + out_shift.unsqueeze(0)).to(torch.bfloat16)

            v_in = normed.index_select(1, video_indices)
            a_in = normed.index_select(1, audio_indices)
            video_output = self.proj_out(v_in)
            audio_output = self.audio_proj_out(a_in)

        if not return_dict:
            return video_output, audio_output
        return self._output_cls(sample=video_output, audio_sample=audio_output)

    def close(self) -> None:
        self.pipe0.close()
        self.pipe1.close()
        self.store0.close()
        self.store1.close()
