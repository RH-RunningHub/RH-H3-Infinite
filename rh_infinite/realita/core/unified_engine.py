"""Unified 1 / 2 / 4 / 8-GPU SM120 Causal Engine for SenseNova-Realita (`TP x CP` 2D Mesh).

ONE unified engine, ONE KV-cache, ONE 50-layer forward loop, and ONE set of SM120 kernels
automatically scaling across:
  - 1x RTX 5090 : TP=1, CP=1 (auto CPU-pinned KV buffer offload -> ~20 GiB VRAM)
  - 2x RTX 5090 : TP=2, CP=1 (2-way PIX TP2, 28 heads/GPU)
  - 4x RTX 5090 : TP=4, CP=1 (4-way PIX TP4, 14 heads/GPU -> 25.1-26.3 fps live)
  - 8x RTX 5090 : TP=4, CP=2 (dual-switch PIX TP4 + overlapped SYS Ring -> 32.8-35.0 fps live)
  - 8x Blackwell (NVLink / explicit) : TP=8, CP=1 (8-way TP8, 7 heads/GPU)

Attention Modes (single runtime knob, zero recompile):
  - `sdpa`         : PyTorch BF16 SDPA reference
  - `deco_dense`   : 100% dense 2-graph 1-pass SM120 FP4-QK / FP8-PV DeCo-Attention
  - `cpu_stream`   : Alias for 1-GPU per-layer CPU-streamed dense DeCo-Attention
  - `deco_compact` : Causal-Compact prefix on non-dense layers + 100% dense intra-chunk attention
  - `deco_sparse`  : Causal-Compact prefix + intra-chunk temporal block-sparse DeCo-Attention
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
from .adaln_cache import B4_AUDIO_SIGMAS, B4_VIDEO_SIGMAS, RealitaAdaLNCache
from .compat import require_sensenova_realita, resolve_realita_transformer_dir
from .cp2_transformer_sm120 import _peer_copy_async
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


def resolve_mesh(
    devs: tuple[int, ...], tp_size: int | None = None, cp_size: int | None = None
) -> tuple[int, int, tuple[tuple[int, ...], ...]]:
    """Resolve optimal 2D `(tp_size, cp_size)` mesh from device list."""
    n = len(devs)
    if tp_size is None and cp_size is None:
        if n == 8:
            tp_size, cp_size = 4, 2
        elif n in (1, 2, 4):
            tp_size, cp_size = n, 1
        else:
            raise ValueError(f"Unsupported GPU count {n}; expected 1, 2, 4, or 8")
    elif tp_size is None:
        assert cp_size in (1, 2) and n % cp_size == 0
        tp_size = n // cp_size
    elif cp_size is None:
        assert n % tp_size == 0
        cp_size = n // tp_size
    assert tp_size in (1, 2, 4, 8) and cp_size in (1, 2) and tp_size * cp_size == n, (
        f"Invalid mesh tp={tp_size}, cp={cp_size} for devs={devs}"
    )
    groups = tuple(tuple(int(d) for d in devs[c * tp_size : (c + 1) * tp_size]) for c in range(cp_size))
    return tp_size, cp_size, groups


def build_adaptive_ref_geoms(
    n_imgs: int,
    canvas_w: int,
    canvas_h: int,
    *,
    budgeted: bool | None = None,
) -> list[tuple[int, int]]:
    """Compute per-reference `(width, height)` pixel targets under multi-ref adaptive token budgeting.

    - Single reference (`n_imgs <= 1`) or `budgeted=False`: full `(canvas_w, canvas_h)`.
    - Multi-reference (`n_imgs > 1`, `budgeted=True` or `None`):
      * Primary reference 0: `512x768` (portrait) or `768x512` (landscape)
      * Auxiliary references 1..k: `384x512` (portrait) or `512x384` (landscape)
    Keeps multi-reference (2-9 images) safely inside 1-GPU & 4/8-GPU KV budgets with zero OOM.
    """
    use_budget = (n_imgs > 1) if budgeted is None else bool(budgeted and n_imgs > 1)
    if not use_budget:
        return [(int(canvas_w), int(canvas_h)) for _ in range(int(n_imgs))]
    portrait = int(canvas_h) >= int(canvas_w)
    out: list[tuple[int, int]] = []
    for idx in range(int(n_imgs)):
        if idx == 0:
            out.append((512, 768) if portrait else (768, 512))
        else:
            out.append((384, 512) if portrait else (512, 384))
    return out


def _compact_prefix_slices(
    plan,
    prefix_keys: tuple[tuple[str, int], ...],
    *,
    latest_frames: int = 2,
    chunk_index: int | None = None,
) -> list[tuple[tuple[str, int], int, int, int]]:
    """Return list of `(key, src_off, src_len, full_prefix_pos_off)` kept in the Causal-Compact prefix."""
    chunk_positions = [i for i, k in enumerate(prefix_keys) if k[0] == "chunk"]
    last_chunk_pos = chunk_positions[-1] if chunk_positions else -1
    if chunk_index is not None and hasattr(plan, "segment_sink_indices") and hasattr(plan, "segment_index"):
        sink_set = set(plan.segment_sink_indices(plan.segment_index(int(chunk_index))))
    else:
        sink_set = {0}
    out: list[tuple[tuple[str, int], int, int, int]] = []
    full_off = 0
    for ki, k in enumerate(prefix_keys):
        kind, kidx = k
        L = int(plan.entry_position_ids(k).shape[0])
        if kind != "chunk":
            out.append((k, 0, L, full_off))
        else:
            aslice = plan.chunk_audio_row_slice(kidx)
            n_vid = int(aslice.start)
            cs = int(plan.policy.chunk_size)
            tpf = max(n_vid // cs, 1)
            is_sink = (kidx in sink_set) or (kidx == 0)
            if is_sink:
                out.append((k, 0, tpf, full_off))
            if ki == last_chunk_pos:
                f_start = max(0, cs - latest_frames) * tpf
                if is_sink and f_start <= tpf:
                    out[-1] = (k, 0, L, full_off)
                else:
                    out.append((k, f_start, L - f_start, full_off + f_start))
            else:
                out.append((k, n_vid, L - n_vid, full_off + n_vid))
        full_off += L
    return out


class UnifiedSM120KVCache:
    """Unified 2D-Mesh `(tp_size x cp_size)` Stacked KV-Cache with Dense / Causal-Compact / Block-Sparse DecoAsym."""

    def __init__(
        self,
        *,
        num_blocks: int,
        plan: Any,
        groups: tuple[tuple[int, ...], ...],
        heads_local: int,
        attn_backend: str = "deco_compact",
        dense_layers: tuple[int, ...] = (0, 1, 48, 49),
        latest_history_frames: int = 2,
        max_kv: int = 24576,
        max_sq_full: int = 6144,
        max_sq_cp: int = 3200,
    ):
        force_cpu_stream = (attn_backend == "cpu_stream")
        if force_cpu_stream:
            attn_backend = "deco_dense"
        assert attn_backend in ("sdpa", "deco_dense", "deco_compact", "deco_sparse"), (
            f"Unknown attn_backend={attn_backend}"
        )
        self.num_blocks = int(num_blocks)
        self.plan = plan
        self.groups = groups
        self.cp_size = len(groups)
        self.tp_size = len(groups[0])
        self.heads_local = int(heads_local)
        self.attn_backend = attn_backend
        self.use_compact = attn_backend in ("deco_compact", "deco_sparse")
        self.use_intra_sparse = attn_backend == "deco_sparse"
        self.intra_dense_layers = frozenset(
            list(range(0, 6)) + list(range(max(6, self.num_blocks - 6), self.num_blocks))
        )
        self.dense_layers = frozenset(dense_layers) if self.use_compact else frozenset(range(self.num_blocks))
        self.latest_history_frames = int(latest_history_frames)

        # Memory tiering across 1 / 2 / 4 / 8 GPUs (32GB RTX 5090):
        self.host_history_buffers = (self.tp_size <= 2 and self.cp_size == 1)
        self.per_layer_cpu_stream = force_cpu_stream or (self.tp_size == 1 and self.cp_size == 1 and not self.use_compact)
        self.cpu_offload = self.per_layer_cpu_stream
        self.max_kv = min(int(max_kv), 18432) if self.host_history_buffers else int(max_kv)
        self.max_sq_full = int(max_sq_full)
        self.max_sq_cp = int(max_sq_cp)

        self._buffers: list[list[dict[tuple[str, int], Any]]] = [
            [{} for _ in range(self.tp_size)] for _ in range(self.cp_size)
        ]
        self._prefix_keys: tuple[tuple[str, int], ...] = ()
        self._entry_key: tuple[str, int] | None = None
        self._persist: bool = False
        self._chunk_index: int | None = None
        self._prefix_sig: Any = None
        self._prefix_len_full: int = 0
        self._prefix_len_compact: int = 0
        self._compact_slices: list[tuple[tuple[str, int], int, int, int]] = []
        self._recompute_basis: bool = True

        self._k_work_full: list[list[torch.Tensor]] = [[] for _ in range(self.cp_size)]
        self._v_work_full: list[list[torch.Tensor]] = [[] for _ in range(self.cp_size)]
        self.max_kv_compact = (
            (10752 if self.latest_history_frames <= 2 else 11264)
            if self.tp_size == 1
            else max(12288, ((self.max_sq_full + 6144 + 127) // 128) * 128)
        )
        self._k_work_comp: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self._v_work_comp: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self._dense_idx_map: dict[int, int] = {li: i for i, li in enumerate(sorted(self.dense_layers))}
        self._sparse_idx_map: dict[int, int] = {
            li: i for i, li in enumerate(idx for idx in range(self.num_blocks) if idx not in self.dense_layers)
        }
        self._n_dense_layers = len(self._dense_idx_map)
        self._n_sparse_layers = len(self._sparse_idx_map)

        self._cos_p_full_cpu: torch.Tensor | None = None
        self._sin_p_full_cpu: torch.Tensor | None = None
        self._cos_p_comp_cpu: torch.Tensor | None = None
        self._sin_p_comp_cpu: torch.Tensor | None = None

        self.ws_loc: list[list[DecoAsymWorkspace | None]] = [[] for _ in range(self.cp_size)]
        self.ws_rem: list[list[DecoAsymWorkspace | None]] = [[] for _ in range(self.cp_size)]
        self.o_loc: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self.o_rem: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self.rem_k: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self.rem_v: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self.rem_k_pre: list[list[torch.Tensor | None]] = [[] for _ in range(self.cp_size)]
        self.kv_copy_streams: list[list[torch.cuda.Stream | None]] = [[] for _ in range(self.cp_size)]
        self.ev_qkv_ready: list[list[torch.cuda.Event | None]] = [[] for _ in range(self.cp_size)]
        self.ev_rem_ready: list[list[torch.cuda.Event | None]] = [[] for _ in range(self.cp_size)]
        self.ev_rem_consumed: list[list[torch.cuda.Event | None]] = [[] for _ in range(self.cp_size)]
        self.ev_peer_read_done: list[list[torch.cuda.Event | None]] = [[] for _ in range(self.cp_size)]
        self._sparse_max_k: list[int] = [0] * self.cp_size

        for cp in range(self.cp_size):
            for _, dev in enumerate(self.groups[cp]):
                with torch.cuda.device(dev):
                    if self.cpu_offload:
                        self._k_work_full[cp].append(torch.empty((1, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._v_work_full[cp].append(torch.empty((1, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._k_work_comp[cp].append(None)
                        self._v_work_comp[cp].append(None)
                    elif self.use_compact:
                        self._k_work_full[cp].append(torch.empty((max(self._n_dense_layers, 1), self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._v_work_full[cp].append(torch.empty((max(self._n_dense_layers, 1), self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._k_work_comp[cp].append(torch.empty((max(self._n_sparse_layers, 1), self.max_kv_compact, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._v_work_comp[cp].append(torch.empty((max(self._n_sparse_layers, 1), self.max_kv_compact, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                    else:
                        self._k_work_full[cp].append(torch.empty((self.num_blocks, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._v_work_full[cp].append(torch.empty((self.num_blocks, self.max_kv, self.heads_local, 128), dtype=torch.bfloat16, device=dev))
                        self._k_work_comp[cp].append(None)
                        self._v_work_comp[cp].append(None)

                    if self.attn_backend != "sdpa":
                        max_sq_here = self.max_sq_full if (self.cp_size == 1 or cp == 0) else self.max_sq_cp
                        self.ws_loc[cp].append(
                            DecoAsymWorkspace(
                                torch.device(f"cuda:{dev}"), H=self.heads_local,
                                max_sq=max_sq_here, max_skv=self.max_kv, num_layers=self.num_blocks, use_cuda_graph=True,
                            )
                        )
                    else:
                        self.ws_loc[cp].append(None)

                    if self.cp_size == 2:
                        self.ws_rem[cp].append(
                            DecoAsymWorkspace(
                                torch.device(f"cuda:{dev}"), H=self.heads_local,
                                max_sq=self.max_sq_cp, max_skv=self.max_sq_cp, num_layers=self.num_blocks, use_cuda_graph=True,
                            ) if self.attn_backend != "sdpa" else None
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
                    else:
                        self.ws_rem[cp].append(None)
                        self.o_loc[cp].append(None)
                        self.o_rem[cp].append(None)
                        self.rem_k[cp].append(None)
                        self.rem_v[cp].append(None)
                        self.rem_k_pre[cp].append(None)
                        self.kv_copy_streams[cp].append(None)
                        self.ev_qkv_ready[cp].append(None)
                        self.ev_rem_ready[cp].append(None)
                        self.ev_rem_consumed[cp].append(None)
                        self.ev_peer_read_done[cp].append(None)

        self._dense_layer_list = sorted(self.dense_layers)
        self._sparse_layer_list = [li for li in range(self.num_blocks) if li not in self.dense_layers]
        self._dense_idx_t = [
            [torch.tensor(self._dense_layer_list, dtype=torch.long, device=dev) for dev in self.groups[cp]]
            for cp in range(self.cp_size)
        ] if (self.use_compact and not self.host_history_buffers) else None
        self._sparse_idx_t = [
            [torch.tensor(self._sparse_layer_list, dtype=torch.long, device=dev) for dev in self.groups[cp]]
            for cp in range(self.cp_size)
        ] if (self.use_compact and not self.host_history_buffers) else None

    def prepare(self, entry_key: tuple[str, int], prefix_keys: tuple[tuple[str, int], ...], *, persist: bool) -> None:
        is_prompt = entry_key[0] == "prompt"
        if persist and is_prompt:
            for cp in range(self.cp_size):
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

    def register_ref_video_view(self, ref_key: tuple[str, int], ref_video_key: tuple[str, int], num_video_rows: int) -> None:
        """Register a zero-copy video-only view of REFERENCE_KEY for silent-segment modality decoupling."""
        nv = int(num_video_rows)
        for cp in range(self.cp_size):
            for t in range(self.tp_size):
                buf = self._buffers[cp][t]
                if ref_key in buf:
                    kb, vb = buf[ref_key]
                    buf[ref_video_key] = (kb[:, :nv], vb[:, :nv])
        self._prefix_sig = None

    def pad_prompt_entry(self, key: tuple[str, int], target_len: int) -> None:
        """Zero-pad stored prompt KV entry from exact real_len to fixed target_len (zero graph recapture)."""
        tgt = int(target_len)
        for cp in range(self.cp_size):
            for t, dev in enumerate(self.groups[cp]):
                buf = self._buffers[cp][t]
                if key not in buf:
                    continue
                kb, vb = buf[key]
                cur = int(kb.shape[1])
                if cur >= tgt:
                    continue
                with torch.cuda.device(dev):
                    kp = torch.zeros((kb.shape[0], tgt, kb.shape[2], kb.shape[3]), dtype=kb.dtype, device=kb.device)
                    vp = torch.zeros((vb.shape[0], tgt, vb.shape[2], vb.shape[3]), dtype=vb.dtype, device=vb.device)
                    kp[:, :cur].copy_(kb)
                    vp[:, :cur].copy_(vb)
                    buf[key] = (kp, vp)
        self._prefix_sig = None

    @property
    def _prefix_len(self) -> int:
        return self._prefix_len_full

    def prefix_cache_is_valid(self, active_cps: int) -> bool:
        return bool(self._prefix_keys) and self._prefix_sig == (self._prefix_keys, self._chunk_index, active_cps)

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
        for cp in range(self.cp_size):
            for t in range(self.tp_size):
                buf = self._buffers[cp][t]
                for k in tuple(buf):
                    kind, idx = k
                    if kind == "chunk" and idx not in keep_full:
                        if idx in keep_audio:
                            aslice = self.plan.chunk_audio_row_slice(idx)
                            old_e = buf.pop(k)
                            if len(old_e) == 5:
                                kd, vd, ks, vs, (tpf, f_tail_start, n_vid, m_full) = old_e
                                n_a = m_full - n_vid
                                a_off_s = tpf + (n_vid - f_tail_start)
                                ka = torch.empty((self.num_blocks, n_a, self.heads_local, 128), dtype=kd.dtype, device=kd.device)
                                va = torch.empty_like(ka)
                                ka.index_copy_(0, self._dense_idx_t[cp][t], kd[:, n_vid:])
                                va.index_copy_(0, self._dense_idx_t[cp][t], vd[:, n_vid:])
                                ka.index_copy_(0, self._sparse_idx_t[cp][t], ks[:, a_off_s:])
                                va.index_copy_(0, self._sparse_idx_t[cp][t], vs[:, a_off_s:])
                            else:
                                k_old, v_old = old_e
                                ka = k_old[:, aslice].contiguous()
                                va = v_old[:, aslice].contiguous()
                            if self.host_history_buffers:
                                ka = ka.pin_memory()
                                va = va.pin_memory()
                            buf[audio_chunk_key(idx)] = (ka, va)
                        else:
                            del buf[k]
                    elif kind == "audio_chunk" and idx not in keep_audio:
                        del buf[k]
        self._prefix_sig = None

    def prepare_prefix_and_sparse(
        self,
        cos_p_by_cp: list[list[torch.Tensor]],
        sin_p_by_cp: list[list[torch.Tensor]],
        streams_by_cp: list[list[torch.cuda.Stream]],
        M_cp: tuple[int, ...],
        *,
        active_cps: int,
        q_pos_cpu: torch.Tensor | None = None,
        audio_indices_cpu: torch.Tensor | None = None,
    ) -> None:
        sig = (self._prefix_keys, self._chunk_index, active_cps)
        if not self._prefix_keys:
            self._prefix_sig = sig
            self._prefix_len_full = 0
            self._prefix_len_compact = 0
            self._compact_slices = []
            self._recompute_basis = True
            self._sparse_max_k = [0] * self.cp_size
            return
        if self._prefix_sig == sig:
            self._recompute_basis = False
            return

        S_full = sum(int(self._buffers[0][0][k][0].shape[1]) for k in self._prefix_keys)
        Sq_max = max(M_cp)
        assert S_full + Sq_max <= self.max_kv, f"Prefix {S_full} + Sq {Sq_max} exceeds max_kv={self.max_kv}"
        self._prefix_len_full = S_full
        self._recompute_basis = True

        do_compact = self.use_compact and (self._chunk_index is not None)
        if do_compact:
            cslices = _compact_prefix_slices(
                self.plan, self._prefix_keys, latest_frames=self.latest_history_frames, chunk_index=self._chunk_index
            )
            S_comp = sum(s[2] for s in cslices)
            if S_comp >= S_full or S_comp + Sq_max > self.max_kv_compact:
                do_compact = False
                S_comp = S_full
                cslices = []
        else:
            cslices = []
            S_comp = S_full
        self._compact_slices = cslices
        self._prefix_len_compact = S_comp

        if self.cpu_offload:
            self._cos_p_full_cpu = cos_p_by_cp[0][0]
            self._sin_p_full_cpu = sin_p_by_cp[0][0]
            if do_compact:
                c_cos = torch.cat([cos_p_by_cp[0][0][p0 : p0 + ln] for (_, _, ln, p0) in cslices], dim=0).contiguous()
                c_sin = torch.cat([sin_p_by_cp[0][0][p0 : p0 + ln] for (_, _, ln, p0) in cslices], dim=0).contiguous()
                self._cos_p_comp_cpu = c_cos
                self._sin_p_comp_cpu = c_sin
            else:
                self._cos_p_comp_cpu = self._cos_p_full_cpu
                self._sin_p_comp_cpu = self._sin_p_full_cpu
        else:
            for cp in range(active_cps):
                for t, dev in enumerate(self.groups[cp]):
                    st = streams_by_cp[cp][t]
                    with torch.cuda.device(dev), torch.cuda.stream(st):
                        buf = self._buffers[cp][t]
                        kw_f = self._k_work_full[cp][t]
                        vw_f = self._v_work_full[cp][t]
                        if not self.use_compact:
                            off = 0
                            for k in self._prefix_keys:
                                kp, vp = buf[k]
                                L = int(kp.shape[1])
                                if self.host_history_buffers:
                                    for li in range(self.num_blocks):
                                        kw_f[li, off : off + L].copy_(kp[li], non_blocking=True)
                                        vw_f[li, off : off + L].copy_(vp[li], non_blocking=True)
                                else:
                                    kw_f[:, off : off + L].copy_(kp)
                                    vw_f[:, off : off + L].copy_(vp)
                                off += L
                            fused_ops.rope_k_layers_nhd(
                                dev, kw_f, cos_p_by_cp[cp][t], sin_p_by_cp[cp][t], kw_f,
                                self.num_blocks, self.max_kv, S_full, self.heads_local, st.cuda_stream,
                            )
                        else:
                            off = 0
                            for k in self._prefix_keys:
                                entry = buf[k]
                                if len(entry) == 5:
                                    kd, vd = entry[0], entry[1]
                                    L = int(kd.shape[1])
                                    kw_f[:, off : off + L].copy_(kd)
                                    vw_f[:, off : off + L].copy_(vd)
                                else:
                                    kp, vp = entry
                                    L = int(kp.shape[1])
                                    if self.host_history_buffers:
                                        for di, li in enumerate(self._dense_layer_list):
                                            kw_f[di, off : off + L].copy_(kp[li], non_blocking=True)
                                            vw_f[di, off : off + L].copy_(vp[li], non_blocking=True)
                                    else:
                                        d_idx = self._dense_idx_t[cp][t]
                                        kw_f[:, off : off + L].copy_(kp.index_select(0, d_idx))
                                        vw_f[:, off : off + L].copy_(vp.index_select(0, d_idx))
                                off += L
                            fused_ops.rope_k_layers_nhd(
                                dev, kw_f, cos_p_by_cp[cp][t], sin_p_by_cp[cp][t], kw_f,
                                self._n_dense_layers, self.max_kv, S_full, self.heads_local, st.cuda_stream,
                            )
                            kw_c = self._k_work_comp[cp][t]
                            vw_c = self._v_work_comp[cp][t]
                            assert kw_c is not None and vw_c is not None
                            if do_compact:
                                off = 0
                                cos_parts, sin_parts = [], []
                                for k, s0, ln, p0 in cslices:
                                    entry = buf[k]
                                    if len(entry) == 5:
                                        ks, vs, (tpf, f_tail_start, _n_vid, _mf) = entry[2], entry[3], entry[4]
                                        cs0 = 0 if (s0 == 0 and ln == tpf) else (tpf + (s0 - f_tail_start))
                                        kw_c[:, off : off + ln].copy_(ks[:, cs0 : cs0 + ln])
                                        vw_c[:, off : off + ln].copy_(vs[:, cs0 : cs0 + ln])
                                    else:
                                        kp, vp = entry
                                        if self.host_history_buffers:
                                            for si, li in enumerate(self._sparse_layer_list):
                                                kw_c[si, off : off + ln].copy_(kp[li, s0 : s0 + ln], non_blocking=True)
                                                vw_c[si, off : off + ln].copy_(vp[li, s0 : s0 + ln], non_blocking=True)
                                        else:
                                            s_idx = self._sparse_idx_t[cp][t]
                                            kw_c[:, off : off + ln].copy_(kp.index_select(0, s_idx)[:, s0 : s0 + ln])
                                            vw_c[:, off : off + ln].copy_(vp.index_select(0, s_idx)[:, s0 : s0 + ln])
                                    cos_parts.append(cos_p_by_cp[cp][t][p0 : p0 + ln])
                                    sin_parts.append(sin_p_by_cp[cp][t][p0 : p0 + ln])
                                    off += ln
                                c_cos = torch.cat(cos_parts, dim=0).contiguous()
                                c_sin = torch.cat(sin_parts, dim=0).contiguous()
                                fused_ops.rope_k_layers_nhd(
                                    dev, kw_c, c_cos, c_sin, kw_c,
                                    self._n_sparse_layers, self.max_kv_compact, S_comp, self.heads_local, st.cuda_stream,
                                )
                            else:
                                off = 0
                                for k in self._prefix_keys:
                                    kp, vp = buf[k]
                                    L = int(kp.shape[1])
                                    if self.host_history_buffers:
                                        for si, li in enumerate(self._sparse_layer_list):
                                            kw_c[si, off : off + L].copy_(kp[li], non_blocking=True)
                                            vw_c[si, off : off + L].copy_(vp[li], non_blocking=True)
                                    else:
                                        s_idx = self._sparse_idx_t[cp][t]
                                        kw_c[:, off : off + L].copy_(kp.index_select(0, s_idx))
                                        vw_c[:, off : off + L].copy_(vp.index_select(0, s_idx))
                                    off += L
                                fused_ops.rope_k_layers_nhd(
                                    dev, kw_c, cos_p_by_cp[cp][t], sin_p_by_cp[cp][t], kw_c,
                                    self._n_sparse_layers, self.max_kv_compact, S_full, self.heads_local, st.cuda_stream,
                                )

        self._sparse_max_k = [0] * self.cp_size
        if self.use_intra_sparse and self._chunk_index is not None and q_pos_cpu is not None and audio_indices_cpu is not None:
            from kernels.cp2_deco_fp8.attn_asym_sparse import build_tile_table

            M_full = int(q_pos_cpu.shape[0])
            is_aud_full = torch.zeros(M_full, dtype=torch.bool)
            is_aud_full[audio_indices_cpu] = True
            base = 0
            for cp in range(active_cps):
                Mc = M_cp[cp]
                S_tot_c = S_comp + Mc
                nTq = (Mc + 127) // 128
                nTk = (S_tot_c + 127) // 128
                q_p = q_pos_cpu[base : base + Mc].float()
                q_a = is_aud_full[base : base + Mc]
                n_pref_tiles = (S_comp + 127) // 128
                pref_dense = list(range(n_pref_tiles))
                vid_ts = q_p[~q_a, 0]
                uniq_t = torch.unique(vid_ts) if vid_ts.numel() > 1 else torch.zeros(1)
                dt_f = float((uniq_t[-1] - uniq_t[0]).item()) / max(len(uniq_t) - 1, 1) if len(uniq_t) > 1 else 6.0
                t_rad = 1.25 * dt_f
                curr_info = []
                for kt in range(n_pref_tiles, nTk):
                    l0 = max(kt * 128 - S_comp, 0)
                    l1 = min((kt + 1) * 128 - S_comp, Mc)
                    if l1 <= l0:
                        continue
                    is_a = bool(q_a[l0:l1].any().item())
                    ts = q_p[l0:l1, 0]
                    curr_info.append((kt, is_a, float(ts.min().item()), float(ts.max().item())))
                all_tiles = list(range(nTk))
                tile_lists = []
                for qt in range(nTq):
                    q0, q1 = qt * 128, min((qt + 1) * 128, Mc)
                    if bool(q_a[q0:q1].any().item()):
                        tile_lists.append(all_tiles)
                        continue
                    qts = q_p[q0:q1, 0]
                    qt_lo, qt_hi = float(qts.min().item()), float(qts.max().item())
                    row = list(pref_dense)
                    for kt, is_a, k_lo, k_hi in curr_info:
                        if is_a or (k_lo <= qt_hi + t_rad and k_hi >= qt_lo - t_rad):
                            row.append(kt)
                    tile_lists.append(row)
                for t, dev in enumerate(self.groups[cp]):
                    st = streams_by_cp[cp][t]
                    ws = self.ws_loc[cp][t]
                    assert ws is not None
                    with torch.cuda.device(dev), torch.cuda.stream(st):
                        ti, tc, tl = build_tile_table(tile_lists, S_tot_c, dev)
                        _, mk = ws.load_sparse_table(ti, tc, tl)
                        self._sparse_max_k[cp] = mk
                base += Mc

        self._prefix_sig = sig

    def ensure_persist_buffers(self, M_full: int, *, active_cps: int) -> None:
        if not self._persist:
            return
        assert self._entry_key is not None
        use_compact_store = (
            self.use_compact
            and not self.cpu_offload
            and not self.host_history_buffers
            and self.cp_size == 1
            and active_cps == 1
            and self._entry_key[0] == "chunk"
        )
        c_meta = None
        if use_compact_store:
            n_vid = int(self.plan.chunk_audio_row_slice(self._entry_key[1]).start)
            cs = int(self.plan.policy.chunk_size)
            tpf = max(n_vid // cs, 1)
            f_tail_start = max(tpf, max(0, cs - self.latest_history_frames) * tpf)
            l_kept = tpf + (M_full - f_tail_start)
            if l_kept < M_full:
                c_meta = (tpf, f_tail_start, n_vid, M_full, l_kept)
        for cp in range(active_cps):
            for t, dev in enumerate(self.groups[cp]):
                if self.host_history_buffers:
                    self._buffers[cp][t][self._entry_key] = (
                        torch.empty((self.num_blocks, M_full, self.heads_local, 128), dtype=torch.bfloat16, pin_memory=True),
                        torch.empty((self.num_blocks, M_full, self.heads_local, 128), dtype=torch.bfloat16, pin_memory=True),
                    )
                elif c_meta is not None:
                    tpf, f_tail_start, n_vid, mf, l_kept = c_meta
                    with torch.cuda.device(dev):
                        self._buffers[cp][t][self._entry_key] = (
                            torch.empty((self._n_dense_layers, mf, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                            torch.empty((self._n_dense_layers, mf, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                            torch.empty((self._n_sparse_layers, l_kept, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                            torch.empty((self._n_sparse_layers, l_kept, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                            (tpf, f_tail_start, n_vid, mf),
                        )
                else:
                    with torch.cuda.device(dev):
                        self._buffers[cp][t][self._entry_key] = (
                            torch.empty((self.num_blocks, M_full, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                            torch.empty((self.num_blocks, M_full, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        )

    def broadcast_condition_entry_to_cp1(self, streams_cp0: list[torch.cuda.Stream]) -> None:
        if self.cp_size < 2 or not self._persist or self._entry_key is None:
            return
        key = self._entry_key
        for t in range(self.tp_size):
            streams_cp0[t].synchronize()
            dev0, dev1 = self.groups[0][t], self.groups[1][t]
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

    def _get_layer_kv_work(self, cp: int, t: int, layer: int, stream: torch.cuda.Stream) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        is_dense = (layer in self.dense_layers) or (self._chunk_index is None)
        if self.cpu_offload:
            kw_l = self._k_work_full[0][0][0]
            vw_l = self._v_work_full[0][0][0]
            buf = self._buffers[0][0]
            if not is_dense and self._compact_slices:
                S_p = self._prefix_len_compact
                off = 0
                for k, s0, ln, _ in self._compact_slices:
                    kp, vp = buf[k]
                    kw_l[off : off + ln].copy_(kp[layer, s0 : s0 + ln], non_blocking=True)
                    vw_l[off : off + ln].copy_(vp[layer, s0 : s0 + ln], non_blocking=True)
                    off += ln
                if S_p > 0:
                    fused_ops.rope_k_nhd(
                        self.groups[0][0], kw_l, self._cos_p_comp_cpu, self._sin_p_comp_cpu,
                        kw_l, S_p, self.heads_local, stream.cuda_stream,
                    )
                return kw_l, vw_l, S_p, (self._sparse_max_k[0] if self.use_intra_sparse else 0)
            else:
                S_p = self._prefix_len_full
                off = 0
                for k in self._prefix_keys:
                    kp, vp = buf[k]
                    L = int(kp.shape[1])
                    kw_l[off : off + L].copy_(kp[layer], non_blocking=True)
                    vw_l[off : off + L].copy_(vp[layer], non_blocking=True)
                    off += L
                if S_p > 0:
                    fused_ops.rope_k_nhd(
                        self.groups[0][0], kw_l, self._cos_p_full_cpu, self._sin_p_full_cpu,
                        kw_l, S_p, self.heads_local, stream.cuda_stream,
                    )
                return kw_l, vw_l, S_p, 0

        if not self.use_compact:
            return self._k_work_full[cp][t][layer], self._v_work_full[cp][t][layer], self._prefix_len_full, 0
        if layer in self.dense_layers:
            di = self._dense_idx_map[layer]
            return self._k_work_full[cp][t][di], self._v_work_full[cp][t][di], self._prefix_len_full, 0
        si = self._sparse_idx_map[layer]
        kw_c = self._k_work_comp[cp][t]
        vw_c = self._v_work_comp[cp][t]
        assert kw_c is not None and vw_c is not None
        S_p = self._prefix_len_full if self._chunk_index is None else self._prefix_len_compact
        mk = (
            self._sparse_max_k[cp]
            if (self.use_intra_sparse and self._chunk_index is not None and layer not in self.intra_dense_layers)
            else 0
        )
        return kw_c[si], vw_c[si], S_p, mk

    def attend_layer(
        self,
        layer: int,
        M_cp: tuple[int, ...],
        attn_scratch: list[list[dict[str, torch.Tensor]]],
        pipes: tuple[RealitaTPPipeline, ...],
        *,
        active_cps: int,
    ) -> None:
        """Unified attention across CP=1 (1/2/4/8-TP8 GPUs) and CP=2 (8-GPU TP4xCP2)."""
        persist = self._persist
        recompute = self._recompute_basis

        if active_cps == 1:
            Mc = M_cp[0]
            for t, dev in enumerate(self.groups[0]):
                st = pipes[0].compute_streams[t]
                asc = attn_scratch[0][t]
                out_flat = pipes[0].bufs[t]["packed_attention"][:Mc]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    if persist:
                        assert self._entry_key is not None
                        entry = self._buffers[0][t][self._entry_key]
                        if len(entry) == 5:
                            kd, vd, ks, vs, (tpf, f_tail_start, _n_vid, _mf) = entry
                            if layer in self._dense_idx_map:
                                di = self._dense_idx_map[layer]
                                kd[di].copy_(asc["k_pre"][0, :Mc])
                                vd[di].copy_(asc["v"][0, :Mc])
                            else:
                                si = self._sparse_idx_map[layer]
                                ks[si, :tpf].copy_(asc["k_pre"][0, :tpf])
                                vs[si, :tpf].copy_(asc["v"][0, :tpf])
                                ks[si, tpf:].copy_(asc["k_pre"][0, f_tail_start:Mc])
                                vs[si, tpf:].copy_(asc["v"][0, f_tail_start:Mc])
                        else:
                            kb, vb = entry
                            kb[layer].copy_(asc["k_pre"][0, :Mc], non_blocking=self.host_history_buffers)
                            vb[layer].copy_(asc["v"][0, :Mc], non_blocking=self.host_history_buffers)
                    kw_l, vw_l, S_pref, mk = self._get_layer_kv_work(0, t, layer, st)
                    S_tot = S_pref + Mc
                    ws = self.ws_loc[0][t]
                    if ws is not None and Mc > 256 and S_tot >= 128:
                        ws.run_kv_step(
                            layer=layer,
                            q_rot=asc["q_rot"][:, :Mc],
                            k_rot=asc["k_rot"][:, :Mc],
                            v_curr=asc["v"][:, :Mc],
                            kw_layer=kw_l,
                            vw_layer=vw_l,
                            S_pref=S_pref,
                            out=out_flat.view(1, Mc, self.heads_local, 128),
                            recompute_basis=recompute,
                            stream=st,
                            sparse_max_k=mk,
                        )
                    else:
                        kw_l[S_pref:S_tot].copy_(asc["k_rot"][0, :Mc])
                        vw_l[S_pref:S_tot].copy_(asc["v"][0, :Mc])
                        attn_out = F.scaled_dot_product_attention(
                            asc["q_rot"][:, :Mc].transpose(1, 2),
                            kw_l[:S_tot].unsqueeze(0).transpose(1, 2),
                            vw_l[:S_tot].unsqueeze(0).transpose(1, 2),
                        )
                        out_flat.copy_(attn_out.transpose(1, 2).reshape(Mc, self.heads_local * 128))
            return

        # CP=2 Overlapped Ring path (8-GPU TP4xCP2)
        M0, M1 = M_cp[0], M_cp[1]
        elem_per_tok_bytes = self.heads_local * 128 * 2

        for cp in range(2):
            for t, dev in enumerate(self.groups[cp]):
                with torch.cuda.device(dev):
                    self.ev_qkv_ready[cp][t].record(pipes[cp].compute_streams[t])

        for cp in range(2):
            peer_cp = 1 - cp
            nbytes_peer = M_cp[peer_cp] * elem_per_tok_bytes
            for t in range(self.tp_size):
                dev, peer_dev = self.groups[cp][t], self.groups[peer_cp][t]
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
            for t, dev in enumerate(self.groups[cp]):
                st = pipes[cp].compute_streams[t]
                asc = attn_scratch[cp][t]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    kw_l, vw_l, S_pref, mk = self._get_layer_kv_work(cp, t, layer, st)
                    self.ws_loc[cp][t].run_kv_step(
                        layer=layer,
                        q_rot=asc["q_rot"][:, :Mc],
                        k_rot=asc["k_rot"][:, :Mc],
                        v_curr=asc["v"][:, :Mc],
                        kw_layer=kw_l,
                        vw_layer=vw_l,
                        S_pref=S_pref,
                        out=self.o_loc[cp][t][:, :Mc],
                        recompute_basis=recompute,
                        stream=st,
                        sparse_max_k=mk,
                    )

        for cp in range(2):
            peer_cp = 1 - cp
            Mc, Mp = M_cp[cp], M_cp[peer_cp]
            for t, dev in enumerate(self.groups[cp]):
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
        for cp in range(self.cp_size):
            for t in range(self.tp_size):
                self._buffers[cp][t].clear()
                if self.ws_loc[cp][t] is not None:
                    self.ws_loc[cp][t].clear_graphs()
                if self.ws_rem[cp][t] is not None:
                    self.ws_rem[cp][t].clear_graphs()
        self._prefix_sig = None
        self._prefix_len_full = 0
        self._prefix_len_compact = 0
        self._compact_slices = []
        self._recompute_basis = True


class UnifiedRealitaSM120Engine(nn.Module):
    """ONE unified SM120 Causal Transformer Engine for 1 / 2 / 4 / 8 GPUs (`TP x CP` mesh)."""

    def __init__(
        self,
        transformer_dir: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        *,
        tp_size: int | None = None,
        cp_size: int | None = None,
        do_rht: bool = True,
        max_m: int = 6144,
        step_mode: str = "b4_4fwd",
    ):
        super().__init__()
        MiniMaxH3RotaryPosEmbed, MiniMaxH3TokenRefiner, MiniMaxH3TransformerOutput = _import_minimax_h3_blocks()
        self._output_cls = MiniMaxH3TransformerOutput

        self.tr_dir = Path(transformer_dir) if transformer_dir is not None else resolve_realita_transformer_dir()
        self.devs = tuple(int(d) for d in devs)
        self.tp_size, self.cp_size, self.groups = resolve_mesh(self.devs, tp_size=tp_size, cp_size=cp_size)
        self.n_devs = self.tp_size * self.cp_size
        self.lead_dev = self.devs[0]
        self.max_m = int(max_m)
        self.max_m_cp = (self.max_m + 1) // 2 + 128 if self.cp_size == 2 else self.max_m
        self.step_mode = str(step_mode)

        if self.n_devs > 1:
            dev_arr = (ctypes.c_int * self.n_devs)(*self.devs)
            _check(_lib().realita_enable_p2p(self.n_devs, dev_arr), "realita_enable_p2p(mesh)")

        store0 = RealitaNVFP4WeightStore(self.tr_dir, devs=self.groups[0], do_rht=do_rht)
        stores = [store0]
        for cp in range(1, self.cp_size):
            stores.append(store0.clone_to_devs(self.groups[cp]))
        self.stores = tuple(stores)

        self.num_layers = store0.num_layers
        self.hidden_size = store0.hidden_size
        self.heads_local = store0.heads_local
        self.inner_local = store0.inner_local
        self.ffn_local = store0.ffn_local

        pipes = [RealitaTPPipeline(self.stores[0], max_m=self.max_m)]
        for cp in range(1, self.cp_size):
            pipes.append(RealitaTPPipeline(self.stores[cp], max_m=self.max_m_cp))
        self.pipes = tuple(pipes)
        self.pipe = self.pipes[0]

        cfg = json.loads((self.tr_dir / "config.json").read_text())
        self.norm_eps = float(cfg["norm_eps"])
        self.qk_norm_eps = float(cfg["qk_norm_eps"])
        self.final_norm_eps = float(cfg["final_norm_eps"])
        sd = store0.non_block_sd
        video_patch_dim = int(sd["proj_in.weight"].shape[1])
        audio_dim = int(sd["audio_proj_in.weight"].shape[1])
        text_dim = int(sd["context_embedder.weight"].shape[1])

        self.adaln_cache = RealitaAdaLNCache.build_or_load(self.tr_dir, step_mode=self.step_mode)
        self.adaln_by_cp = [
            [self.adaln_cache.to_device(d) for d in self.groups[cp]] for cp in range(self.cp_size)
        ]

        with torch.cuda.device(self.lead_dev):
            self.proj_in = nn.Linear(video_patch_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.audio_proj_in = nn.Linear(audio_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.context_embedder = nn.Linear(text_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.token_refiner = MiniMaxH3TokenRefiner(
                hidden_size=self.hidden_size,
                num_attention_heads=store0.num_heads,
                attention_head_dim=store0.head_dim,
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
            store0.non_block_sd.clear()

        self.attn_scratch: list[list[dict[str, torch.Tensor]]] = [[] for _ in range(self.cp_size)]
        for cp in range(self.cp_size):
            m_cap = self.max_m if cp == 0 else self.max_m_cp
            for dev in self.groups[cp]:
                with torch.cuda.device(dev):
                    self.attn_scratch[cp].append({
                        "q_rot": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        "k_rot": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        "k_pre": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                        "v": torch.empty((1, m_cap, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    })

        self.transformer_blocks = [None] * self.num_layers
        self.stage_timings_ms: dict[str, float] = {}
        self._ptr_tables = {
            1: self._build_ptr_table(1),
            self.cp_size: self._build_ptr_table(self.cp_size),
        }
        print(
            f"[UnifiedRealitaSM120Engine] Ready: mesh=TP{self.tp_size}xCP{self.cp_size} "
            f"devs={self.devs} H_local={self.heads_local}",
            flush=True,
        )

    def nvfp4_tensors(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for s in self.stores:
            out.extend(s.nvfp4_tensors())
        return out

    def _build_ptr_table(self, active_cps: int) -> dict[str, Any]:
        n = self.tp_size * active_cps
        VP = ctypes.c_void_p * n
        IntArr = ctypes.c_int * n
        flat = [(cp, t) for cp in range(active_cps) for t in range(self.tp_size)]
        tbl: dict[str, Any] = {
            "n": n, "VP": VP, "IntArr": IntArr,
            "devs": IntArr(*[self.groups[cp][t] for cp, t in flat]),
            "streams": VP(*[self.pipes[cp].compute_streams[t].cuda_stream for cp, t in flat]),
            "x": VP(*[self.pipes[cp].bufs[t]["x"].data_ptr() for cp, t in flat]),
            "proj": VP(*[self.pipes[cp].bufs[t]["local_projection"].data_ptr() for cp, t in flat]),
            "lnorm": VP(*[self.pipes[cp].bufs[t]["local_norm"].data_ptr() for cp, t in flat]),
            "qkv": VP(*[self.pipes[cp].bufs[t]["qkv"].data_ptr() for cp, t in flat]),
            "up": VP(*[self.pipes[cp].bufs[t]["up"].data_ptr() for cp, t in flat]),
            "act": VP(*[self.pipes[cp].bufs[t]["act"].data_ptr() for cp, t in flat]),
            "qrot": VP(*[self.attn_scratch[cp][t]["q_rot"].data_ptr() for cp, t in flat]),
            "krot": VP(*[self.attn_scratch[cp][t]["k_rot"].data_ptr() for cp, t in flat]),
            "kpre": VP(*[self.attn_scratch[cp][t]["k_pre"].data_ptr() for cp, t in flat]),
            "null": VP(*([0] * n)),
            "v": VP(*[self.attn_scratch[cp][t]["v"].data_ptr() for cp, t in flat]),
            "n1_0": VP(*[self.stores[cp].norms[0, t]["norm1"].data_ptr() for cp, t in flat]),
            "sh_0": VP(*[self.adaln_by_cp[cp][t]["layers"][0][0].data_ptr() for cp, t in flat]),
            "sc_0": VP(*[self.adaln_by_cp[cp][t]["layers"][0][1].data_ptr() for cp, t in flat]),
            "layers": [],
        }
        for li in range(self.num_layers):
            d = {
                "nq": VP(*[self.stores[cp].norms[li, t]["norm_q"].data_ptr() for cp, t in flat]),
                "nk": VP(*[self.stores[cp].norms[li, t]["norm_k"].data_ptr() for cp, t in flat]),
                "n2": VP(*[self.stores[cp].norms[li, t]["norm2"].data_ptr() for cp, t in flat]),
                "g_msa": VP(*[self.adaln_by_cp[cp][t]["layers"][li][2].data_ptr() for cp, t in flat]),
                "sh_mlp": VP(*[self.adaln_by_cp[cp][t]["layers"][li][3].data_ptr() for cp, t in flat]),
                "sc_mlp": VP(*[self.adaln_by_cp[cp][t]["layers"][li][4].data_ptr() for cp, t in flat]),
                "g_mlp": VP(*[self.adaln_by_cp[cp][t]["layers"][li][5].data_ptr() for cp, t in flat]),
            }
            if li + 1 < self.num_layers:
                d["n1_next"] = VP(*[self.stores[cp].norms[li + 1, t]["norm1"].data_ptr() for cp, t in flat])
                d["sh_next"] = VP(*[self.adaln_by_cp[cp][t]["layers"][li + 1][0].data_ptr() for cp, t in flat])
                d["sc_next"] = VP(*[self.adaln_by_cp[cp][t]["layers"][li + 1][1].data_ptr() for cp, t in flat])
            tbl["layers"].append(d)
        return tbl

    def synchronize_all(self) -> None:
        for p in self.pipes:
            p.synchronize()

    def create_kv_cache(
        self,
        plan,
        *,
        attn_backend: str = "deco_compact",
        dense_layers: tuple[int, ...] = (0, 1, 48, 49),
        latest_history_frames: int = 2,
        max_kv: int = 24576,
    ) -> UnifiedSM120KVCache:
        return UnifiedSM120KVCache(
            num_blocks=self.num_layers,
            plan=plan,
            groups=self.groups,
            heads_local=self.heads_local,
            attn_backend=attn_backend,
            dense_layers=dense_layers,
            latest_history_frames=latest_history_frames,
            max_kv=max_kv,
            max_sq_full=self.max_m,
            max_sq_cp=self.max_m_cp,
        )

    def _mesh_gather(self, layer: int, stage: int, active_cps: int, rows_by_cp: list[list[int]], offs_by_cp: list[list[int]]) -> None:
        if active_cps == 1:
            self.pipes[0].gather(layer, stage, rows_by_cp[0], offs_by_cp[0])
        else:
            gather_dual(self.pipes[0], self.pipes[1], layer, stage, rows_by_cp[0], offs_by_cp[0], rows_by_cp[1], offs_by_cp[1])

    def _mesh_row_project(self, layer: int, key: int, active_cps: int, rows_by_cp: list[list[int]], offs_by_cp: list[list[int]]) -> None:
        if active_cps == 1:
            self.pipes[0].row_project(layer, key, rows_by_cp[0], offs_by_cp[0])
        else:
            row_project_dual(self.pipes[0], self.pipes[1], layer, key, rows_by_cp[0], offs_by_cp[0], rows_by_cp[1], offs_by_cp[1])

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
        kv_cache: UnifiedSM120KVCache,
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
        active_cps = 1 if streaming_mode == "condition" else self.cp_size
        pos_cpu_for_sparse = position_ids.detach().cpu() if (streaming_mode == "chunk" and kv_cache.use_intra_sparse) else None
        aud_cpu_for_sparse = audio_indices.detach().cpu() if (streaming_mode == "chunk" and kv_cache.use_intra_sparse) else None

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
            if prefix_pos.numel() > 0 and not kv_cache.prefix_cache_is_valid(active_cps):
                cos_p_0, sin_p_0 = self.rope(prefix_pos)
                cos_p_0 = cos_p_0.float().contiguous()
                sin_p_0 = sin_p_0.float().contiguous()
            else:
                cos_p_0 = sin_p_0 = None
            adaln_idx_0, t_idx_0 = self.adaln_cache.map_timesteps(timestep, timestep_indices, token_tags)

        torch.cuda.current_stream(self.lead_dev).synchronize()
        packed_2d = packed[0]

        if active_cps == 1:
            M_cp = (M,)
            cp_base = (0,)
        else:
            M0 = M // 2
            M_cp = (M0, M - M0)
            cp_base = (0, M0)

        rows_by_cp, offs_by_cp = [], []
        adaln_cp: list[list[torch.Tensor]] = [[] for _ in range(active_cps)]
        cos_q_cp: list[list[torch.Tensor]] = [[] for _ in range(active_cps)]
        sin_q_cp: list[list[torch.Tensor]] = [[] for _ in range(active_cps)]
        cos_p_cp: list[list[torch.Tensor]] = [[] for _ in range(active_cps)]
        sin_p_cp: list[list[torch.Tensor]] = [[] for _ in range(active_cps)]

        for cp in range(active_cps):
            Mc = M_cp[cp]
            base = cp_base[cp]
            r_list, o_list = self.pipes[cp].split_rows(Mc)
            rows_by_cp.append(r_list)
            offs_by_cp.append(o_list)
            cq_s = cos_q_0[base : base + Mc]
            sq_s = sin_q_0[base : base + Mc]
            for t, dev in enumerate(self.groups[cp]):
                st = self.pipes[cp].compute_streams[t]
                r0 = base + o_list[t]
                r1 = r0 + r_list[t]
                with torch.cuda.device(dev), torch.cuda.stream(st):
                    self.pipes[cp].bufs[t]["x"][: r_list[t]].copy_(packed_2d[r0:r1], non_blocking=True)
                    adaln_cp[cp].append(adaln_idx_0[r0:r1].to(dev, non_blocking=True).contiguous())
                    cos_q_cp[cp].append(cq_s.to(dev, non_blocking=True).contiguous())
                    sin_q_cp[cp].append(sq_s.to(dev, non_blocking=True).contiguous())
                    if cos_p_0 is not None:
                        cos_p_cp[cp].append(cos_p_0.to(dev, non_blocking=True).contiguous())
                        sin_p_cp[cp].append(sin_p_0.to(dev, non_blocking=True).contiguous())

        t_pref0 = time.perf_counter() if profile else 0.0
        kv_cache.prepare_prefix_and_sparse(
            cos_p_cp, sin_p_cp, [self.pipes[cp].compute_streams for cp in range(active_cps)],
            M_cp, active_cps=active_cps, q_pos_cpu=pos_cpu_for_sparse, audio_indices_cpu=aud_cpu_for_sparse,
        )
        kv_cache.ensure_persist_buffers(M, active_cps=active_cps)
        if profile:
            self.synchronize_all()
            t_pref_ms = (time.perf_counter() - t_pref0) * 1000.0
        else:
            t_pref_ms = 0.0

        tbl = self._ptr_tables[active_cps]
        n = tbl["n"]
        VP, IntArr = tbl["VP"], tbl["IntArr"]
        m_full = IntArr(*[M_cp[cp] for cp in range(active_cps) for _ in range(self.tp_size)])
        m_rows = IntArr(*[r for r_list in rows_by_cp for r in r_list])
        cq_ptrs = VP(*[cos_q_cp[cp][t].data_ptr() for cp in range(active_cps) for t in range(self.tp_size)])
        sq_ptrs = VP(*[sin_q_cp[cp][t].data_ptr() for cp in range(active_cps) for t in range(self.tp_size)])
        idx_ptrs = VP(*[adaln_cp[cp][t].data_ptr() for cp in range(active_cps) for t in range(self.tp_size)])
        kpre_ptrs = tbl["kpre"] if kv_cache._persist else tbl["null"]

        fused_ops.rmsnorm_adaln_batch(
            n, tbl["devs"], tbl["x"], tbl["n1_0"], tbl["sh_0"], tbl["sc_0"],
            idx_ptrs, tbl["lnorm"], m_rows, self.hidden_size, self.norm_eps, tbl["streams"],
        )

        prof = {"gather": 0.0, "qkv_rope": 0.0, "attn": 0.0, "row_proj": 0.0, "elem": 0.0}
        for layer in range(self.num_layers):
            lp = tbl["layers"][layer]

            if profile:
                self.synchronize_all()
                _t = time.perf_counter()
            self._mesh_gather(layer, 0, active_cps, rows_by_cp, offs_by_cp)
            if profile:
                self.synchronize_all()
                prof["gather"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if active_cps == 2 and layer > 0:
                for cp in range(2):
                    for t, dev in enumerate(self.groups[cp]):
                        with torch.cuda.device(dev):
                            self.pipes[cp].compute_streams[t].wait_event(kv_cache.ev_peer_read_done[cp][t])
            fused_ops.qkv_qknorm_rope_batch(
                n, tbl["devs"], tbl["qkv"], lp["nq"], lp["nk"], cq_ptrs, sq_ptrs,
                tbl["qrot"], tbl["krot"], kpre_ptrs, tbl["v"],
                m_full, self.heads_local, self.qk_norm_eps, tbl["streams"],
            )
            if profile:
                self.synchronize_all()
                prof["qkv_rope"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            kv_cache.attend_layer(layer, M_cp, self.attn_scratch, self.pipes, active_cps=active_cps)
            if profile:
                self.synchronize_all()
                prof["attn"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            self._mesh_row_project(layer, 0, active_cps, rows_by_cp, offs_by_cp)
            if profile:
                self.synchronize_all()
                prof["row_proj"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            fused_ops.residual_rmsnorm_adaln_batch(
                n, tbl["devs"], tbl["x"], tbl["proj"], lp["g_msa"], lp["n2"],
                lp["sh_mlp"], lp["sc_mlp"], idx_ptrs, tbl["lnorm"],
                m_rows, self.hidden_size, self.norm_eps, tbl["streams"],
            )
            if profile:
                self.synchronize_all()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            self._mesh_gather(layer, 1, active_cps, rows_by_cp, offs_by_cp)
            if profile:
                self.synchronize_all()
                prof["gather"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            fused_ops.swiglu_batch(n, tbl["devs"], tbl["up"], tbl["act"], m_full, self.ffn_local, tbl["streams"])
            if profile:
                self.synchronize_all()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            self._mesh_row_project(layer, 1, active_cps, rows_by_cp, offs_by_cp)
            if profile:
                self.synchronize_all()
                prof["row_proj"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if layer + 1 < self.num_layers:
                fused_ops.residual_rmsnorm_adaln_batch(
                    n, tbl["devs"], tbl["x"], tbl["proj"], lp["g_mlp"], lp["n1_next"],
                    lp["sh_next"], lp["sc_next"], idx_ptrs, tbl["lnorm"],
                    m_rows, self.hidden_size, self.norm_eps, tbl["streams"],
                )
            else:
                fused_ops.residual_only_batch(
                    n, tbl["devs"], tbl["x"], tbl["proj"], lp["g_mlp"],
                    idx_ptrs, m_rows, self.hidden_size, tbl["streams"],
                )
            if profile:
                self.synchronize_all()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

        self.synchronize_all()
        if profile:
            prof["prefix_prep"] = t_pref_ms
            prof["total"] = (time.perf_counter() - t_all0) * 1000.0
            self.stage_timings_ms = prof

        if streaming_mode == "condition":
            kv_cache.broadcast_condition_entry_to_cp1(self.pipes[0].compute_streams)
            return None

        with torch.cuda.device(self.lead_dev):
            parts = [
                self.pipes[cp].bufs[t]["x"][: rows_by_cp[cp][t]].to(self.lead_dev)
                for cp in range(active_cps)
                for t in range(self.tp_size)
            ]
            out_x = torch.cat(parts, dim=0).unsqueeze(0)
            out_shift = self.adaln_by_cp[0][0]["out_shift"].index_select(0, t_idx_0.long())
            out_scale = self.adaln_by_cp[0][0]["out_scale"].index_select(0, t_idx_0.long())
            normed = F.rms_norm(out_x, (self.hidden_size,), self.norm_out_weight, self.final_norm_eps)
            normed = (normed * (1.0 + out_scale.unsqueeze(0)) + out_shift.unsqueeze(0)).to(torch.bfloat16)

            v_in = normed.index_select(1, video_indices)
            a_in = normed.index_select(1, audio_indices)
            video_output = self.proj_out(v_in)
            audio_output = self.audio_proj_out(a_in)

        if not return_dict:
            return video_output, audio_output
        return self._output_cls(sample=video_output, audio_sample=audio_output)

    @torch.inference_mode()
    def generate_chunks(
        self,
        *,
        prefix: dict[str, Any],
        prompt: str,
        global_prompt: str = "",
        width: int = 768,
        height: int = 1344,
        n_chunks: int = 4,
        mode: str = "ref2va",
        seed: int = 42,
        vae: Any = None,
        qwen_enc: Any = None,
        reset_kv: bool = True,
        abort_check: Any = None,
        attn_backend: str = "deco_compact",
    ) -> dict[str, Any]:
        """Hot resident window generation hook for `rh_infinite.serve.adapters.RealitaEngineAdapter`."""
        import numpy as np
        from PIL import Image
        from types import SimpleNamespace

        from .live_plan import REF_VIDEO_KEY, LiveStreamingPlan
        from .vae_parallel import LiveAVDecoder

        cfg_mod = require_sensenova_realita("config")
        pack_mod = require_sensenova_realita("packing")
        sched_mod = require_sensenova_realita("scheduler")
        stream_mod = require_sensenova_realita("streaming")
        ref_img_mod = require_sensenova_realita("models.reference_image")

        build_row_timesteps = pack_mod.build_row_timesteps
        H3Sigma = sched_mod.H3Sigma
        H3State = sched_mod.H3State
        RenoiseScheduler = sched_mod.RenoiseScheduler
        GLOBAL_KEY = stream_mod.GLOBAL_KEY
        REFERENCE_KEY = stream_mod.REFERENCE_KEY
        chunk_key = stream_mod.chunk_key
        prompt_key = stream_mod.prompt_key

        if vae is None or qwen_enc is None:
            raise ValueError("generate_chunks requires resident `vae` and `qwen_enc` instances")

        d0 = self.lead_dev
        chunk_size = 5
        n_emit = max(1, int(n_chunks))
        mode_l = str(mode or "ref2va").strip().lower()
        t_qwen = 0.0
        t_dit = 0.0
        t_vae = 0.0

        # Extract pre-encoded reference image rows & geometries from prefix
        ref_v_list: list[torch.Tensor] = []
        ref_geoms: list[Any] = []
        for item in prefix.get("ref_img_latents") or []:
            if isinstance(item, tuple) and len(item) == 2:
                ref_v_list.append(item[0].to(d0, dtype=torch.bfloat16))
                ref_geoms.append(item[1])
            elif isinstance(item, torch.Tensor):
                ref_v_list.append(item.to(d0, dtype=torch.bfloat16))
                ref_geoms.append(
                    pack_mod.ImageReferenceGeometry(latent_height=height // 16, latent_width=width // 16)
                )
        if not ref_v_list:
            raise ValueError("Prefix must include at least one encoded reference image")
        ref_v_rows = torch.cat(ref_v_list, dim=1).contiguous()

        ref_a_list = prefix.get("ref_aud_latents") or []
        use_ref_aud = (mode_l == "refa2va") and len(ref_a_list) > 0
        ref_a_rows = ref_a_list[0].to(d0, dtype=torch.bfloat16) if use_ref_aud else None
        n_ref_a_lat = (int(ref_a_rows.shape[1]) // 2) if ref_a_rows is not None else 0

        pil_refs = [
            ref_img_mod.prepare_reference_image(Image.open(p).convert("RGB"), width, height)
            for p in (prefix.get("ref_image_paths") or [])
        ]
        if not pil_refs:
            pil_refs = [Image.new("RGB", (width, height), (128, 128, 128))]

        g_text = (global_prompt or prefix.get("base_prompt") or prompt or "").strip()
        if "<Picture 1>" not in g_text:
            g_text = (
                "subject_definitions:\n"
                "<Picture 1> serves as the visual reference for [Shot 1].\n"
                "<Subject 1> is the person depicted in <Picture 1>.\n\n"
                f"summary:\n{g_text}\n"
            )
        m_text = (prompt or g_text).strip()

        srv_state = getattr(self, "_serve_session", None)
        sig_key = (prefix.get("prefix_id"), width, height, mode_l)
        need_init = reset_kv or (srv_state is None) or (srv_state.get("sig") != sig_key)

        empty_p = torch.empty((1, 0, 5120), device=d0, dtype=torch.bfloat16)
        gen = torch.Generator(device=d0).manual_seed(int(seed))

        if need_init:
            if srv_state is not None and srv_state.get("kv") is not None:
                srv_state["kv"].clear()
            tq0 = time.perf_counter()
            g_emb, g_tags = qwen_enc.encode_reference_prompt(g_text, pil_refs, 1 if use_ref_aud else 0)
            t_qwen += time.perf_counter() - tq0

            base_pol = cfg_mod.AttentionConfig()
            policy = SimpleNamespace(
                chunk_size=chunk_size,
                sink_chunk_num=int(base_pol.sink_chunk_num),
                latest_chunk_num=int(base_pol.latest_chunk_num),
                audio_latest_chunk_num=4,
                media_rope_max_chunk_offset=int(base_pol.media_rope_max_chunk_offset),
                sink_text_condition=bool(base_pol.sink_text_condition),
                sink_ref_condition=bool(base_pol.sink_ref_condition),
                motion_prompt_origin=int(base_pol.motion_prompt_origin),
                media_origin=int(base_pol.media_origin),
            )
            plan = LiveStreamingPlan(
                global_token_tags=g_tags,
                references=ref_geoms,
                num_reference_audio_latents=n_ref_a_lat,
                latent_height=height // 16,
                latent_width=width // 16,
                policy=policy,
            )
            kv = self.create_kv_cache(plan, attn_backend=attn_backend, dense_layers=(0,), latest_history_frames=2)
            av_dec = LiveAVDecoder(vae, width=width, height=height, chunk_size=chunk_size)

            td0 = time.perf_counter()
            g_lay = plan.global_layout()
            ts, ti = build_row_timesteps(
                g_lay, video_timestep=1.0, audio_timestep=1.0, condition_video_timestep=1.0, condition_audio_timestep=1.0
            )
            kv.prepare(GLOBAL_KEY, (), persist=True)
            self(
                None, g_emb.to(d0, dtype=torch.bfloat16), ts.to(d0), ti.to(d0),
                g_lay.token_tags, g_lay.position_ids, g_lay.video_indices, g_lay.audio_indices, g_lay.text_indices,
                kv_cache=kv, streaming_mode="condition",
            )
            ref_lay = plan.reference_layout()
            ts, ti = build_row_timesteps(
                ref_lay, video_timestep=1.0, audio_timestep=1.0, condition_video_timestep=0.999, condition_audio_timestep=1.0
            )
            kv.prepare(REFERENCE_KEY, (GLOBAL_KEY,), persist=True)
            ref_noise = torch.randn(ref_v_rows.shape, generator=gen, device=d0, dtype=torch.float32)
            cond_v_aug = (0.999 * ref_v_rows.float() + 0.001 * ref_noise).to(torch.bfloat16)
            self(
                None, empty_p, ts.to(d0), ti.to(d0),
                ref_lay.token_tags, ref_lay.position_ids, ref_lay.video_indices, ref_lay.audio_indices, ref_lay.text_indices,
                condition_video_states=cond_v_aug, condition_audio_states=ref_a_rows,
                kv_cache=kv, streaming_mode="condition",
            )
            kv.register_ref_video_view(REFERENCE_KEY, REF_VIDEO_KEY, plan.num_reference_video_rows)
            self.synchronize_all()
            t_dit += time.perf_counter() - td0

            srv_state = {"sig": sig_key, "plan": plan, "kv": kv, "av_dec": av_dec, "chunk_idx": 0}
            self._serve_session = srv_state

        plan = srv_state["plan"]
        kv = srv_state["kv"]
        av_dec = srv_state["av_dec"]
        chunk_idx = int(srv_state["chunk_idx"])

        # Encode & prefill motion prompt for this window
        tq0 = time.perf_counter()
        if hasattr(qwen_enc, "encode_text"):
            try:
                m_emb, m_tags = qwen_enc.encode_text(m_text, bucket_len=128)
            except TypeError:
                m_emb, m_tags = qwen_enc.encode_text(m_text)
        else:
            raise RuntimeError("qwen_enc does not expose encode_text")
        t_qwen += time.perf_counter() - tq0

        td0 = time.perf_counter()
        seg_id = plan.add_motion_segment(chunk_idx, m_tags, use_ref_audio=use_ref_aud)
        p_lay = plan.prompt_layout(seg_id)
        ts, ti = build_row_timesteps(
            p_lay, video_timestep=1.0, audio_timestep=1.0, condition_video_timestep=1.0, condition_audio_timestep=1.0
        )
        kv.prepare(prompt_key(seg_id), plan.fixed_keys(use_ref_audio=use_ref_aud), persist=True)
        self(
            None, m_emb.to(d0, dtype=torch.bfloat16), ts.to(d0), ti.to(d0),
            p_lay.token_tags, p_lay.position_ids, p_lay.video_indices, p_lay.audio_indices, p_lay.text_indices,
            kv_cache=kv, streaming_mode="condition",
        )
        self.synchronize_all()
        t_dit += time.perf_counter() - td0

        sched = RenoiseScheduler(video_shift=5.0, audio_shift=3.0).set_timesteps(4, d0)
        b4_v = torch.tensor(list(B4_VIDEO_SIGMAS), device=d0, dtype=torch.float32)
        b4_a = torch.tensor(list(B4_AUDIO_SIGMAS), device=d0, dtype=torch.float32)
        use_b4 = self.step_mode == "b4_4fwd"

        # First chunk of a fresh session prebuffers 1 lookahead chunk before emitting
        chunks_to_run = n_emit + (1 if chunk_idx == 0 else 0)
        rgb_parts: list[np.ndarray] = []
        wav_parts: list[np.ndarray] = []

        for _ in range(chunks_to_run):
            if callable(abort_check) and abort_check():
                break
            td0 = time.perf_counter()
            c_lay = plan.chunk_layout(chunk_idx)
            n_v = int(c_lay.video_indices.numel())
            n_a = int(c_lay.audio_indices.numel())
            state = H3State(
                torch.randn((1, n_v, 96), generator=gen, device=d0, dtype=torch.float32),
                torch.randn((1, n_a, 32), generator=gen, device=d0, dtype=torch.float32),
            )
            do_clean = (not use_b4) or (chunk_idx == 0)
            for step_i in range(4):
                if use_b4:
                    sig = H3Sigma(video=b4_v[step_i : step_i + 1], audio=b4_a[step_i : step_i + 1])
                    nsig = H3Sigma(video=b4_v[step_i + 1 : step_i + 2], audio=b4_a[step_i + 1 : step_i + 2])
                else:
                    sig = sched.sigma_at(step_i, 1)
                    nsig = sched.sigma_at(step_i + 1, 1)
                is_last = step_i == 3
                persist_now = (not do_clean) and is_last
                ts, ti = build_row_timesteps(
                    c_lay, video_timestep=1.0 - float(sig.video[0]), audio_timestep=1.0 - float(sig.audio[0])
                )
                kv.prepare(
                    chunk_key(chunk_idx) if persist_now else ("noisy", chunk_idx),
                    plan.noisy_prefix_keys(chunk_idx),
                    persist=persist_now,
                )
                out = self(
                    state.video.to(torch.bfloat16), empty_p, ts.to(d0), ti.to(d0),
                    c_lay.token_tags, c_lay.position_ids, c_lay.video_indices, c_lay.audio_indices, c_lay.text_indices,
                    audio_hidden_states=state.audio.to(torch.bfloat16),
                    kv_cache=kv, streaming_mode="chunk", chunk_index=chunk_idx,
                )
                pred = H3State(-out.sample.float(), -out.audio_sample.float())
                if not is_last:
                    sn = H3State(
                        torch.randn(state.video.shape, generator=gen, device=d0, dtype=torch.float32),
                        torch.randn(state.audio.shape, generator=gen, device=d0, dtype=torch.float32),
                    )
                    state = sched.step(state, pred, sig, nsig, sn)
                else:
                    state = sched._step_to(state, pred, sig, sig.zeros_like())

            if do_clean:
                ts_c, ti_c = build_row_timesteps(c_lay, video_timestep=1.0, audio_timestep=1.0)
                kv.prepare(chunk_key(chunk_idx), plan.clean_prefix_keys(chunk_idx), persist=True)
                self(
                    state.video.to(torch.bfloat16), empty_p, ts_c.to(d0), ti_c.to(d0),
                    c_lay.token_tags, c_lay.position_ids, c_lay.video_indices, c_lay.audio_indices, c_lay.text_indices,
                    audio_hidden_states=state.audio.to(torch.bfloat16),
                    kv_cache=kv, streaming_mode="chunk", chunk_index=chunk_idx,
                )
            kv.finish_chunk(chunk_idx)
            plan.prune_old_chunks(chunk_idx)
            self.synchronize_all()
            t_dit += time.perf_counter() - td0

            tv0 = time.perf_counter()
            emitted = av_dec.push_chunk(state.video, state.audio)
            t_vae += time.perf_counter() - tv0
            if emitted is not None:
                rgb_u8, wave_t = emitted
                rgb_parts.append(rgb_u8.copy())
                wav_parts.append(wave_t.numpy().copy())
            chunk_idx += 1

        srv_state["chunk_idx"] = chunk_idx
        rgb_np = np.concatenate(rgb_parts, axis=0) if rgb_parts else np.zeros((17, height, width, 3), dtype=np.uint8)
        wav_np = np.concatenate(wav_parts, axis=1) if wav_parts else np.zeros((2, int(round(17 / 24.0 * 32000))), dtype=np.float32)
        return {
            "rgb": rgb_np,
            "wav": wav_np,
            "sample_rate": 32000,
            "timing": {
                "qwen_s": round(t_qwen, 4),
                "dit_s": round(t_dit, 4),
                "vae_s": round(t_vae, 4),
            },
        }

    def close(self) -> None:
        srv_state = getattr(self, "_serve_session", None)
        if srv_state is not None and srv_state.get("kv") is not None:
            try:
                srv_state["kv"].clear()
            except Exception:
                pass
            self._serve_session = None
        for p in self.pipes:
            p.close()
        for s in self.stores:
            s.close()


__all__ = [
    "B4_AUDIO_SIGMAS",
    "B4_VIDEO_SIGMAS",
    "UnifiedRealitaSM120Engine",
    "UnifiedSM120KVCache",
    "build_adaptive_ref_geoms",
    "resolve_mesh",
]
