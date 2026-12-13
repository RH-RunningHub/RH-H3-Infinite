"""Block-Sparse Asymmetric (Sq, Skv) sm120 FP8-PV DeCo-Attention (128x128 tile-level static index table).

Zero modification to NVIDIA deco_attention library or MMA/SMEM/softmax pipelines:
  - Each query tile `qt in [0, nTq)` visits an arbitrary list of `cnt[qt]` key tiles stored in
    `tile_idx[qt, 0..cnt[qt]-1]` (int32, `shape=[nTq, max_k]`).
  - If the partial tail tile `nTk - 1` (when `Skv % 128 != 0`) is included for `qt`, it MUST be placed
    at the last slot `cnt[qt] - 1`, with `tail_lim[qt] = (Skv - 1) % 128 + 1` (else `128`).
  - Returns exact BF16 `O [B, Sq, H, 128]` AND FP32 `stats [B, Sq, H, 2] = (anc_log2, l_sum)`
    for exact CP2 Ring-Attention LSE merge (`merge6_lse_bf16` / `merge2_lse_bf16`) & 100% CUDA-Graph safe!
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import Float32, Int32, Int64

from . import ensure_deco_importable

ensure_deco_importable()

from deco_attention.common.mem import load_invariant  # noqa: E402
from deco_attention.runtime import compiled, current_stream, gmem_ptr  # noqa: E402
from deco_attention.sm120.fp8pv.epilogue import store_rows  # noqa: E402
from deco_attention.sm120.fp8pv.kernel import (  # noqa: E402
    barrier_cta_sync,
    cta_state,
    issue_tile,
    last_pv_phase,
    last_qk_phase,
    load_operands,
    loop_phase,
    pass_turn,
    qk_phase,
    softmax_init,
    softmax_step,
    stage_next,
    start_ring,
)
from deco_attention.sm120.fp8pv.layout import (  # noqa: E402
    EP,
    K_STEPS,
    KA_BYTES,
    KT,
    NTHR,
    QT,
    SF_BYTES,
    SMEM_BYTES,
    STAGE_BYTES,
    STAGES,
)
from deco_attention.sm120.fp8pv.mma import DIST  # noqa: E402
from .attn_asym import inv_row_sums_with_sums, store_stats  # noqa: E402


@cute.jit
def sparse_tile(j, row_base, n):
    """Fetch key tile index for step j of this CTA from L1-cached static int32 row `tile_idx[qt, :]`."""
    jj = cutlass.min(j, n - Int32(1))
    return load_invariant(Int32, row_base + Int64(jj) * 4)


@cute.jit
def first_stages_sparse(st, row_base, n):
    for tl in cutlass.range_constexpr(STAGES):
        phase = True if tl <= 1 else n >= tl
        has_k = Int32(1) if tl < 1 else Int32(tl < n)
        nvm = Int32(2 if tl == 2 else 0)
        if cutlass.const_expr(tl == 1):
            nvm = Int32(n == 1)
        vt = sparse_tile(Int32(max(tl - 1, 0)), row_base, n)
        if phase:
            issue_tile(
                st,
                tl,
                sparse_tile(Int32(tl), row_base, n),
                vt,
                has_k,
                Int32(1 if tl >= 1 else 0),
                sparse_tile(Int32(0), row_base, n) if tl == 2 else vt,
                vt,
                nvm,
                Int32(0),
            )


@cute.jit
def refill_first_sparse(st, old, row_base, n):
    if (old & 7) == 7:
        if Int32(2) < n:
            vt2 = sparse_tile(Int32(2), row_base, n)
            cute.arch.fence_proxy("async.shared", space="cta")
            issue_tile(
                st,
                0,
                sparse_tile(Int32(3), row_base, n),
                vt2,
                Int32(3 < n),
                Int32(1),
                vt2,
                vt2,
                Int32(n == 3),
                Int32(1),
            )


@cute.jit
def refill_loop_sparse(st, old, k, stage, row_base, n):
    if (old & 7) == 7:
        if k + Int32(2) < n:
            vt = sparse_tile(k + Int32(2), row_base, n)
            nvm = Int32(0)
            vma = vt
            if (k & 1) == 1:
                nvm = Int32(2)
                vma = sparse_tile(k + Int32(1), row_base, n)
            else:
                if k + Int32(2) == n - Int32(1):
                    nvm = Int32(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            issue_tile(
                st,
                stage,
                sparse_tile(k + Int32(3), row_base, n),
                vt,
                Int32(k + Int32(3) < n),
                Int32(1),
                vma,
                vt,
                nvm,
                ((k + Int32(2)) >> 1) & 1,
            )


@cute.jit
def run_phases_sparse(st, ops, row_base, n, tail_lim, Sq, Skv, H):
    nTq = (Sq + QT - 1) // QT
    nTk = (Skv + KT - 1) // KT
    start_ring(st, ops, H, nTk)
    if st.warp == 4:
        first_stages_sparse(st, row_base, n)
    if st.grp == 1:
        pass_turn(st)
    load_operands(st, ops, Sq, H, nTq)
    sm = softmax_init()
    nzp = Int32(0)
    acc = qk_phase(st, st.smem, (st.fbar, Int32(0)), st.turn)
    if n == Int32(1):
        sm = softmax_step(st, acc, sm, tail_lim)
    else:
        sm = softmax_step(
            st, acc, sm, KT, stage=0, refill=lambda old: refill_first_sparse(st, old, row_base, n)
        )
    sk_i = Int32(1)
    ph = Int32(0)
    for k in cutlass.range(1, n - Int32(1), unroll=1):
        nzp, sm = loop_phase(
            st, k, sk_i, ph, nzp, sm, lambda old: refill_loop_sparse(st, old, k, sk_i, row_base, n)
        )
        sk_i, ph = stage_next(sk_i, ph, STAGES)
    if n >= Int32(2):
        nzp, sm = last_qk_phase(st, n - Int32(1), nzp, sm, tail_lim)
    last_pv_phase(st, n, nzp)
    if st.grp == 0:
        pass_turn(st)
    return sm


@cute.kernel
def attn_asym_sparse_kernel(
    q_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    ss_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    tile_idx_ptr: cute.Pointer,
    tile_cnt_ptr: cute.Pointer,
    tail_lim_ptr: cute.Pointer,
    tma_atom_k: cute.CopyAtom,
    tma_k: cute.Tensor,
    tma_atom_v: cute.CopyAtom,
    tma_v: cute.Tensor,
    tma_atom_s: cute.CopyAtom,
    tma_s: cute.Tensor,
    tma_atom_m: cute.CopyAtom,
    tma_m: cute.Tensor,
    Sq: Int32,
    Skv: Int32,
    H: Int32,
    max_k: Int32,
):
    bid_, _, _ = cute.arch.block_idx()
    bid = Int32(bid_)
    tidx = Int32(cute.arch.thread_idx()[0])
    nTq = (Sq + QT - 1) // QT
    qt = bid % nTq
    hh = (bid // nTq) % H
    bb = bid // (nTq * H)
    st = cta_state(tidx, qt, hh, bb, DIST)

    n = load_invariant(Int32, tile_cnt_ptr.toint() + Int64(qt) * 4)
    tail_lim = load_invariant(Int32, tail_lim_ptr.toint() + Int64(qt) * 4)
    row_base = tile_idx_ptr.toint() + Int64(qt * max_k) * 4

    ops = (
        q_ptr, qsf_ptr, ss_ptr, flags_ptr,
        (tma_atom_k, tma_k, tma_atom_v, tma_v, tma_atom_s, tma_s, tma_atom_m, tma_m),
    )
    anc0, anc1, l0, l1, _ = run_phases_sparse(st, ops, row_base, n, tail_lim, Sq, Skv, H)
    f, l0_sum, l1_sum = inv_row_sums_with_sums(l0, l1, st.q)
    store_stats(anc0, anc1, l0_sum, l1_sum, st.g, st.q, st.warp, st.qt, stats_ptr.toint(), st.bb, st.hh, Sq, H)
    barrier_cta_sync(Int32(0), thread_count=NTHR)
    store_rows(
        st.O, f, load_invariant(Float32, vs_ptr.toint()),
        st.smem + st.grp * STAGE_BYTES + (st.warp & 3) * (16 * EP),
        st.g, st.q, st.lane, st.warp, st.qt, o_ptr.toint(), st.bb, st.hh, Sq, H, None,
    )


@cute.jit
def attn_asym_sparse_launch(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    ksf_ptr: cute.Pointer,
    ss_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    vm_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    tile_idx_ptr: cute.Pointer,
    tile_cnt_ptr: cute.Pointer,
    tail_lim_ptr: cute.Pointer,
    Sq: Int32,
    Skv: Int32,
    H: Int32,
    B: Int32,
    max_k: Int32,
    stream: cuda.CUstream,
):
    nTq = (Sq + QT - 1) // QT
    nTk = (Skv + KT - 1) // KT
    batch_kv = Int64(Skv) * H * 128
    lay_k = cute.make_layout((32, Skv, K_STEPS, H, B), stride=(1, H * 128, 32, 128, batch_kv))
    tma_atom_k, tma_k = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(k_ptr, lay_k),
        cute.make_composed_layout(
            cute.make_swizzle(1, 4, 3), 0, cute.make_layout((32, KT, K_STEPS), stride=(1, 32, KA_BYTES))
        ),
        (32, KT, K_STEPS),
    )
    lay_v = cute.make_layout((Skv, 128, H, B), stride=(H * 128, 1, 128, batch_kv))
    tma_atom_v, tma_v = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(v_ptr, lay_v),
        cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((KT, 128), stride=(128, 1))
        ),
        (KT, 128),
    )
    srows = 32 * K_STEPS
    lay_s = cute.make_layout(
        (nTk * srows, 16, H, B), stride=(16, 1, nTk * SF_BYTES, Int64(H) * nTk * SF_BYTES)
    )
    tma_atom_s, tma_s = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(ksf_ptr, lay_s),
        cute.make_layout((srows, 16), stride=(16, 1)),
        (srows, 16),
    )
    lay_m = cute.make_layout(
        (128, 8 * nTk, 2, H, B), stride=(1, 256, 128, 8 * nTk * 256, Int64(H) * nTk * (8 * 256))
    )
    tma_atom_m, tma_m = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(vm_ptr, lay_m),
        cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((128, 8, 2), stride=(1, 128, 1024))
        ),
        (128, 8, 2),
    )
    attn_asym_sparse_kernel(
        q_ptr, qsf_ptr, ss_ptr, vs_ptr, o_ptr, stats_ptr, flags_ptr,
        tile_idx_ptr, tile_cnt_ptr, tail_lim_ptr,
        tma_atom_k, tma_k, tma_atom_v, tma_v, tma_atom_s, tma_s, tma_atom_m, tma_m,
        Sq, Skv, H, max_k,
    ).launch(grid=(nTq * H * B, 1, 1), block=(NTHR, 1, 1), smem=SMEM_BYTES, stream=stream)


_COMPILED_SPARSE: dict = {}


def build_tile_table(
    tile_lists: list[list[int]],
    Skv: int,
    device: torch.device | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-qt active key-tile lists into contiguous int32 `(tile_idx, tile_cnt, tail_lim)` on GPU.

    Automatically sorts each row so if the partial tail tile `nTk - 1` (`Skv % 128 != 0`) is present,
    it is placed at the final index `cnt - 1` and `tail_lim[qt] = (Skv - 1) % 128 + 1` (else `128`).
    """
    nTq = len(tile_lists)
    nTk = (Skv + KT - 1) // KT
    partial_len = (Skv - 1) % KT + 1
    has_partial = (partial_len != KT)
    tail_id = nTk - 1

    norm_rows: list[list[int]] = []
    cnts: list[int] = []
    lims: list[int] = []
    max_k = 1
    for qt, raw in enumerate(tile_lists):
        uniq = sorted(set(int(t) for t in raw if 0 <= int(t) < nTk))
        if not uniq:
            uniq = [0]
        if has_partial and tail_id in uniq:
            # Ensure tail_id is strictly at the last index (already last since uniq is sorted!)
            assert uniq[-1] == tail_id
            lims.append(partial_len)
        else:
            lims.append(KT)
        # Rotate non-tail tiles by qt to prevent L2 bank hotspotting across concurrent CTAs!
        if len(uniq) > 2:
            body = uniq[:-1] if (has_partial and uniq[-1] == tail_id) else uniq
            rot = qt % len(body)
            body = body[rot:] + body[:rot]
            uniq = body + ([tail_id] if (has_partial and uniq[-1] == tail_id) else [])
        norm_rows.append(uniq)
        cnts.append(len(uniq))
        if len(uniq) > max_k:
            max_k = len(uniq)

    idx_t = torch.zeros((nTq, max_k), dtype=torch.int32)
    for qt, row in enumerate(norm_rows):
        idx_t[qt, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return (
        idx_t.to(device=device, non_blocking=False).contiguous(),
        torch.tensor(cnts, dtype=torch.int32, device=device).contiguous(),
        torch.tensor(lims, dtype=torch.int32, device=device).contiguous(),
    )


def run_attn_asym_sparse(
    *,
    q4: torch.Tensor,
    q_sf: torch.Tensor,
    score_scale: torch.Tensor,
    k4: torch.Tensor,
    k_sf: torch.Tensor,
    v8: torch.Tensor,
    v_mean: torch.Tensor,
    v8_scale: torch.Tensor,
    v_flags: torch.Tensor,
    o: torch.Tensor,
    stats: torch.Tensor,
    tile_idx: torch.Tensor,
    tile_cnt: torch.Tensor,
    tail_lim: torch.Tensor,
) -> None:
    B, Sq, H, _ = q4.shape
    Skv = k4.shape[1]
    max_k = int(tile_idx.shape[1])
    dev = q4.device
    stream = current_stream(dev)
    ptrs = [
        gmem_ptr(cutlass.Uint8, q4, 16),
        gmem_ptr(cutlass.Uint8, k4, 16),
        gmem_ptr(cutlass.Uint8, q_sf, 16),
        gmem_ptr(cutlass.Uint8, k_sf, 16),
        gmem_ptr(cutlass.Float32, score_scale, 16),
        gmem_ptr(cutlass.Uint8, v8, 16),
        gmem_ptr(cutlass.Float32, v8_scale, 16),
        gmem_ptr(cutlass.Uint8, v_mean, 16),
        gmem_ptr(cutlass.BFloat16, o, 16),
        gmem_ptr(cutlass.Float32, stats, 16),
        gmem_ptr(cutlass.Int32, v_flags, 16),
        gmem_ptr(cutlass.Int32, tile_idx, 16),
        gmem_ptr(cutlass.Int32, tile_cnt, 16),
        gmem_ptr(cutlass.Int32, tail_lim, 16),
    ]
    sizes = (Sq, Skv, H, B, max_k)
    args = (*ptrs, *(Int32(n) for n in sizes), stream)
    compiled(_COMPILED_SPARSE, (dev.index, "attn_sparse"), lambda: attn_asym_sparse_launch, *args)(*ptrs, *sizes, stream)
