"""Asymmetric (Sq, Skv) sm120 FP8-PV DeCo-Attention returning exact BF16 O [B, Sq, H, 128]
AND FP32 stats [B, Sq, H, 2] = (anc_log2, l_sum) for mathematically exact CP2 Ring-Attention merge."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import Float32, Int32, Int64

from . import ensure_deco_importable

ensure_deco_importable()

from deco_attention.common.expmath import RN  # noqa: E402
from deco_attention.common.mem import gptr, load_invariant  # noqa: E402
from deco_attention.runtime import compiled, current_stream, gmem_ptr, num_sms  # noqa: E402
from deco_attention.sm120.fp8pv.epilogue import PART_N, store_partials, store_rows  # noqa: E402
from deco_attention.sm120.fp8pv.kernel import (  # noqa: E402
    cta_state,
    first_stages,
    last_pv_phase,
    last_qk_phase,
    load_operands,
    loop_phase,
    pass_turn,
    qk_phase,
    refill_first,
    refill_loop,
    softmax_init,
    softmax_step,
    stage_next,
    start_ring,
)
from deco_attention.sm120.fp8pv.launch import split_plan  # noqa: E402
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
from deco_attention.sm120.fp8pv.kernel import barrier_cta_sync  # noqa: E402


def inv_row_sums_with_sums(l0, l1, q):
    """Return (inv_factors_tuple, l0_total, l1_total) reduced across the 4-lane quad."""
    l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=1)
    l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=1)
    l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=2)
    l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=2)
    r0 = Float32(1.0) / l0
    r1 = Float32(1.0) / l1
    f = (
        cute.arch.shuffle_sync(r0, 8 * q),
        cute.arch.shuffle_sync(r0, 8 * q + 4),
        cute.arch.shuffle_sync(r1, 8 * q),
        cute.arch.shuffle_sync(r1, 8 * q + 4),
    )
    return f, l0, l1


@cute.jit
def store_stats(anc0, anc1, l0_sum, l1_sum, g, q, warp, qt, stats_b, bb, hh, Sq, H):
    """Store exact FP32 (anc_log2, l_sum) per query row at [B, Sq, H, 2]. Only q==0 lanes write."""
    if q == 0:
        oq0 = qt * QT + warp * 16 + g
        if oq0 < Sq:
            dst0 = stats_b + Int64((bb * Sq + oq0) * H + hh) * 8
            cute.arch.store(gptr(Float32, dst0), anc0)
            cute.arch.store(gptr(Float32, dst0 + 4), l0_sum)
        oq1 = oq0 + 8
        if oq1 < Sq:
            dst1 = stats_b + Int64((bb * Sq + oq1) * H + hh) * 8
            cute.arch.store(gptr(Float32, dst1), anc1)
            cute.arch.store(gptr(Float32, dst1 + 4), l1_sum)


@cute.jit
def run_phases_asym(st, ops, rng, Sq, Skv, H):
    nTq = (Sq + QT - 1) // QT
    nTk = (Skv + KT - 1) // KT
    n = rng[1]()
    refill = lambda old, k, stage: refill_loop(st, old, k, stage, rng)  # noqa: E731
    start_ring(st, ops, H, nTk)
    if st.warp == 4:
        first_stages(st, rng)
    if st.grp == 1:
        pass_turn(st)
    load_operands(st, ops, Sq, H, nTq)
    sm = softmax_init()
    nzp = Int32(0)
    acc = qk_phase(st, st.smem, (st.fbar, Int32(0)), st.turn)
    if n == 1:
        sm = softmax_step(st, acc, sm, rng[3]())
    else:
        sm = softmax_step(st, acc, sm, KT, stage=0, refill=lambda old: refill_first(st, old, rng))
    sk_i = Int32(1)
    ph = Int32(0)
    for k in cutlass.range(1, n - 1, unroll=1):
        nzp, sm = loop_phase(st, k, sk_i, ph, nzp, sm, lambda old: refill(old, k, sk_i))
        sk_i, ph = stage_next(sk_i, ph, STAGES)
    if n >= 2:
        nzp, sm = last_qk_phase(st, n - 1, nzp, sm, rng[3]())
    last_pv_phase(st, n, nzp)
    if st.grp == 0:
        pass_turn(st)
    return sm


@cute.kernel
def attn_asym_kernel(
    q_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    ss_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    part_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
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
    n_full: Int32,
    split: Int32,
):
    bid_, _, _ = cute.arch.block_idx()
    bid = Int32(bid_)
    tidx = Int32(cute.arch.thread_idx()[0])
    nTq = (Sq + QT - 1) // QT
    nTk = (Skv + KT - 1) // KT
    whole = bid < n_full
    unit = Int32(cutlass.select_(whole, bid, n_full + (bid - n_full) // split))
    st = cta_state(tidx, unit % nTq, (unit // nTq) % H, unit // (nTq * H), DIST)
    piece = Int32(cutlass.select_(whole, Int32(0), (bid - n_full) % split))
    parts = Int32(cutlass.select_(whole, Int32(1), split))
    r0 = piece * nTk // parts
    r1 = ((piece + 1) * nTk // parts) - r0
    r2 = Int32(cutlass.select_(whole, st.qt % cutlass.max(nTk - 1, Int32(1)), Int32(0)))
    r3 = Int32(cutlass.select_(r0 + r1 == nTk, (Skv - 1) % KT + 1, Int32(KT)))
    rng = (lambda: r0, lambda: r1, lambda: r2, lambda: r3)
    ops = (
        q_ptr, qsf_ptr, ss_ptr, flags_ptr,
        (tma_atom_k, tma_k, tma_atom_v, tma_v, tma_atom_s, tma_s, tma_atom_m, tma_m),
    )
    anc0, anc1, l0, l1, _ = run_phases_asym(st, ops, rng, Sq, Skv, H)
    if whole:
        f, l0_sum, l1_sum = inv_row_sums_with_sums(l0, l1, st.q)
        store_stats(anc0, anc1, l0_sum, l1_sum, st.g, st.q, st.warp, st.qt, stats_ptr.toint(), st.bb, st.hh, Sq, H)
        barrier_cta_sync(Int32(0), thread_count=NTHR)
        store_rows(
            st.O, f, load_invariant(Float32, vs_ptr.toint()),
            st.smem + st.grp * STAGE_BYTES + (st.warp & 3) * (16 * EP),
            st.g, st.q, st.lane, st.warp, st.qt, o_ptr.toint(), st.bb, st.hh, Sq, H, None,
        )
    else:
        store_partials(part_ptr, bid - n_full, st.tidx, st.O, anc0, anc1, l0, l1)


@cute.kernel
def merge_partial_asym_kernel(
    part_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    Sq: Int32,
    H: Int32,
    split: Int32,
    unit0: Int32,
):
    bid_, _, _ = cute.arch.block_idx()
    tidx_, _, _ = cute.arch.thread_idx()
    bid = Int32(bid_)
    tidx = Int32(tidx_)
    nTq = (Sq + QT - 1) // QT
    unit = unit0 + bid
    qt = unit % nTq
    hh = (unit // nTq) % H
    bb = unit // (nTq * H)
    warp = tidx >> 5
    lane = tidx & 31
    g = lane >> 2
    q = lane & 3

    pb0 = part_ptr.toint() + Int64(bid * split * PART_N) * (NTHR * 4) + tidx * 4
    m0 = load_invariant(Float32, pb0 + 64 * (NTHR * 4))
    m1 = load_invariant(Float32, pb0 + 65 * (NTHR * 4))
    for p in cutlass.range(1, split, unroll=1):
        pb = pb0 + Int64(p * PART_N) * (NTHR * 4)
        m0 = cute.arch.fmax(m0, load_invariant(Float32, pb + 64 * (NTHR * 4)))
        m1 = cute.arch.fmax(m1, load_invariant(Float32, pb + 65 * (NTHR * 4)))
    O = cute.make_rmem_tensor(cute.make_layout(64), Float32)
    O.fill(0.0)
    l0 = Float32(0.0)
    l1 = Float32(0.0)
    for p in cutlass.range(split, unroll=1):
        pb = pb0 + Int64(p * PART_N) * (NTHR * 4)
        a0 = cute.arch.exp2(load_invariant(Float32, pb + 64 * (NTHR * 4)) - m0)
        a1 = cute.arch.exp2(load_invariant(Float32, pb + 65 * (NTHR * 4)) - m1)
        l0 = cute.math.fma(load_invariant(Float32, pb + 66 * (NTHR * 4)), a0, l0, rounding=RN)
        l1 = cute.math.fma(load_invariant(Float32, pb + 67 * (NTHR * 4)), a1, l1, rounding=RN)
        fa = cute.arch.shuffle_sync(a0, 8 * q)
        fb = cute.arch.shuffle_sync(a0, 8 * q + 4)
        fc = cute.arch.shuffle_sync(a1, 8 * q)
        fd = cute.arch.shuffle_sync(a1, 8 * q + 4)
        for i in cutlass.range_constexpr(64):
            if cutlass.const_expr(i % 8 < 4):
                factor = fa if i % 2 == 0 else fb
            else:
                factor = fc if i % 2 == 0 else fd
            O[i] = cute.math.fma(load_invariant(Float32, pb + i * (NTHR * 4)), factor, O[i], rounding=RN)
    f, l0_sum, l1_sum = inv_row_sums_with_sums(l0, l1, q)
    store_stats(m0, m1, l0_sum, l1_sum, g, q, warp, qt, stats_ptr.toint(), bb, hh, Sq, H)
    vsc = load_invariant(Float32, vs_ptr.toint())
    smem = Int32(cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16).toint())
    store_rows(O, f, vsc, smem + warp * (16 * EP), g, q, lane, warp, qt, o_ptr.toint(), bb, hh, Sq, H, None)


@cute.jit
def attn_asym_launch(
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
    part_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    Sq: Int32,
    Skv: Int32,
    H: Int32,
    B: Int32,
    n_full: Int32,
    n_tail: Int32,
    parts: Int32,
    stream: cuda.CUstream,
):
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
    attn_asym_kernel(
        q_ptr, qsf_ptr, ss_ptr, vs_ptr, o_ptr, stats_ptr, part_ptr, flags_ptr,
        tma_atom_k, tma_k, tma_atom_v, tma_v, tma_atom_s, tma_s, tma_atom_m, tma_m,
        Sq, Skv, H, n_full, parts,
    ).launch(grid=(n_full + n_tail * parts, 1, 1), block=(NTHR, 1, 1), smem=SMEM_BYTES, stream=stream)


@cute.jit
def merge_asym_launch(
    part_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    Sq: Int32,
    H: Int32,
    n_full: Int32,
    n_tail: Int32,
    parts: Int32,
    stream: cuda.CUstream,
):
    merge_partial_asym_kernel(part_ptr, o_ptr, stats_ptr, vs_ptr, Sq, H, parts, n_full).launch(
        grid=(n_tail, 1, 1), block=(NTHR, 1, 1), smem=8 * 16 * EP, stream=stream
    )


_COMPILED_ASYM: dict = {}


def partial_scratch_elems(B: int, Sq: int, Skv: int, H: int, dev: torch.device | int) -> int:
    nTq = (Sq + QT - 1) // QT
    nTk = (Skv + KT - 1) // KT
    _, n_tail, parts = split_plan(nTq * H * B, nTk, num_sms(dev))
    return max(1, n_tail * parts * PART_N * NTHR)


def run_attn_asym(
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
    partial: torch.Tensor,
) -> None:
    B, Sq, H, _ = q4.shape
    Skv = k4.shape[1]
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
        gmem_ptr(cutlass.Float32, partial, 16),
        gmem_ptr(cutlass.Int32, v_flags, 16),
    ]
    nTq = (Sq + QT - 1) // QT
    nTk = (Skv + KT - 1) // KT
    plan = split_plan(nTq * H * B, nTk, num_sms(dev))
    sizes = (Sq, Skv, H, B, *plan)
    args = (*ptrs, *(Int32(n) for n in sizes), stream)
    compiled(_COMPILED_ASYM, (dev.index, "attn"), lambda: attn_asym_launch, *args)(*ptrs, *sizes, stream)
    if plan[1]:
        mptrs = [ptrs[10], ptrs[8], ptrs[9], ptrs[6]]
        msizes = (Sq, H, *plan)
        margs = (*mptrs, *(Int32(n) for n in msizes), stream)
        compiled(_COMPILED_ASYM, (dev.index, "merge"), lambda: merge_asym_launch, *margs)(*mptrs, *msizes, stream)
