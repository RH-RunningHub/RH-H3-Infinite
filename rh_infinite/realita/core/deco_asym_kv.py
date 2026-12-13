"""True 1-Pass Asymmetric (Sq, Skv) SM120 DeCo-FP8 Attention for Causal KV-Cache.

Reuses vendored Apache-2.0 NVIDIA DeCo-Attention sm120 primitives + asymmetric FP8-PV attention
(`kernels.cp2_deco_fp8.attn_asym`) so a causal chunk query `Q[1, Sq, H, 128]` attends to the FULL
concatenated KV-cache `K/V[1, Skv, H, 128]` in ONE single pass (no 4x slice loop, zero CPU syncs).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from . import fused_ops
from .compat import resolve_deco_dir

_HAS_DECO_CUTLASS = False
_DECO_IMPORT_ERROR: Exception | None = None


def _ensure_deco_on_path() -> Path:
    deco_dir = resolve_deco_dir()
    parent = str(deco_dir.parent)
    if deco_dir.exists() and parent not in sys.path:
        sys.path.insert(0, parent)
    return deco_dir


try:
    _ensure_deco_on_path()
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint16, Uint32
    from cutlass.utils import SmemAllocator

    from kernels.cp2_deco_fp8 import ensure_deco_importable
    from kernels.cp2_deco_fp8.attn_asym import partial_scratch_elems, run_attn_asym
    from kernels.cp2_deco_fp8.attn_asym_sparse import build_tile_table, run_attn_asym_sparse
    from kernels.cp2_deco_fp8.merge_triton import merge_lse_bf16
    from kernels.cp2_deco_fp8.prep_split import run_basis_only, run_v_pass_only

    ensure_deco_importable()

    from deco_attention.common.expmath import e4m3x4, f2u, pow2_ceil_448, u2f, warp_max
    from deco_attention.common.mem import gptr, load_invariant, load_vector, sptr, store_vector
    from deco_attention.constants import DEFAULT_RANK, HEAD_DIM, QK_CHANNELS, QPRE, key_tiles
    from deco_attention.inputs import hadamard
    from deco_attention.runtime import current_stream, num_sms, token_pitches
    from deco_attention.sm120.fp8pv.softmax import MIN_SCORE_LOG2
    from deco_attention.sm120.prep.basis import bf16_f32
    from deco_attention.sm120.prep.encode import ENCODE_THREADS, TILE_CHUNKS
    from deco_attention.sm120.prep.qk_pass import (
        QK_THREADS,
        SQ_HDT,
        SQ_RED,
        SQ_STG,
        SQ_TOTAL,
        SQ_UTS,
        STG_W,
        TILE_SCALES,
        _body_block,
        _emit,
        _load_rows,
        _quant_block,
        _rows_base,
        _side_pitch,
        _store_rows,
    )
    from deco_attention.sm120.ptx.shared import mma_bf16, st_global_b32_v2_hint

    _HAS_DECO_CUTLASS = True
except Exception as _exc:  # Allows CPU-only inspection / CI imports without Blackwell CUTLASS DSL
    _DECO_IMPORT_ERROR = _exc


if _HAS_DECO_CUTLASS:

    def _asym_coords(item, nq_items, Tq, Tk, BH, H):
        side = Int32(item >= nq_items)
        li = item - side * nq_items
        T_side = Int32(cutlass.select_(side != 0, Tk, Tq))
        bh = li // T_side
        tile = li - bh * T_side
        bb = bh // H
        hh = bh - bb * H
        return side, bh, bb, hh, tile

    @cute.kernel
    def qk_asym_kernel(
        q_p: Int64,
        k_p: Int64,
        had_p: Int64,
        ut_p: Int64,
        q4_p: Int64,
        k4_p: Int64,
        prov_q_p: Int64,
        prov_k_p: Int64,
        gmax_p: Int64,
        B: Int32,
        Sq: Int32,
        Skv: Int32,
        H: Int32,
        QP: Int32,
        KP: Int32,
        Tq: Int32,
        Tk: Int32,
        ncta: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & 31
        warp = tid >> 5
        g = lane >> 2
        t = lane & 3
        smem = SmemAllocator()
        buf = smem.allocate_array(Uint32, SQ_TOTAL // 4, byte_alignment=128)
        sb = Int32(buf.toint())
        hdt = sb + SQ_HDT
        uts = sb + SQ_UTS
        stg = sb + SQ_STG + warp * STG_W
        sst = stg + 16 * 144
        red = sb + SQ_RED
        flag = red + 256

        if tid == 0:
            cute.arch.store(sptr(Uint32, flag), Uint32(1))
        ok = Uint32(1)
        for it in cutlass.range_constexpr(8):
            idx = it * QK_THREADS + tid
            c = idx >> 4
            j0 = (idx & 15) * 8
            w = load_invariant(Uint32, had_p + Int64(c * 128 + j0) * 2, 4)
            s0 = Uint32(load_invariant(Uint16, had_p + Int64(c * 128) * 2))
            ok = ok & Uint32((s0 == Uint32(0x3F80)) | (s0 == Uint32(0xBF80)))
            for e in cutlass.range_constexpr(8):
                j = j0 + e
                slot = (c >> 2) ^ ((j & 3) << 2)
                hv = (w[e // 2] if e % 2 == 0 else w[e // 2] >> Uint32(16)) & Uint32(0xFFFF)
                cute.arch.store(sptr(Uint16, hdt + j * 256 + slot * 8 + (c & 3) * 2), hv.to(Uint16))
                par = Uint32(cute.arch.popc(Uint32(c & j)) & 1)
                ok = ok & Uint32(hv == (s0 ^ (par << Uint32(15))))
        zz = Uint32(0)
        for it in cutlass.range_constexpr(5):
            off = it * 512 + lane * 16
            if off < 16 * 144:
                store_vector(sptr(Uint32, stg + off, 16), (zz, zz, zz, zz))
        cute.arch.sync_threads()
        if ok == Uint32(0):
            cute.arch.store(sptr(Uint32, flag), Uint32(0))
        cute.arch.sync_threads()
        fast = Int32(cute.arch.load(sptr(Uint32, flag), Uint32))

        hb = cute.make_rmem_tensor((32,), Uint32)
        for a in cutlass.range_constexpr(8):
            for n in cutlass.range_constexpr(2):
                row = 8 * n + g
                bv = load_vector(
                    sptr(Uint32, hdt + row * 256 + ((4 * a + t) ^ ((row & 3) << 2)) * 8, 8), 2
                )
                hb[a * 4 + n * 2] = bv[0]
                hb[a * 4 + n * 2 + 1] = bv[1]

        gm = cute.make_rmem_tensor((6,), Float32)
        gm.fill(0.0)
        BH = B * H
        nq_items = BH * Tq
        nitems = nq_items + BH * Tk
        item_lo = (cta * nitems) // ncta
        item_hi = ((cta + 1) * nitems) // ncta
        cur_bh = Int32(-1)
        pitches = (QP, KP)
        af = cute.make_rmem_tensor((32,), Uint32)
        afn = cute.make_rmem_tensor((32,), Uint32)

        if item_lo < item_hi:
            side0, _, bb0, hh0, tile0 = _asym_coords(item_lo, nq_items, Tq, Tk, BH, H)
            S0 = Int32(cutlass.select_(side0 != 0, Skv, Sq))
            rg0 = tile0 * 128 + warp * 16 + g
            _load_rows(
                afn,
                _rows_base((q_p, k_p), pitches, side0, bb0, hh0, rg0, S0, t),
                _side_pitch(pitches, side0),
                rg0,
                S0,
            )

        for item in cutlass.range(item_lo, item_hi, unroll=1):
            for i in cutlass.range_constexpr(32):
                af[i] = afn[i]
            side, bh, bb, hh, tile = _asym_coords(item, nq_items, Tq, Tk, BH, H)
            S_side = Int32(cutlass.select_(side != 0, Skv, Sq))

            nitem = item + 1
            nok = Int32(nitem < item_hi)
            nitem_c = Int32(cutlass.select_(nok != 0, nitem, item))
            nside, _, nbb, nhh, ntile = _asym_coords(nitem_c, nq_items, Tq, Tk, BH, H)
            nS = Int32(cutlass.select_(nside != 0, Skv, Sq))
            nrg = ntile * 128 + warp * 16 + g
            _load_rows(
                afn,
                _rows_base((q_p, k_p), pitches, nside, nbb, nhh, nrg, nS, t),
                _side_pitch(pitches, nside),
                nrg,
                nS,
                nok,
            )

            if bh != cur_bh:
                cute.arch.sync_threads()
                for it in cutlass.range_constexpr(2):
                    idx = it * QK_THREADS + tid
                    r = idx >> 4
                    cc = idx & 15
                    w = load_invariant(
                        Uint32, ut_p + (Int64(bh) * 4096 + Int64(r * 128 + cc * 8)) * 2, 4
                    )
                    store_vector(
                        sptr(Uint32, uts + r * 272 + cc * 16, 16), (w[0], w[1], w[2], w[3])
                    )
                cute.arch.sync_threads()
                cur_bh = bh

            dst = Int64(cutlass.select_(side != 0, k4_p, q4_p))
            pre = Float32(cutlass.select_(side != 0, Float32(1.0), Float32(QPRE)))
            tok0 = tile * 128 + warp * 16
            pq = cute.make_rmem_tensor((16,), Float32)
            pd = cute.make_rmem_tensor((16,), Float32)
            pq.fill(0.0)
            pd.fill(0.0)
            gb = Float32(0.0)
            if fast != 0:
                yv = cute.make_rmem_tensor((64,), Float32)
                for a in cutlass.range_constexpr(8):
                    aa = [af[4 * a], af[4 * a + 2], af[4 * a + 1], af[4 * a + 3]]
                    for n in cutlass.range_constexpr(2):
                        r = mma_bf16(
                            [Float32(0.0)] * 4, aa, [hb[a * 4 + n * 2], hb[a * 4 + n * 2 + 1]]
                        )
                        for e in cutlass.range_constexpr(4):
                            yv[a * 8 + n * 4 + e] = r[e]
                for pos in cutlass.range_constexpr(8):
                    for hstep in (1, 2, 4):
                        for a in cutlass.range_constexpr(8):
                            if (a & hstep) == 0:
                                u0 = yv[a * 8 + pos]
                                u1 = yv[(a + hstep) * 8 + pos]
                                yv[a * 8 + pos] = u0 + u1
                                yv[(a + hstep) * 8 + pos] = u0 - u1
                for bo in cutlass.range_constexpr(8):
                    x = [yv[bo * 8 + i] * pre for i in range(8)]
                    gb = cute.arch.fmax(gb, _body_block(bo, x, pq, pd, uts, stg, sst, g, t))
            else:
                for bo in cutlass.range_constexpr(8):
                    acc = [Float32(0.0)] * 8
                    for s in cutlass.range_constexpr(8):
                        aa = [af[4 * s], af[4 * s + 2], af[4 * s + 1], af[4 * s + 3]]
                        for n in cutlass.range_constexpr(2):
                            row = 8 * (2 * bo + n) + g
                            bv = load_vector(
                                sptr(
                                    Uint32,
                                    hdt + row * 256 + ((4 * s + t) ^ ((row & 3) << 2)) * 8,
                                    8,
                                ),
                                2,
                            )
                            r = mma_bf16(
                                [acc[4 * n], acc[4 * n + 1], acc[4 * n + 2], acc[4 * n + 3]], aa, bv
                            )
                            for e in cutlass.range_constexpr(4):
                                acc[4 * n + e] = r[e]
                    x = [acc[i] * pre for i in range(8)]
                    gb = cute.arch.fmax(gb, _body_block(bo, x, pq, pd, uts, stg, sst, g, t))

            gc = [Float32(0.0)] * 2
            for ci in cutlass.range_constexpr(2):
                for bp in cutlass.range_constexpr(2):
                    nb = 2 * bp
                    v = [Float32(0.0)] * 8
                    for e in cutlass.range_constexpr(4):
                        pqa = pq[4 * nb + e]
                        pqb = pq[4 * (nb + 1) + e]
                        pda = pd[4 * nb + e]
                        pdb = pd[4 * (nb + 1) + e]
                        if ci == 0:
                            v[e] = Float32(cutlass.select_(side != 0, pqa, pda))
                            v[4 + e] = Float32(cutlass.select_(side != 0, pqb, pdb))
                        else:
                            v[e] = Float32(cutlass.select_(side != 0, pda, pqa))
                            v[4 + e] = Float32(cutlass.select_(side != 0, pdb, pqb))
                    cw0, sc0, *_ = _quant_block(v[0], v[1], v[4], v[5])
                    cw1, sc1, *_ = _quant_block(v[2], v[3], v[6], v[7])
                    gc[ci] = cute.arch.fmax(gc[ci], cute.arch.fmax(sc0, sc1))
                    _emit(stg, sst, g, t, Int32(8 + 2 * ci + bp), cw0, cw1, sc0, sc1)

            isk = Int32(side == 1)
            groups = (gb, gc[0], gc[1])
            for j in cutlass.range_constexpr(3):
                gm[j] = cute.arch.fmax(gm[j], Float32(cutlass.select_(isk != 0, Float32(0.0), groups[j])))
            for j in cutlass.range_constexpr(3):
                gm[3 + j] = cute.arch.fmax(
                    gm[3 + j], Float32(cutlass.select_(isk != 0, groups[j], Float32(0.0)))
                )

            cute.arch.sync_warp()
            _store_rows(stg, lane, tok0, dst, bb, hh, S_side, H)
            pbase_q = prov_q_p + (Int64(bh) * Int64(Tq) + Int64(tile)) * (2 * TILE_SCALES)
            pbase_k = prov_k_p + (Int64(bh) * Int64(Tk) + Int64(tile)) * (2 * TILE_SCALES)
            pbase = Int64(cutlass.select_(side != 0, pbase_k, pbase_q))
            for m in cutlass.range_constexpr(2):
                idx = lane + 32 * m
                if idx < 48:
                    rl = idx // 3
                    at = idx - rl * 3
                    sv = load_vector(sptr(Uint32, sst + rl * 24 + at * 8, 8), 2)
                    rw = warp * 16 + rl
                    st_global_b32_v2_hint(
                        pbase + (at * 512 + (rw & 31) * 16 + (rw >> 5) * 4) * 2,
                        sv[0],
                        sv[1],
                        "evict_last",
                    )
            cute.arch.sync_warp()

        for i in cutlass.range_constexpr(6):
            mv = warp_max(gm[i])
            if lane == 0:
                cute.arch.store(sptr(Float32, red + (warp * 8 + i) * 4), mv)
        cute.arch.sync_threads()
        if tid < 6:
            mv = Float32(0.0)
            for wi in cutlass.range_constexpr(8):
                mv = cute.arch.fmax(mv, cute.arch.load(sptr(Float32, red + (wi * 8 + tid) * 4), Float32))
            cute.arch.store(gptr(Float32, gmax_p + (Int64(cta) * 8 + Int64(tid)) * 4), mv)

    @cute.kernel
    def encode_asym_kernel(
        prov_q_p: Int64,
        prov_k_p: Int64,
        gmax_p: Int64,
        qsf_p: Int64,
        ksf_p: Int64,
        score_scale_p: Int64,
        B: Int32,
        H: Int32,
        Tq: Int32,
        Tk: Int32,
        nqk_cta: Int32,
        msl: Int32,
        ncta: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & 31
        warp = tid >> 5
        smem = SmemAllocator()
        buf = smem.allocate_array(Uint32, 64, byte_alignment=16)
        red = Int32(buf.toint())
        gmv = cute.make_rmem_tensor((6,), Float32)
        gmv.fill(0.0)
        for i in cutlass.range(tid, nqk_cta, ENCODE_THREADS, unroll=1):
            for j in cutlass.range_constexpr(6):
                gmv[j] = cute.arch.fmax(
                    gmv[j], u2f(cute.arch.load(gptr(Uint32, gmax_p + (Int64(i) * 8 + j) * 4), Uint32))
                )
        for j in cutlass.range_constexpr(6):
            mv = warp_max(gmv[j])
            if lane == 0:
                cute.arch.store(sptr(Float32, red + (warp * 6 + j) * 4), mv)
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(6):
            mv = Float32(0.0)
            for wi in cutlass.range_constexpr(ENCODE_THREADS // 32):
                mv = cute.arch.fmax(mv, cute.arch.load(sptr(Float32, red + (wi * 6 + j) * 4), Float32))
            gmv[j] = mv
        gq = [pow2_ceil_448(gmv[j]) for j in range(3)]
        gk = [pow2_ceil_448(gmv[3 + j]) for j in range(3)]
        prod = cute.arch.fmax(cute.arch.fmax(gq[0] * gk[0], gq[1] * gk[1]), gq[2] * gk[2])
        minp = u2f(Uint32((127 + 7 + msl) << 23))
        ep = Int32(f2u(prod) >> Uint32(23))
        em = Int32(f2u(minp) >> Uint32(23))
        raise_ = Int32(prod < minp)
        gap = em - ep
        up = u2f(Uint32((127 + ((gap + 1) >> 1)) << 23))
        upf = Float32(cutlass.select_(raise_ != 0, up, Float32(1.0)))
        gq = [x * upf for x in gq]
        prod = Float32(cutlass.select_(raise_ != 0, minp, prod))
        if cta == 0 and tid == 0:
            score_scale = prod * Float32(1.0 / 128.0)
            cute.arch.store(gptr(Float32, score_scale_p), score_scale)
        iq = [cute.math.rcp(x) for x in gq]
        ik = [x * cute.math.rcp(prod) for x in gq]

        nq = B * H * Tq * TILE_CHUNKS
        nk = B * H * Tk * TILE_CHUNKS
        nch = nq + nk
        for i in cutlass.range(cta * ENCODE_THREADS + tid, nch, ncta * ENCODE_THREADS, unroll=1):
            side = Int32(i >= nq)
            li = i - side * nq
            atom = (li % TILE_CHUNKS) >> 6
            src_base = Int64(cutlass.select_(side != 0, prov_k_p, prov_q_p))
            w = load_vector(gptr(Uint32, src_base + Int64(li) * 16, 16), 4)
            f = [Float32(0.0)] * 8
            for e in cutlass.range_constexpr(4):
                f[2 * e] = bf16_f32(w[e], 0)
                f[2 * e + 1] = bf16_f32(w[e], 1)
            d = [Float32(cutlass.select_(side != 0, ik[j], iq[j])) for j in range(3)]
            db = Float32(cutlass.select_(atom == 2, d[1], d[0]))
            dc = Float32(cutlass.select_(atom == 2, d[2], d[0]))
            lo = e4m3x4(f[0] * db, f[1] * db, f[2] * dc, f[3] * dc)
            hi = e4m3x4(f[4] * db, f[5] * db, f[6] * dc, f[7] * dc)
            dst_base = Int64(cutlass.select_(side != 0, ksf_p, qsf_p))
            store_vector(gptr(Uint32, dst_base + Int64(li) * 8, 8), (lo, hi))

    @cute.jit
    def _host_qk_asym(
        q_p: Int64, k_p: Int64, had_p: Int64, ut_p: Int64,
        q4_p: Int64, k4_p: Int64, prov_q_p: Int64, prov_k_p: Int64, gmax_p: Int64,
        B: Int32, Sq: Int32, Skv: Int32, H: Int32, QP: Int32, KP: Int32, Tq: Int32, Tk: Int32, ncta: Int32,
        stream: cuda.CUstream,
    ):
        qk_asym_kernel(
            q_p, k_p, had_p, ut_p, q4_p, k4_p, prov_q_p, prov_k_p, gmax_p,
            B, Sq, Skv, H, QP, KP, Tq, Tk, ncta,
        ).launch(grid=(ncta, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)

    @cute.jit
    def _host_encode_asym(
        prov_q_p: Int64, prov_k_p: Int64, gmax_p: Int64, qsf_p: Int64, ksf_p: Int64, score_scale_p: Int64,
        B: Int32, H: Int32, Tq: Int32, Tk: Int32, nqk_cta: Int32, msl: Int32, ncta: Int32,
        stream: cuda.CUstream,
    ):
        encode_asym_kernel(
            prov_q_p, prov_k_p, gmax_p, qsf_p, ksf_p, score_scale_p,
            B, H, Tq, Tk, nqk_cta, msl, ncta,
        ).launch(grid=(ncta, 1, 1), block=(ENCODE_THREADS, 1, 1), stream=stream)


_COMPILED_CACHE: dict = {}


def _get_compiled(tag: str, fn_jit, dev_idx: int, n_i64: int, n_i32: int):
    key = (tag, dev_idx)
    fn = _COMPILED_CACHE.get(key)
    if fn is None:
        args = [Int64(0)] * n_i64 + [Int32(1)] * n_i32 + [cute.runtime.make_fake_stream()]
        fn = _COMPILED_CACHE[key] = cute.compile(fn_jit, *args)
    return fn


class DecoAsymWorkspace:
    """Reusable per-GPU workspace for 1-pass asymmetric (Sq, Skv) SM120 DeCo-FP8."""

    def __init__(
        self,
        dev: torch.device,
        H: int,
        max_sq: int = 6144,
        max_skv: int = 24576,
        n_samp: int = 256,
        num_layers: int = 50,
        use_cuda_graph: bool = True,
    ):
        if not _HAS_DECO_CUTLASS:
            raise RuntimeError(
                f"DeCo-Attention SM120 CUTLASS DSL is unavailable ({_DECO_IMPORT_ERROR}). "
                'Install Blackwell dependencies with `pip install -e ".[blackwell]"` and ensure '
                "third_party/deco_attention is present."
            )
        self.dev = dev
        self.H = H
        self.max_sq = max_sq
        self.max_skv = max_skv
        self.n_samp = n_samp
        self.num_layers = num_layers
        self.use_cuda_graph = bool(use_cuda_graph)
        nsm = num_sms(dev)
        self.nsm = nsm
        Tq = key_tiles(max_sq)
        Tk = key_tiles(max_skv)
        nspare = max(nsm - H, 16)

        with torch.cuda.device(dev):
            self.ut_layers = [
                torch.empty((H * DEFAULT_RANK * HEAD_DIM,), dtype=torch.bfloat16, device=dev)
                for _ in range(num_layers)
            ]
            self.ut_stage = torch.empty((H * DEFAULT_RANK * HEAD_DIM,), dtype=torch.bfloat16, device=dev)
            self.k_stage = torch.empty((1, max_skv, H, 128), dtype=torch.bfloat16, device=dev)
            self.v_stage = torch.empty((1, max_skv, H, 128), dtype=torch.bfloat16, device=dev)
            self.vmax = torch.empty((nspare,), dtype=torch.float32, device=dev)
            self.gmax = torch.empty((nsm, 8), dtype=torch.float32, device=dev)
            self.prov_q = torch.empty((H * Tq * TILE_SCALES,), dtype=torch.bfloat16, device=dev)
            self.prov_k = torch.empty((H * Tk * TILE_SCALES,), dtype=torch.bfloat16, device=dev)
            self.q4 = torch.empty((1, max_sq, H, 128), dtype=torch.uint8, device=dev)
            self.k4 = torch.empty((1, max_skv, H, 128), dtype=torch.uint8, device=dev)
            self.q_sf = torch.empty((1, H, Tq, 3 * 512), dtype=torch.uint8, device=dev)
            self.k_sf = torch.empty((1, H, Tk, 3 * 512), dtype=torch.uint8, device=dev)
            self.score_scale = torch.empty((1,), dtype=torch.float32, device=dev)
            self.v8 = torch.empty((1, max_skv, H, 128), dtype=torch.uint8, device=dev)
            self.v_mean = torch.empty((1, H, 8 * Tk, 256), dtype=torch.uint8, device=dev)
            self.v8_scale = torch.empty((1,), dtype=torch.float32, device=dev)
            self.v_flags = torch.empty((1, H, Tk), dtype=torch.int32, device=dev)
            self.stats = torch.empty((1, max_sq, H, 2), dtype=torch.float32, device=dev)
            max_part = max(partial_scratch_elems(1, max_sq, max_skv, H, dev), 1 << 20)
            self.partial = torch.empty((max_part,), dtype=torch.float32, device=dev)
            self.rows_samp = torch.arange(n_samp, dtype=torch.int32, device=dev)
            self._idx_cache: dict[int, torch.Tensor] = {}
            self.sp_tile_idx = torch.zeros((Tq * Tk,), dtype=torch.int32, device=dev)
            self.sp_tile_cnt = torch.zeros((Tq,), dtype=torch.int32, device=dev)
            self.sp_tail_lim = torch.full((Tq,), 128, dtype=torch.int32, device=dev)
            self._sp_active_sig: tuple[int, int, int] | None = None
            self._graphs: dict = {}
            self._graph_order: list = []
            self._max_graphs = 192

    def _samp_idx(self, S: int) -> torch.Tensor:
        idx = self._idx_cache.get(S)
        if idx is None:
            idx = torch.linspace(0, max(S - 1, 0), self.n_samp, device=self.dev).long()
            self._idx_cache[S] = idx
        return idx

    def load_sparse_table(self, tile_idx: torch.Tensor, tile_cnt: torch.Tensor, tail_lim: torch.Tensor) -> tuple[int, int]:
        nTq, max_k = int(tile_idx.shape[0]), int(tile_idx.shape[1])
        self.sp_tile_idx[: nTq * max_k].view(nTq, max_k).copy_(tile_idx.contiguous(), non_blocking=True)
        self.sp_tile_cnt[:nTq].copy_(tile_cnt.contiguous(), non_blocking=True)
        self.sp_tail_lim[:nTq].copy_(tail_lim.contiguous(), non_blocking=True)
        return nTq, max_k

    def _run_core(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        out: torch.Tensor,
        ut: torch.Tensor,
        *,
        recompute_basis: bool,
        sparse_max_k: int = 0,
    ) -> None:
        B, Sq, H, _ = q.shape
        Skv = k_full.shape[1]
        Tq = key_tiles(Sq)
        Tk = key_tiles(Skv)
        dev = self.dev
        nsm = self.nsm

        if recompute_basis:
            idx_q = self._samp_idx(Sq)
            idx_k = self._samp_idx(Skv)
            q_samp = q.index_select(1, idx_q)
            k_samp = k_full.index_select(1, idx_k)
            run_basis_only(q_samp, k_samp, self.rows_samp, ut)

        v8_v = self.v8[:, :Skv]
        vm_v = self.v_mean[:, :, : 8 * Tk]
        vf_v = self.v_flags[:, :, :Tk]
        run_v_pass_only(v_full, self.vmax, v8_v, vm_v, self.v8_scale, vf_v)

        q4_v = self.q4[:, :Sq]
        k4_v = self.k4[:, :Skv]
        nqk_cta = min(B * H * (Tq + Tk), nsm)
        qp, kp, _ = token_pitches(q, k_full, v_full)
        fn_qk = _get_compiled("qk_asym", _host_qk_asym, dev.index, 9, 9)
        fn_qk(
            q.data_ptr(), k_full.data_ptr(), hadamard(dev).data_ptr(), ut.data_ptr(),
            q4_v.data_ptr(), k4_v.data_ptr(), self.prov_q.data_ptr(), self.prov_k.data_ptr(),
            self.gmax.data_ptr(),
            B, Sq, Skv, H, qp, kp, Tq, Tk, nqk_cta,
            current_stream(dev),
        )

        qsf_v = self.q_sf[:, :, :Tq]
        ksf_v = self.k_sf[:, :, :Tk]
        nenc_cta = min(max((B * H * (Tq + Tk) * QK_CHANNELS + ENCODE_THREADS - 1) // ENCODE_THREADS, 1), 8 * nsm)
        fn_enc = _get_compiled("enc_asym", _host_encode_asym, dev.index, 6, 7)
        fn_enc(
            self.prov_q.data_ptr(), self.prov_k.data_ptr(), self.gmax.data_ptr(),
            qsf_v.data_ptr(), ksf_v.data_ptr(), self.score_scale.data_ptr(),
            B, H, Tq, Tk, nqk_cta, MIN_SCORE_LOG2, nenc_cta,
            current_stream(dev),
        )

        if sparse_max_k > 0:
            nTq = (Sq + 127) // 128
            run_attn_asym_sparse(
                q4=q4_v, q_sf=qsf_v, score_scale=self.score_scale,
                k4=k4_v, k_sf=ksf_v,
                v8=v8_v, v_mean=vm_v, v8_scale=self.v8_scale, v_flags=vf_v,
                o=out, stats=self.stats[:, :Sq],
                tile_idx=self.sp_tile_idx[: nTq * sparse_max_k].view(nTq, sparse_max_k),
                tile_cnt=self.sp_tile_cnt[:nTq],
                tail_lim=self.sp_tail_lim[:nTq],
            )
        else:
            need_part = partial_scratch_elems(B, Sq, Skv, H, dev)
            if self.partial.numel() < need_part:
                self.partial = torch.empty((need_part,), dtype=torch.float32, device=dev)
            run_attn_asym(
                q4=q4_v, q_sf=qsf_v, score_scale=self.score_scale,
                k4=k4_v, k_sf=ksf_v,
                v8=v8_v, v_mean=vm_v, v8_scale=self.v8_scale, v_flags=vf_v,
                o=out, stats=self.stats[:, :Sq], partial=self.partial,
            )

    def run(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        out: torch.Tensor,
        *,
        layer: int = 0,
        recompute_basis: bool = True,
    ) -> None:
        self._run_core(q, k_full, v_full, out, self.ut_layers[layer], recompute_basis=recompute_basis)

    def run_kv_step(
        self,
        *,
        layer: int,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v_curr: torch.Tensor,
        kw_layer: torch.Tensor,
        vw_layer: torch.Tensor,
        S_pref: int,
        out: torch.Tensor,
        recompute_basis: bool,
        stream: torch.cuda.Stream,
        sparse_max_k: int = 0,
    ) -> None:
        Sq = int(q_rot.shape[1])
        S_tot = S_pref + Sq
        if kw_layer.ndim == 3:
            kw_layer = kw_layer.unsqueeze(0)
            vw_layer = vw_layer.unsqueeze(0)

        if not self.use_cuda_graph:
            kw_layer[:, S_pref:S_tot].copy_(k_rot)
            vw_layer[:, S_pref:S_tot].copy_(v_curr)
            self._run_core(
                q_rot, kw_layer[:, :S_tot], vw_layer[:, :S_tot], out, self.ut_layers[layer],
                recompute_basis=recompute_basis, sparse_max_k=sparse_max_k,
            )
            return

        pref_bytes = S_pref * self.H * 256 if S_pref > 0 else 0
        ut_bytes = 0 if recompute_basis else self.ut_stage.numel() * 2
        fused_ops.stage_d2d_3(
            self.dev.index,
            self.k_stage.data_ptr(), kw_layer.data_ptr(), pref_bytes,
            self.v_stage.data_ptr(), vw_layer.data_ptr(), pref_bytes,
            self.ut_stage.data_ptr(), self.ut_layers[layer].data_ptr(), ut_bytes,
            stream.cuda_stream,
        )

        gkey = (Sq, S_tot, recompute_basis, sparse_max_k, q_rot.data_ptr(), k_rot.data_ptr(), v_curr.data_ptr(), out.data_ptr())
        g = self._graphs.get(gkey)
        if g is None:
            need_part = partial_scratch_elems(1, Sq, S_tot, self.H, self.dev)
            if self.partial.numel() < need_part:
                self.partial = torch.empty((need_part,), dtype=torch.float32, device=self.dev)
            if recompute_basis:
                self._samp_idx(Sq)
                self._samp_idx(S_tot)
            self.k_stage[:, S_pref:S_tot].copy_(k_rot)
            self.v_stage[:, S_pref:S_tot].copy_(v_curr)
            self._run_core(
                q_rot, self.k_stage[:, :S_tot], self.v_stage[:, :S_tot], out, self.ut_stage,
                recompute_basis=recompute_basis, sparse_max_k=sparse_max_k,
            )
            if recompute_basis:
                fused_ops.stage_d2d_3(
                    self.dev.index, self.ut_layers[layer].data_ptr(), self.ut_stage.data_ptr(),
                    self.ut_stage.numel() * 2, 0, 0, 0, 0, 0, 0, stream.cuda_stream,
                )
            stream.synchronize()
            while len(self._graph_order) >= self._max_graphs:
                old_k = self._graph_order.pop(0)
                self._graphs.pop(old_k, None)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                self.k_stage[:, S_pref:S_tot].copy_(k_rot)
                self.v_stage[:, S_pref:S_tot].copy_(v_curr)
                self._run_core(
                    q_rot, self.k_stage[:, :S_tot], self.v_stage[:, :S_tot], out, self.ut_stage,
                    recompute_basis=recompute_basis, sparse_max_k=sparse_max_k,
                )
            self._graphs[gkey] = g
            self._graph_order.append(gkey)
            return

        g.replay()
        if recompute_basis:
            fused_ops.stage_d2d_3(
                self.dev.index, self.ut_layers[layer].data_ptr(), self.ut_stage.data_ptr(),
                self.ut_stage.numel() * 2, 0, 0, 0, 0, 0, 0, stream.cuda_stream,
            )

    def run_remote_and_merge(
        self,
        *,
        layer: int,
        q_rot: torch.Tensor,
        rem_k: torch.Tensor,
        rem_v: torch.Tensor,
        ut_shared: torch.Tensor,
        o_loc: torch.Tensor,
        stats_loc: torch.Tensor,
        o_rem: torch.Tensor,
        out_merged: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> None:
        """Run 1-graph DecoAsym(q_rot, rem_k, rem_v) reusing ws_loc U^T + fused Triton merge_lse_bf16."""
        Sq = int(q_rot.shape[1])
        S_rem = int(rem_k.shape[1])
        if not self.use_cuda_graph:
            self._run_core(q_rot, rem_k, rem_v, o_rem, ut_shared, recompute_basis=False)
            merge_lse_bf16(o_loc, stats_loc, o_rem, self.stats[:, :Sq], out_merged)
            return

        gkey = (Sq, S_rem, q_rot.data_ptr(), out_merged.data_ptr(), rem_k.data_ptr(), o_loc.data_ptr(), ut_shared.data_ptr())
        g = self._graphs.get(gkey)
        if g is None:
            need_part = partial_scratch_elems(1, Sq, S_rem, self.H, self.dev)
            if self.partial.numel() < need_part:
                self.partial = torch.empty((need_part,), dtype=torch.float32, device=self.dev)
            self._run_core(q_rot, rem_k, rem_v, o_rem, ut_shared, recompute_basis=False)
            merge_lse_bf16(o_loc, stats_loc, o_rem, self.stats[:, :Sq], out_merged)
            stream.synchronize()
            while len(self._graph_order) >= self._max_graphs:
                old_k = self._graph_order.pop(0)
                self._graphs.pop(old_k, None)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                self._run_core(q_rot, rem_k, rem_v, o_rem, ut_shared, recompute_basis=False)
                merge_lse_bf16(o_loc, stats_loc, o_rem, self.stats[:, :Sq], out_merged)
            self._graphs[gkey] = g
            self._graph_order.append(gkey)
            return

        g.replay()

    def clear_graphs(self) -> None:
        self._graphs.clear()
        self._graph_order.clear()


def build_realita_sparse_table(
    *,
    plan,
    prefix_keys: tuple[tuple[str, int], ...],
    chunk_index: int,
    q_pos_cpu: torch.Tensor,
    q_is_audio_cpu: torch.Tensor,
    k_local_pos_cpu: torch.Tensor,
    k_local_is_audio_cpu: torch.Tensor,
    device: torch.device | int,
    mode: str = "balanced",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Resolution-agnostic Temporal-Causal Block-Sparse 128x128 tile table for Realita."""
    if not _HAS_DECO_CUTLASS:
        raise RuntimeError(f"build_realita_sparse_table requires kernels.cp2_deco_fp8 ({_DECO_IMPORT_ERROR})")
    Sq = int(q_pos_cpu.shape[0])
    nTq = (Sq + 127) // 128

    p_pos = plan.prefix_position_ids(prefix_keys, chunk_index).cpu().float() if prefix_keys else torch.empty((0, 3))
    S_pref = int(p_pos.shape[0])
    S_tot = S_pref + Sq
    nTk = (S_tot + 127) // 128

    always_dense = [False] * nTk
    kt_is_curr = [False] * nTk
    kt_t_min = [0.0] * nTk
    kt_t_max = [0.0] * nTk

    chunk_key_positions = [i for i, k in enumerate(prefix_keys) if k[0] == "chunk"]
    last_chunk_pos_idx = chunk_key_positions[-1] if chunk_key_positions else -1

    def _mark_span_dense(tok0: int, tok1: int) -> None:
        if tok1 <= tok0:
            return
        for kt in range(tok0 // 128, (tok1 - 1) // 128 + 1):
            if 0 <= kt < nTk:
                always_dense[kt] = True

    off = 0
    for ki, k in enumerate(prefix_keys):
        kind, kidx = k
        L = int(plan.entry_position_ids(k).shape[0])
        if kind != "chunk":
            _mark_span_dense(off, off + L)
        else:
            aslice = plan.chunk_audio_row_slice(kidx)
            n_vid = int(aslice.start)
            tpf = max(n_vid // 5, 1)
            _mark_span_dense(off + n_vid, off + L)
            if kidx == 0:
                _mark_span_dense(off, off + tpf)
                if mode == "conservative":
                    _mark_span_dense(off + 4 * tpf, off + n_vid)
            if ki == last_chunk_pos_idx:
                n_tail_f = 1 if mode == "fast" else 2
                _mark_span_dense(off + (5 - n_tail_f) * tpf, off + n_vid)
        off += L

    k_loc_pos = k_local_pos_cpu.float()
    vid_ts = k_loc_pos[~k_local_is_audio_cpu, 0]
    if vid_ts.numel() > 1:
        uniq_t = torch.unique(vid_ts)
        dt_frame = float((uniq_t[-1] - uniq_t[0]).item()) / max(len(uniq_t) - 1, 1) if len(uniq_t) > 1 else 6.0
        t0_curr = float(uniq_t[0].item())
    else:
        dt_frame = 6.0
        t0_curr = 0.0

    for kt in range(S_pref // 128, nTk):
        s0 = max(kt * 128, S_pref)
        s1 = min((kt + 1) * 128, S_tot)
        l0, l1 = s0 - S_pref, s1 - S_pref
        if l1 <= l0:
            continue
        if mode == "conservative" or bool(k_local_is_audio_cpu[l0:l1].any().item()):
            always_dense[kt] = True
        else:
            ts = k_loc_pos[l0:l1, 0]
            tmin, tmax = float(ts.min().item()), float(ts.max().item())
            if mode == "balanced" and tmin <= t0_curr + 0.25 * dt_frame:
                always_dense[kt] = True
            else:
                kt_is_curr[kt] = True
                kt_t_min[kt] = tmin
                kt_t_max[kt] = tmax

    t_rad = 1.25 * dt_frame
    dense_list = [kt for kt in range(nTk) if always_dense[kt]]
    curr_sparse_tiles = [kt for kt in range(nTk) if kt_is_curr[kt]]
    all_tiles = list(range(nTk))

    tile_lists: list[list[int]] = []
    tot_active = 0
    for qt in range(nTq):
        q0 = qt * 128
        q1 = min(q0 + 128, Sq)
        if bool(q_is_audio_cpu[q0:q1].any().item()):
            tile_lists.append(all_tiles)
            tot_active += nTk
            continue
        q_ts = q_pos_cpu[q0:q1, 0]
        qt_tmin, qt_tmax = float(q_ts.min().item()), float(q_ts.max().item())
        row = list(dense_list)
        for kt in curr_sparse_tiles:
            if (kt_t_min[kt] <= qt_tmax + t_rad) and (kt_t_max[kt] >= qt_tmin - t_rad):
                row.append(kt)
        tile_lists.append(row)
        tot_active += len(row)

    density = tot_active / max(nTq * nTk, 1)
    t_idx, t_cnt, t_lim = build_tile_table(tile_lists, S_tot, device)
    return t_idx, t_cnt, t_lim, density
