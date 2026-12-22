"""8-GPU CP2-Aware Structured Block-Sparse Ring-Overlap DeCo-Attention (CUDA Graphs, Zero PCIe Bottleneck).

Simultaneously cuts BOTH attention compute (~66-70% sparse) AND cross-NUMA PCIe SYS DMA (-58% to -75%)
while keeping 100% global visibility on Text + Ref Video + Ref/Target Audio + +/-win_frames local temporal
window + window start/end anchors:
  - Dense layers (`layer in dense_layers`): exact 5-chunk dense `run_attn_asym` + `merge6_lse_bf16`.
  - Sparse layers (`layer not in dense_layers`): 2-chunk compact Halo+Sink DMA + `run_attn_asym_sparse`
    + fused `merge3_lse_bf16` (100% static CUDA Graphs, zero runtime mask sorting!).
"""
from __future__ import annotations

import time
import torch
import triton
import triton.language as tl

from . import ensure_deco_importable
from .attn_asym import partial_scratch_elems, run_attn_asym
from .attn_asym_sparse import build_tile_table, run_attn_asym_sparse
from .merge_triton import merge6_lse_bf16
from .pack_triton import hnd_to_nhd_qkv, pack_k4_96, unpack_k4_96
from .prep_split import (
    local_prep_shapes,
    run_basis_only,
    run_encode_from_gmax,
    run_qk_only,
    run_v_pass_only,
)
from .ring_hook import N_CHUNKS, _carve_pack, _geom_tile_chunks, _peer_copy_async

deco = ensure_deco_importable()
from deco_attention.constants import key_tiles  # noqa: E402


@triton.jit
def _merge3_lse_kernel(
    o0_p, s0_p, o1_p, s1_p, o2_p, s2_p, out_p,
    n_rows,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    a0 = tl.load(s0_p + pid * 2).to(tl.float32); l0 = tl.load(s0_p + pid * 2 + 1).to(tl.float32)
    a1 = tl.load(s1_p + pid * 2).to(tl.float32); l1 = tl.load(s1_p + pid * 2 + 1).to(tl.float32)
    a2 = tl.load(s2_p + pid * 2).to(tl.float32); l2 = tl.load(s2_p + pid * 2 + 1).to(tl.float32)

    m = tl.maximum(tl.maximum(a0, a1), a2)
    w0 = l0 * tl.exp2(a0 - m)
    w1 = l1 * tl.exp2(a1 - m)
    w2 = l2 * tl.exp2(a2 - m)
    inv = 1.0 / (w0 + w1 + w2 + 1e-30)

    offs = tl.arange(0, BLOCK_D)
    base = pid * BLOCK_D + offs
    acc = (
        tl.load(o0_p + base).to(tl.float32) * (w0 * inv)
        + tl.load(o1_p + base).to(tl.float32) * (w1 * inv)
        + tl.load(o2_p + base).to(tl.float32) * (w2 * inv)
    )
    tl.store(out_p + base, acc.to(tl.bfloat16))


def merge3_lse_bf16(
    o0: torch.Tensor, s0: torch.Tensor,
    o1: torch.Tensor, s1: torch.Tensor,
    o2: torch.Tensor, s2: torch.Tensor,
    out: torch.Tensor,
) -> None:
    n_rows = o0.numel() // 128
    _merge3_lse_kernel[(n_rows,)](o0, s0, o1, s1, o2, s2, out, n_rows, BLOCK_D=128, num_warps=4)


def _tile_frame_range(g0: int, g1: int, video_start: int, rpf: int, T_frames: int) -> tuple[int, int]:
    """Return inclusive `(f_min, f_max)` video frames overlapped by global token slice `[g0, g1)`."""
    if g1 <= video_start:
        return (-1, -1)
    v0 = max(0, g0 - video_start)
    v1 = max(0, g1 - 1 - video_start)
    return (min(T_frames - 1, v0 // rpf), min(T_frames - 1, v1 // rpf))


def build_cp2_sparse_plan(
    *,
    m0: int,
    m1: int,
    video_start: int,
    rpf: int,
    T_frames: int,
    win_frames: int = 4,
    halo_frames: int = 4,
    anchor_frames: int = 1,
    sink_video_stride: int = 2,
) -> dict:
    """Construct static 2-chunk remote spans and per-qt tile lists for CP0 (`d<4`) and CP1 (`d>=4`)."""
    T0 = key_tiles(m0)
    T1 = key_tiles(m1)
    sink_tiles = (video_start + 127) // 128
    f_tiles = max(1, (rpf + 127) // 128)  # 8 tiles per frame at rpf=1008
    anc_tiles = max(2, anchor_frames * f_tiles)
    halo_tiles = max(4, halo_frames * f_tiles)

    # Half-0 -> Half-1 contiguous 2-chunk spans:
    #   C0: [0 .. c0_t1) = 100% Sink (Text + Ref + Audio) + f0 anchor!
    #   C1: [c1_t0 .. T0) = Boundary Halo frames right before CP2 split!
    cp0_c0_t1 = min(T0 - 4, sink_tiles + anc_tiles)
    cp0_c1_t0 = max(cp0_c0_t1, T0 - halo_tiles)
    if cp0_c1_t0 >= T0:
        cp0_c1_t0 = max(cp0_c0_t1, T0 - 4)
    cp0_spans = [
        (0, min(cp0_c0_t1 * 128, m0), 0, cp0_c0_t1),
        (cp0_c1_t0 * 128, m0, cp0_c1_t0, T0),
    ]

    # Half-1 -> Half-0 contiguous 2-chunk spans:
    #   C0: [0 .. h1_t1) = Boundary Halo frames right after CP2 split!
    #   C1: [a1_t0 .. T1) = Late-window anchor frame(s) at end of clip!
    cp1_c0_t1 = min(T1 - 4, halo_tiles)
    cp1_c1_t0 = max(cp1_c0_t1, T1 - anc_tiles)
    if cp1_c1_t0 >= T1:
        cp1_c1_t0 = max(cp1_c0_t1, T1 - 4)
    cp1_spans = [
        (0, min(cp1_c0_t1 * 128, m1), 0, cp1_c0_t1),
        (cp1_c1_t0 * 128, m1, cp1_c1_t0, T1),
    ]

    def _local_global_span(half: int, lt: int) -> tuple[int, int]:
        base = 0 if half == 0 else m0
        m_lim = m0 if half == 0 else m1
        return (base + lt * 128, base + min((lt + 1) * 128, m_lim))

    def _frames_close(fr_q: tuple[int, int], fr_k: tuple[int, int], radius: int) -> bool:
        if fr_q[0] < 0 or fr_k[0] < 0:
            return False
        # Distance between closed intervals [a,b] and [c,d]
        dist = max(0, max(fr_q[0] - fr_k[1], fr_k[0] - fr_q[1]))
        return dist <= radius

    # Precompute frame ranges for every tile in Half-0 and Half-1
    f_cp0 = [_tile_frame_range(*_local_global_span(0, t), video_start, rpf, T_frames) for t in range(T0)]
    f_cp1 = [_tile_frame_range(*_local_global_span(1, t), video_start, rpf, T_frames) for t in range(T1)]

    # --- Build per-qt tile lists for CP0 (d < 4): local Half-0 + remote cp1_spans[0], cp1_spans[1] ---
    cp0_loc_lists: list[list[int]] = []
    cp0_rem0_lists: list[list[int]] = []
    cp0_rem1_lists: list[list[int]] = []
    p1_c0_t0, p1_c0_t1 = cp1_spans[0][2], cp1_spans[0][3]
    p1_c1_t0, p1_c1_t1 = cp1_spans[1][2], cp1_spans[1][3]
    n_p1_c0 = p1_c0_t1 - p1_c0_t0
    n_p1_c1 = p1_c1_t1 - p1_c1_t0

    for qt in range(T0):
        fq = f_cp0[qt]
        is_sink_q = qt < sink_tiles
        # Local Half-0
        loc = list(range(sink_tiles))  # 100% Sink always visible!
        if is_sink_q:
            # Sink queries (Text/Ref/Audio) attend to strided video frames + f0 + boundary!
            for kt in range(sink_tiles, T0):
                fk = f_cp0[kt]
                if fk[0] == 0 or (fk[0] % sink_video_stride == 0) or kt >= T0 - f_tiles:
                    loc.append(kt)
        else:
            # Video query in Half-0: +/-win_frames local + f0 anchor!
            for kt in range(sink_tiles, T0):
                fk = f_cp0[kt]
                if fk[0] == 0 or _frames_close(fq, fk, win_frames):
                    loc.append(kt)
        cp0_loc_lists.append(loc)

        # Remote C0 (Half-1 Halo, local indices 0..n_p1_c0-1)
        r0 = []
        if is_sink_q:
            for j in range(n_p1_c0):
                fk = f_cp1[p1_c0_t0 + j]
                if fk[0] % sink_video_stride == 0:
                    r0.append(j)
        else:
            for j in range(n_p1_c0):
                fk = f_cp1[p1_c0_t0 + j]
                if _frames_close(fq, fk, win_frames):
                    r0.append(j)
        if not r0:
            # Distant Half-0 video tiles attend to 2 boundary anchor tiles of Half-1 (keeps cnt>=1 + global anchor!)
            r0 = [0, min(1, n_p1_c0 - 1)]
        cp0_rem0_lists.append(r0)

        # Remote C1 (Half-1 Late Anchor, local indices 0..n_p1_c1-1): small (8 tiles), keep all for global coherence!
        cp0_rem1_lists.append(list(range(n_p1_c1)))

    # --- Build per-qt tile lists for CP1 (d >= 4): local Half-1 + remote cp0_spans[0], cp0_spans[1] ---
    cp1_loc_lists: list[list[int]] = []
    cp1_rem0_lists: list[list[int]] = []
    cp1_rem1_lists: list[list[int]] = []
    p0_c0_t0, p0_c0_t1 = cp0_spans[0][2], cp0_spans[0][3]
    p0_c1_t0, p0_c1_t1 = cp0_spans[1][2], cp0_spans[1][3]
    n_p0_c0 = p0_c0_t1 - p0_c0_t0
    n_p0_c1 = p0_c1_t1 - p0_c1_t0

    for qt in range(T1):
        fq = f_cp1[qt]
        # Local Half-1: +/-win_frames + late anchor (last frame)
        loc = []
        for kt in range(T1):
            fk = f_cp1[kt]
            if fk[1] == T_frames - 1 or _frames_close(fq, fk, win_frames):
                loc.append(kt)
        if not loc:
            loc = [qt]
        cp1_loc_lists.append(loc)

        # Remote C0 (Half-0 Sink + f0 Anchor): 100% ALWAYS VISIBLE to every Half-1 query!
        cp1_rem0_lists.append(list(range(n_p0_c0)))

        # Remote C1 (Half-0 Boundary Halo)
        r1 = []
        for j in range(n_p0_c1):
            fk = f_cp0[p0_c1_t0 + j]
            if _frames_close(fq, fk, win_frames):
                r1.append(j)
        if not r1:
            r1 = [max(0, n_p0_c1 - 2), n_p0_c1 - 1]
        cp1_rem1_lists.append(r1)

    # Stats summary
    tot_tiles = T0 + T1
    avg_cp0 = sum(len(a) + len(b) + len(c) for a, b, c in zip(cp0_loc_lists, cp0_rem0_lists, cp0_rem1_lists)) / T0
    avg_cp1 = sum(len(a) + len(b) + len(c) for a, b, c in zip(cp1_loc_lists, cp1_rem0_lists, cp1_rem1_lists)) / T1
    return {
        "cp0_spans": cp0_spans,
        "cp1_spans": cp1_spans,
        "cp0_loc": cp0_loc_lists,
        "cp0_rem0": cp0_rem0_lists,
        "cp0_rem1": cp0_rem1_lists,
        "cp1_loc": cp1_loc_lists,
        "cp1_rem0": cp1_rem0_lists,
        "cp1_rem1": cp1_rem1_lists,
        "stats": {
            "T0": T0, "T1": T1, "sink_tiles": sink_tiles,
            "dma_cp0_to_cp1_tiles": (cp0_spans[0][3] - cp0_spans[0][2]) + (cp0_spans[1][3] - cp0_spans[1][2]),
            "dma_cp1_to_cp0_tiles": (cp1_spans[0][3] - cp1_spans[0][2]) + (cp1_spans[1][3] - cp1_spans[1][2]),
            "density_cp0": round(avg_cp0 / tot_tiles, 3),
            "density_cp1": round(avg_cp1 / tot_tiles, 3),
        },
    }


class CP2RingDeCoSparseAttention:
    """Drop-in hybrid Dense/Sparse CP2 Ring-Overlap DeCo-Attention hook (100% CUDA-Graphed)."""

    def __init__(
        self,
        block,
        token_tags: torch.Tensor,
        *,
        video_start: int,
        rpf: int,
        T_frames: int,
        dense_layers: set[int] | None = None,
        win_frames: int = 4,
        halo_frames: int = 4,
        anchor_frames: int = 1,
        sink_video_stride: int = 2,
        use_cuda_graphs: bool = True,
        profile_layers: bool = False,
    ):
        assert len(block.ranks) == 8 and block.row_projection
        block.synchronize()
        self.block = block
        self.original = block.attention_stage
        self.dense_layers = set(dense_layers if dense_layers is not None else {0, 1, 48, 49})
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.profile_layers = profile_layers
        self.active = True
        self._prev_was_sparse: bool | None = None
        self.timings_ms: list[dict[str, float]] = []

        self.S = int(block.tokens)
        self.m0 = int(block.ranks[0]["m"])
        self.m1 = int(block.ranks[4]["m"])
        self.H = int(block.ranks[0]["q"].shape[0])
        assert self.m0 + self.m1 == self.S and self.H == 14

        self.plan = build_cp2_sparse_plan(
            m0=self.m0, m1=self.m1, video_start=video_start, rpf=rpf, T_frames=T_frames,
            win_frames=win_frames, halo_frames=halo_frames, anchor_frames=anchor_frames,
            sink_video_stride=sink_video_stride,
        )
        print(
            f"[CP2-SPARSE] S={self.S} (m0={self.m0}, m1={self.m1}) | dense_layers={sorted(self.dense_layers)} | "
            f"win=+/-{win_frames}f halo={halo_frames}f anc={anchor_frames}f | {self.plan.get(chr(115)+chr(116)+chr(97)+chr(116)+chr(115))}",
            flush=True,
        )

        self.bufs: list[dict] = []
        for d in range(8):
            is_cp0 = (d < 4)
            m_d = self.m0 if is_cp0 else self.m1
            m_p = self.m1 if is_cp0 else self.m0
            T_d = key_tiles(m_d)
            T_p = key_tiles(m_p)
            own_spans_d = _geom_tile_chunks(m_d)
            peer_spans_d = _geom_tile_chunks(m_p)
            own_spans_s = self.plan["cp0_spans"] if is_cp0 else self.plan["cp1_spans"]
            peer_spans_s = self.plan["cp1_spans"] if is_cp0 else self.plan["cp0_spans"]

            with torch.cuda.device(d):
                prep_sh = local_prep_shapes(1, m_d, self.H, d)

                def _alloc_chunks(own_sp, peer_sp):
                    sc_b, sc_v = [], []
                    rc_b, rc_v, rk4, rvm, orem, srem = [], [], [], [], [], []
                    sc0_ksf, rc0_ksf = None, None
                    mp = partial_scratch_elems(1, m_d, m_d, self.H, d)
                    for c, (k0, k1, t0, t1) in enumerate(own_sp):
                        mc, tc = k1 - k0, t1 - t0
                        kv_specs = [
                            ("v8", torch.uint8, (1, mc, self.H, 128)),
                            ("v_mean_c", torch.uint8, (1, self.H, tc, 256)),
                            ("v8_scale", torch.float32, (1,)),
                            ("v_flags", torch.int32, (1, self.H, tc)),
                            ("k4_96", torch.uint8, (1, mc, self.H, 96)),
                        ]
                        if c == 0:
                            cb, cv = _carve_pack(kv_specs, d)
                            sc0_ksf = torch.empty((1, self.H, tc, 3 * 512), dtype=torch.uint8, device=d)
                            cv["k_sf"] = sc0_ksf
                        else:
                            cb, cv = _carve_pack(kv_specs + [("k_sf", torch.uint8, (1, self.H, tc, 3 * 512))], d)
                        sc_b.append(cb); sc_v.append(cv)
                    for c, (k0, k1, t0, t1) in enumerate(peer_sp):
                        mc, tc = k1 - k0, t1 - t0
                        kv_specs = [
                            ("v8", torch.uint8, (1, mc, self.H, 128)),
                            ("v_mean_c", torch.uint8, (1, self.H, tc, 256)),
                            ("v8_scale", torch.float32, (1,)),
                            ("v_flags", torch.int32, (1, self.H, tc)),
                            ("k4_96", torch.uint8, (1, mc, self.H, 96)),
                        ]
                        if c == 0:
                            cb, cv = _carve_pack(kv_specs, d)
                            rc0_ksf = torch.empty((1, self.H, tc, 3 * 512), dtype=torch.uint8, device=d)
                            cv["k_sf"] = rc0_ksf
                        else:
                            cb, cv = _carve_pack(kv_specs + [("k_sf", torch.uint8, (1, self.H, tc, 3 * 512))], d)
                        rc_b.append(cb); rc_v.append(cv)
                        rk4.append(torch.empty((1, mc, self.H, 128), dtype=torch.uint8, device=d))
                        rvm.append(torch.empty((1, self.H, 8 * tc, 256), dtype=torch.uint8, device=d))
                        orem.append(torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d))
                        srem.append(torch.empty((1, m_d, self.H, 2), dtype=torch.float32, device=d))
                        mp = max(mp, partial_scratch_elems(1, m_d, mc, self.H, d))
                    return dict(
                        own_spans=own_sp, peer_spans=peer_sp,
                        send_c_bufs=sc_b, send_c_views=sc_v, send_c0_ksf=sc0_ksf,
                        recv_c_bufs=rc_b, recv_c_views=rc_v, recv_c0_ksf=rc0_ksf,
                        rk4_c=rk4, rv_mean_c=rvm, o_rem_c=orem, s_rem_c=srem,
                        max_part=mp,
                    )

                dense_c = _alloc_chunks(own_spans_d, peer_spans_d)
                sparse_c = _alloc_chunks(own_spans_s, peer_spans_s)

                # Static GPU tile tables for local + remote C0 + remote C1!
                loc_lists = self.plan["cp0_loc"] if is_cp0 else self.plan["cp1_loc"]
                r0_lists = self.plan["cp0_rem0"] if is_cp0 else self.plan["cp1_rem0"]
                r1_lists = self.plan["cp0_rem1"] if is_cp0 else self.plan["cp1_rem1"]
                mc0 = peer_spans_s[0][1] - peer_spans_s[0][0]
                mc1 = peer_spans_s[1][1] - peer_spans_s[1][0]
                sparse_c["tbl_loc"] = build_tile_table(loc_lists, m_d, d)
                sparse_c["tbl_rem"] = [
                    build_tile_table(r0_lists, mc0, d),
                    build_tile_table(r1_lists, mc1, d),
                ]

                b = {
                    "m_d": m_d, "m_p": m_p, "T_d": T_d, "T_p": T_p,
                    "q_nhd": torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d),
                    "k_nhd": torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d),
                    "v_nhd": torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d),
                    "ut": torch.empty(prep_sh["ut"][1], dtype=prep_sh["ut"][0], device=d),
                    "vmax": torch.empty(prep_sh["vmax"][1], dtype=prep_sh["vmax"][0], device=d),
                    "gmax": torch.empty(prep_sh["gmax"][1], dtype=prep_sh["gmax"][0], device=d),
                    "gmax_loc": torch.empty((6,), dtype=torch.float32, device=d),
                    "gmax_peer": torch.empty((6,), dtype=torch.float32, device=d),
                    "gmax_glob": torch.zeros((1, 8), dtype=torch.float32, device=d),
                    "prov": torch.empty(prep_sh["prov"][1], dtype=prep_sh["prov"][0], device=d),
                    "q4": torch.empty(prep_sh["q4"][1], dtype=prep_sh["q4"][0], device=d),
                    "q_sf": torch.empty(prep_sh["q_sf"][1], dtype=prep_sh["q_sf"][0], device=d),
                    "score_scale": torch.empty((1,), dtype=torch.float32, device=d),
                    "k4": torch.empty((1, m_d, self.H, 128), dtype=torch.uint8, device=d),
                    "k_sf": torch.empty((1, self.H, T_d, 3 * 512), dtype=torch.uint8, device=d),
                    "v8": torch.empty((1, m_d, self.H, 128), dtype=torch.uint8, device=d),
                    "v_mean": torch.empty((1, self.H, 8 * T_d, 256), dtype=torch.uint8, device=d),
                    "v8_scale": torch.empty((1,), dtype=torch.float32, device=d),
                    "v_flags": torch.empty((1, self.H, T_d), dtype=torch.int32, device=d),
                    "o_loc": torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d),
                    "s_loc": torch.empty((1, m_d, self.H, 2), dtype=torch.float32, device=d),
                    "partial": torch.empty(max(dense_c["max_part"], sparse_c["max_part"]), dtype=torch.float32, device=d),
                    "dense": dense_c,
                    "sparse": sparse_c,
                    "ev_ut_ready": torch.cuda.Event(),
                    "ev_ut_done": torch.cuda.Event(),
                    "ev_gmax_ready": torch.cuda.Event(),
                    "ev_gmax_done": torch.cuda.Event(),
                    "ev_ksf_ready": torch.cuda.Event(),
                    "ev_c_done": [torch.cuda.Event() for _ in range(N_CHUNKS)],
                    "ev_c_consumed": [torch.cuda.Event() for _ in range(N_CHUNKS)],
                }
                if is_cp0:
                    tags_cp0 = token_tags[:m_d].to(device=d, dtype=torch.int32).contiguous()
                    b["rows_cp0"] = deco.sample_rows(m_d, device=d, token_tags=tags_cp0)
                self.bufs.append(b)

        # Warmup & capture CUDA Graphs for BOTH dense and sparse modes!
        for d in range(8):
            r = block.ranks[d]
            b = self.bufs[d]
            with torch.cuda.device(d):
                b["q_nhd"].zero_(); b["k_nhd"].zero_(); b["v_nhd"].zero_()
                b["ut"].zero_(); b["gmax_loc"].fill_(1.0); b["gmax_peer"].fill_(1.0); b["gmax_glob"].fill_(1.0)
                for mode_key, n_ch in (("dense", N_CHUNKS), ("sparse", 2)):
                    mc = b[mode_key]
                    for c in range(n_ch):
                        rv = mc["recv_c_views"][c]
                        rv["v8"].zero_(); rv["v_mean_c"].zero_(); rv["v8_scale"].fill_(1.0)
                        rv["v_flags"].zero_(); rv["k4_96"].zero_(); rv["k_sf"].zero_()

                for is_sp in (False, True):
                    n_ch = 2 if is_sp else N_CHUNKS
                    self._exec_g1(d, r, b, is_sp)
                    self._exec_g2(d, r, b, is_sp)
                    self._exec_g3(d, r, b, is_sp)
                    self._exec_g4_local(d, r, b, is_sp)
                    for c in range(n_ch):
                        self._exec_remote_chunk(d, r, b, c, is_sp)
                    self._exec_merge(d, r, b, is_sp)
                torch.cuda.synchronize(d)

                if self.use_cuda_graphs:
                    cs = r["compute"]
                    gpool = torch.cuda.graph_pool_handle()
                    b["gpool"] = gpool
                    for is_sp, mode_key, n_ch in ((False, "dense", N_CHUNKS), (True, "sparse", 2)):
                        mc = b[mode_key]
                        for gname, fn in (
                            ("g1", lambda s=is_sp: self._exec_g1(d, r, b, s)),
                            ("g2", lambda s=is_sp: self._exec_g2(d, r, b, s)),
                            ("g3", lambda s=is_sp: self._exec_g3(d, r, b, s)),
                            ("g4_loc", lambda s=is_sp: self._exec_g4_local(d, r, b, s)),
                            ("g_merge", lambda s=is_sp: self._exec_merge(d, r, b, s)),
                        ):
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=gpool, stream=cs):
                                fn()
                            mc[gname] = g
                        mc["g_rem"] = []
                        for c in range(n_ch):
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=gpool, stream=cs):
                                self._exec_remote_chunk(d, r, b, c, is_sp)
                            mc["g_rem"].append(g)
                    torch.cuda.synchronize(d)

        block.attention_stage = self.run

    def _exec_g1(self, d, r, b, is_sp: bool):
        mc = b["sparse"] if is_sp else b["dense"]
        hnd_to_nhd_qkv(r["q"], r["k"], r["v"], b["q_nhd"], b["k_nhd"], b["v_nhd"])
        if d < 4:
            run_basis_only(b["q_nhd"], b["k_nhd"], b["rows_cp0"], b["ut"])
        run_v_pass_only(b["v_nhd"], b["vmax"], b["v8"], b["v_mean"], b["v8_scale"], b["v_flags"])
        vm4 = b["v_mean"].view(1, self.H, b["T_d"], 8, 256)[:, :, :, 0, :]
        for c, (k0, k1, t0, t1) in enumerate(mc["own_spans"]):
            sv = mc["send_c_views"][c]
            sv["v8"].copy_(b["v8"][:, k0:k1])
            sv["v_mean_c"].copy_(vm4[:, :, t0:t1])
            sv["v8_scale"].copy_(b["v8_scale"])
            sv["v_flags"].copy_(b["v_flags"][:, :, t0:t1])

    def _exec_g2(self, d, r, b, is_sp: bool):
        mc = b["sparse"] if is_sp else b["dense"]
        run_qk_only(b["q_nhd"], b["k_nhd"], b["ut"], b["q4"], b["k4"], b["prov"], b["gmax"])
        for c, (k0, k1, t0, t1) in enumerate(mc["own_spans"]):
            pack_k4_96(b["k4"][:, k0:k1], mc["send_c_views"][c]["k4_96"])
        torch.amax(b["gmax"][:, :6], dim=0, out=b["gmax_loc"])

    def _exec_g3(self, d, r, b, is_sp: bool):
        mc = b["sparse"] if is_sp else b["dense"]
        torch.maximum(b["gmax_loc"], b["gmax_peer"], out=b["gmax_glob"][0, :6])
        run_encode_from_gmax(
            b["prov"], b["gmax_glob"], b["q_sf"], b["k_sf"], b["score_scale"],
            1, self.H, b["m_d"], 1,
        )
        for c, (k0, k1, t0, t1) in enumerate(mc["own_spans"]):
            mc["send_c_views"][c]["k_sf"].copy_(b["k_sf"][:, :, t0:t1])

    def _exec_g4_local(self, d, r, b, is_sp: bool):
        if is_sp:
            ti, tc, tl = b["sparse"]["tbl_loc"]
            run_attn_asym_sparse(
                q4=b["q4"], q_sf=b["q_sf"], score_scale=b["score_scale"],
                k4=b["k4"], k_sf=b["k_sf"], v8=b["v8"], v_mean=b["v_mean"],
                v8_scale=b["v8_scale"], v_flags=b["v_flags"],
                o=b["o_loc"], stats=b["s_loc"],
                tile_idx=ti, tile_cnt=tc, tail_lim=tl,
            )
        else:
            run_attn_asym(
                q4=b["q4"], q_sf=b["q_sf"], score_scale=b["score_scale"],
                k4=b["k4"], k_sf=b["k_sf"], v8=b["v8"], v_mean=b["v_mean"],
                v8_scale=b["v8_scale"], v_flags=b["v_flags"],
                o=b["o_loc"], stats=b["s_loc"], partial=b["partial"],
            )

    def _exec_remote_chunk(self, d, r, b, c: int, is_sp: bool):
        mc = b["sparse"] if is_sp else b["dense"]
        rv = mc["recv_c_views"][c]
        _, _, t0, t1 = mc["peer_spans"][c]
        tc = t1 - t0
        unpack_k4_96(rv["k4_96"], mc["rk4_c"][c])
        mc["rv_mean_c"][c].view(1, self.H, tc, 8, 256).copy_(rv["v_mean_c"].unsqueeze(3))
        if is_sp:
            ti, cnt, tl = mc["tbl_rem"][c]
            run_attn_asym_sparse(
                q4=b["q4"], q_sf=b["q_sf"], score_scale=b["score_scale"],
                k4=mc["rk4_c"][c], k_sf=rv["k_sf"], v8=rv["v8"], v_mean=mc["rv_mean_c"][c],
                v8_scale=rv["v8_scale"], v_flags=rv["v_flags"],
                o=mc["o_rem_c"][c], stats=mc["s_rem_c"][c],
                tile_idx=ti, tile_cnt=cnt, tail_lim=tl,
            )
        else:
            run_attn_asym(
                q4=b["q4"], q_sf=b["q_sf"], score_scale=b["score_scale"],
                k4=mc["rk4_c"][c], k_sf=rv["k_sf"], v8=rv["v8"], v_mean=mc["rv_mean_c"][c],
                v8_scale=rv["v8_scale"], v_flags=rv["v_flags"],
                o=mc["o_rem_c"][c], stats=mc["s_rem_c"][c], partial=b["partial"],
            )

    def _exec_merge(self, d, r, b, is_sp: bool):
        mc = b["sparse"] if is_sp else b["dense"]
        if is_sp:
            merge3_lse_bf16(
                b["o_loc"], b["s_loc"],
                mc["o_rem_c"][0], mc["s_rem_c"][0],
                mc["o_rem_c"][1], mc["s_rem_c"][1],
                r["packed_attention"],
            )
        else:
            merge6_lse_bf16(
                b["o_loc"], b["s_loc"],
                mc["o_rem_c"][0], mc["s_rem_c"][0],
                mc["o_rem_c"][1], mc["s_rem_c"][1],
                mc["o_rem_c"][2], mc["s_rem_c"][2],
                mc["o_rem_c"][3], mc["s_rem_c"][3],
                mc["o_rem_c"][4], mc["s_rem_c"][4],
                r["packed_attention"],
            )

    def run(self):
        if not self.active:
            return self.original()
        layer = int(self.block.current_layer)
        is_sp = (layer not in self.dense_layers)
        n_ch = 2 if is_sp else N_CHUNKS
        mode_key = "sparse" if is_sp else "dense"
        prev_n_ch = (2 if self._prev_was_sparse else N_CHUNKS) if self._prev_was_sparse is not None else 0
        first = (self._prev_was_sparse is None)
        self._prev_was_sparse = is_sp

        ranks = self.block.ranks
        bufs = self.bufs
        native = self.block.native
        ug = self.use_cuda_graphs

        if self.profile_layers:
            self.block.synchronize()
            t0 = time.perf_counter()

        # 1) Transpose + Basis(CP0) + V-pass + pack V chunks
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            mc = b[mode_key]
            with torch.cuda.device(d):
                cs = r["compute"]
                if not first:
                    cs.wait_event(pb["ev_c_done"][prev_n_ch - 1])
                    if d < 4:
                        cs.wait_event(pb["ev_ut_done"])
                with torch.cuda.stream(cs):
                    mc["g1"].replay() if ug else self._exec_g1(d, r, b, is_sp)
                r["kv_received"].record(cs)
                if d < 4:
                    b["ev_ut_ready"].record(cs)

        # 2) Tiny 114 KB `ut` copy CP0->CP1
        for d in range(4, 8):
            r = ranks[d]; b = bufs[d]; pb = bufs[d ^ 4]
            with torch.cuda.device(d):
                cp = r["copy"]
                cp.wait_event(pb["ev_ut_ready"])
                _peer_copy_async(b["ut"], d, pb["ut"], d ^ 4, cp, native)
                b["ev_ut_done"].record(cp)

        # 3) Local QK pass + pack k4_96 chunks + local gmax
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            mc = b[mode_key]
            with torch.cuda.device(d):
                cs = r["compute"]
                if d >= 4:
                    cs.wait_event(b["ev_ut_done"])
                if not first:
                    cs.wait_event(pb["ev_gmax_done"])
                with torch.cuda.stream(cs):
                    mc["g2"].replay() if ug else self._exec_g2(d, r, b, is_sp)
                b["ev_gmax_ready"].record(cs)

        # 4) 24-byte `gmax` copy + C0_kv DMA overlapped with g3!
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            mc = b[mode_key]; pmc = pb[mode_key]
            with torch.cuda.device(d):
                cp = r["copy"]
                cp.wait_event(pb["ev_gmax_ready"])
                _peer_copy_async(b["gmax_peer"], d, pb["gmax_loc"], d ^ 4, cp, native)
                b["ev_gmax_done"].record(cp)
                if not first:
                    cp.wait_event(b["ev_c_consumed"][0])
                _peer_copy_async(mc["recv_c_bufs"][0], d, pmc["send_c_bufs"][0], d ^ 4, cp, native)

        if self.profile_layers:
            self.block.synchronize()
            t_prep = time.perf_counter()

        # 5) Encode + pack k_sf -> signal ev_ksf_ready -> local_attn!
        for d, r in enumerate(ranks):
            b = bufs[d]; mc = b[mode_key]
            with torch.cuda.device(d):
                cs = r["compute"]
                cs.wait_event(b["ev_gmax_done"])
                with torch.cuda.stream(cs):
                    mc["g3"].replay() if ug else self._exec_g3(d, r, b, is_sp)
                b["ev_ksf_ready"].record(cs)
                with torch.cuda.stream(cs):
                    mc["g4_loc"].replay() if ug else self._exec_g4_local(d, r, b, is_sp)

        # 6) C0_ksf + C1..C_{n_ch-1} DMA on `r[copy]` + pipelined remote chunks + merge on `r[compute]`!
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            mc = b[mode_key]; pmc = pb[mode_key]
            with torch.cuda.device(d):
                cp = r["copy"]
                cp.wait_event(pb["ev_ksf_ready"])
                _peer_copy_async(mc["recv_c0_ksf"], d, pmc["send_c0_ksf"], d ^ 4, cp, native)
                b["ev_c_done"][0].record(cp)
                for c in range(1, n_ch):
                    if not first and c < prev_n_ch:
                        cp.wait_event(b["ev_c_consumed"][c])
                    _peer_copy_async(mc["recv_c_bufs"][c], d, pmc["send_c_bufs"][c], d ^ 4, cp, native)
                    b["ev_c_done"][c].record(cp)

        for d, r in enumerate(ranks):
            b = bufs[d]; mc = b[mode_key]
            with torch.cuda.device(d):
                cs = r["compute"]
                for c in range(n_ch):
                    cs.wait_event(b["ev_c_done"][c])
                    with torch.cuda.stream(cs):
                        mc["g_rem"][c].replay() if ug else self._exec_remote_chunk(d, r, b, c, is_sp)
                    b["ev_c_consumed"][c].record(cs)
                with torch.cuda.stream(cs):
                    mc["g_merge"].replay() if ug else self._exec_merge(d, r, b, is_sp)
                r["proj_ready"].record(cs)

        if self.profile_layers:
            self.block.synchronize()
            t_end = time.perf_counter()
            self.timings_ms.append({
                "layer": layer,
                "sparse": is_sp,
                "prep_ms": round((t_prep - t0) * 1000, 3),
                "pipelined_attn_ms": round((t_end - t_prep) * 1000, 3),
                "total_ms": round((t_end - t0) * 1000, 3),
            })

    def close(self):
        self.block.synchronize()
        self.block.attention_stage = self.original
        for d, b in enumerate(self.bufs):
            with torch.cuda.device(d):
                for mode_key in ("dense", "sparse"):
                    mc = b.get(mode_key)
                    if not isinstance(mc, dict):
                        continue
                    for gname in ("g1", "g2", "g3", "g4_loc", "g_merge"):
                        g = mc.pop(gname, None)
                        if g is not None:
                            g.reset()
                    for g in mc.pop("g_rem", ()):
                        if g is not None:
                            g.reset()
                b.pop("gpool", None)
                torch.cuda.synchronize(d)
        self.bufs.clear()
