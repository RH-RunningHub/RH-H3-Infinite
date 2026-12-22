"""8-GPU CP2 Ring-Overlap DeCo-Attention v4 (Geometric 5-Chunk + g3-Overlapped C0_kv DMA + CUDA Graphs!).

Near-physical-limit hiding of 53.2 MB cross-NUMA SYS DMA (6.71 ms wire floor vs 6.72 ms compute floor):
  - Geometric 5-chunk tile split [45%, 25%, 16%, 9%, 5%] (~[56, 31, 20, 11, 7] tiles):
      last chunk C4 is ONLY 6-7 key tiles (~0.20 ms remote attn outside DMA shadow!).
  - C0's bulk KV (v8 + k4_96 + v_mean_c + v8_scale + v_flags) launches on `r['copy']` the instant
    24-byte `gmax` completes — hiding 100% of `g3` (`run_encode_from_gmax`, ~0.27 ms) behind SYS DMA!
  - Single fused 6-way exact FP32 LSE Triton merge (`merge6_lse_bf16`) -> `r['packed_attention']`.
"""
from __future__ import annotations

import ctypes
import time
import torch

from . import ensure_deco_importable
from .attn_asym import partial_scratch_elems, run_attn_asym
from .merge_triton import merge6_lse_bf16
from .pack_triton import hnd_to_nhd_qkv, pack_k4_96, unpack_k4_96
from .prep_split import (
    local_prep_shapes,
    run_basis_only,
    run_encode_from_gmax,
    run_qk_only,
    run_v_pass_only,
)

deco = ensure_deco_importable()
from deco_attention.constants import key_tiles  # noqa: E402

N_CHUNKS = 5
CHUNK_FRACS = (0.45, 0.25, 0.16, 0.09, 0.05)


def _load_cudart():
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
            return fn
        except OSError:
            continue
    return None


_PEER_COPY = _load_cudart()


def _peer_copy_async(dst: torch.Tensor, dst_dev: int, src: torch.Tensor, src_dev: int, stream: torch.cuda.Stream, native):
    if _PEER_COPY is not None:
        err = _PEER_COPY(dst.data_ptr(), dst_dev, src.data_ptr(), src_dev, dst.numel() * dst.element_size(), stream.cuda_stream)
        if err != 0:
            raise RuntimeError(f"cudaMemcpyPeerAsync failed: {err}")
    else:
        native.copy(dst, src, stream)


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _carve_pack(specs: list[tuple[str, torch.dtype, tuple[int, ...]]], dev: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    offsets = []
    cur = 0
    for name, dt, sh in specs:
        nbytes = int(torch.empty(0, dtype=dt).element_size())
        for s in sh:
            nbytes *= s
        offsets.append((name, dt, sh, cur, nbytes))
        cur = _align256(cur + nbytes)
    buf = torch.empty(max(cur, 256), dtype=torch.uint8, device=dev)
    views = {}
    for name, dt, sh, off, nb in offsets:
        views[name] = buf[off : off + nb].view(dt).view(sh)
    return buf, views


def _geom_tile_chunks(m: int, fracs: tuple[float, ...] = CHUNK_FRACS) -> list[tuple[int, int, int, int]]:
    """Split m tokens into geometric 128-key-tile-aligned spans: [(k0, k1, t0, t1), ...]."""
    T = key_tiles(m)
    counts = [max(4, int(round(T * f))) for f in fracs[:-1]]
    rem = T - sum(counts)
    while rem < 4:
        idx_max = max(range(len(counts)), key=lambda i: counts[i])
        counts[idx_max] -= 1
        rem += 1
    counts.append(rem)
    spans = []
    t0 = 0
    for tc in counts:
        t1 = t0 + tc
        k0 = t0 * 128
        k1 = min(t1 * 128, m)
        spans.append((k0, k1, t0, t1))
        t0 = t1
    assert spans[-1][1] == m and spans[-1][3] == T
    return spans


class CP2RingDeCoAttention:
    """Drop-in Geometric 5-Chunk + g3-Overlapped CUDA-Graph CP2 Ring-Overlap DeCo-Attention hook."""

    def __init__(
        self,
        block,
        token_tags: torch.Tensor,
        *,
        fallback_int8=None,
        keep_int8_layers: set[int] | None = None,
        use_cuda_graphs: bool = True,
        profile_layers: bool = False,
    ):
        assert len(block.ranks) == 8 and block.row_projection
        block.synchronize()
        self.block = block
        self.original = block.attention_stage
        self.fallback_int8 = fallback_int8
        self.keep_int8_layers = set(keep_int8_layers or ())
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.profile_layers = profile_layers
        self.active = True
        self._first_call = True
        self.timings_ms: list[dict[str, float]] = []

        self.S = int(block.tokens)
        self.m0 = int(block.ranks[0]["m"])
        self.m1 = int(block.ranks[4]["m"])
        self.H = int(block.ranks[0]["q"].shape[0])
        assert self.m0 + self.m1 == self.S and self.H == 14

        self.bufs: list[dict] = []
        for d in range(8):
            m_d = self.m0 if d < 4 else self.m1
            m_p = self.m1 if d < 4 else self.m0
            T_d = key_tiles(m_d)
            T_p = key_tiles(m_p)
            own_spans = _geom_tile_chunks(m_d)
            peer_spans = _geom_tile_chunks(m_p)

            with torch.cuda.device(d):
                prep_sh = local_prep_shapes(1, m_d, self.H, d)

                # Chunk 0 split into kv (ready after g2) + ksf (ready after g3); Chunks 1..4 single contiguous pack!
                send_c_bufs, send_c_views = [], []
                for c, (k0, k1, t0, t1) in enumerate(own_spans):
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
                        send_c0_ksf = torch.empty((1, self.H, tc, 3 * 512), dtype=torch.uint8, device=d)
                        cv["k_sf"] = send_c0_ksf
                        send_c_bufs.append(cb); send_c_views.append(cv)
                    else:
                        cb, cv = _carve_pack(kv_specs + [("k_sf", torch.uint8, (1, self.H, tc, 3 * 512))], d)
                        send_c_bufs.append(cb); send_c_views.append(cv)

                recv_c_bufs, recv_c_views = [], []
                rk4_c, rv_mean_c, o_rem_c, s_rem_c = [], [], [], []
                max_part = partial_scratch_elems(1, m_d, m_d, self.H, d)
                for c, (k0, k1, t0, t1) in enumerate(peer_spans):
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
                        recv_c0_ksf = torch.empty((1, self.H, tc, 3 * 512), dtype=torch.uint8, device=d)
                        cv["k_sf"] = recv_c0_ksf
                        recv_c_bufs.append(cb); recv_c_views.append(cv)
                    else:
                        cb, cv = _carve_pack(kv_specs + [("k_sf", torch.uint8, (1, self.H, tc, 3 * 512))], d)
                        recv_c_bufs.append(cb); recv_c_views.append(cv)
                    rk4_c.append(torch.empty((1, mc, self.H, 128), dtype=torch.uint8, device=d))
                    rv_mean_c.append(torch.empty((1, self.H, 8 * tc, 256), dtype=torch.uint8, device=d))
                    o_rem_c.append(torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d))
                    s_rem_c.append(torch.empty((1, m_d, self.H, 2), dtype=torch.float32, device=d))
                    max_part = max(max_part, partial_scratch_elems(1, m_d, mc, self.H, d))

                b = {
                    "m_d": m_d, "m_p": m_p, "T_d": T_d, "T_p": T_p,
                    "own_spans": own_spans, "peer_spans": peer_spans,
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
                    "send_c_bufs": send_c_bufs, "send_c_views": send_c_views,
                    "send_c0_ksf": send_c0_ksf, "recv_c0_ksf": recv_c0_ksf,
                    "recv_c_bufs": recv_c_bufs, "recv_c_views": recv_c_views,
                    "rk4_c": rk4_c, "rv_mean_c": rv_mean_c, "o_rem_c": o_rem_c, "s_rem_c": s_rem_c,
                    "o_loc": torch.empty((1, m_d, self.H, 128), dtype=torch.bfloat16, device=d),
                    "s_loc": torch.empty((1, m_d, self.H, 2), dtype=torch.float32, device=d),
                    "partial": torch.empty(max_part, dtype=torch.float32, device=d),
                    "ev_ut_ready": torch.cuda.Event(),
                    "ev_ut_done": torch.cuda.Event(),
                    "ev_gmax_ready": torch.cuda.Event(),
                    "ev_gmax_done": torch.cuda.Event(),
                    "ev_ksf_ready": torch.cuda.Event(),
                    "ev_c_done": [torch.cuda.Event() for _ in range(N_CHUNKS)],
                    "ev_c_consumed": [torch.cuda.Event() for _ in range(N_CHUNKS)],
                }
                if d < 4:
                    tags_cp0 = token_tags[:m_d].to(device=d, dtype=torch.int32).contiguous()
                    b["rows_cp0"] = deco.sample_rows(m_d, device=d, token_tags=tags_cp0)
                self.bufs.append(b)

        # Sequential per-GPU compile warmup + CUDA Graph capture!
        for d in range(8):
            r = block.ranks[d]
            b = self.bufs[d]
            with torch.cuda.device(d):
                b["q_nhd"].zero_(); b["k_nhd"].zero_(); b["v_nhd"].zero_()
                b["ut"].zero_(); b["gmax_loc"].fill_(1.0); b["gmax_peer"].fill_(1.0); b["gmax_glob"].fill_(1.0)
                for c in range(N_CHUNKS):
                    rv = b["recv_c_views"][c]
                    rv["v8"].zero_(); rv["v_mean_c"].zero_(); rv["v8_scale"].fill_(1.0)
                    rv["v_flags"].zero_(); rv["k4_96"].zero_(); rv["k_sf"].zero_()
                self._exec_g1(d, r, b)
                self._exec_g2(d, r, b)
                self._exec_g3(d, r, b)
                self._exec_g4_local(d, r, b)
                for c in range(N_CHUNKS):
                    self._exec_remote_chunk(d, r, b, c)
                self._exec_merge(d, r, b)
                torch.cuda.synchronize(d)

                if self.use_cuda_graphs:
                    cs = r["compute"]
                    gpool = torch.cuda.graph_pool_handle()
                    b["gpool"] = gpool
                    for gname, fn in (
                        ("g1", lambda: self._exec_g1(d, r, b)),
                        ("g2", lambda: self._exec_g2(d, r, b)),
                        ("g3", lambda: self._exec_g3(d, r, b)),
                        ("g4_loc", lambda: self._exec_g4_local(d, r, b)),
                        ("g_merge", lambda: self._exec_merge(d, r, b)),
                    ):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=gpool, stream=cs):
                            fn()
                        b[gname] = g
                    b["g_rem"] = []
                    for c in range(N_CHUNKS):
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=gpool, stream=cs):
                            self._exec_remote_chunk(d, r, b, c)
                        b["g_rem"].append(g)
                    torch.cuda.synchronize(d)
                    torch.cuda.synchronize(d)

        block.attention_stage = self.run

    def _exec_g1(self, d, r, b):
        hnd_to_nhd_qkv(r["q"], r["k"], r["v"], b["q_nhd"], b["k_nhd"], b["v_nhd"])
        if d < 4:
            run_basis_only(b["q_nhd"], b["k_nhd"], b["rows_cp0"], b["ut"])
        run_v_pass_only(b["v_nhd"], b["vmax"], b["v8"], b["v_mean"], b["v8_scale"], b["v_flags"])
        vm4 = b["v_mean"].view(1, self.H, b["T_d"], 8, 256)[:, :, :, 0, :]
        for c, (k0, k1, t0, t1) in enumerate(b["own_spans"]):
            sv = b["send_c_views"][c]
            sv["v8"].copy_(b["v8"][:, k0:k1])
            sv["v_mean_c"].copy_(vm4[:, :, t0:t1])
            sv["v8_scale"].copy_(b["v8_scale"])
            sv["v_flags"].copy_(b["v_flags"][:, :, t0:t1])

    def _exec_g2(self, d, r, b):
        run_qk_only(b["q_nhd"], b["k_nhd"], b["ut"], b["q4"], b["k4"], b["prov"], b["gmax"])
        for c, (k0, k1, t0, t1) in enumerate(b["own_spans"]):
            pack_k4_96(b["k4"][:, k0:k1], b["send_c_views"][c]["k4_96"])
        torch.amax(b["gmax"][:, :6], dim=0, out=b["gmax_loc"])

    def _exec_g3(self, d, r, b):
        torch.maximum(b["gmax_loc"], b["gmax_peer"], out=b["gmax_glob"][0, :6])
        run_encode_from_gmax(
            b["prov"], b["gmax_glob"], b["q_sf"], b["k_sf"], b["score_scale"],
            1, self.H, b["m_d"], 1,
        )
        for c, (k0, k1, t0, t1) in enumerate(b["own_spans"]):
            b["send_c_views"][c]["k_sf"].copy_(b["k_sf"][:, :, t0:t1])

    def _exec_g4_local(self, d, r, b):
        run_attn_asym(
            q4=b["q4"], q_sf=b["q_sf"], score_scale=b["score_scale"],
            k4=b["k4"], k_sf=b["k_sf"], v8=b["v8"], v_mean=b["v_mean"],
            v8_scale=b["v8_scale"], v_flags=b["v_flags"],
            o=b["o_loc"], stats=b["s_loc"], partial=b["partial"],
        )

    def _exec_remote_chunk(self, d, r, b, c: int):
        rv = b["recv_c_views"][c]
        _, _, t0, t1 = b["peer_spans"][c]
        tc = t1 - t0
        unpack_k4_96(rv["k4_96"], b["rk4_c"][c])
        b["rv_mean_c"][c].view(1, self.H, tc, 8, 256).copy_(rv["v_mean_c"].unsqueeze(3))
        run_attn_asym(
            q4=b["q4"], q_sf=b["q_sf"], score_scale=b["score_scale"],
            k4=b["rk4_c"][c], k_sf=rv["k_sf"], v8=rv["v8"], v_mean=b["rv_mean_c"][c],
            v8_scale=rv["v8_scale"], v_flags=rv["v_flags"],
            o=b["o_rem_c"][c], stats=b["s_rem_c"][c], partial=b["partial"],
        )

    def _exec_merge(self, d, r, b):
        merge6_lse_bf16(
            b["o_loc"], b["s_loc"],
            b["o_rem_c"][0], b["s_rem_c"][0],
            b["o_rem_c"][1], b["s_rem_c"][1],
            b["o_rem_c"][2], b["s_rem_c"][2],
            b["o_rem_c"][3], b["s_rem_c"][3],
            b["o_rem_c"][4], b["s_rem_c"][4],
            r["packed_attention"],
        )

    def run(self):
        if not self.active:
            return self.original()
        layer = int(self.block.current_layer)
        if self.fallback_int8 is not None and layer in self.keep_int8_layers:
            return self.fallback_int8.run()

        ranks = self.block.ranks
        bufs = self.bufs
        native = self.block.native
        first = self._first_call
        self._first_call = False
        ug = self.use_cuda_graphs

        if self.profile_layers:
            self.block.synchronize()
            t0 = time.perf_counter()

        # 1) Transpose + Basis(CP0) + V-pass + pack V chunks
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            with torch.cuda.device(d):
                cs = r["compute"]
                if not first:
                    cs.wait_event(pb["ev_c_done"][N_CHUNKS - 1])
                    if d < 4:
                        cs.wait_event(pb["ev_ut_done"])
                with torch.cuda.stream(cs):
                    b["g1"].replay() if ug else self._exec_g1(d, r, b)
                r["kv_received"].record(cs)
                if d < 4:
                    b["ev_ut_ready"].record(cs)

        # 2) Tiny 114 KB `ut` copy CP0->CP1 on empty copy engine
        for d in range(4, 8):
            r = ranks[d]; b = bufs[d]; pb = bufs[d ^ 4]
            with torch.cuda.device(d):
                cp = r["copy"]
                cp.wait_event(pb["ev_ut_ready"])
                _peer_copy_async(b["ut"], d, pb["ut"], d ^ 4, cp, native)
                b["ev_ut_done"].record(cp)

        # 3) Local QK pass + pack k4_96 chunks + local gmax -> C0_kv is NOW READY!
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            with torch.cuda.device(d):
                cs = r["compute"]
                if d >= 4:
                    cs.wait_event(b["ev_ut_done"])
                if not first:
                    cs.wait_event(pb["ev_gmax_done"])
                with torch.cuda.stream(cs):
                    b["g2"].replay() if ug else self._exec_g2(d, r, b)
                b["ev_gmax_ready"].record(cs)

        # 4) 24-byte `gmax` copy, then IMMEDIATELY start C0_kv DMA (~22.6 MB) overlapped with g3!
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            with torch.cuda.device(d):
                cp = r["copy"]
                cp.wait_event(pb["ev_gmax_ready"])
                _peer_copy_async(b["gmax_peer"], d, pb["gmax_loc"], d ^ 4, cp, native)
                b["ev_gmax_done"].record(cp)
                if not first:
                    cp.wait_event(b["ev_c_consumed"][0])
                _peer_copy_async(b["recv_c_bufs"][0], d, pb["send_c_bufs"][0], d ^ 4, cp, native)

        if self.profile_layers:
            # Note: profiling syncs before g3 so we measure prep(g1+g2) vs g3+pipelined!
            self.block.synchronize()
            t_prep = time.perf_counter()

        # 5) Encode + pack k_sf (overlapped with C0_kv DMA!) -> signal ev_ksf_ready -> local_attn!
        for d, r in enumerate(ranks):
            b = bufs[d]
            with torch.cuda.device(d):
                cs = r["compute"]
                cs.wait_event(b["ev_gmax_done"])
                with torch.cuda.stream(cs):
                    b["g3"].replay() if ug else self._exec_g3(d, r, b)
                b["ev_ksf_ready"].record(cs)
                with torch.cuda.stream(cs):
                    b["g4_loc"].replay() if ug else self._exec_g4_local(d, r, b)

        # 6) C0_ksf + C1..C4 DMA on `r['copy']` + pipelined remote chunks 0..4 + 6-way merge on `r['compute']`!
        for d, r in enumerate(ranks):
            b = bufs[d]; pb = bufs[d ^ 4]
            with torch.cuda.device(d):
                cp = r["copy"]
                cp.wait_event(pb["ev_ksf_ready"])
                _peer_copy_async(b["recv_c0_ksf"], d, pb["send_c0_ksf"], d ^ 4, cp, native)
                b["ev_c_done"][0].record(cp)
                for c in range(1, N_CHUNKS):
                    if not first:
                        cp.wait_event(b["ev_c_consumed"][c])
                    _peer_copy_async(b["recv_c_bufs"][c], d, pb["send_c_bufs"][c], d ^ 4, cp, native)
                    b["ev_c_done"][c].record(cp)

        for d, r in enumerate(ranks):
            b = bufs[d]
            with torch.cuda.device(d):
                cs = r["compute"]
                for c in range(N_CHUNKS):
                    cs.wait_event(b["ev_c_done"][c])
                    with torch.cuda.stream(cs):
                        b["g_rem"][c].replay() if ug else self._exec_remote_chunk(d, r, b, c)
                    b["ev_c_consumed"][c].record(cs)
                with torch.cuda.stream(cs):
                    b["g_merge"].replay() if ug else self._exec_merge(d, r, b)
                r["proj_ready"].record(cs)

        if self.profile_layers:
            self.block.synchronize()
            t_end = time.perf_counter()
            self.timings_ms.append({
                "prep_ms": round((t_prep - t0) * 1000, 3),
                "pipelined_attn_ms": round((t_end - t_prep) * 1000, 3),
                "total_ms": round((t_end - t0) * 1000, 3),
            })

    def close(self):
        self.block.synchronize()
        self.block.attention_stage = self.original
        for d, b in enumerate(self.bufs):
            with torch.cuda.device(d):
                for gname in ("g1", "g2", "g3", "g4_loc", "g_merge"):
                    g = b.pop(gname, None)
                    if g is not None:
                        g.reset()
                for g in b.pop("g_rem", ()):
                    if g is not None:
                        g.reset()
                b.pop("gpool", None)
                torch.cuda.synchronize(d)
        self.bufs.clear()
