"""Decoupled sm120/fp8pv preparation kernels for CP2 Ring DeCo-Attention.

Zero modification to trtllm_deco: directly reuses NVIDIA's _eig, _vscan_gs, v_kernel,
qk_kernel, and encode_kernel in 4 independently schedulable stages so:
  1) Local V-pass runs immediately on local m_d tokens -> starts streaming V8+Vmean across SYS right away!
  2) Global basis U^T runs on 128 tag-sampled (Q, K) rows (64 from CP0 + 64 from CP1) -> 114 KB broadcast!
  3) Local QK-pass uses global U^T -> writes Q4, K4, prov, and local 6-float gmax -> 24-byte max sync!
  4) Encode uses synced global 6-float gmax -> bit-exact globally consistent q_sf, k_sf, and score_scale!
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from . import ensure_deco_importable

ensure_deco_importable()

from deco_attention.constants import DEFAULT_RANK, HEAD_DIM, QK_CHANNELS, key_tiles  # noqa: E402
from deco_attention.inputs import hadamard  # noqa: E402
from deco_attention.runtime import current_stream, num_sms, token_pitches  # noqa: E402
from deco_attention.sm120.fp8pv.softmax import MIN_SCORE_LOG2  # noqa: E402
from deco_attention.sm120.fp8pv.v_pass import V_THREADS, _vscan_gs, v_kernel  # noqa: E402
from deco_attention.sm120.prep.basis import EIG_THREADS, SM_TOTAL, _eig  # noqa: E402
from deco_attention.sm120.prep.encode import ENCODE_THREADS, encode_kernel  # noqa: E402
from deco_attention.sm120.prep.qk_pass import QK_THREADS, TILE_SCALES, qk_kernel  # noqa: E402


@cute.kernel
def basis_only_kernel(
    q_p: Int64,
    k_p: Int64,
    rows_p: Int64,
    had_p: Int64,
    ut_p: Int64,
    S: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    NQK: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    pid, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, SM_TOTAL // 4, byte_alignment=128)
    sb = Int32(buf.toint())
    _eig(q_p, k_p, rows_p, had_p, ut_p, pid, S, H, QP, KP, NQK, tid, sb, None, None)


@cute.kernel
def vscan_only_kernel(
    v_p: Int64,
    vmax_p: Int64,
    B: Int32,
    S: Int32,
    H: Int32,
    VP: Int32,
    nspare: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, SM_TOTAL // 4, byte_alignment=128)
    sb = Int32(buf.toint())
    _vscan_gs(v_p, vmax_p, B, S, H, VP, cta, nspare, tid, sb, None)


@cute.jit
def _host_basis_only(
    q_p: Int64, k_p: Int64, rows_p: Int64, had_p: Int64, ut_p: Int64,
    S: Int32, H: Int32, QP: Int32, KP: Int32, NQK: Int32, BH: Int32,
    stream: cuda.CUstream,
):
    basis_only_kernel(q_p, k_p, rows_p, had_p, ut_p, S, H, QP, KP, NQK).launch(
        grid=(BH, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream
    )


@cute.jit
def _host_v_pass_only(
    v_p: Int64, vmax_p: Int64, v8_p: Int64, vmean_p: Int64, v8s_p: Int64, flags_p: Int64,
    B: Int32, S: Int32, H: Int32, VP: Int32, T: Int32, nspare: Int32, nv_items: Int32, nv_cta: Int32,
    stream: cuda.CUstream,
):
    vscan_only_kernel(v_p, vmax_p, B, S, H, VP, nspare).launch(
        grid=(nspare, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream
    )
    v_kernel(v_p, vmax_p, v8_p, vmean_p, v8s_p, flags_p, S, H, VP, T, nspare, nv_items, nv_cta, None).launch(
        grid=(nv_cta, 1, 1), block=(V_THREADS, 1, 1), stream=stream
    )


@cute.jit
def _host_qk_only(
    q_p: Int64, k_p: Int64, had_p: Int64, ut_p: Int64,
    q4_p: Int64, k4_p: Int64, prov_p: Int64, gmax_p: Int64,
    B: Int32, S: Int32, H: Int32, QP: Int32, KP: Int32, T: Int32, nqk_items: Int32, nqk_cta: Int32,
    stream: cuda.CUstream,
):
    qk_kernel(
        q_p, k_p, had_p, ut_p, q4_p, k4_p, prov_p, gmax_p,
        B, S, H, QP, KP, T, nqk_items, nqk_cta, None, tile_pitch=None,
    ).launch(grid=(nqk_cta, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)


@cute.jit
def _host_encode_only(
    prov_p: Int64, gmax_p: Int64, qsf_p: Int64, ksf_p: Int64, score_scale_p: Int64,
    B: Int32, H: Int32, T: Int32, nqk_cta_eff: Int32, msl: Int32, nenc_cta: Int32,
    stream: cuda.CUstream,
):
    encode_kernel(
        prov_p, gmax_p, qsf_p, ksf_p, score_scale_p,
        B, H, T, nqk_cta_eff, msl, nenc_cta, tile_pitch=None,
    ).launch(grid=(nenc_cta, 1, 1), block=(ENCODE_THREADS, 1, 1), stream=stream)


_CACHE: dict = {}


def _get_fn(tag: str, host_fn, dev_idx: int, n_i64: int, n_i32: int):
    key = (tag, dev_idx)
    fn = _CACHE.get(key)
    if fn is None:
        args = [Int64(0)] * n_i64 + [Int32(1)] * n_i32 + [cute.runtime.make_fake_stream()]
        fn = _CACHE[key] = cute.compile(host_fn, *args)
    return fn


def run_basis_only(q_samp: torch.Tensor, k_samp: torch.Tensor, rows: torch.Tensor, ut: torch.Tensor) -> None:
    B, S, H, _ = q_samp.shape
    dev = q_samp.device
    qp, kp, _ = token_pitches(q_samp, k_samp, k_samp)
    fn = _get_fn("basis", _host_basis_only, dev.index, 5, 6)
    fn(
        q_samp.data_ptr(), k_samp.data_ptr(), rows.data_ptr(), hadamard(dev).data_ptr(), ut.data_ptr(),
        S, H, qp, kp, rows.shape[-1], B * H,
        current_stream(dev),
    )


def run_v_pass_only(
    v: torch.Tensor, vmax: torch.Tensor, v8: torch.Tensor, v_mean: torch.Tensor, v8_scale: torch.Tensor, v_flags: torch.Tensor
) -> None:
    B, S, H, _ = v.shape
    dev = v.device
    nsm = num_sms(dev)
    T = key_tiles(S)
    nspare = max(nsm - B * H, 16)
    nv_items = B * H * T
    nv_cta = min(nv_items, 2 * nsm)
    _, _, vp = token_pitches(v, v, v)
    fn = _get_fn("vpass", _host_v_pass_only, dev.index, 6, 8)
    fn(
        v.data_ptr(), vmax.data_ptr(), v8.data_ptr(), v_mean.data_ptr(), v8_scale.data_ptr(), v_flags.data_ptr(),
        B, S, H, vp, T, nspare, nv_items, nv_cta,
        current_stream(dev),
    )


def run_qk_only(
    q: torch.Tensor, k: torch.Tensor, ut: torch.Tensor,
    q4: torch.Tensor, k4: torch.Tensor, prov: torch.Tensor, gmax: torch.Tensor,
) -> int:
    B, S, H, _ = q.shape
    dev = q.device
    nsm = num_sms(dev)
    T = key_tiles(S)
    nqk_items = 2 * B * H * T
    nqk_cta = min(nqk_items, nsm)
    qp, kp, _ = token_pitches(q, k, k)
    fn = _get_fn("qk", _host_qk_only, dev.index, 8, 8)
    fn(
        q.data_ptr(), k.data_ptr(), hadamard(dev).data_ptr(), ut.data_ptr(),
        q4.data_ptr(), k4.data_ptr(), prov.data_ptr(), gmax.data_ptr(),
        B, S, H, qp, kp, T, nqk_items, nqk_cta,
        current_stream(dev),
    )
    return nqk_cta


def run_encode_from_gmax(
    prov: torch.Tensor, gmax_eff: torch.Tensor, q_sf: torch.Tensor, k_sf: torch.Tensor, score_scale: torch.Tensor,
    B: int, H: int, S: int, nqk_cta_eff: int = 1,
) -> None:
    dev = prov.device
    nsm = num_sms(dev)
    T = key_tiles(S)
    nenc_cta = min(max((2 * B * H * T * QK_CHANNELS + ENCODE_THREADS - 1) // ENCODE_THREADS, 1), 8 * nsm)
    fn = _get_fn("enc", _host_encode_only, dev.index, 5, 6)
    fn(
        prov.data_ptr(), gmax_eff.data_ptr(), q_sf.data_ptr(), k_sf.data_ptr(), score_scale.data_ptr(),
        B, H, T, nqk_cta_eff, MIN_SCORE_LOG2, nenc_cta,
        current_stream(dev),
    )


def local_prep_shapes(B: int, S: int, H: int, dev: torch.device | int):
    nsm = num_sms(dev)
    BH = B * H
    T = key_tiles(S)
    nspare = max(nsm - BH, 16)
    nqk_cta = min(2 * BH * T, nsm)
    return {
        "ut": (torch.bfloat16, (BH * DEFAULT_RANK * HEAD_DIM,)),
        "vmax": (torch.float32, (nspare,)),
        "gmax": (torch.float32, (nqk_cta, 8)),
        "prov": (torch.bfloat16, (2 * BH * T * TILE_SCALES,)),
        "q4": (torch.uint8, (B, S, H, 128)),
        "q_sf": (torch.uint8, (B, H, T, 3 * 512)),
        "score_scale": (torch.float32, (1,)),
        # V pack (streamed immediately after v_pass)
        "v8": (torch.uint8, (B, S, H, 128)),
        "v_mean": (torch.uint8, (B, H, 8 * T, 256)),
        "v8_scale": (torch.float32, (1,)),
        "v_flags": (torch.int32, (B, H, T)),
        # K pack (streamed immediately after encode)
        "k4": (torch.uint8, (B, S, H, 128)),
        "k_sf": (torch.uint8, (B, H, T, 3 * 512)),
    }
