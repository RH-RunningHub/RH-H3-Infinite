"""Python ctypes bindings for `librealita_fused_ops.so` (SM120 fused block operators)."""
from __future__ import annotations

import ctypes

import torch

from kernels._lib_resolver import resolve_kernel_so

_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = resolve_kernel_so("librealita_fused_ops.so")
    lib = ctypes.CDLL(str(lib_path))
    lib.realita_rmsnorm_adaln.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.realita_residual_rmsnorm_adaln.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.realita_residual_only.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.realita_qkv_qknorm_rope_nhd.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.realita_rope_k_layers_nhd.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.realita_rope_k_layers_nhd.restype = ctypes.c_int
    lib.realita_stage_d2d_3.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.realita_stage_d2d_3.restype = ctypes.c_int
    lib.realita_qkv_qknorm_rope_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.realita_qkv_qknorm_rope_batch.restype = ctypes.c_int
    lib.realita_residual_rmsnorm_adaln_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.realita_residual_rmsnorm_adaln_batch.restype = ctypes.c_int
    lib.realita_swiglu_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.realita_swiglu_batch.restype = ctypes.c_int
    lib.realita_rmsnorm_adaln_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.realita_rmsnorm_adaln_batch.restype = ctypes.c_int
    lib.realita_residual_only_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.realita_residual_only_batch.restype = ctypes.c_int
    lib.realita_rope_k_nhd.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.realita_swiglu.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    _LIB = lib
    return lib


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with rc={rc}")


def rmsnorm_adaln(
    dev: int, x: torch.Tensor, norm_w: torch.Tensor,
    shift_tbl: torch.Tensor, scale_tbl: torch.Tensor, adaln_idx: torch.Tensor,
    out: torch.Tensor, M: int, D: int = 5376, eps: float = 1e-5, stream: int = 0,
) -> None:
    _check(_lib().realita_rmsnorm_adaln(
        dev, x.data_ptr(), norm_w.data_ptr(),
        shift_tbl.data_ptr(), scale_tbl.data_ptr(), adaln_idx.data_ptr(),
        out.data_ptr(), M, D, float(eps), stream,
    ), "realita_rmsnorm_adaln")


def residual_rmsnorm_adaln(
    dev: int, x: torch.Tensor, proj_f32: torch.Tensor, gate_tbl: torch.Tensor,
    norm_w: torch.Tensor, shift_tbl: torch.Tensor, scale_tbl: torch.Tensor, adaln_idx: torch.Tensor,
    norm_out: torch.Tensor, M: int, D: int = 5376, eps: float = 1e-5, stream: int = 0,
) -> None:
    _check(_lib().realita_residual_rmsnorm_adaln(
        dev, x.data_ptr(), proj_f32.data_ptr(), gate_tbl.data_ptr(),
        norm_w.data_ptr(), shift_tbl.data_ptr(), scale_tbl.data_ptr(), adaln_idx.data_ptr(),
        norm_out.data_ptr(), M, D, float(eps), stream,
    ), "realita_residual_rmsnorm_adaln")


def residual_only(
    dev: int, x: torch.Tensor, proj_f32: torch.Tensor, gate_tbl: torch.Tensor,
    adaln_idx: torch.Tensor, M: int, D: int = 5376, stream: int = 0,
) -> None:
    _check(_lib().realita_residual_only(
        dev, x.data_ptr(), proj_f32.data_ptr(), gate_tbl.data_ptr(),
        adaln_idx.data_ptr(), M, D, stream,
    ), "realita_residual_only")


def qkv_qknorm_rope_nhd(
    dev: int, qkv: torch.Tensor, nq_w: torch.Tensor, nk_w: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor,
    q_rot_out: torch.Tensor, k_rot_out: torch.Tensor,
    k_pre_out: torch.Tensor | None, v_out: torch.Tensor,
    M: int, H: int, eps: float = 1e-5, stream: int = 0,
) -> None:
    k_pre_ptr = k_pre_out.data_ptr() if k_pre_out is not None else 0
    _check(_lib().realita_qkv_qknorm_rope_nhd(
        dev, qkv.data_ptr(), nq_w.data_ptr(), nk_w.data_ptr(),
        cos_q.data_ptr(), sin_q.data_ptr(),
        q_rot_out.data_ptr(), k_rot_out.data_ptr(), k_pre_ptr, v_out.data_ptr(),
        M, H, float(eps), stream,
    ), "realita_qkv_qknorm_rope_nhd")


def rope_k_nhd(
    dev: int, k_pre: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    k_rot_out: torch.Tensor, S: int, H: int, stream: int = 0,
) -> None:
    _check(_lib().realita_rope_k_nhd(
        dev, k_pre.data_ptr(), cos_k.data_ptr(), sin_k.data_ptr(),
        k_rot_out.data_ptr(), S, H, stream,
    ), "realita_rope_k_nhd")


def swiglu(
    dev: int, up: torch.Tensor, act: torch.Tensor, M: int, D: int, stream: int = 0,
) -> None:
    _check(_lib().realita_swiglu(
        dev, up.data_ptr(), act.data_ptr(), M, D, stream,
    ), "realita_swiglu")


def rope_k_layers_nhd(
    dev: int, k_pre: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    k_rot_out: torch.Tensor, num_layers: int, max_kv: int, S: int, H: int, stream_ptr: int,
) -> None:
    rc = _lib().realita_rope_k_layers_nhd(
        dev, k_pre.data_ptr(), cos_k.data_ptr(), sin_k.data_ptr(),
        k_rot_out.data_ptr(), num_layers, max_kv, S, H, stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"realita_rope_k_layers_nhd failed: rc={rc}")


def stage_d2d_3(
    dev: int,
    dst0: int, src0: int, n0: int,
    dst1: int, src1: int, n1: int,
    dst2: int, src2: int, n2: int,
    stream_ptr: int,
) -> None:
    rc = _lib().realita_stage_d2d_3(dev, dst0, src0, n0, dst1, src1, n1, dst2, src2, n2, stream_ptr)
    if rc != 0:
        raise RuntimeError(f"realita_stage_d2d_3 failed: rc={rc}")


def qkv_qknorm_rope_batch(n, devs, qkv, nq, nk, cq, sq, qo, kro, kpo, vo, m_arr, H, eps, streams) -> None:
    rc = _lib().realita_qkv_qknorm_rope_batch(n, devs, qkv, nq, nk, cq, sq, qo, kro, kpo, vo, m_arr, H, eps, streams)
    if rc != 0:
        raise RuntimeError(f"realita_qkv_qknorm_rope_batch failed: rc={rc}")


def residual_rmsnorm_adaln_batch(n, devs, x, proj, gate, nw, sh, sc, idx, out, m_arr, D, eps, streams) -> None:
    rc = _lib().realita_residual_rmsnorm_adaln_batch(n, devs, x, proj, gate, nw, sh, sc, idx, out, m_arr, D, eps, streams)
    if rc != 0:
        raise RuntimeError(f"realita_residual_rmsnorm_adaln_batch failed: rc={rc}")


def swiglu_batch(n, devs, up, act, m_arr, D, streams) -> None:
    rc = _lib().realita_swiglu_batch(n, devs, up, act, m_arr, D, streams)
    if rc != 0:
        raise RuntimeError(f"realita_swiglu_batch failed: rc={rc}")


def rmsnorm_adaln_batch(n, devs, x, nw, sh, sc, idx, out, m_arr, D, eps, streams) -> None:
    rc = _lib().realita_rmsnorm_adaln_batch(n, devs, x, nw, sh, sc, idx, out, m_arr, D, eps, streams)
    if rc != 0:
        raise RuntimeError(f"realita_rmsnorm_adaln_batch failed: rc={rc}")


def residual_only_batch(n, devs, x, proj, gate, idx, m_arr, D, streams) -> None:
    rc = _lib().realita_residual_only_batch(n, devs, x, proj, gate, idx, m_arr, D, streams)
    if rc != 0:
        raise RuntimeError(f"realita_residual_only_batch failed: rc={rc}")
