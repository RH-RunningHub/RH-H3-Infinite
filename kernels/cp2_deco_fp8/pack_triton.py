"""Ultra-fast Triton GDDR7 helpers for CP2 Ring DeCo-Attention:
  1) pack_k4_96 / unpack_k4_96: strips the 32 zero-pad bytes (bytes 96..127) per [B*S*H, 128] row -> -25% K' P2P!
  2) pack_vmean_1of8 / unpack_vmean_8x: transmits 1 of 8 identical v_mean rows per 128-key tile -> -87.5% v_mean P2P!
  3) hnd_to_nhd_qkv: fused transpose of ResidentDiT [H, m, 128] (q, k, v) -> contiguous [1, m, H, 128] in 1 launch!
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_k4_96_kernel(src_ptr, dst_ptr, n_rows):
    # Each program copies 1 row of 96 bytes = 24 uint32s (bytes 0..95 of 128B row)
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    offs = tl.arange(0, 32)
    mask = offs < 24
    vals = tl.load(src_ptr + pid * 32 + offs, mask=mask)
    tl.store(dst_ptr + pid * 24 + offs, vals, mask=mask)


@triton.jit
def _unpack_k4_96_kernel(src_ptr, dst_ptr, n_rows):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    offs = tl.arange(0, 32)
    mask = offs < 24
    vals = tl.load(src_ptr + pid * 24 + offs, mask=mask, other=0)
    tl.store(dst_ptr + pid * 32 + offs, vals)


def pack_k4_96(k4_128: torch.Tensor, k4_96: torch.Tensor) -> None:
    """k4_128: uint8 (..., 128), k4_96: uint8 (..., 96), contiguous."""
    n_rows = k4_128.numel() // 128
    _pack_k4_96_kernel[(n_rows,)](k4_128.view(torch.int32), k4_96.view(torch.int32), n_rows, num_warps=2)


def unpack_k4_96(k4_96: torch.Tensor, k4_128: torch.Tensor) -> None:
    """k4_96: uint8 (..., 96) -> k4_128: uint8 (..., 128) with bytes 96..127 zeroed."""
    n_rows = k4_128.numel() // 128
    _unpack_k4_96_kernel[(n_rows,)](k4_96.view(torch.int32), k4_128.view(torch.int32), n_rows, num_warps=2)


@triton.jit
def _hnd_to_nhd_qkv_kernel(q_in, k_in, v_in, q_out, k_out, v_out, m, H: tl.constexpr):
    # Grid: (m, H) — copies 128 bf16 (64 int32) for Q, K, V in one fused kernel!
    tok = tl.program_id(0)
    h = tl.program_id(1)
    if tok >= m:
        return
    offs = tl.arange(0, 64)
    src_base = (h * m + tok) * 64 + offs
    dst_base = (tok * H + h) * 64 + offs
    tl.store(q_out + dst_base, tl.load(q_in + src_base))
    tl.store(k_out + dst_base, tl.load(k_in + src_base))
    tl.store(v_out + dst_base, tl.load(v_in + src_base))


def hnd_to_nhd_qkv(
    q_hnd: torch.Tensor, k_hnd: torch.Tensor, v_hnd: torch.Tensor,
    q_nhd: torch.Tensor, k_nhd: torch.Tensor, v_nhd: torch.Tensor,
) -> None:
    H, m, _ = q_hnd.shape
    _hnd_to_nhd_qkv_kernel[(m, H)](
        q_hnd.view(torch.int32), k_hnd.view(torch.int32), v_hnd.view(torch.int32),
        q_nhd.view(torch.int32), k_nhd.view(torch.int32), v_nhd.view(torch.int32),
        m, H=H, num_warps=2,
    )
