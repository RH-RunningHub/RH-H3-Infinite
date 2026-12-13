"""Fused Triton kernel merging (O0, anc0, l0) + (O1, anc1, l1) directly into BF16 out [Sq, H, 128]."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_lse_kernel(
    o0_ptr, s0_ptr, o1_ptr, s1_ptr, out_ptr,
    n_rows,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    a0 = tl.load(s0_ptr + pid * 2).to(tl.float32)
    l0 = tl.load(s0_ptr + pid * 2 + 1).to(tl.float32)
    a1 = tl.load(s1_ptr + pid * 2).to(tl.float32)
    l1 = tl.load(s1_ptr + pid * 2 + 1).to(tl.float32)

    m = tl.maximum(a0, a1)
    w0 = l0 * tl.exp2(a0 - m)
    w1 = l1 * tl.exp2(a1 - m)
    inv = 1.0 / (w0 + w1 + 1e-30)
    f0 = w0 * inv
    f1 = w1 * inv

    offs = tl.arange(0, BLOCK_D)
    base = pid * BLOCK_D + offs
    v0 = tl.load(o0_ptr + base).to(tl.float32)
    v1 = tl.load(o1_ptr + base).to(tl.float32)
    res = (v0 * f0 + v1 * f1).to(tl.bfloat16)
    tl.store(out_ptr + base, res)


def merge_lse_bf16(o0: torch.Tensor, stats0: torch.Tensor, o1: torch.Tensor, stats1: torch.Tensor, out: torch.Tensor) -> None:
    """o0, o1, out: contiguous BF16 with identical total elements (n_rows * 128); stats0, stats1: FP32 (..., 2)."""
    n_rows = o0.numel() // 128
    _merge_lse_kernel[(n_rows,)](o0, stats0, o1, stats1, out, n_rows, BLOCK_D=128, num_warps=4)


@triton.jit
def _merge5_lse_kernel(
    o0_p, s0_p, o1_p, s1_p, o2_p, s2_p, o3_p, s3_p, o4_p, s4_p, out_p,
    n_rows,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    a0 = tl.load(s0_p + pid * 2).to(tl.float32); l0 = tl.load(s0_p + pid * 2 + 1).to(tl.float32)
    a1 = tl.load(s1_p + pid * 2).to(tl.float32); l1 = tl.load(s1_p + pid * 2 + 1).to(tl.float32)
    a2 = tl.load(s2_p + pid * 2).to(tl.float32); l2 = tl.load(s2_p + pid * 2 + 1).to(tl.float32)
    a3 = tl.load(s3_p + pid * 2).to(tl.float32); l3 = tl.load(s3_p + pid * 2 + 1).to(tl.float32)
    a4 = tl.load(s4_p + pid * 2).to(tl.float32); l4 = tl.load(s4_p + pid * 2 + 1).to(tl.float32)

    m = tl.maximum(tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3)), a4)
    w0 = l0 * tl.exp2(a0 - m)
    w1 = l1 * tl.exp2(a1 - m)
    w2 = l2 * tl.exp2(a2 - m)
    w3 = l3 * tl.exp2(a3 - m)
    w4 = l4 * tl.exp2(a4 - m)
    inv = 1.0 / (w0 + w1 + w2 + w3 + w4 + 1e-30)

    offs = tl.arange(0, BLOCK_D)
    base = pid * BLOCK_D + offs
    acc = (
        tl.load(o0_p + base).to(tl.float32) * (w0 * inv)
        + tl.load(o1_p + base).to(tl.float32) * (w1 * inv)
        + tl.load(o2_p + base).to(tl.float32) * (w2 * inv)
        + tl.load(o3_p + base).to(tl.float32) * (w3 * inv)
        + tl.load(o4_p + base).to(tl.float32) * (w4 * inv)
    )
    tl.store(out_p + base, acc.to(tl.bfloat16))


def merge5_lse_bf16(
    o0: torch.Tensor, s0: torch.Tensor,
    o1: torch.Tensor, s1: torch.Tensor,
    o2: torch.Tensor, s2: torch.Tensor,
    o3: torch.Tensor, s3: torch.Tensor,
    o4: torch.Tensor, s4: torch.Tensor,
    out: torch.Tensor,
) -> None:
    n_rows = o0.numel() // 128
    _merge5_lse_kernel[(n_rows,)](o0, s0, o1, s1, o2, s2, o3, s3, o4, s4, out, n_rows, BLOCK_D=128, num_warps=4)


@triton.jit
def _merge6_lse_kernel(
    o0_p, s0_p, o1_p, s1_p, o2_p, s2_p, o3_p, s3_p, o4_p, s4_p, o5_p, s5_p, out_p,
    n_rows,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    a0 = tl.load(s0_p + pid * 2).to(tl.float32); l0 = tl.load(s0_p + pid * 2 + 1).to(tl.float32)
    a1 = tl.load(s1_p + pid * 2).to(tl.float32); l1 = tl.load(s1_p + pid * 2 + 1).to(tl.float32)
    a2 = tl.load(s2_p + pid * 2).to(tl.float32); l2 = tl.load(s2_p + pid * 2 + 1).to(tl.float32)
    a3 = tl.load(s3_p + pid * 2).to(tl.float32); l3 = tl.load(s3_p + pid * 2 + 1).to(tl.float32)
    a4 = tl.load(s4_p + pid * 2).to(tl.float32); l4 = tl.load(s4_p + pid * 2 + 1).to(tl.float32)
    a5 = tl.load(s5_p + pid * 2).to(tl.float32); l5 = tl.load(s5_p + pid * 2 + 1).to(tl.float32)

    m = tl.maximum(
        tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3)),
        tl.maximum(a4, a5),
    )
    w0 = l0 * tl.exp2(a0 - m)
    w1 = l1 * tl.exp2(a1 - m)
    w2 = l2 * tl.exp2(a2 - m)
    w3 = l3 * tl.exp2(a3 - m)
    w4 = l4 * tl.exp2(a4 - m)
    w5 = l5 * tl.exp2(a5 - m)
    inv = 1.0 / (w0 + w1 + w2 + w3 + w4 + w5 + 1e-30)

    offs = tl.arange(0, BLOCK_D)
    base = pid * BLOCK_D + offs
    acc = (
        tl.load(o0_p + base).to(tl.float32) * (w0 * inv)
        + tl.load(o1_p + base).to(tl.float32) * (w1 * inv)
        + tl.load(o2_p + base).to(tl.float32) * (w2 * inv)
        + tl.load(o3_p + base).to(tl.float32) * (w3 * inv)
        + tl.load(o4_p + base).to(tl.float32) * (w4 * inv)
        + tl.load(o5_p + base).to(tl.float32) * (w5 * inv)
    )
    tl.store(out_p + base, acc.to(tl.bfloat16))


def merge6_lse_bf16(
    o0: torch.Tensor, s0: torch.Tensor,
    o1: torch.Tensor, s1: torch.Tensor,
    o2: torch.Tensor, s2: torch.Tensor,
    o3: torch.Tensor, s3: torch.Tensor,
    o4: torch.Tensor, s4: torch.Tensor,
    o5: torch.Tensor, s5: torch.Tensor,
    out: torch.Tensor,
) -> None:
    n_rows = o0.numel() // 128
    _merge6_lse_kernel[(n_rows,)](o0, s0, o1, s1, o2, s2, o3, s3, o4, s4, o5, s5, out, n_rows, BLOCK_D=128, num_warps=4)
