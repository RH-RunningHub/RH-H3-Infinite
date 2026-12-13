"""Native Blackwell sm_120 NVFP4 (W4A4 BlockWise1x16 E2M1 + UE4M3 + FP32 global scale)
with fused Triton quantizer + direct SWIZZLE_32_4_4 output + optional 16x16 Walsh-Hadamard RHT."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import ScalingType, SwizzleType
import triton
import triton.language as tl


def make_rht16_matrix(device: torch.device | int, seed: int = 20261128) -> torch.Tensor:
    """Return orthogonal 16x16 RHT matrix R = diag(d) @ H_16 (float32), R @ R.T == I_16."""
    H = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(4):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / 4.0  # 16x16 normalized Walsh-Hadamard
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (16,), generator=g, dtype=torch.float32) * 2.0 - 1.0)
    R = (signs[:, None] * H).to(device=device, dtype=torch.float32).contiguous()
    return R


@triton.jit
def _quant_nvfp4_swizzled_kernel(
    x_ptr,          # [M, K] bf16/fp16/fp32
    s_glob_ptr,     # [1] fp32 global scale = amax / (6 * 448)
    q_ptr,          # [Mp, K // 2] uint8 (packed float4_e2m1fn_x2)
    sf_ptr,         # [Mp * Kp] fp8_e4m3fn in SWIZZLE_32_4_4 layout
    M, K, Mp, Kp,
    BLOCK_M: tl.constexpr,
    BLOCK_KB: tl.constexpr,  # number of 16-elem blocks per tile (e.g., 4 -> 64 elems)
):
    pid_m = tl.program_id(0)
    pid_kb = tl.program_id(1)
    r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [BM]
    in_m = r < M
    s_glob = tl.load(s_glob_ptr).to(tl.float32)
    inv_glob_6 = 1.0 / (6.0 * s_glob + 1e-30)

    # Process each 16-element block (unrolled over BLOCK_KB)
    for b in tl.static_range(BLOCK_KB):
        kb = pid_kb * BLOCK_KB + b
        k0 = kb * 16
        # Load 16 elements in two interleaved halves: even (0,2,4..14) and odd (1,3,5..15)
        e_idx = tl.arange(0, 8)
        x_ev = tl.load(x_ptr + r[:, None] * K + (k0 + e_idx[None, :] * 2), mask=in_m[:, None], other=0.0).to(tl.float32)
        x_od = tl.load(x_ptr + r[:, None] * K + (k0 + e_idx[None, :] * 2 + 1), mask=in_m[:, None], other=0.0).to(tl.float32)

        bmax = tl.maximum(tl.max(tl.abs(x_ev), axis=1), tl.max(tl.abs(x_od), axis=1))  # [BM]
        # FP8 E4M3FN block scale
        sb_f32 = tl.minimum(bmax * inv_glob_6, 448.0)
        sb_fp8 = sb_f32.to(tl.float8e4nv)
        eff_s = tl.maximum(sb_fp8.to(tl.float32) * s_glob, 1e-30)
        inv_eff = 1.0 / eff_s[:, None]

        # Quantize even & odd elements to IEEE round-to-nearest-even FP4 E2M1
        ye = x_ev * inv_eff
        yo = x_od * inv_eff
        se = tl.where(ye < 0.0, 8, 0).to(tl.uint8)
        so = tl.where(yo < 0.0, 8, 0).to(tl.uint8)
        ae = tl.abs(ye)
        ao = tl.abs(yo)
        ce = (
            (ae > 0.25).to(tl.uint8)
            + (ae >= 0.75).to(tl.uint8)
            + (ae > 1.25).to(tl.uint8)
            + (ae >= 1.75).to(tl.uint8)
            + (ae > 2.50).to(tl.uint8)
            + (ae >= 3.50).to(tl.uint8)
            + (ae > 5.00).to(tl.uint8)
        ) | se
        co = (
            (ao > 0.25).to(tl.uint8)
            + (ao >= 0.75).to(tl.uint8)
            + (ao > 1.25).to(tl.uint8)
            + (ao >= 1.75).to(tl.uint8)
            + (ao > 2.50).to(tl.uint8)
            + (ao >= 3.50).to(tl.uint8)
            + (ao > 5.00).to(tl.uint8)
        ) | so
        packed = ce | (co << 4)
        # Write packed [BM, 8] to q_ptr[r, kb*8 : kb*8+8] (zero-padded rows M..Mp-1 automatically!)
        tl.store(q_ptr + r[:, None] * (K // 2) + (kb * 8 + e_idx[None, :]), packed, mask=(r < Mp)[:, None])

        # Write sb_fp8 directly into SWIZZLE_32_4_4 offset!
        m_tile = r // 128
        m_in = r % 128
        sub = m_in // 32
        row32 = m_in % 32
        k_tile = kb // 4
        k4 = kb % 4
        sf_off = (((m_tile * (Kp // 4) + k_tile) * 32 + row32) * 4 + sub) * 4 + k4
        tl.store(sf_ptr + sf_off, sb_fp8, mask=(r < Mp))


def quantize_nvfp4(
    x: torch.Tensor,
    *,
    rht16: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Quantize 2D [M, K] (K % 64 == 0) tensor into NVFP4 (q_packed [Mp, K//2], sf_swizzled, s_glob [1], M_orig)."""
    assert x.ndim == 2 and x.shape[1] % 64 == 0
    M, K = x.shape
    if rht16 is not None:
        # Apply orthogonal 16x16 RHT along K blocks of 16!
        x = (x.view(-1, 16).to(rht16.dtype) @ rht16).to(x.dtype).view(M, K)
    if not x.is_contiguous():
        x = x.contiguous()
    Mp = ((M + 127) // 128) * 128
    Kb = K // 16
    Kp = ((Kb + 3) // 4) * 4

    s_glob = (x.abs().amax().float().clamp_min(1e-12) / (6.0 * 448.0)).view(1)
    q_u8 = torch.empty((Mp, K // 2), dtype=torch.uint8, device=x.device)
    sf = torch.zeros((Mp * Kp,), dtype=torch.float8_e4m3fn, device=x.device)

    BLOCK_M = 32
    BLOCK_KB = 4  # 64 elements per block
    grid = (triton.cdiv(Mp, BLOCK_M), Kb // BLOCK_KB)
    with torch.cuda.device(x.device):
        _quant_nvfp4_swizzled_kernel[grid](
            x, s_glob, q_u8, sf, M, K, Mp, Kp,
            BLOCK_M=BLOCK_M, BLOCK_KB=BLOCK_KB, num_warps=4,
        )
    return q_u8.view(torch.float4_e2m1fn_x2), sf, s_glob, M


def nvfp4_linear_fn(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_sf: torch.Tensor,
    w_glob: torch.Tensor,
    bias: torch.Tensor | None = None,
    rht16: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    xq, xsf, xglob, M = quantize_nvfp4(x2d, rht16=rht16)
    out = F.scaled_mm(
        xq, w_q.t(),
        scale_a=[xsf, xglob], scale_recipe_a=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
        scale_b=[w_sf, w_glob], scale_recipe_b=[ScalingType.BlockWise1x16, ScalingType.TensorWise],
        swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
        swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
        output_dtype=torch.bfloat16,
    )[:M]
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape, out.shape[-1])


class NVFP4Linear(nn.Module):
    """Drop-in replacement for nn.Linear using native Blackwell sm_120 NVFP4 W4A4 (+ optional RHT16 & BF16 LoRA)."""

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        use_rht16: bool = False,
        rht16: torch.Tensor | None = None,
        lora_a: torch.Tensor | None = None,
        lora_b: torch.Tensor | None = None,
    ):
        super().__init__()
        self.use_rht16 = use_rht16
        self.register_buffer("rht16", rht16 if use_rht16 else None, persistent=False)
        wq, wsf, wglob, N = quantize_nvfp4(weight_bf16.contiguous(), rht16=self.rht16)
        assert N == weight_bf16.shape[0]
        # Note: if N % 128 != 0 we'd slice, all H3 N are multiples of 128!
        self.N_out = N
        self.register_buffer("w_q", wq, persistent=False)
        self.register_buffer("w_sf", wsf, persistent=False)
        self.register_buffer("w_glob", wglob, persistent=False)
        self.register_buffer("bias", bias.to(torch.bfloat16).contiguous() if bias is not None else None, persistent=False)
        self.register_buffer("lora_a", lora_a.to(torch.bfloat16).contiguous() if lora_a is not None else None, persistent=False)
        self.register_buffer("lora_b", lora_b.to(torch.bfloat16).contiguous() if lora_b is not None else None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = nvfp4_linear_fn(x, self.w_q, self.w_sf, self.w_glob, bias=self.bias, rht16=self.rht16)
        if y.shape[-1] != self.N_out:
            y = y[..., :self.N_out]
        if self.lora_a is not None:
            y = y + F.linear(F.linear(x.to(torch.bfloat16), self.lora_a), self.lora_b)
        return y


class FP8Linear(nn.Module):
    """Exact dynamic rowwise FP8 E4M3FN linear (for hybrid wdown / boundary layer ablations)."""

    def __init__(self, weight_bf16: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        wf = weight_bf16.float()
        ws = (wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0).to(torch.float32)  # [N, 1]
        wq = (wf / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_q", wq, persistent=False)
        self.register_buffer("w_s", ws.t().contiguous(), persistent=False)  # [1, N]
        self.register_buffer("bias", bias.to(torch.bfloat16).contiguous() if bias is not None else None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1]).float()
        xs = (x2.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0).to(torch.float32)  # [M, 1]
        xq = (x2 / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        out = torch._scaled_mm(xq, self.w_q.t(), scale_a=xs, scale_b=self.w_s, out_dtype=torch.bfloat16)
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig, out.shape[-1])
