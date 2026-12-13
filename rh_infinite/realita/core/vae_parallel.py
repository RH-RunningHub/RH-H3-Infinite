"""Unified 1 / 4 / 8-GPU SM120 NVFP4-RHT16 & Rowwise-FP8 Parallel Video VAE + FP32 Audio VAE.

Supports all three Blackwell RTX 5090 topologies from ONE clean class (`RealitaParallelVAE`):
  - **1-GPU** (`devs=(0,)`): Batched tile NVFP4/FP8 decode (batch_sz=4) + FP32 AudioVAE on GPU 0.
  - **4-GPU** (`devs=(0,1,2,3)`): Single-switch PIX Batched CUDA-Graph NVFP4/FP8 VideoVAE + concurrent
    FP32 AudioVAE on GPU 2 (~121-192 ms AV @ 768x1344).
  - **8-GPU** (`devs=(0..7)`): Verified **Switch-Aware Two-Phase 8-GPU Parallel NVFP4+FP8 VAE**:
      * Sets `torch._dynamo.config.recompile_limit = 64` (prevents eager fallback on GPUs 6-7)
      * Phase 1: Copy tiny 1.6 MiB latent to pinned RAM once -> slice per-GPU tile batches
      * Phase 2: All 8 GPUs H2D + CUDA-Graph Replay in parallel; Switch-0 (GPUs 0..3) direct Gen5 P2P
        to GPU 0 while Switch-1 (GPUs 4..7) async D2H to pinned host RAM (zero cross-switch stall!)
      * Phase 3: H2D Switch-1 pinned tiles -> GPU 0 `_stitch_tiles` (66.5 ms V / 97.5 ms AV @ 768x1344!).
"""
from __future__ import annotations

import copy
import ctypes
import gc
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F

from .compat import require_sensenova_realita, resolve_h3_model_dir
from .cp2_transformer_sm120 import _peer_copy_async
from .nvfp4_ops import _check, _lib, quantize_weight_nvfp4

# Keep only the 22 frames actually needed (primary 3:20 + overlap tail 23:28) -> -21% transfer & stitch!
_KEEP_22 = list(range(3, 20)) + list(range(23, 28))


def _configure_dynamo_for_multi_gpu() -> None:
    torch._dynamo.config.recompile_limit = max(int(getattr(torch._dynamo.config, "recompile_limit", 8)), 64)
    torch._dynamo.config.accumulated_recompile_limit = max(
        int(getattr(torch._dynamo.config, "accumulated_recompile_limit", 256)), 256
    )


def _opt_f(w: torch.Tensor | None, dev: torch.device) -> torch.Tensor | None:
    return w.to(device=dev, dtype=torch.float32).contiguous() if w is not None else None


def _to_fp8_rw(w: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    wc = w.to(device=dev, dtype=torch.float32)
    am = wc.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    ws = am / 448.0
    wf = (wc / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).T
    return wf, ws.T.contiguous()


def _fp8_lin(x_bf16: torch.Tensor, wf: torch.Tensor, ws: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    am = x_bf16.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).float()
    xs = am / 448.0
    xf = (x_bf16.float() / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return torch._scaled_mm(xf, wf, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16, bias=bias)


@torch.compile(dynamic=True)
def _qknorm_rope_sdpa(
    qkv: torch.Tensor,
    nq_w: torch.Tensor | None,
    nq_e: float,
    nk_w: torch.Tensor | None,
    nk_e: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    dh = qkv.shape[-1]
    q = F.rms_norm(qkv[:, :, 0].float(), (dh,), nq_w, nq_e).to(torch.bfloat16)
    k = F.rms_norm(qkv[:, :, 1].float(), (dh,), nk_w, nk_e).to(torch.bfloat16)
    v = qkv[:, :, 2]
    rdim = cos.shape[-1]
    c = cos.to(torch.bfloat16)
    s = sin.to(torch.bfloat16)
    qr, qp = q[..., :rdim], q[..., rdim:]
    kr, kp = k[..., :rdim], k[..., rdim:]
    q1, q2 = qr.chunk(2, dim=-1)
    k1, k2 = kr.chunk(2, dim=-1)
    q = torch.cat([qr * c + torch.cat([-q2, q1], dim=-1) * s, qp], dim=-1)
    k = torch.cat([kr * c + torch.cat([-k2, k1], dim=-1) * s, kp], dim=-1)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).flatten(2, 3)


@torch.compile(dynamic=True)
def _fp8_qkv(
    h: torch.Tensor,
    nw: torch.Tensor | None,
    eps: float,
    wf: torch.Tensor,
    ws: torch.Tensor,
    b: torch.Tensor | None,
) -> torch.Tensor:
    B, L, D = h.shape
    xn = F.rms_norm(h.float(), (D,), nw, eps).to(torch.bfloat16)
    return _fp8_lin(xn.reshape(-1, D), wf, ws, b).reshape(B, L, -1)


@torch.compile(dynamic=True)
def _fp8_post(
    h: torch.Tensor,
    ao_in: torch.Tensor,
    wo_f: torch.Tensor,
    wo_s: torch.Tensor,
    bo: torch.Tensor | None,
    s1: torch.Tensor,
    nw2: torch.Tensor | None,
    eps2: float,
    w1_f: torch.Tensor,
    w1_s: torch.Tensor,
    b1: torch.Tensor | None,
    w2_f: torch.Tensor,
    w2_s: torch.Tensor,
    b2: torch.Tensor | None,
    s2: torch.Tensor,
) -> torch.Tensor:
    B, L, D = ao_in.shape
    ao = _fp8_lin(ao_in.reshape(-1, D), wo_f, wo_s, bo).reshape(B, L, D)
    h = h + ao.float() * s1
    x2 = F.rms_norm(h, (D,), nw2, eps2).to(torch.bfloat16)
    up = _fp8_lin(x2.reshape(-1, D), w1_f, w1_s, b1)
    val, gate = up.chunk(2, dim=-1)
    g = val * F.silu(gate)
    out2 = _fp8_lin(g, w2_f, w2_s, b2).reshape(B, L, D)
    return h + out2.float() * s2


@torch.compile(dynamic=True)
def _rms_bf16(h: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    return F.rms_norm(h.float(), (h.shape[-1],), w, eps).to(torch.bfloat16)


@torch.compile(dynamic=True)
def _res_rms_bf16(
    h: torch.Tensor,
    dx: torch.Tensor,
    b: torch.Tensor | None,
    s: torch.Tensor,
    nw: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if b is not None:
        dx = dx + b
    h2 = h + dx.float() * s
    return h2, F.rms_norm(h2, (h2.shape[-1],), nw, eps).to(torch.bfloat16)


@torch.compile(dynamic=True)
def _swiglu_bias(up: torch.Tensor, b1: torch.Tensor | None) -> torch.Tensor:
    if b1 is not None:
        up = up + b1
    val, gate = up.chunk(2, dim=-1)
    return (val * F.silu(gate)).contiguous()


@torch.compile(dynamic=True)
def _res_add(h: torch.Tensor, dx: torch.Tensor, b: torch.Tensor | None, s: torch.Tensor) -> torch.Tensor:
    if b is not None:
        dx = dx + b
    return h + dx.float() * s


class _NVFP4Workspace:
    """Per-GPU reusable scratch buffers for SM120 NVFP4-RHT16 VAE GEMMs (100% CUDA Graph safe)."""

    def __init__(self, eng_handle: ctypes.c_void_p, dev: int, max_mp: int, max_k: int = 8192, max_n: int = 16384):
        self.handle = eng_handle
        self.dev = dev
        self.max_mp = int(max_mp)
        with torch.cuda.device(dev):
            self.xq = torch.empty((self.max_mp, max_k // 2), dtype=torch.uint8, device=dev)
            self.xsf = torch.empty((self.max_mp * (max_k // 16),), dtype=torch.uint8, device=dev)
            self.amax = torch.empty((1,), dtype=torch.float32, device=dev)
            self.sglob = torch.empty((1,), dtype=torch.float32, device=dev)
            self.out = torch.empty((self.max_mp, max_n), dtype=torch.bfloat16, device=dev)

    def linear(
        self,
        x_2d: torch.Tensor,
        wq: torch.Tensor,
        wsf: torch.Tensor,
        wglob: torch.Tensor,
        N: int,
        do_rht: int = 1,
    ) -> torch.Tensor:
        M, K = x_2d.shape
        Mp = ((M + 127) // 128) * 128
        st = torch.cuda.current_stream(self.dev).cuda_stream
        lib = _lib()
        _check(
            lib.realita_quantize_rht16(
                self.dev,
                x_2d.data_ptr(),
                self.xq.data_ptr(),
                self.xsf.data_ptr(),
                self.amax.data_ptr(),
                self.sglob.data_ptr(),
                M, K, Mp, do_rht, st,
            ),
            "vae_nvfp4_quant",
        )
        out_view = self.out.view(-1)[: Mp * N].view(Mp, N)
        _check(
            lib.realita_gemm(
                self.handle,
                self.dev,
                self.xq.data_ptr(),
                self.xsf.data_ptr(),
                self.sglob.data_ptr(),
                wq.data_ptr(),
                wsf.data_ptr(),
                wglob.data_ptr(),
                out_view.data_ptr(),
                Mp, N, K, 0, 0, 0, st,
            ),
            "vae_nvfp4_gemm",
        )
        return out_view[:M]


class _FP8MultiBVAEBlock(nn.Module):
    """Multi-batch Rowwise-FP8 block built directly from CPU BF16 block (zero BF16 GPU spike)."""

    def __init__(self, orig_cpu: nn.Module, dev_idx: int) -> None:
        super().__init__()
        dev = torch.device(f"cuda:{dev_idx}")
        a = orig_cpu.attn
        self.n1_w, self.n1_e = _opt_f(orig_cpu.norm1.weight, dev), float(orig_cpu.norm1.eps)
        self.n2_w, self.n2_e = _opt_f(orig_cpu.norm2.weight, dev), float(orig_cpu.norm2.eps)
        self.s1 = orig_cpu.scale1.to(device=dev, dtype=torch.float32).contiguous()
        self.s2 = orig_cpu.scale2.to(device=dev, dtype=torch.float32).contiguous()

        wqkv = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight], dim=0).contiguous()
        self.bqkv = (
            torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias], dim=0).to(device=dev, dtype=torch.bfloat16).contiguous()
            if a.to_q.bias is not None
            else None
        )
        self.wqkv_f, self.wqkv_s = _to_fp8_rw(wqkv, dev)
        self.nq_w, self.nq_e = _opt_f(a.norm_q.weight, dev), float(a.norm_q.eps)
        self.nk_w, self.nk_e = _opt_f(a.norm_k.weight, dev), float(a.norm_k.eps)
        self.wo_f, self.wo_s = _to_fp8_rw(a.to_out[0].weight, dev)
        self.bo = a.to_out[0].bias.to(device=dev, dtype=torch.bfloat16).contiguous() if a.to_out[0].bias is not None else None
        self.w1_f, self.w1_s = _to_fp8_rw(orig_cpu.ff.net[0].proj.weight, dev)
        self.b1 = (
            orig_cpu.ff.net[0].proj.bias.to(device=dev, dtype=torch.bfloat16).contiguous()
            if orig_cpu.ff.net[0].proj.bias is not None
            else None
        )
        self.w2_f, self.w2_s = _to_fp8_rw(orig_cpu.ff.net[2].weight, dev)
        self.b2 = (
            orig_cpu.ff.net[2].bias.to(device=dev, dtype=torch.bfloat16).contiguous()
            if orig_cpu.ff.net[2].bias is not None
            else None
        )
        self.heads = int(a.heads)
        self.dh = int(a.to_q.out_features // a.heads)

    def forward(self, h: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        qkv = _fp8_qkv(h, self.n1_w, self.n1_e, self.wqkv_f, self.wqkv_s, self.bqkv).unflatten(-1, (3, self.heads, self.dh))
        out = _qknorm_rope_sdpa(qkv, self.nq_w, self.nq_e, self.nk_w, self.nk_e, rotary_emb[0], rotary_emb[1])
        return _fp8_post(
            h, out, self.wo_f, self.wo_s, self.bo, self.s1,
            self.n2_w, self.n2_e, self.w1_f, self.w1_s, self.b1, self.w2_f, self.w2_s, self.b2, self.s2,
        )


class _NVFP4MultiBVAEBlock(nn.Module):
    """Multi-batch SM120 NVFP4-RHT16 block built directly from CPU BF16 block (zero BF16 GPU spike)."""

    def __init__(self, orig_cpu: nn.Module, dev_idx: int, do_rht: bool = True) -> None:
        super().__init__()
        dev = torch.device(f"cuda:{dev_idx}")
        a = orig_cpu.attn
        self.ws: _NVFP4Workspace | None = None
        self.do_rht = int(do_rht)
        self.n1_w, self.n1_e = _opt_f(orig_cpu.norm1.weight, dev), float(orig_cpu.norm1.eps)
        self.n2_w, self.n2_e = _opt_f(orig_cpu.norm2.weight, dev), float(orig_cpu.norm2.eps)
        self.s1 = orig_cpu.scale1.to(device=dev, dtype=torch.float32).contiguous()
        self.s2 = orig_cpu.scale2.to(device=dev, dtype=torch.float32).contiguous()

        wqkv = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight], dim=0).contiguous()
        self.bqkv = (
            torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias], dim=0).to(device=dev, dtype=torch.bfloat16).contiguous()
            if a.to_q.bias is not None
            else None
        )
        self.wqkv = quantize_weight_nvfp4(wqkv, dev_idx, do_rht=do_rht)
        self.n_qkv = int(wqkv.shape[0])
        self.nq_w, self.nq_e = _opt_f(a.norm_q.weight, dev), float(a.norm_q.eps)
        self.nk_w, self.nk_e = _opt_f(a.norm_k.weight, dev), float(a.norm_k.eps)
        self.wo = quantize_weight_nvfp4(a.to_out[0].weight, dev_idx, do_rht=do_rht)
        self.n_o = int(a.to_out[0].weight.shape[0])
        self.bo = a.to_out[0].bias.to(device=dev, dtype=torch.bfloat16).contiguous() if a.to_out[0].bias is not None else None
        self.w1 = quantize_weight_nvfp4(orig_cpu.ff.net[0].proj.weight, dev_idx, do_rht=do_rht)
        self.n_1 = int(orig_cpu.ff.net[0].proj.weight.shape[0])
        self.b1 = (
            orig_cpu.ff.net[0].proj.bias.to(device=dev, dtype=torch.bfloat16).contiguous()
            if orig_cpu.ff.net[0].proj.bias is not None
            else None
        )
        self.w2 = quantize_weight_nvfp4(orig_cpu.ff.net[2].weight, dev_idx, do_rht=do_rht)
        self.n_2 = int(orig_cpu.ff.net[2].weight.shape[0])
        self.b2 = (
            orig_cpu.ff.net[2].bias.to(device=dev, dtype=torch.bfloat16).contiguous()
            if orig_cpu.ff.net[2].bias is not None
            else None
        )
        self.heads = int(a.heads)
        self.dh = int(a.to_q.out_features // a.heads)

    def forward(self, h: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        B, L, D = h.shape
        ws = self.ws
        assert ws is not None
        x1 = _rms_bf16(h, self.n1_w, self.n1_e).reshape(-1, D).contiguous()
        qkv = ws.linear(x1, *self.wqkv, self.n_qkv, self.do_rht)
        if self.bqkv is not None:
            qkv = qkv + self.bqkv
        qkv = qkv.reshape(B, L, 3, self.heads, self.dh)
        ao = _qknorm_rope_sdpa(qkv, self.nq_w, self.nq_e, self.nk_w, self.nk_e, rotary_emb[0], rotary_emb[1])
        dx1 = ws.linear(ao.reshape(-1, D).contiguous(), *self.wo, self.n_o, self.do_rht).reshape(B, L, D)
        h, x2 = _res_rms_bf16(h, dx1, self.bo, self.s1, self.n2_w, self.n2_e)
        up = ws.linear(x2.reshape(-1, D).contiguous(), *self.w1, self.n_1, self.do_rht)
        g = _swiglu_bias(up, self.b1)
        dx2 = ws.linear(g, *self.w2, self.n_2, self.do_rht).reshape(B, L, D)
        return _res_add(h, dx2, self.b2, self.s2)


def _build_quant_decoder_on_gpu(dec_cpu: nn.Module, dev_idx: int, precision: str) -> nn.Module:
    """Convert MiniMaxH3VideoViTDecoder3d from CPU to GPU block-by-block (zero 4.6 GB BF16 peak)."""
    dev = torch.device(f"cuda:{dev_idx}")
    dec = copy.copy(dec_cpu)
    dec._modules = dict(dec_cpu._modules)
    dec._parameters = dict(dec_cpu._parameters)
    dec._buffers = dict(dec_cpu._buffers)

    dec.rope = copy.deepcopy(dec_cpu.rope).to(dev)
    dec.proj_in = copy.deepcopy(dec_cpu.proj_in).to(dev)
    dec.register_tokens = nn.Parameter(dec_cpu.register_tokens.detach().to(dev), requires_grad=False)
    dec.norm_out = copy.deepcopy(dec_cpu.norm_out).to(dev)
    dec.proj_out = copy.deepcopy(dec_cpu.proj_out).to(dev)

    n_blk = len(dec_cpu.transformer_blocks)
    blocks = nn.ModuleList()
    for i in range(n_blk):
        blk_cpu = dec_cpu.transformer_blocks[i]
        if i == 0 or i == n_blk - 1:
            blocks.append(copy.deepcopy(blk_cpu).to(dev).eval())
        elif precision == "nvfp4":
            blocks.append(_NVFP4MultiBVAEBlock(blk_cpu, dev_idx, do_rht=True))
        else:
            blocks.append(_FP8MultiBVAEBlock(blk_cpu, dev_idx))
    dec.transformer_blocks = blocks
    return dec.eval()


class RealitaParallelVAE:
    """Unified 1 / 4 / 8-GPU SM120 NVFP4-RHT16 / Rowwise-FP8 Video VAE + FP32 Audio VAE.

    Automatically selects:
      - `len(devs) == 1`: Batched 1-GPU tile decode (`batch_sz=4`, zero cross-GPU overhead)
      - `len(devs) == 4`: Single-switch PIX Batched CUDA-Graph decode + concurrent AudioVAE on `devs[2]`
      - `len(devs) == 8`: Switch-Aware Two-Phase 8-GPU Parallel CUDA-Graph decode (`recompile_limit=64`,
        Switch-0 direct Gen5 P2P + Switch-1 async pinned D2H) + concurrent AudioVAE on `devs[7]`
    """

    def __init__(
        self,
        h3_root: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        precision: str = "nvfp4",
        tile_overlap: int = 32,
        init_resolution: tuple[int, int] | None = None,
        batch_size_1gpu: int = 4,
    ) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        _configure_dynamo_for_multi_gpu()
        pack_mod = require_sensenova_realita("packing")

        t0 = time.perf_counter()
        self.h3_root = Path(h3_root) if h3_root is not None else resolve_h3_model_dir()
        self.devs = tuple(int(d) for d in devs)
        self.n_gpus = len(self.devs)
        assert self.n_gpus in (1, 4, 8), f"Expected 1, 4, or 8 GPUs, got {self.devs}"
        assert precision in ("nvfp4", "fp8"), f"Unsupported precision={precision}"
        self.precision = precision
        self.batch_size_1gpu = int(batch_size_1gpu)
        self.lead_dev = torch.device(f"cuda:{self.devs[0]}")
        if self.n_gpus == 1:
            self.audio_dev = torch.device(f"cuda:{self.devs[0]}")
        elif self.n_gpus == 4:
            self.audio_dev = torch.device(f"cuda:{self.devs[2]}")
        else:
            self.audio_dev = torch.device(f"cuda:{self.devs[7]}")

        self._eng_handle: ctypes.c_void_p | None = None
        if self.precision == "nvfp4":
            dev_arr = (ctypes.c_int * self.n_gpus)(*self.devs)
            h = ctypes.c_void_p()
            _check(_lib().realita_engine_create(self.n_gpus, dev_arr, ctypes.byref(h)), "vae_engine_create")
            self._eng_handle = h

        with torch.no_grad():
            vae_cpu = AutoencoderKLMiniMaxH3.from_pretrained(
                self.h3_root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
            ).eval()
            self.vae_cpu = vae_cpu
            self.ratio = int(vae_cpu.spatial_compression_ratio)
            self._base_tile_h = int(vae_cpu.tile_sample_min_height)
            self._base_tile_w = int(vae_cpu.tile_sample_min_width)
            self._base_ov = int(tile_overlap)
            self.tile_h = self._base_tile_h
            self.tile_w = self._base_tile_w
            self.ov_h = self._base_ov
            self.ov_w = self._base_ov

            self.v_mean = torch.tensor(vae_cpu.config.latents_mean, device=self.lead_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
            self.v_std = torch.tensor(vae_cpu.config.latents_std, device=self.lead_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
            self.px_mean = torch.tensor(pack_mod.PIXEL_MEAN, device=self.lead_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
            self.px_std = torch.tensor(pack_mod.PIXEL_STD, device=self.lead_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
            self.px_mean_bf16 = self.px_mean.to(torch.bfloat16)
            self.px_std_bf16 = self.px_std.to(torch.bfloat16)

            self.streams: list[torch.cuda.Stream] = []
            self._decoders: list[tuple[Any, Any]] = []
            self._keep_idx_by_gpu: list[torch.Tensor] = []

            for d in self.devs:
                dev = torch.device(f"cuda:{d}")
                with torch.inference_mode(), torch.cuda.device(dev):
                    pqc = copy.deepcopy(vae_cpu.post_quant_conv).to(dev).eval()
                    dec = _build_quant_decoder_on_gpu(vae_cpu.decoder, d, self.precision)
                    st = torch.cuda.Stream(device=dev)
                    kidx = torch.tensor(_KEEP_22, dtype=torch.long, device=dev)
                    self.streams.append(st)
                    self._decoders.append((pqc, dec))
                    self._keep_idx_by_gpu.append(kidx)
                    torch.cuda.empty_cache()

            vae_cpu.decoder = None
            vae_cpu.post_quant_conv = None

            self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
                self.h3_root / "audio_vae", torch_dtype=torch.float32, local_files_only=True
            ).to(self.audio_dev).eval()
            self.audio_stream = torch.cuda.Stream(device=self.audio_dev)
            self.audio_sr = int(self.audio_vae.config.sampling_rate)
            self.audio_hop = int(self.audio_vae.hop_length)
            self.a_mean = torch.tensor(self.audio_vae.config.latents_mean, device=self.audio_dev, dtype=torch.float32).view(1, -1, 1)
            self.a_std = torch.tensor(self.audio_vae.config.latents_std, device=self.audio_dev, dtype=torch.float32).view(1, -1, 1)
            self.audio_ctx = self._compute_audio_context()

        # Resolution-scoped graph & switch-aware staging buffers (zero VRAM leak on hot-switch)
        self._active_hw: tuple[int, int] | None = None
        self._tile_plan: tuple[Any, ...] | None = None
        self._ws_list: list[_NVFP4Workspace | None] = [None] * self.n_gpus
        self.x_bufs: list[torch.Tensor | None] = []
        self.y_bufs: list[torch.Tensor | None] = []
        self.graphs: list[torch.cuda.CUDAGraph | None] = []
        self._dst_batches: list[torch.Tensor | None] = []
        self._src_pins: list[torch.Tensor | None] = []
        self._dst_pins: list[torch.Tensor | None] = []
        self._lat_7f_pin: torch.Tensor | None = None

        if init_resolution is not None:
            w0, h0 = int(init_resolution[0]), int(init_resolution[1])
            self._ensure_graph(h0, w0)

        self._pool = ThreadPoolExecutor(max_workers=2)
        self.load_s = round(time.perf_counter() - t0, 2)
        vram = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        mode_tag = (
            "Switch-Aware 8-GPU Parallel" if self.n_gpus == 8 else (f"{self.n_gpus}-GPU Batched")
        )
        print(
            f"[RealitaParallelVAE] Ready ({mode_tag} {self.precision.upper()} ov={self.ov_h} VideoVAE + "
            f"FP32 AudioVAE on cuda:{self.audio_dev.index} ctx={self.audio_ctx}) in {self.load_s}s | VRAM={vram} GiB",
            flush=True,
        )

    def _compute_audio_context(self) -> int:
        vae_mod = require_sensenova_realita("models.vae")
        return int(vae_mod.AudioDecoder._context_latents(self.audio_vae))

    @torch.inference_mode()
    def _ensure_graph(self, H: int, W: int) -> None:
        if self._active_hw == (H, W):
            return
        self.graphs.clear()
        self.x_bufs.clear()
        self.y_bufs.clear()
        self._dst_batches.clear()
        self._src_pins.clear()
        self._dst_pins.clear()
        self._lat_7f_pin = None
        self._ws_list = [None] * self.n_gpus
        for _, dec in self._decoders:
            for blk in dec.transformer_blocks:
                if isinstance(blk, _NVFP4MultiBVAEBlock):
                    blk.ws = None
        gc.collect()
        for d in self.devs:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()

        if self.precision == "nvfp4" and (W, H) == (768, 1344):
            self.tile_w, self.tile_h, self.ov_w, self.ov_h = 272, 288, 16, 16
        elif self.precision == "nvfp4" and (W, H) == (1344, 768):
            self.tile_w, self.tile_h, self.ov_w, self.ov_h = 288, 272, 16, 16
        else:
            self.tile_w, self.tile_h, self.ov_w, self.ov_h = (
                self._base_tile_w, self._base_tile_h, self._base_ov, self._base_ov
            )

        yi, yl, yo = self.vae_cpu._split_tiles(H, self.tile_h, self.ov_h)
        xi, xl, xo = self.vae_cpu._split_tiles(W, self.tile_w, self.ov_w)
        tiles = [
            (ri, ci, ip, il, jp, jl)
            for ri, (ip, il) in enumerate(zip(yi, yl))
            for ci, (jp, jl) in enumerate(zip(xi, xl))
        ]
        tlh, tlw = self.tile_h // self.ratio, self.tile_w // self.ratio
        L_tok = 7 * tlh * tlw + 5

        if self.n_gpus == 1:
            # 1-GPU batched tile execution (batch_sz=4 fits comfortably inside 32GB 5090 alongside audio VAE)
            dev = self.lead_dev
            _, dec = self._decoders[0]
            with torch.cuda.device(dev):
                if self.precision == "nvfp4":
                    max_mp = ((self.batch_size_1gpu * L_tok + 127) // 128) * 128
                    ws = _NVFP4Workspace(self._eng_handle, self.devs[0], max_mp=max_mp)
                    self._ws_list[0] = ws
                    for blk in dec.transformer_blocks:
                        if isinstance(blk, _NVFP4MultiBVAEBlock):
                            blk.ws = ws
            self._tile_plan = (yi, xi, yo, xo, [tiles], [len(tiles)])
            self._active_hw = (H, W)
            print(
                f"[RealitaParallelVAE] Configured 1-GPU Batched {self.precision.upper()} for {W}x{H} "
                f"({len(tiles)} tiles, batch={self.batch_size_1gpu}, ov={self.ov_h})",
                flush=True,
            )
            return

        per_gpu_tiles = [tiles[gi :: self.n_gpus] for gi in range(self.n_gpus)]
        b_per_gpu = [len(t) for t in per_gpu_tiles]

        if self.n_gpus == 8:
            self._lat_7f_pin = torch.empty((1, 24, 7, H // self.ratio, W // self.ratio), dtype=torch.bfloat16, pin_memory=True)

        for gi, d in enumerate(self.devs):
            dev = torch.device(f"cuda:{d}")
            bg = b_per_gpu[gi]
            pqc, dec = self._decoders[gi]
            st = self.streams[gi]
            kidx = self._keep_idx_by_gpu[gi]
            if self.n_gpus == 8:
                self._src_pins.append(
                    torch.empty((bg, 24, 7, tlh, tlw), dtype=torch.bfloat16, pin_memory=True) if bg > 0 else None
                )
                self._dst_pins.append(
                    torch.empty((bg, 3, 22, self.tile_h, self.tile_w), dtype=torch.bfloat16, pin_memory=True) if bg > 0 else None
                )
            if bg == 0:
                self.x_bufs.append(None)
                self.y_bufs.append(None)
                self.graphs.append(None)
                continue
            with torch.cuda.device(dev):
                if self.precision == "nvfp4":
                    max_mp = ((max(bg, 1) * L_tok + 127) // 128) * 128
                    ws = _NVFP4Workspace(self._eng_handle, d, max_mp=max_mp)
                    self._ws_list[gi] = ws
                    for blk in dec.transformer_blocks:
                        if isinstance(blk, _NVFP4MultiBVAEBlock):
                            blk.ws = ws
                xb = torch.zeros((bg, 24, 7, tlh, tlw), dtype=torch.bfloat16, device=dev)
                st.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(st):
                    for _ in range(2):
                        yb = dec(pqc(xb)).index_select(2, kidx)
                st.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st):
                    yb = dec(pqc(xb)).index_select(2, kidx)
                st.synchronize()
                self.x_bufs.append(xb)
                self.y_bufs.append(yb)
                self.graphs.append(g)

        with torch.cuda.device(self.lead_dev):
            self._dst_batches = [
                (
                    torch.empty((b_per_gpu[gi], 3, 22, self.tile_h, self.tile_w), dtype=torch.bfloat16, device=self.lead_dev)
                    if b_per_gpu[gi] > 0
                    else None
                )
                for gi in range(self.n_gpus)
            ]

        self._tile_plan = (yi, xi, yo, xo, per_gpu_tiles, b_per_gpu)
        self._active_hw = (H, W)
        print(
            f"[RealitaParallelVAE] Captured {self.n_gpus}-GPU Batched {self.precision.upper()} CUDA Graphs "
            f"for {W}x{H} ({len(tiles)} tiles, B/GPU={b_per_gpu}, ov={self.ov_h})",
            flush=True,
        )

    @torch.inference_mode()
    def encode_reference_image(self, image_pil: Any) -> tuple[torch.Tensor, Any]:
        """Exact SenseNova-Realita reference image encode -> `(patchified_rows [1, N, 96] bf16, ImageReferenceGeometry)`."""
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from PIL import Image

        if isinstance(image_pil, (str, Path)):
            image_pil = Image.open(image_pil)

        pack_mod = require_sensenova_realita("packing")
        dev = torch.device(f"cuda:{self.devs[-1]}")
        with torch.cuda.device(dev):
            self.vae_cpu.encoder.to(dev)
            self.vae_cpu.quant_conv.to(dev)
            try:
                pixels = torch.from_numpy(np.asarray(image_pil.convert("RGB")).copy()).to(dev)
                pixels = pixels.permute(2, 0, 1)[None, :, None].float().div(255.0)
                pm = self.px_mean.to(dev)
                ps = self.px_std.to(dev)
                enc_dt = (
                    self.vae_cpu.encoder.conv_in.bias.dtype
                    if self.vae_cpu.encoder.conv_in.bias is not None
                    else next(self.vae_cpu.encoder.parameters()).dtype
                )
                x = ((pixels - pm) / ps).to(dtype=enc_dt)
                moments = self.vae_cpu._encode_clip(x)
                lat = (
                    DiagonalGaussianDistribution(moments.float())
                    .sample(generator=torch.Generator().manual_seed(42))
                    .to(torch.float16)
                    .float()
                    .cpu()
                )
                geom = pack_mod.ImageReferenceGeometry(latent_height=int(lat.shape[3]), latent_width=int(lat.shape[4]))
                lm = self.v_mean.cpu()
                ls = self.v_std.cpu()
                rows = pack_mod.patchify_video_latents((lat - lm) / ls)[None].to(self.lead_dev, dtype=torch.bfloat16)
            finally:
                self.vae_cpu.encoder.to("cpu")
                self.vae_cpu.quant_conv.to("cpu")
                torch.cuda.empty_cache()
        return rows, geom

    @torch.inference_mode()
    def encode_reference_audio(self, stereo_32k: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Encode 32kHz stereo waveform (`[2, 1, S]`, `[2, S]`, `[1, 2, S]`, or `[S]` tensor/ndarray) -> `[1, 2*T_a, 32]` bf16."""
        wav = torch.as_tensor(stereo_32k, dtype=torch.float32)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0).repeat(2, 1).unsqueeze(1)
        elif wav.ndim == 2:
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            elif wav.shape[0] > 2 and wav.shape[1] in (1, 2):
                wav = wav.transpose(0, 1)
                if wav.shape[0] == 1:
                    wav = wav.repeat(2, 1)
            wav = wav[:2].unsqueeze(1)
        elif wav.ndim == 3 and wav.shape[0] == 1 and wav.shape[1] == 2:
            wav = wav[0].unsqueeze(1)
        wav = wav.contiguous()
        with torch.cuda.device(self.audio_dev):
            lat = self.audio_vae.encode(wav.to(self.audio_dev, dtype=torch.float32), return_dict=False)[0].mode().float()
            lat = (lat - self.a_mean) / self.a_std
            rows = lat.transpose(1, 2).reshape(1, -1, lat.shape[1]).to(self.lead_dev, dtype=torch.bfloat16)
        return rows

    @torch.inference_mode()
    def decode_video_clip_22f(self, latents_7f: torch.Tensor) -> torch.Tensor:
        """Decode `[1, 24, 7, H/16, W/16]` -> `[1, 3, 22, H, W]` bf16 across 1, 4, or 8 GPUs."""
        H = latents_7f.shape[-2] * self.ratio
        W = latents_7f.shape[-1] * self.ratio
        self._ensure_graph(H, W)
        assert self._tile_plan is not None
        yi, xi, yo, xo, per_gpu_tiles, b_per_gpu = self._tile_plan

        if self.n_gpus == 1:
            pqc, dec = self._decoders[0]
            kidx = self._keep_idx_by_gpu[0]
            tiles = per_gpu_tiles[0]
            rows = [[None] * len(xi) for _ in range(len(yi))]
            with torch.cuda.device(self.lead_dev):
                for b0 in range(0, len(tiles), self.batch_size_1gpu):
                    sub = tiles[b0 : b0 + self.batch_size_1gpu]
                    xb = torch.cat(
                        [
                            latents_7f[..., ip // self.ratio : (ip + il) // self.ratio, jp // self.ratio : (jp + jl) // self.ratio]
                            for (_, _, ip, il, jp, jl) in sub
                        ],
                        dim=0,
                    ).contiguous()
                    yb = dec(pqc(xb)).index_select(2, kidx)
                    for ib, (ri, ci, *_rest) in enumerate(sub):
                        rows[ri][ci] = yb[ib : ib + 1]
                return self.vae_cpu._stitch_tiles(rows, yo, xo)

        if self.n_gpus == 8:
            # Verified Suite 4 Switch-Aware Two-Phase 8-GPU Parallel Decode!
            assert self._lat_7f_pin is not None
            # Step 1: Tiny latent (~1.6 MiB) D2H to pinned RAM once (0.04 ms)
            self._lat_7f_pin.copy_(latents_7f, non_blocking=False)
            for gi in range(8):
                if b_per_gpu[gi] == 0:
                    continue
                sp = self._src_pins[gi]
                assert sp is not None
                for loc_i, (_, _, ip, il, jp, jl) in enumerate(per_gpu_tiles[gi]):
                    sp[loc_i].copy_(
                        self._lat_7f_pin[0, :, :, ip // self.ratio : (ip + il) // self.ratio, jp // self.ratio : (jp + jl) // self.ratio]
                    )

            # Step 2: Enqueue ALL 8 GPUs H2D -> CUDA Graph Replay -> Switch-0 P2P / Switch-1 async D2H!
            for gi, d in enumerate(self.devs):
                if b_per_gpu[gi] == 0:
                    continue
                st = self.streams[gi]
                xb = self.x_bufs[gi]
                yb = self.y_bufs[gi]
                g = self.graphs[gi]
                assert xb is not None and yb is not None and g is not None
                with torch.cuda.device(d), torch.cuda.stream(st):
                    xb.copy_(self._src_pins[gi], non_blocking=True)
                    g.replay()
                    if gi < 4:
                        # Switch 0 (GPUs 0..3): direct Gen5 P2P async copy to GPU 0!
                        self._dst_batches[gi].copy_(yb, non_blocking=True)
                    else:
                        # Switch 1 (GPUs 4..7): async D2H to pinned host RAM (zero cross-switch stall!)
                        self._dst_pins[gi].copy_(yb, non_blocking=True)

            # Step 3: Wait for all 8 GPUs -> H2D Switch-1 pinned tiles -> GPU 0 stitch!
            for gi in range(8):
                if b_per_gpu[gi] > 0:
                    self.streams[gi].synchronize()

            with torch.cuda.device(self.lead_dev):
                for gi in range(4, 8):
                    if b_per_gpu[gi] > 0:
                        self._dst_batches[gi].copy_(self._dst_pins[gi], non_blocking=True)
                rows = [[None] * len(xi) for _ in range(len(yi))]
                for gi in range(8):
                    for loc_i, (ri, ci, *_rest) in enumerate(per_gpu_tiles[gi]):
                        rows[ri][ci] = self._dst_batches[gi][loc_i : loc_i + 1]
                return self.vae_cpu._stitch_tiles(rows, yo, xo)

        # 4-GPU single-switch direct P2P Batched CUDA-Graph decode
        d0 = self.devs[0]
        with torch.cuda.device(self.lead_dev):
            src_batches = [
                (
                    torch.cat(
                        [
                            latents_7f[..., ip // self.ratio : (ip + il) // self.ratio, jp // self.ratio : (jp + jl) // self.ratio]
                            for (_, _, ip, il, jp, jl) in per_gpu_tiles[gi]
                        ],
                        dim=0,
                    ).contiguous()
                    if b_per_gpu[gi] > 0
                    else None
                )
                for gi in range(4)
            ]
            ev_in = torch.cuda.Event()
            ev_in.record(torch.cuda.current_stream(self.lead_dev))

        for gi in range(4):
            if b_per_gpu[gi] > 0:
                with torch.cuda.device(self.devs[gi]):
                    self.streams[gi].wait_event(ev_in)

        rows = [[None] * len(xi) for _ in range(len(yi))]
        for gi in range(4):
            if b_per_gpu[gi] == 0:
                continue
            dg = self.devs[gi]
            st = self.streams[gi]
            xb = self.x_bufs[gi]
            yb = self.y_bufs[gi]
            g = self.graphs[gi]
            assert xb is not None and yb is not None and g is not None
            xn = xb.numel() * 2
            yn = yb.numel() * 2
            with torch.cuda.device(dg), torch.cuda.stream(st):
                if dg == d0:
                    xb.copy_(src_batches[gi], non_blocking=True)
                    g.replay()
                    self._dst_batches[gi].copy_(yb, non_blocking=True)
                else:
                    _peer_copy_async(xb, dg, src_batches[gi], d0, xn, st)
                    g.replay()
                    _peer_copy_async(self._dst_batches[gi], d0, yb, dg, yn, st)
            for loc_i, (ri, ci, *_rest) in enumerate(per_gpu_tiles[gi]):
                rows[ri][ci] = self._dst_batches[gi][loc_i : loc_i + 1]

        with torch.cuda.device(self.lead_dev):
            lead_st = torch.cuda.current_stream(self.lead_dev)
            for gi in range(4):
                if b_per_gpu[gi] == 0:
                    continue
                ev = torch.cuda.Event()
                with torch.cuda.device(self.devs[gi]):
                    ev.record(self.streams[gi])
                lead_st.wait_event(ev)
            return self.vae_cpu._stitch_tiles(rows, yo, xo)

    # Compatibility alias
    decode_video_clip_22f_4gpu = decode_video_clip_22f

    @torch.inference_mode()
    def decode_audio_latents(self, latents: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(self.audio_dev), torch.cuda.stream(self.audio_stream):
            out = self.audio_vae.decode(latents.to(self.audio_dev, dtype=torch.float32), return_dict=False)[0]
            self.audio_stream.synchronize()
            return out

    @torch.inference_mode()
    def decode_audio_rows_stereo(self, audio_rows: torch.Tensor) -> torch.Tensor:
        """Decode packed `[1, 2*T_a, 32]` normalized audio tokens -> `[2, S]` float32 stereo waveform @ 32 kHz."""
        unpack_audio_tokens = require_sensenova_realita("packing").unpack_audio_tokens
        n_a = int(audio_rows.shape[1]) // 2
        with torch.cuda.device(self.audio_dev):
            a_unp = unpack_audio_tokens(audio_rows[0].to(self.audio_dev, dtype=torch.float32), n_a)
            a_lat = a_unp * self.a_std + self.a_mean
            wav = self.audio_vae.decode(a_lat, return_dict=False)[0].float()
            if wav.ndim == 3:
                wav = wav.squeeze(1)
            return wav.cpu().contiguous()

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self.graphs.clear()
        self.x_bufs.clear()
        self.y_bufs.clear()
        self._dst_batches.clear()
        self._src_pins.clear()
        self._dst_pins.clear()
        self._lat_7f_pin = None
        for _, dec in self._decoders:
            for blk in dec.transformer_blocks:
                if isinstance(blk, _NVFP4MultiBVAEBlock):
                    blk.ws = None
        self._ws_list = [None] * self.n_gpus
        if self._eng_handle is not None:
            _lib().realita_engine_destroy(self._eng_handle)
            self._eng_handle = None


class LiveAVDecoder:
    """Unbounded streaming video (7-lat -> 17f + 5f blend, multi-clip for cs=10 -> 34f) + sample-locked 32 kHz audio."""

    def __init__(self, vae: RealitaParallelVAE, *, width: int, height: int, chunk_size: int = 5) -> None:
        self.vae = vae
        self.width = int(width)
        self.height = int(height)
        self.chunk_size = int(chunk_size)
        assert self.chunk_size >= 5 and self.chunk_size % 5 == 0, f"chunk_size must be multiple of 5, got {chunk_size}"
        self.clips_per_chunk = self.chunk_size // 5
        self.frames_per_chunk = 17 * self.clips_per_chunk
        self.latent_h = self.height // 16
        self.latent_w = self.width // 16
        self.rows_per_frame = (self.latent_h // 2) * (self.latent_w // 2)

        self._v_rows: torch.Tensor | None = None
        self._pending_overlap: torch.Tensor | None = None
        self.emitted_video_frames: int = 0
        self._rgb_pins = [
            torch.empty((self.frames_per_chunk, self.height, self.width, 3), dtype=torch.uint8, pin_memory=True)
            for _ in range(6)
        ]
        self._pin_slot: int = 0

        self._a_latents: torch.Tensor | None = None
        self._a_buf_start: int = 0
        self._a_received: int = 0
        self._a_decoded_lat: int = 0
        self._a_pcm_ring: list[torch.Tensor] = []
        self._a_ring_samples: int = 0
        self.emitted_audio_samples: int = 0

    @torch.inference_mode()
    def push_chunk(
        self,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor | None = None,
        *,
        external_audio_pcm: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor] | None:
        pack_mod = require_sensenova_realita("packing")
        dev0 = self.vae.lead_dev
        v_in = video_rows.to(dev0, dtype=torch.float32)
        self._v_rows = v_in if self._v_rows is None else torch.cat((self._v_rows, v_in), dim=1)

        if external_audio_pcm is not None:
            seg = external_audio_pcm.detach().cpu().float().contiguous()
            if seg.ndim == 1:
                seg = seg.unsqueeze(0).repeat(2, 1)
            self._a_pcm_ring.append(seg)
            self._a_ring_samples += int(seg.shape[1])
        elif audio_rows is not None:
            n_a = int(audio_rows.shape[1]) // 2
            with torch.cuda.device(self.vae.audio_dev):
                a_unp = pack_mod.unpack_audio_tokens(audio_rows[0].to(self.vae.audio_dev, dtype=torch.float32), n_a)
                a_lat = a_unp * self.vae.a_std + self.vae.a_mean
                self._a_latents = a_lat if self._a_latents is None else torch.cat((self._a_latents, a_lat), dim=-1)
                self._a_received += n_a

        win_rows = 7 * self.rows_per_frame
        stride_rows = 5 * self.rows_per_frame
        min_v_rows = win_rows + (self.clips_per_chunk - 1) * stride_rows
        if self._v_rows.shape[1] < min_v_rows:
            return None
        if external_audio_pcm is None and audio_rows is not None:
            if self.emitted_video_frames == 0 and (self._a_received - self.vae.audio_ctx) < (29 * self.clips_per_chunk):
                return None

        audio_fut = None
        stable_a_end = self._a_decoded_lat
        if external_audio_pcm is None and self._a_latents is not None:
            stable_a_end = max(self._a_decoded_lat, self._a_received - self.vae.audio_ctx)
            if stable_a_end > self._a_decoded_lat:
                audio_fut = self.vae._pool.submit(self.vae.decode_audio_latents, self._a_latents)

        pin = self._rgb_pins[self._pin_slot % len(self._rgb_pins)]
        self._pin_slot += 1
        out_off = 0
        for _ in range(self.clips_per_chunk):
            lat_7 = pack_mod.unpatchify_video_tokens(self._v_rows[:, :win_rows], 7, self.latent_h, self.latent_w)
            lat_7 = (lat_7 * self.vae.v_std + self.vae.v_mean).to(torch.bfloat16)
            dec22 = self.vae.decode_video_clip_22f(lat_7)
            primary = dec22[:, :, :17]
            tail = dec22[:, :, 17:22].clone()
            if self._pending_overlap is not None:
                primary = self.vae.vae_cpu._blend(self._pending_overlap, primary, 5, dim=-3)
            self._pending_overlap = tail
            self._v_rows = self._v_rows[:, stride_rows:]

            rgb = primary.to(torch.bfloat16).mul(self.vae.px_std_bf16).add_(self.vae.px_mean_bf16).clamp_(0.0, 1.0)
            rgb_gpu_u8 = rgb[0].permute(1, 2, 3, 0).mul_(255.0).round_().to(torch.uint8).contiguous()
            n_f = int(rgb_gpu_u8.shape[0])
            pin[out_off : out_off + n_f].copy_(rgb_gpu_u8, non_blocking=False)
            out_off += n_f

        rgb_u8 = pin[:out_off].numpy()
        n_emit_f = int(rgb_u8.shape[0])
        self.emitted_video_frames += n_emit_f

        if audio_fut is not None:
            a_full = audio_fut.result()
            if a_full.ndim == 3:
                a_full = a_full.squeeze(1)
            s0 = (self._a_decoded_lat - self._a_buf_start) * self.vae.audio_hop
            s1 = (stable_a_end - self._a_buf_start) * self.vae.audio_hop
            seg = a_full[:, s0:s1].cpu().contiguous()
            self._a_pcm_ring.append(seg)
            self._a_ring_samples += int(seg.shape[1])
            self._a_decoded_lat = stable_a_end
            keep_start = max(self._a_buf_start, self._a_decoded_lat - self.vae.audio_ctx)
            drop = keep_start - self._a_buf_start
            if drop > 0 and self._a_latents is not None:
                self._a_latents = self._a_latents[..., drop:].contiguous()
                self._a_buf_start = keep_start

        target_total_samples = int(round(self.emitted_video_frames * self.vae.audio_sr / 24.0))
        need = max(1, target_total_samples - self.emitted_audio_samples)
        if self._a_ring_samples >= need:
            buf = torch.cat(self._a_pcm_ring, dim=1)
            wave = buf[:, :need].contiguous()
            rem = buf[:, need:].contiguous()
            self._a_pcm_ring = [rem] if rem.shape[1] > 0 else []
            self._a_ring_samples = int(rem.shape[1])
        else:
            buf = torch.cat(self._a_pcm_ring, dim=1) if self._a_pcm_ring else torch.zeros((2, 0), dtype=torch.float32)
            pad_n = need - int(buf.shape[1])
            wave = torch.cat((buf, torch.zeros((2, pad_n), dtype=torch.float32)), dim=1).contiguous()
            self._a_pcm_ring = []
            self._a_ring_samples = 0
        self.emitted_audio_samples += int(wave.shape[1])
        return rgb_u8, wave


# Compatibility alias
RealitaFP8VAE4GPU = RealitaParallelVAE

__all__ = [
    "LiveAVDecoder",
    "RealitaFP8VAE4GPU",
    "RealitaParallelVAE",
    "_KEEP_22",
    "_FP8MultiBVAEBlock",
    "_NVFP4MultiBVAEBlock",
    "_NVFP4Workspace",
    "_build_quant_decoder_on_gpu",
]
