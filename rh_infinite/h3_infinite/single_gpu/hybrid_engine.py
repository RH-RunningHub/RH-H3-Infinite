"""Single-GPU RH-H3 Infinite Hybrid Engine (`hybrid_engine.py`).

Runs full 50-layer MiniMax-H3 on a single 24–32 GiB SM120 GPU (`cuda:0`):
  - `SingleGPUHybridExp4c`: Hybrid Curve-AdaLN (74 MiB Rank-8) + release LoRA FP32 merge
    + native SM120 NVFP4-RHT16 linear engine (`libnvfp4_engine.so`, 10.1 GiB) + dynamic
    NVIDIA DeCo-FP8 attention + PCIe Gen5 pinned CPU offload/reload (`~0.35s`).
  - `SingleGPUQwenTextEncoder`: Layer-streamed 50-layer BF16 Qwen3-VL encoder (`~2.5 GiB` peak VRAM)
    supporting `0-Ref`, `1-Ref`, and full `9+3` multimodal prefixes directly from `H3_MODEL_DIR`.
  - `SingleGPUFP8VAE`: Re-export of `SingleGPURowwiseFP8VAE` (CUDA-Graph Rowwise-FP8 Video + FP32 Audio VAE).
"""

from __future__ import annotations

import ctypes
import gc
import itertools
import json
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from rh_infinite.common.kernel_loader import (
    configure_persistent_jit_cache,
    ensure_runtime_paths,
    resolve_adapter_dir,
    resolve_kernel_lib,
    resolve_model_path,
    resolve_model_root,
)

from ..core.dit.cp1_deco_attn import import_deco_attention
from ..core.dit.h3_int8_convrot import regular_hadamard_cpu
from ..core.dit.h3_workflow_resident import CurveEmbedding, refiner_state
from ..core.fp4_checkpoint import (
    H3_NUM_LAYERS,
    H3_SINGLE_FP4_FORMAT,
    is_h3_single_fp4,
    resolve_h3_single_fp4_file,
)
from ..core.vae_fp8_official import SingleGPURowwiseFP8VAE

SingleGPUFP8VAE = SingleGPURowwiseFP8VAE

_NVFP4_LIB: ctypes.CDLL | None = None

_QWEN_H = 5120
_QWEN_NL = 50
_QWEN_QH = 64
_QWEN_KVH = 8
_QWEN_HD = 128
_QWEN_FF = 25600
_QWEN_EPS = 1e-6


def _load_nvfp4_lib() -> ctypes.CDLL:
    global _NVFP4_LIB
    if _NVFP4_LIB is not None:
        return _NVFP4_LIB
    so_path = resolve_kernel_lib("libnvfp4_engine.so")
    lib = ctypes.CDLL(str(so_path))
    lib.nvfp4_engine_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.nvfp4_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.nvfp4_quantize_rht16.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.nvfp4_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    _NVFP4_LIB = lib
    return lib


def _resolve_hybrid_file(path: str | Path | None = None) -> Path:
    cand = Path(path) if path is not None else resolve_model_path("h3_int8c")
    if cand.is_file():
        return cand
    if cand.is_dir():
        preferred = (
            cand / "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8_r.safetensors",
            cand / "minimax_h3_hybrid_ref2va_int8_r.safetensors",
        )
        for p in preferred:
            if p.is_file():
                return p
        matches = sorted(cand.glob("*hybrid*int8*.safetensors")) or sorted(cand.glob("*.safetensors"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"H3 Hybrid Curve-AdaLN checkpoint not found at {cand}. "
        f"Set H3_INT8C_DIR in `.env` or run `rh-infinite download --target upscaler`."
    )


def _resolve_adapter_files(adapter_dir: str | Path | None = None) -> tuple[Path, Path | None]:
    cand = Path(adapter_dir) if adapter_dir is not None else resolve_adapter_dir()
    if cand.is_file():
        man = cand.parent / "manifest.json"
        return cand, man if man.is_file() else None
    if cand.is_dir():
        ad = cand / "adapter.safetensors"
        if ad.is_file():
            man = cand / "manifest.json"
            return ad, man if man.is_file() else None
        matches = sorted(cand.glob("*.safetensors"))
        if matches:
            man = cand / "manifest.json"
            return matches[0], man if man.is_file() else None
    raise FileNotFoundError(
        f"H3 release LoRA adapter not found at {cand}. "
        f"Set H3_LORA_PATH in `.env` or run `rh-infinite download --target upscaler`."
    )


class SharedScratch:
    """Shared activation-quantization scratchpad for `CudaNVFP4Linear` on a single GPU."""

    def __init__(self, max_m: int = 56320, max_k: int = 14336, device: int = 0) -> None:
        self.lib = _load_nvfp4_lib()
        self.device = int(device)
        self.max_m = ((int(max_m) + 127) // 128) * 128
        self.max_k = int(max_k)
        self.eng = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            rc = self.lib.nvfp4_engine_create(1, ctypes.byref(self.eng))
            if rc != 0:
                raise RuntimeError(f"nvfp4_engine_create failed with code {rc}")
        self.xq: torch.Tensor | None = None
        self.xsf: torch.Tensor | None = None
        self.xa: torch.Tensor | None = None
        self.xg: torch.Tensor | None = None
        self._allocate_buffers()

    def _allocate_buffers(self) -> None:
        dev = torch.device(f"cuda:{self.device}")
        self.xq = torch.empty((self.max_m, self.max_k // 2), dtype=torch.uint8, device=dev)
        self.xsf = torch.empty((self.max_m * (self.max_k // 16),), dtype=torch.uint8, device=dev)
        self.xa = torch.empty((1,), dtype=torch.float32, device=dev)
        self.xg = torch.empty((1,), dtype=torch.float32, device=dev)

    def ensure_capacity(self, m_padded: int, k: int) -> None:
        need_alloc = self.xq is None
        if m_padded > self.max_m:
            self.max_m = ((int(m_padded) + 127) // 128) * 128
            need_alloc = True
        if k > self.max_k:
            self.max_k = int(k)
            need_alloc = True
        if need_alloc:
            self.release_buffers()
            self._allocate_buffers()

    def release_buffers(self) -> None:
        self.xq = None
        self.xsf = None
        self.xa = None
        self.xg = None

    def close(self) -> None:
        self.release_buffers()
        if self.eng:
            self.lib.nvfp4_engine_destroy(self.eng)
            self.eng = ctypes.c_void_p()


class CudaNVFP4Linear(nn.Module):
    """Single-GPU SM120 NVFP4-RHT16 linear layer with pinned CPU offload support."""

    def __init__(
        self,
        w_bf16: torch.Tensor,
        bias: torch.Tensor | None,
        scratch: SharedScratch,
        *,
        do_rht: bool = True,
    ) -> None:
        super().__init__()
        n_out, k_in = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        self.N = n_out
        self.K = k_in
        self.scratch = scratch
        self.do_rht = 1 if do_rht else 0
        dev = torch.device(f"cuda:{scratch.device}")

        self.register_buffer("wq", torch.empty((n_out, k_in // 2), dtype=torch.uint8, device=dev))
        self.register_buffer("wsf", torch.empty((n_out * (k_in // 16),), dtype=torch.uint8, device=dev))
        self.register_buffer("wg", torch.empty((1,), dtype=torch.float32, device=dev))
        wa = torch.empty((1,), dtype=torch.float32, device=dev)
        w_gpu = w_bf16.to(device=dev, dtype=torch.bfloat16).contiguous()
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = scratch.lib.nvfp4_quantize_rht16(
            scratch.device,
            w_gpu.data_ptr(),
            self.wq.data_ptr(),
            self.wsf.data_ptr(),
            wa.data_ptr(),
            self.wg.data_ptr(),
            n_out,
            k_in,
            n_out,
            self.do_rht,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"nvfp4_quantize_rht16(weight) failed with code {rc}")
        self.bias = bias.to(device=dev, dtype=torch.bfloat16).contiguous() if bias is not None else None
        del w_gpu, wa

    @classmethod
    def from_prequantized(
        cls,
        wq: torch.Tensor,
        wsf: torch.Tensor,
        wg: torch.Tensor,
        scratch: SharedScratch,
        *,
        bias: torch.Tensor | None = None,
        do_rht: bool = True,
    ) -> "CudaNVFP4Linear":
        """Construct directly from pre-quantized `(wq, wsf, wg)` NVFP4-RHT16 tensors (zero online quantization)."""
        if wq.ndim != 2 or wq.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 2D wq [N, K//2], got shape={tuple(wq.shape)}, dtype={wq.dtype}")
        if wsf.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 wsf, got dtype={wsf.dtype}")
        n_out = int(wq.shape[0])
        k_in = int(wq.shape[1]) * 2
        expected_sf = n_out * (k_in // 16)
        if n_out % 128 != 0 or k_in % 64 != 0:
            raise ValueError(f"NVFP4 weight dims (N={n_out}, K={k_in}) must be multiples of (128, 64)")
        if wsf.numel() != expected_sf:
            raise ValueError(f"wsf numel {wsf.numel()} != expected {expected_sf} for N={n_out}, K={k_in}")

        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.N = n_out
        self.K = k_in
        self.scratch = scratch
        self.do_rht = 1 if do_rht else 0
        dev = torch.device(f"cuda:{scratch.device}")

        self.register_buffer("wq", wq.contiguous().to(device=dev, non_blocking=True))
        self.register_buffer("wsf", wsf.reshape(expected_sf).contiguous().to(device=dev, non_blocking=True))
        self.register_buffer("wg", wg.reshape(1).to(device=dev, dtype=torch.float32, non_blocking=True).contiguous())
        self.bias = bias.to(device=dev, dtype=torch.bfloat16).contiguous() if bias is not None else None
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        x2 = x.reshape(-1, self.K).contiguous()
        m = int(x2.shape[0])
        mp = ((m + 127) // 128) * 128
        sc = self.scratch
        sc.ensure_capacity(mp, self.K)
        assert sc.xq is not None and sc.xsf is not None and sc.xa is not None and sc.xg is not None
        dev = x2.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = sc.lib.nvfp4_quantize_rht16(
            sc.device,
            x2.data_ptr(),
            sc.xq.data_ptr(),
            sc.xsf.data_ptr(),
            sc.xa.data_ptr(),
            sc.xg.data_ptr(),
            m,
            self.K,
            mp,
            self.do_rht,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"nvfp4_quantize_rht16(act) failed with code {rc}")
        y_out = torch.empty((m, self.N), dtype=torch.bfloat16, device=dev)
        rc = sc.lib.nvfp4_gemm(
            sc.eng,
            sc.device,
            sc.xq.data_ptr(),
            sc.xsf.data_ptr(),
            sc.xg.data_ptr(),
            self.wq.data_ptr(),
            self.wsf.data_ptr(),
            self.wg.data_ptr(),
            y_out.data_ptr(),
            m,
            self.N,
            self.K,
            0,
            0,
            0,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"nvfp4_gemm failed with code {rc}")
        if self.bias is not None:
            y_out.add_(self.bias)
        return y_out.view(*sh[:-1], self.N)


class SwitchableAttnProcessor:
    """MiniMax-H3 attention processor supporting BF16 FlashAttention SDPA OR SM120 DeCo-FP8."""

    def __init__(self, mode: str = "flash", deco_ctx: dict[int, Any] | None = None) -> None:
        self.mode = mode
        self.deco_ctx = deco_ctx

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attention_mask: Any = None,
    ) -> torch.Tensor:
        del attention_mask
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        if self.mode == "flash" or not self.deco_ctx:
            qt = query.transpose(1, 2)
            kt = key.transpose(1, 2)
            vt = value.transpose(1, 2)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                ot = F.scaled_dot_product_attention(qt, kt, vt)
            hidden_states = ot.transpose(1, 2).flatten(2, 3).type_as(query)
        else:
            dev_idx = int(query.device.index or 0)
            ctx = self.deco_ctx[dev_idx]
            s_len = int(query.shape[1])
            q_c = query.contiguous()
            k_c = key.contiguous()
            v_c = value.contiguous()
            o_c = ctx["o_buf"][:, :s_len]
            rows = ctx["rows_by_S"][s_len]
            ops = ctx["deco"].prepare(q_c, k_c, v_c, ctx["ws"], pv="fp8", rows=rows)
            ctx["deco"].attention(ops, o_c)
            hidden_states = o_c.flatten(2, 3).type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class CurveBlockAdaln(nn.Module):
    def __init__(self, w_fp16: torch.Tensor, b_fp16: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("w", w_fp16.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("b", b_fp16.to(device=device, dtype=torch.bfloat16).contiguous())

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = F.linear(coords.to(torch.bfloat16), self.w, self.b)
        return out.view(-1, 6 * 5376).chunk(6, dim=-1)


class CurveHeadNormOut(nn.Module):
    def __init__(self, norm_w: torch.Tensor, w_fp16: torch.Tensor, b_fp16: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(5376, eps=1e-6)
        self.norm.weight = nn.Parameter(norm_w.to(device=device, dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("w", w_fp16.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("b", b_fp16.to(device=device, dtype=torch.bfloat16).contiguous())

    def forward(self, hidden_states: torch.Tensor, coords: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = F.linear(coords.to(torch.bfloat16), self.w, self.b).chunk(2, dim=-1)
        x = self.norm(hidden_states)
        return x * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


class SingleGPUHybridExp4c:
    """1-GPU RH-H3 Infinite DiT Engine (Single-File NVFP4-RHT16 fast path + legacy INT8c/LoRA fallback)."""

    def __init__(
        self,
        hybrid_path: str | Path | None = None,
        adapter_dir: str | Path | None = None,
        *,
        fp4_path: str | Path | None = None,
        model_root: str | Path | None = None,
        max_m: int = 56320,
        device: int = 0,
    ) -> None:
        configure_persistent_jit_cache()
        ensure_runtime_paths()

        from accelerate import init_empty_weights
        from diffusers import MiniMaxH3Transformer3DModel
        from safetensors import safe_open

        t0 = time.perf_counter()
        self.device_idx = int(device)
        self.device = torch.device(f"cuda:{self.device_idx}")
        self.model_root = Path(model_root) if model_root is not None else resolve_model_root()
        self.max_m = int(max_m)
        self._offloaded = False
        self._pinned_weights: list[torch.Tensor] | None = None
        self._attached_twopass: Any = None
        self.fp4_file: Path | None = None
        self.hybrid_file: Path
        self.adapter_file: Path | None = None
        self.manifest_file: Path | None = None

        resolved_fp4: Path | None = None
        if fp4_path is not None and str(fp4_path).strip():
            resolved_fp4 = resolve_h3_single_fp4_file(fp4_path)
        elif hybrid_path is not None and is_h3_single_fp4(hybrid_path):
            resolved_fp4 = Path(hybrid_path).expanduser().resolve()
        elif hybrid_path is None:
            resolved_fp4 = resolve_h3_single_fp4_file(None)

        self.scratch = SharedScratch(max_m=self.max_m, max_k=14336, device=self.device_idx)

        if resolved_fp4 is not None:
            self.fp4_file = resolved_fp4
            self.hybrid_file = resolved_fp4
            print(f"[H3-1GPU] Loading single-file NVFP4-RHT16 checkpoint ({resolved_fp4.name})...", flush=True)
            with safe_open(str(resolved_fp4), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                if meta.get("format") != H3_SINGLE_FP4_FORMAT:
                    raise ValueError(
                        f"Unsupported single-file H3 FP4 format {meta.get('format')!r} in {resolved_fp4}"
                    )
                do_rht = meta.get("do_rht", "true").strip().lower() == "true"
                num_layers = int(meta.get("num_layers", str(H3_NUM_LAYERS)))
                cfg_json = meta.get("transformer_config_json")
                with init_empty_weights():
                    if cfg_json:
                        m = MiniMaxH3Transformer3DModel.from_config(json.loads(cfg_json))
                    else:
                        m = MiniMaxH3Transformer3DModel.from_config(
                            str(self.model_root / "transformer" / "config.json")
                        )
                m.time_proj = nn.Identity()
                m.time_embedder = CurveEmbedding(
                    f.get_tensor("adaln_t_table").to(device=self.device, dtype=torch.float32)
                )
                m.norm_out = CurveHeadNormOut(
                    f.get_tensor("final_layer.norm.weight"),
                    f.get_tensor("final_layer.adaln_proj.linear.weight"),
                    f.get_tensor("final_layer.adaln_proj.linear.bias"),
                    self.device,
                )
                front_state: dict[str, torch.Tensor] = {}
                mapping = {
                    "video_patch_proj": "proj_in",
                    "audio_patch_proj": "audio_proj_in",
                    "condition_proj": "context_embedder",
                    "final_layer.video_out": "proj_out",
                    "final_layer.audio_out": "audio_proj_out",
                    "token_refiner.final_norm": "token_refiner.final_norm",
                }
                all_keys = list(f.keys())
                for src, dst in mapping.items():
                    for key in all_keys:
                        if key.startswith(src + "."):
                            front_state[dst + key[len(src) :]] = f.get_tensor(key)
                for i in range(2):
                    for k, v in refiner_state(f, f"token_refiner.blocks.{i}.").items():
                        front_state[f"token_refiner.refiner_blocks.{i}.{k}"] = v
                m.load_state_dict(front_state, strict=False, assign=True)
                m.rope.inv_freq = f.get_tensor("rope.inv_freq").to(device=self.device)

                for attr in (
                    "proj_in",
                    "audio_proj_in",
                    "context_embedder",
                    "proj_out",
                    "audio_proj_out",
                    "token_refiner",
                ):
                    getattr(m, attr).to(device=self.device)

                for li in range(num_layers):
                    prefix = f"blocks.{li}."
                    blk = m.transformer_blocks[li]
                    blk.adaln_proj = CurveBlockAdaln(
                        f.get_tensor(prefix + "adaln_proj.linear.weight"),
                        f.get_tensor(prefix + "adaln_proj.linear.bias"),
                        self.device,
                    )
                    blk.norm1 = nn.RMSNorm(5376, eps=1e-6)
                    blk.norm1.weight = nn.Parameter(
                        f.get_tensor(prefix + "norm1.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.norm2 = nn.RMSNorm(5376, eps=1e-6)
                    blk.norm2.weight = nn.Parameter(
                        f.get_tensor(prefix + "norm2.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.attn.norm_q = nn.RMSNorm(128, eps=1e-6)
                    blk.attn.norm_q.weight = nn.Parameter(
                        f.get_tensor(prefix + "attn.q_norm.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.attn.norm_k = nn.RMSNorm(128, eps=1e-6)
                    blk.attn.norm_k.weight = nn.Parameter(
                        f.get_tensor(prefix + "attn.k_norm.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.attn.fused_projections = True
                    blk.attn.to_q = None
                    blk.attn.to_k = None
                    blk.attn.to_v = None

                    blk.attn.to_qkv = CudaNVFP4Linear.from_prequantized(
                        f.get_tensor(prefix + "wqkv.q"),
                        f.get_tensor(prefix + "wqkv.sf"),
                        f.get_tensor(prefix + "wqkv.sg"),
                        self.scratch,
                        do_rht=do_rht,
                    )
                    blk.attn.to_out[0] = CudaNVFP4Linear.from_prequantized(
                        f.get_tensor(prefix + "wo.q"),
                        f.get_tensor(prefix + "wo.sf"),
                        f.get_tensor(prefix + "wo.sg"),
                        self.scratch,
                        do_rht=do_rht,
                    )
                    blk.attn.to_out[1] = nn.Identity()

                    blk.ff.net[0].proj = CudaNVFP4Linear.from_prequantized(
                        f.get_tensor(prefix + "wup.q"),
                        f.get_tensor(prefix + "wup.sf"),
                        f.get_tensor(prefix + "wup.sg"),
                        self.scratch,
                        do_rht=do_rht,
                    )
                    blk.ff.net[1] = nn.Identity()

                    blk.ff.net[2] = CudaNVFP4Linear.from_prequantized(
                        f.get_tensor(prefix + "wdown.q"),
                        f.get_tensor(prefix + "wdown.sf"),
                        f.get_tensor(prefix + "wdown.sg"),
                        self.scratch,
                        do_rht=do_rht,
                    )
            mode_tag = "single-FP4"
        else:
            import safetensors.torch as st

            self.hybrid_file = _resolve_hybrid_file(hybrid_path)
            self.adapter_file, self.manifest_file = _resolve_adapter_files(adapter_dir)
            h256 = regular_hadamard_cpu(256).to(device=self.device, dtype=torch.float32).contiguous()

            print(f"[H3-1GPU] Loading release LoRA ({self.adapter_file.name})...", flush=True)
            lora_sd = st.load_file(str(self.adapter_file))
            manifest = json.loads(self.manifest_file.read_text(encoding="utf-8")) if self.manifest_file else {}
            lora_scale = float(manifest.get("alpha", 128)) / float(manifest.get("rank", 128))

            with init_empty_weights():
                m = MiniMaxH3Transformer3DModel.from_config(str(self.model_root / "transformer" / "config.json"))
            m.time_proj = nn.Identity()

            with safe_open(str(self.hybrid_file), framework="pt", device="cpu") as f:
                m.time_embedder = CurveEmbedding(
                    f.get_tensor("adaln_t_table").to(device=self.device, dtype=torch.float32)
                )
                m.norm_out = CurveHeadNormOut(
                    f.get_tensor("final_layer.norm.weight"),
                    f.get_tensor("final_layer.adaln_proj.linear.weight"),
                    f.get_tensor("final_layer.adaln_proj.linear.bias"),
                    self.device,
                )
                front_state = {}
                mapping = {
                    "video_patch_proj": "proj_in",
                    "audio_patch_proj": "audio_proj_in",
                    "condition_proj": "context_embedder",
                    "final_layer.video_out": "proj_out",
                    "final_layer.audio_out": "audio_proj_out",
                    "token_refiner.final_norm": "token_refiner.final_norm",
                }
                all_keys = list(f.keys())
                for src, dst in mapping.items():
                    for key in all_keys:
                        if key.startswith(src + "."):
                            front_state[dst + key[len(src) :]] = f.get_tensor(key)
                for i in range(2):
                    for k, v in refiner_state(f, f"token_refiner.blocks.{i}.").items():
                        front_state[f"token_refiner.refiner_blocks.{i}.{k}"] = v
                m.load_state_dict(front_state, strict=False, assign=True)
                m.rope.inv_freq = f.get_tensor("rope.inv_freq").to(device=self.device)

                for attr in (
                    "proj_in",
                    "audio_proj_in",
                    "context_embedder",
                    "proj_out",
                    "audio_proj_out",
                    "token_refiner",
                ):
                    getattr(m, attr).to(device=self.device)

                for ri in range(2):
                    rblk = m.token_refiner.refiner_blocks[ri]
                    for sub_name, mod in (
                        ("attn.to_q", rblk.attn.to_q),
                        ("attn.to_k", rblk.attn.to_k),
                        ("attn.to_v", rblk.attn.to_v),
                        ("attn.to_out.0", rblk.attn.to_out[0]),
                        ("ff.net.0.proj", rblk.ff.net[0].proj),
                        ("ff.net.2", rblk.ff.net[2]),
                    ):
                        mk = f"token_refiner.refiner_blocks.{ri}.{sub_name}"
                        ak, bk = f"{mk}.lora_A.default.weight", f"{mk}.lora_B.default.weight"
                        if ak in lora_sd:
                            a_t = lora_sd[ak].to(device=self.device, dtype=torch.float32)
                            b_t = lora_sd[bk].to(device=self.device, dtype=torch.float32)
                            w_fp32 = mod.weight.data.float().addmm_(b_t, a_t, alpha=lora_scale)
                            mod.weight.data.copy_(w_fp32.to(mod.weight.dtype))
                            del a_t, b_t, w_fp32

                def load_unrot(prefix: str, name: str, *, _h256: torch.Tensor = h256) -> torch.Tensor:
                    qi = f.get_tensor(f"{prefix}{name}.weight").to(device=self.device, dtype=torch.float32)
                    si = f.get_tensor(f"{prefix}{name}.weight_scale").to(device=self.device, dtype=torch.float32)
                    n_r, k_c = qi.shape
                    w_rot = qi * si.view(n_r, 1)
                    return (w_rot.view(n_r, k_c // 256, 256) @ _h256).view(n_r, k_c)

                def add_lora(
                    w: torch.Tensor,
                    mod_key: str,
                    row_slice: slice | None = None,
                    *,
                    _sd: dict[str, torch.Tensor] = lora_sd,
                ) -> None:
                    ak = f"{mod_key}.lora_A.default.weight"
                    bk = f"{mod_key}.lora_B.default.weight"
                    if ak in _sd:
                        a_t = _sd[ak].to(device=self.device, dtype=torch.float32)
                        b_t = _sd[bk].to(device=self.device, dtype=torch.float32)
                        if row_slice is None:
                            w.addmm_(b_t, a_t, alpha=lora_scale)
                        else:
                            w[row_slice].addmm_(b_t, a_t, alpha=lora_scale)
                        del a_t, b_t

                for li in range(50):
                    prefix = f"blocks.{li}."
                    blk = m.transformer_blocks[li]
                    blk.adaln_proj = CurveBlockAdaln(
                        f.get_tensor(prefix + "adaln_proj.linear.weight"),
                        f.get_tensor(prefix + "adaln_proj.linear.bias"),
                        self.device,
                    )
                    blk.norm1 = nn.RMSNorm(5376, eps=1e-6)
                    blk.norm1.weight = nn.Parameter(
                        f.get_tensor(prefix + "norm1.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.norm2 = nn.RMSNorm(5376, eps=1e-6)
                    blk.norm2.weight = nn.Parameter(
                        f.get_tensor(prefix + "norm2.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.attn.norm_q = nn.RMSNorm(128, eps=1e-6)
                    blk.attn.norm_q.weight = nn.Parameter(
                        f.get_tensor(prefix + "attn.q_norm.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.attn.norm_k = nn.RMSNorm(128, eps=1e-6)
                    blk.attn.norm_k.weight = nn.Parameter(
                        f.get_tensor(prefix + "attn.k_norm.weight").to(device=self.device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    blk.attn.fused_projections = True
                    blk.attn.to_q = None
                    blk.attn.to_k = None
                    blk.attn.to_v = None

                    w_qkv = load_unrot(prefix, "attn.qkv_proj")
                    add_lora(w_qkv, f"transformer_blocks.{li}.attn.to_q", slice(0, 7168))
                    add_lora(w_qkv, f"transformer_blocks.{li}.attn.to_k", slice(7168, 14336))
                    add_lora(w_qkv, f"transformer_blocks.{li}.attn.to_v", slice(14336, 21504))
                    blk.attn.to_qkv = CudaNVFP4Linear(w_qkv.to(torch.bfloat16), None, self.scratch)
                    del w_qkv

                    w_o = load_unrot(prefix, "attn.out_proj")
                    add_lora(w_o, f"transformer_blocks.{li}.attn.to_out.0")
                    blk.attn.to_out[0] = CudaNVFP4Linear(w_o.to(torch.bfloat16), None, self.scratch)
                    blk.attn.to_out[1] = nn.Identity()
                    del w_o

                    w_fc1 = load_unrot(prefix, "mlp.fc1")
                    gate, val = w_fc1.chunk(2, dim=0)
                    w_up = torch.cat((val, gate), dim=0).contiguous()
                    del w_fc1, gate, val
                    add_lora(w_up, f"transformer_blocks.{li}.ff.net.0.proj")
                    blk.ff.net[0].proj = CudaNVFP4Linear(w_up.to(torch.bfloat16), None, self.scratch)
                    blk.ff.net[1] = nn.Identity()
                    del w_up

                    w_dn = load_unrot(prefix, "mlp.fc2")
                    add_lora(w_dn, f"transformer_blocks.{li}.ff.net.2")
                    blk.ff.net[2] = CudaNVFP4Linear(w_dn.to(torch.bfloat16), None, self.scratch)
                    del w_dn

            del lora_sd, h256
            mode_tag = "legacy-INT8c+LoRA"

        gc.collect()
        torch.cuda.empty_cache()

        self.deco = import_deco_attention()
        self.model = m.eval()
        self._deco_ctx: dict[int, Any] | None = None
        torch.cuda.synchronize(self.device_idx)
        self.base_alloc_gib = round(torch.cuda.memory_allocated(self.device_idx) / (1024**3), 3)
        print(
            f"[H3-1GPU] Ready ({mode_tag}) on cuda:{self.device_idx} in {time.perf_counter() - t0:.2f}s | "
            f"base_alloc={self.base_alloc_gib} GiB (max_m={self.max_m})",
            flush=True,
        )

    def nvfp4_modules(self) -> list[CudaNVFP4Linear]:
        return [mod for mod in self.model.transformer_blocks.modules() if isinstance(mod, CudaNVFP4Linear)]

    def nvfp4_tensors(self) -> list[torch.Tensor]:
        return [p for mod in self.nvfp4_modules() for p in (mod.wq, mod.wsf, mod.wg)]

    def offload_to_pinned_cpu(self) -> float:
        """Stream all 10.1 GiB NVFP4 weights + scratch to pinned CPU RAM (~0.35s PCIe Gen5)."""
        if self._offloaded:
            return 0.0
        self.release_deco()
        self.scratch.release_buffers()
        mods = self.nvfp4_modules()
        if self._pinned_weights is None:
            self._pinned_weights = [
                torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
                for mod in mods
                for t in (mod.wq, mod.wsf, mod.wg)
            ]
        torch.cuda.synchronize(self.device_idx)
        t0 = time.perf_counter()
        idx = 0
        for mod in mods:
            for attr in ("wq", "wsf", "wg"):
                gpu_t = getattr(mod, attr)
                pin_t = self._pinned_weights[idx]
                pin_t.copy_(gpu_t, non_blocking=True)
                setattr(mod, attr, torch.empty(0, dtype=gpu_t.dtype, device="cpu"))
                idx += 1
        torch.cuda.synchronize(self.device_idx)
        dt = time.perf_counter() - t0
        self._offloaded = True
        gc.collect()
        torch.cuda.empty_cache()
        return dt

    def reload_from_pinned_cpu(self) -> float:
        """Restore NVFP4 weights + scratch from pinned CPU RAM back onto GPU (~0.35s PCIe Gen5)."""
        if not self._offloaded:
            return 0.0
        assert self._pinned_weights is not None
        mods = self.nvfp4_modules()
        torch.cuda.synchronize(self.device_idx)
        t0 = time.perf_counter()
        idx = 0
        for mod in mods:
            for attr in ("wq", "wsf", "wg"):
                pin_t = self._pinned_weights[idx]
                gpu_t = torch.empty(pin_t.shape, dtype=pin_t.dtype, device=self.device)
                gpu_t.copy_(pin_t, non_blocking=True)
                setattr(mod, attr, gpu_t)
                idx += 1
        self.scratch._allocate_buffers()
        torch.cuda.synchronize(self.device_idx)
        self._offloaded = False
        return time.perf_counter() - t0

    def bind_deco_for_seq(self, token_tags: torch.Tensor) -> None:
        """Allocate exact per-sequence DeCo-FP8 workspace (reclaiming any previous workspace first)."""
        if self._offloaded:
            self.reload_from_pinned_cpu()
        self.release_deco()
        s_len = int(token_tags.numel())
        ws_sz = self.deco.workspace_size(batch=1, seq_len=s_len, heads=56, device=self.device_idx, pv="fp8")
        ws = torch.empty(ws_sz, dtype=torch.uint8, device=self.device)
        o_buf = torch.empty((1, s_len, 56, 128), dtype=torch.bfloat16, device=self.device)
        rows = self.deco.sample_rows(
            s_len, device=self.device_idx, token_tags=token_tags.to(device=self.device, dtype=torch.int32).contiguous()
        )
        self._deco_ctx = {self.device_idx: {"deco": self.deco, "ws": ws, "o_buf": o_buf, "rows_by_S": {s_len: rows}}}
        proc = SwitchableAttnProcessor(mode="deco_fp8", deco_ctx=self._deco_ctx)
        for blk in self.model.transformer_blocks:
            blk.attn.set_processor(proc)

    def release_deco(self) -> None:
        if self._deco_ctx is not None:
            self._deco_ctx.clear()
            self._deco_ctx = None
        for blk in self.model.transformer_blocks:
            blk.attn.set_processor(None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def forward(self, **kw: Any) -> Any:
        if self._offloaded:
            self.reload_from_pinned_cpu()
        return self.model(return_dict=False, **kw)

    def generate_window(self, **kwargs: Any) -> dict[str, Any]:
        """High-level single-window entrypoint used by `rh-infinite serve --engine h3 --gpus 1`."""
        if self._attached_twopass is None:
            from .two_pass import H3TwoPassEngine

            self._attached_twopass = H3TwoPassEngine(
                model_root=self.model_root,
                device=self.device_idx,
                dit_engine=self,
            )
        return self._attached_twopass.render_window(**kwargs)

    render_window = generate_window

    def close(self) -> None:
        if self._attached_twopass is not None:
            self._attached_twopass._owns_dit = False
            self._attached_twopass.close()
            self._attached_twopass = None
        self.release_deco()
        self._pinned_weights = None
        self.scratch.close()


def _qwen_apply_rope(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x * c + torch.cat((-x[..., _QWEN_HD // 2 :], x[..., : _QWEN_HD // 2]), dim=-1) * s


class SingleGPUQwenTextEncoder:
    """Layer-streamed 50-layer BF16 Qwen3-VL encoder on 1 GPU (`~2.5 GiB` peak VRAM, zero extra weights).

    Streams `model.language_model.layers.0..49` one layer at a time from `H3_MODEL_DIR/text_encoder`
    directly onto `cuda:0` in BF16, supporting `0-Ref`, `1-Ref`, and full `9+3` multimodal prefixes
    while keeping peak VRAM strictly `< 3 GiB`.
    """

    def __init__(
        self,
        model_root: str | Path | None = None,
        *,
        device: int = 0,
        cache_max: int = 32,
    ) -> None:
        self.model_root = Path(model_root) if model_root is not None else resolve_model_root()
        self.te_dir = self.model_root / "text_encoder"
        self.device_idx = int(device)
        self.device = torch.device(f"cuda:{self.device_idx}" if torch.cuda.is_available() else "cpu")
        self._cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._cache_max = int(cache_max)

        self._tok: Any = None
        self._processor: Any = None
        self._enc_step: Any = None
        self._wmap: dict[str, str] | None = None
        self._cfg: dict[str, Any] | None = None
        self._theta: float = 1000000.0
        self._embed_cpu: torch.Tensor | None = None

    def _ensure_meta(self) -> None:
        if self._tok is not None:
            return
        from safetensors import safe_open
        from transformers import AutoProcessor, AutoTokenizer

        cfg_raw = json.loads((self.te_dir / "config.json").read_text(encoding="utf-8"))
        self._cfg = cfg_raw.get("text_config", cfg_raw)
        rs = self._cfg.get("rope_scaling") or self._cfg.get("rope_parameters") or {}
        self._theta = float(rs.get("rope_theta", self._cfg.get("rope_theta", 1000000.0)))

        idx_p = self.te_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            self._wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        else:
            self._wmap = {}

        self._tok = AutoTokenizer.from_pretrained(self.te_dir, local_files_only=True)
        self._processor = AutoProcessor.from_pretrained(self.te_dir, local_files_only=True)
        emb_key = "model.language_model.embed_tokens.weight"
        shard = self._wmap.get(emb_key, "model.safetensors")
        with safe_open(str(self.te_dir / shard), framework="pt", device="cpu") as f:
            self._embed_cpu = f.get_tensor(emb_key).contiguous()

    def _get_enc_step(self) -> Any:
        if self._enc_step is None:
            from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

            self._enc_step = MiniMaxH3Ref2VATextEncoderStep()
        return self._enc_step

    def _run_vision_tower_once(
        self, vis_in: dict[str, Any]
    ) -> tuple[list[tuple[torch.Tensor, list[torch.Tensor], int, int]], list[tuple[torch.Tensor, list[torch.Tensor], int, int]]]:
        from safetensors import safe_open
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        assert self._wmap is not None
        cfg = Qwen3VLConfig.from_pretrained(self.te_dir, local_files_only=True)
        vis_cfg = cfg.vision_config
        vis_cfg._attn_implementation = "sdpa"
        merge_size = int(getattr(vis_cfg, "spatial_merge_size", 2))

        shards = sorted({self._wmap[k] for k in self._wmap if k.startswith("model.visual.")}) or ["model.safetensors"]
        state: dict[str, torch.Tensor] = {}
        for sh in shards:
            with safe_open(str(self.te_dir / sh), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        state[k[len("model.visual.") :]] = f.get_tensor(k)

        vis_model = Qwen3VLVisionModel._from_config(vis_cfg)
        vis_model.load_state_dict(state, strict=False, assign=True)
        del state
        vis_model = vis_model.to(device=self.device, dtype=torch.bfloat16).eval()

        img_chunks: list[tuple[torch.Tensor, list[torch.Tensor], int, int]] = []
        vid_chunks: list[tuple[torch.Tensor, list[torch.Tensor], int, int]] = []
        try:
            if "pixel_values" in vis_in:
                pv = vis_in["pixel_values"].to(device=self.device, dtype=torch.bfloat16)
                gthw = vis_in["image_grid_thw"].to(device=self.device)
                out = vis_model(pv, grid_thw=gthw)
                emb_all = out.pooler_output.detach().cpu().contiguous()
                ds_all = [t.detach().cpu().contiguous() for t in (out.deepstack_features or [])]
                cur = 0
                for g in gthw.cpu().tolist():
                    gh, gw = int(g[1]) // merge_size, int(g[2]) // merge_size
                    n_tok = int(g[0]) * gh * gw
                    img_chunks.append((emb_all[cur : cur + n_tok], [d[cur : cur + n_tok] for d in ds_all], gh, gw))
                    cur += n_tok
            if "pixel_values_videos" in vis_in:
                pv = vis_in["pixel_values_videos"].to(device=self.device, dtype=torch.bfloat16)
                gthw = vis_in["video_grid_thw"].to(device=self.device)
                out = vis_model(pv, grid_thw=gthw)
                emb_all = out.pooler_output.detach().cpu().contiguous()
                ds_all = [t.detach().cpu().contiguous() for t in (out.deepstack_features or [])]
                cur = 0
                for g in gthw.cpu().tolist():
                    gt, gh, gw = int(g[0]), int(g[1]) // merge_size, int(g[2]) // merge_size
                    n_blk = gh * gw
                    for _ in range(gt):
                        vid_chunks.append((emb_all[cur : cur + n_blk], [d[cur : cur + n_blk] for d in ds_all], gh, gw))
                        cur += n_blk
        finally:
            del vis_model
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return img_chunks, vid_chunks

    def _build_mrope(
        self, seq_len: int, mm_blocks: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor]] | None]:
        assert self._cfg is not None
        p3 = torch.empty((3, seq_len), dtype=torch.long)
        blocks = sorted(mm_blocks, key=lambda b: int(b["row"]))
        img_mask = torch.zeros(seq_len, dtype=torch.bool)
        emb_parts: list[torch.Tensor] = []
        ds_parts: list[list[torch.Tensor]] = [[], [], []]
        cum_delta = 0
        cursor = 0
        for b in blocks:
            a = int(b["row"])
            gt, gh, gw = int(b.get("gt", 1)), int(b["gh"]), int(b["gw"])
            n = int(b["emb"].shape[0])
            if a > cursor:
                vals = torch.arange(cursor, a) + cum_delta
                p3[:, cursor:a] = vals.unsqueeze(0)
            base = a + cum_delta
            idx = torch.arange(n)
            p3[0, a : a + n] = base + idx // (gh * gw)
            p3[1, a : a + n] = base + (idx // gw) % gh
            p3[2, a : a + n] = base + idx % gw
            img_mask[a : a + n] = True
            emb_parts.append(b["emb"].to(torch.bfloat16))
            for li, d_t in enumerate((b.get("ds") or [])[:3]):
                ds_parts[li].append(d_t.to(torch.bfloat16))
            cum_delta += max(gt, gh, gw) - n
            cursor = a + n
        if cursor < seq_len:
            vals = torch.arange(cursor, seq_len) + cum_delta
            p3[:, cursor:seq_len] = vals.unsqueeze(0)

        rs = self._cfg.get("rope_scaling") or self._cfg.get("rope_parameters") or {}
        sec = rs.get("mrope_section", [24, 20, 20])
        inv = 1.0 / (self._theta ** (torch.arange(0, _QWEN_HD, 2, dtype=torch.float32) / _QWEN_HD))
        fr = p3[..., None].float() * inv
        f = fr[0].clone()
        for dim_i, off in ((1, 1), (2, 2)):
            sl = slice(off, sec[dim_i] * 3, 3)
            f[:, sl] = fr[dim_i][:, sl]
        em = torch.cat([f, f], dim=-1)
        cos = em.cos().to(device=self.device, dtype=torch.bfloat16)[:, None, :]
        sin = em.sin().to(device=self.device, dtype=torch.bfloat16)[:, None, :]

        loc = torch.nonzero(img_mask).flatten()
        add_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        if len(loc) > 0 and emb_parts:
            ds_all = [torch.cat(parts, dim=0) for parts in ds_parts if parts]
            if ds_all:
                add_cpu = {li: (loc, ds_all[li]) for li in range(len(ds_all))}
        return cos, sin, loc, emb_parts, add_cpu

    @torch.inference_mode()
    def encode(
        self,
        prompt: str,
        *,
        ref_images: list[Image.Image | str | Path] | None = None,
        ref_videos: list[tuple[np.ndarray, bool]] | None = None,
        has_audio_refs: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Encode `(prompt, ref_images, ref_videos, has_audio_refs)` -> `(prompt_embeds [1, L, 5120] bf16 CPU, text_tags [L] int64 CPU, seconds)`."""
        t0 = time.perf_counter()
        self._ensure_meta()
        assert self._tok is not None and self._processor is not None and self._embed_cpu is not None and self._wmap is not None

        p_clean = prompt.strip()
        ref_key_parts = []
        pil_imgs: list[Image.Image] = []
        for item in ref_images or []:
            if isinstance(item, Image.Image):
                rgb_im = item.convert("RGB")
                pil_imgs.append(rgb_im)
                ref_key_parts.append(f"pil:{rgb_im.size}:{hash(rgb_im.tobytes()[:4096])}")
            else:
                p = Path(item)
                st = p.stat()
                ref_key_parts.append(f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}")
                pil_imgs.append(Image.open(p).convert("RGB"))
        vid_items: list[tuple[np.ndarray, bool]] = []
        for frames_arr, has_aud in ref_videos or []:
            arr = np.asarray(frames_arr, dtype=np.uint8)
            vid_items.append((arr, bool(has_aud)))
            ref_key_parts.append(f"vid:{arr.shape}:{bool(has_aud)}:{hash(arr[0].tobytes()[:4096])}")

        ckey = json.dumps({"p": p_clean, "refs": ref_key_parts, "na": int(has_audio_refs)}, sort_keys=True)
        cached = self._cache.get(ckey)
        if cached is not None:
            self._cache.move_to_end(ckey)
            return cached[0], cached[1], round(time.perf_counter() - t0, 4)

        mm_blocks: list[dict[str, Any]] = []
        if not pil_imgs and not vid_items and int(has_audio_refs) <= 0:
            ids = self._tok(p_clean, add_special_tokens=False)["input_ids"]
            if not ids:
                ids = self._tok("A cinematic scene.", add_special_tokens=False)["input_ids"]
            tags = torch.ones(len(ids), dtype=torch.long)
        else:
            enc_step = self._get_enc_step()
            norm_refs: list[Any] = [SimpleNamespace(kind="image", has_audio=False, image=im) for im in pil_imgs]
            for frames_arr, has_aud in vid_items:
                norm_refs.append(
                    SimpleNamespace(kind="video", has_audio=bool(has_aud), frames=frames_arr, fps=24.0, audio=None)
                )
            for _ in range(int(has_audio_refs)):
                norm_refs.append(SimpleNamespace(kind="audio", has_audio=True, audio=None))
            vis_in, img_cnts, vid_cnts, vid_ts = enc_step._gather_vision_features(self._processor, norm_refs, 24.0)
            ids, tags_l = enc_step._build_presentation(self._tok, p_clean, norm_refs, img_cnts, vid_cnts, vid_ts)
            tags = torch.tensor(tags_l, dtype=torch.long)
            if "pixel_values" in vis_in or "pixel_values_videos" in vis_in:
                img_chunks, vid_chunks = self._run_vision_tower_once(vis_in)
                img_pad_id = int(self._tok.convert_tokens_to_ids("<|image_pad|>"))
                vid_pad_id = int(self._tok.convert_tokens_to_ids("<|video_pad|>"))
                img_it = iter(img_chunks)
                vid_it = iter(vid_chunks)
                for key, grp in itertools.groupby(enumerate(ids), key=lambda x: x[1]):
                    if key not in (img_pad_id, vid_pad_id):
                        continue
                    grp_l = list(grp)
                    emb_c, ds_c, gh, gw = next(img_it) if key == img_pad_id else next(vid_it)
                    mm_blocks.append({"row": grp_l[0][0], "emb": emb_c, "ds": ds_c, "gt": 1, "gh": gh, "gw": gw})

        seq_len = len(ids)
        cos, sin, loc, emb_parts, add_cpu = self._build_mrope(seq_len, mm_blocks)

        ids_t = torch.tensor(ids, dtype=torch.long)
        x = self._embed_cpu.index_select(0, ids_t).to(device=self.device, dtype=torch.bfloat16)
        if len(loc) > 0 and emb_parts:
            x.index_copy_(0, loc.to(self.device), torch.cat(emb_parts, dim=0).to(self.device))

        from safetensors import safe_open

        open_shards: dict[str, Any] = {}
        try:
            def _get(key: str) -> torch.Tensor:
                sh = self._wmap.get(key, "model.safetensors")  # type: ignore[union-attr]
                if sh not in open_shards:
                    open_shards[sh] = safe_open(str(self.te_dir / sh), framework="pt", device="cpu")
                return open_shards[sh].get_tensor(key).to(device=self.device, dtype=torch.bfloat16, non_blocking=True)

            for layer_i in range(_QWEN_NL):
                pfx = f"model.language_model.layers.{layer_i}."
                n1 = _get(pfx + "input_layernorm.weight")
                h = F.rms_norm(x, (_QWEN_H,), n1, _QWEN_EPS)
                q = F.linear(h, _get(pfx + "self_attn.q_proj.weight")).reshape(seq_len, _QWEN_QH, _QWEN_HD)
                k = F.linear(h, _get(pfx + "self_attn.k_proj.weight")).reshape(seq_len, _QWEN_KVH, _QWEN_HD)
                v = F.linear(h, _get(pfx + "self_attn.v_proj.weight")).reshape(seq_len, _QWEN_KVH, _QWEN_HD)
                q = _qwen_apply_rope(F.rms_norm(q, (_QWEN_HD,), _get(pfx + "self_attn.q_norm.weight"), _QWEN_EPS), cos, sin)
                k = _qwen_apply_rope(F.rms_norm(k, (_QWEN_HD,), _get(pfx + "self_attn.k_norm.weight"), _QWEN_EPS), cos, sin)
                attn_out = F.scaled_dot_product_attention(
                    q.permute(1, 0, 2)[None],
                    k.permute(1, 0, 2)[None],
                    v.permute(1, 0, 2)[None],
                    is_causal=True,
                    enable_gqa=True,
                )
                o = F.linear(attn_out[0].permute(1, 0, 2).reshape(seq_len, _QWEN_QH * _QWEN_HD), _get(pfx + "self_attn.o_proj.weight"))
                x = x + o
                del n1, h, q, k, v, attn_out, o

                n2 = _get(pfx + "post_attention_layernorm.weight")
                h2 = F.rms_norm(x, (_QWEN_H,), n2, _QWEN_EPS)
                gate = F.linear(h2, _get(pfx + "mlp.gate_proj.weight"))
                up = F.linear(h2, _get(pfx + "mlp.up_proj.weight"))
                down = F.linear(F.silu(gate) * up, _get(pfx + "mlp.down_proj.weight"))
                x = x + down
                del n2, h2, gate, up, down

                if add_cpu is not None and layer_i in add_cpu:
                    kd_c, feat_c = add_cpu[layer_i]
                    x = x.index_add(0, kd_c.to(self.device), feat_c.to(self.device))
        finally:
            open_shards.clear()

        emb_cpu = x[None].detach().cpu().contiguous()
        del x, cos, sin
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self._cache[ckey] = (emb_cpu, tags)
        while len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return emb_cpu, tags, round(time.perf_counter() - t0, 3)

    def close(self) -> None:
        self._cache.clear()
        self._embed_cpu = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


__all__ = [
    "CudaNVFP4Linear",
    "CurveBlockAdaln",
    "CurveHeadNormOut",
    "SharedScratch",
    "SingleGPUFP8VAE",
    "SingleGPUHybridExp4c",
    "SingleGPUQwenTextEncoder",
    "SwitchableAttnProcessor",
]
