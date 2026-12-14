"""Universal Single-File NVFP4-RHT16 Checkpoint Format, Exporter & 4/8-GPU Resident Loader (`fp4_checkpoint.py`).

Packs the entire RH-H3 Infinite DiT (Curve-AdaLN, norms, RoPE, patch projections, FP32 LoRA-merged
`token_refiner`, embedded `transformer/config.json`, and 50 layers of topology-agnostic NVFP4-RHT16
linear weights with `exp4c_g080` LoRA already merged in FP32) into ONE `.safetensors` file:

    rh_h3_infinite_exp4c_g080_nvfp4.safetensors

Layout contract (exact match with `kernels/nvfp4_linear/nvfp4_engine.cu:138`):
  - `blocks.{li}.{wqkv,wup,wo,wdown}.q`  : `uint8  [N, K // 2]`
  - `blocks.{li}.{wqkv,wup,wo,wdown}.sf` : `uint8  [N // 128, K // 64, 512]` (SWIZZLE_32_4_4 tiles)
  - `blocks.{li}.{wqkv,wup,wo,wdown}.sg` : `float32 [1]` (`s_glob`)
  - Row ordering:
      * `wqkv` (`[21504, 5376]`): `[Q (7168), K (7168), V (7168)]` (`num_chunks=3`)
      * `wup`  (`[28672, 5376]`): `[val (14336), gate (14336)]`    (`num_chunks=2`, diffusers order)
      * `wo`   (`[5376,  7168]`): full output projection
      * `wdown`(`[5376, 14336]`): full FFN down projection

All H3 dimensions (`5376 = 42*128 = 84*64`, `7168 = 56*128 = 112*64`, `14336 = 112*128 = 224*64`)
divide `128` (rows) and `64` (cols) evenly across `tp_size in {1, 2, 4, 8}`, enabling zero online
quantization and zero INT8c / LoRA dependencies across 1-GPU, 4-GPU (`TP4xCP1`), and 8-GPU (`TP4xCP2`).
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open

from rh_infinite.common.kernel_loader import (
    DEFAULT_H3_NVFP4_FILENAME,
    resolve_h3_nvfp4_path,
    resolve_kernel_lib,
)

H3_SINGLE_FP4_FORMAT: str = "rh_h3_infinite_nvfp4_rht16_v1"
H3_NUM_LAYERS: int = 50
H3_HIDDEN_SIZE: int = 5376
H3_INNER_DIM: int = 7168
H3_FFN_DIM: int = 14336
H3_DEFAULT_RELEASE_ID: str = "h3-768p-realtime-v1-exp4c-g080"

NVFP4_TILE_N: int = 128
NVFP4_TILE_K: int = 64
NVFP4_TILE_SF_BYTES: int = 512

_DEFAULT_INT8C_FILENAMES: tuple[str, ...] = (
    "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8_r.safetensors",
    "minimax_h3_hybrid_ref2va_int8_r.safetensors",
)

_NON_BLOCK_COPY_KEYS: tuple[str, ...] = (
    "adaln_t_table",
    "rope.inv_freq",
    "video_patch_proj.weight",
    "video_patch_proj.bias",
    "audio_patch_proj.weight",
    "audio_patch_proj.bias",
    "condition_proj.weight",
    "condition_proj.bias",
    "final_layer.norm.weight",
    "final_layer.adaln_proj.linear.weight",
    "final_layer.adaln_proj.linear.bias",
    "final_layer.video_out.weight",
    "final_layer.video_out.bias",
    "final_layer.audio_out.weight",
    "final_layer.audio_out.bias",
    "token_refiner.final_norm.weight",
)

_QUANT_LIB: ctypes.CDLL | None = None


def _get_quant_lib() -> ctypes.CDLL:
    """Lazy-load `libnvfp4_engine.so` for `nvfp4_quantize_rht16` during export."""
    global _QUANT_LIB
    if _QUANT_LIB is not None:
        return _QUANT_LIB
    lib = ctypes.CDLL(str(resolve_kernel_lib("libnvfp4_engine.so")))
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
    lib.nvfp4_quantize_rht16.restype = ctypes.c_int
    _QUANT_LIB = lib
    return lib


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_h3_fp4_metadata(path: str | Path) -> dict[str, str]:
    """Read the safetensors header metadata dictionary from a single-file FP4 checkpoint (CPU-only)."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    return {str(k): str(v) for k, v in meta.items()}


def is_h3_single_fp4(path: str | Path | None) -> bool:
    """Return True iff `path` is an existing RH-H3 Infinite single-file NVFP4-RHT16 safetensors file."""
    if path is None or not str(path).strip():
        return False
    try:
        p = Path(path).expanduser()
        if p.is_dir():
            cand = p / DEFAULT_H3_NVFP4_FILENAME
            if cand.is_file():
                p = cand
        if not p.is_file() or p.suffix.lower() != ".safetensors":
            return False
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        return meta.get("format") == H3_SINGLE_FP4_FORMAT
    except Exception:
        return False


def resolve_h3_single_fp4_file(fp4_path: str | Path | None = None) -> Path | None:
    """Resolve a validated single-file H3 NVFP4 checkpoint path.

    - If `fp4_path` is explicitly provided, validates that it exists and matches `H3_SINGLE_FP4_FORMAT`
      (raising `FileNotFoundError` / `ValueError` otherwise).
    - If `fp4_path` is None, checks `resolve_h3_nvfp4_path()` (`H3_NVFP4_PATH` -> `<repo>/models/...`)
      and returns the `Path` iff it exists and matches `H3_SINGLE_FP4_FORMAT`; otherwise returns `None`
      so legacy INT8c+LoRA fallback continues to work when single-file FP4 is not configured.
    """
    if fp4_path is not None and str(fp4_path).strip():
        cand = resolve_h3_nvfp4_path(fp4_path)
        if not cand.is_file():
            raise FileNotFoundError(f"Explicit H3 single-file NVFP4 checkpoint not found: {cand}")
        if not is_h3_single_fp4(cand):
            raise ValueError(
                f"File '{cand}' is not a valid H3 single-file NVFP4 checkpoint "
                f"(expected safetensors metadata format={H3_SINGLE_FP4_FORMAT!r})."
            )
        return cand

    cand = resolve_h3_nvfp4_path(None)
    if is_h3_single_fp4(cand):
        return cand
    return None


def _as_sf_3d(sf: torch.Tensor, n_rows: int, k_cols: int) -> torch.Tensor:
    if n_rows % NVFP4_TILE_N != 0:
        raise ValueError(f"N={n_rows} must be a multiple of {NVFP4_TILE_N}")
    if k_cols % NVFP4_TILE_K != 0:
        raise ValueError(f"K={k_cols} must be a multiple of {NVFP4_TILE_K}")
    if sf.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 scale factors `sf`, got {sf.dtype}")
    expected_shape = (n_rows // NVFP4_TILE_N, k_cols // NVFP4_TILE_K, NVFP4_TILE_SF_BYTES)
    expected_numel = expected_shape[0] * expected_shape[1] * expected_shape[2]
    if sf.ndim == 3 and tuple(sf.shape) == expected_shape:
        return sf
    if sf.numel() == expected_numel:
        return sf.reshape(expected_shape)
    raise ValueError(f"Unexpected `sf` shape {tuple(sf.shape)} for N={n_rows}, K={k_cols} (expected {expected_shape})")


def slice_nvfp4_gather(
    q: torch.Tensor,
    sf: torch.Tensor,
    sg: torch.Tensor,
    *,
    tp_rank: int,
    tp_size: int,
    num_chunks: int = 1,
    flatten_sf: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice a column-parallel / gather NVFP4-RHT16 weight `(q, sf, sg)` along output rows `N`.

    Pure PyTorch (CPU- & CUDA-compatible) slicing over exact `128`-row SWIZZLE_32_4_4 tiles:
      - `num_chunks=1`: plain row-contiguous sharding (`[N // tp_size, K // 2]`)
      - `num_chunks=2`: paired-chunk sharding for `wup = [val, gate]` (`[val_t, gate_t]`)
      - `num_chunks=3`: triple-chunk sharding for `wqkv = [Q, K, V]` (`[Q_t, K_t, V_t]`)

    Args:
        q: `uint8` packed FP4x2 tensor of shape `[N, K // 2]`.
        sf: `uint8` SWIZZLE_32_4_4 scale tensor of shape `[N // 128, K // 64, 512]` (or flat `[N * (K // 16)]`).
        sg: `float32` global scale tensor of shape `[1]`.
        tp_rank: Target TP rank in `[0, tp_size)`.
        tp_size: Total TP shards (e.g. `1, 2, 4, 8`).
        num_chunks: Number of fused output projections (`3` for `wqkv`, `2` for `wup`, `1` for plain).
        flatten_sf: If True, return `sf` flattened to 1D `[N_sh * (K // 16)]`; otherwise `[N_sh // 128, K // 64, 512]`.

    Returns:
        `(q_shard, sf_shard, sg_out)` contiguous tensors preserving exact mathematical equivalence.
    """
    if q.ndim != 2 or q.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 2D tensor `q` [N, K//2], got shape={tuple(q.shape)}, dtype={q.dtype}")
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}")
    if num_chunks < 1:
        raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")

    n_rows = int(q.shape[0])
    k_cols = int(q.shape[1]) * 2
    sf_3d = _as_sf_3d(sf, n_rows, k_cols)
    n_tiles = n_rows // NVFP4_TILE_N

    if n_tiles % (num_chunks * tp_size) != 0:
        raise ValueError(
            f"Row tiles N//128={n_tiles} not divisible by num_chunks*tp_size={num_chunks * tp_size} "
            f"(N={n_rows}, num_chunks={num_chunks}, tp_size={tp_size})"
        )

    sg_out = sg.reshape(1).to(torch.float32).contiguous()
    if tp_size == 1:
        q_out = q.contiguous()
        sf_out = sf_3d.reshape(-1).contiguous() if flatten_sf else sf_3d.contiguous()
        return q_out, sf_out, sg_out

    chunk_tiles = n_tiles // num_chunks
    shard_tiles = chunk_tiles // tp_size
    chunk_rows = chunk_tiles * NVFP4_TILE_N
    shard_rows = shard_tiles * NVFP4_TILE_N

    if num_chunks == 1:
        r0 = tp_rank * shard_rows
        t0 = tp_rank * shard_tiles
        q_out = q[r0 : r0 + shard_rows].contiguous()
        sf_slice = sf_3d[t0 : t0 + shard_tiles].contiguous()
    else:
        q_parts = [
            q[c * chunk_rows + tp_rank * shard_rows : c * chunk_rows + (tp_rank + 1) * shard_rows]
            for c in range(num_chunks)
        ]
        sf_parts = [
            sf_3d[c * chunk_tiles + tp_rank * shard_tiles : c * chunk_tiles + (tp_rank + 1) * shard_tiles]
            for c in range(num_chunks)
        ]
        q_out = torch.cat(q_parts, dim=0).contiguous()
        sf_slice = torch.cat(sf_parts, dim=0).contiguous()

    sf_out = sf_slice.reshape(-1).contiguous() if flatten_sf else sf_slice
    return q_out, sf_out, sg_out


def slice_nvfp4_row(
    q: torch.Tensor,
    sf: torch.Tensor,
    sg: torch.Tensor,
    *,
    tp_rank: int,
    tp_size: int,
    flatten_sf: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice a row-parallel NVFP4-RHT16 weight `(q, sf, sg)` (`wo`, `wdown`) along input dim `K`.

    Pure PyTorch (CPU- & CUDA-compatible) slicing over exact `64`-column SWIZZLE_32_4_4 tiles:
      - `q`: slices `[N, K // 2]` -> `[N, (K // tp_size) // 2]`
      - `sf`: slices `[N // 128, K // 64, 512]` -> `[N // 128, (K // 64) // tp_size, 512]`
      - `sg`: preserved unchanged (`float32 [1]`) so dequantized elements are bit-identical!
    """
    if q.ndim != 2 or q.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 2D tensor `q` [N, K//2], got shape={tuple(q.shape)}, dtype={q.dtype}")
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}")

    n_rows = int(q.shape[0])
    k_cols = int(q.shape[1]) * 2
    sf_3d = _as_sf_3d(sf, n_rows, k_cols)
    k_tiles = k_cols // NVFP4_TILE_K

    if k_tiles % tp_size != 0:
        raise ValueError(f"K tiles K//64={k_tiles} not divisible by tp_size={tp_size} (K={k_cols})")

    sg_out = sg.reshape(1).to(torch.float32).contiguous()
    if tp_size == 1:
        q_out = q.contiguous()
        sf_out = sf_3d.reshape(-1).contiguous() if flatten_sf else sf_3d.contiguous()
        return q_out, sf_out, sg_out

    shard_ktiles = k_tiles // tp_size
    shard_k_bytes = shard_ktiles * (NVFP4_TILE_K // 2)  # 32 packed FP4x2 bytes per 64-col tile
    k0 = tp_rank * shard_ktiles
    b0 = tp_rank * shard_k_bytes

    q_out = q[:, b0 : b0 + shard_k_bytes].contiguous()
    sf_slice = sf_3d[:, k0 : k0 + shard_ktiles, :].contiguous()
    sf_out = sf_slice.reshape(-1).contiguous() if flatten_sf else sf_slice
    return q_out, sf_out, sg_out


def _resolve_int8c_source(int8c_path: str | Path) -> Path:
    p = Path(int8c_path).expanduser().resolve()
    if p.is_file():
        return p
    if p.is_dir():
        for name in _DEFAULT_INT8C_FILENAMES:
            cand = p / name
            if cand.is_file():
                return cand
        matches = sorted(p.glob("*hybrid*int8*.safetensors")) or sorted(p.glob("*.safetensors"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"H3 INT8c source checkpoint not found at {p}")


def _resolve_lora_source(lora_dir: str | Path) -> tuple[Path, Path | None]:
    p = Path(lora_dir).expanduser().resolve()
    if p.is_file():
        man = p.parent / "manifest.json"
        return p, man if man.is_file() else None
    if p.is_dir():
        ad = p / "adapter.safetensors"
        if ad.is_file():
            man = p / "manifest.json"
            return ad, man if man.is_file() else None
        matches = sorted(p.glob("*.safetensors"))
        if matches:
            man = p / "manifest.json"
            return matches[0], man if man.is_file() else None
    raise FileNotFoundError(f"H3 LoRA adapter source not found at {p}")


def _resolve_transformer_config(model_root: str | Path) -> Path:
    p = Path(model_root).expanduser().resolve()
    if p.is_file():
        return p
    for cand in (p / "transformer" / "config.json", p / "config.json"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"MiniMax-H3 transformer config.json not found under {p}")


def _quantize_bf16_to_nvfp4_cpu(
    w_bf16: torch.Tensor,
    *,
    device: int,
    do_rht: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a BF16 `[N, K]` CUDA tensor on `cuda:{device}` and return CPU `(q, sf_3d, sg)`."""
    lib = _get_quant_lib()
    n_rows, k_cols = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if n_rows % NVFP4_TILE_N != 0 or k_cols % NVFP4_TILE_K != 0:
        raise ValueError(f"Weight shape ({n_rows}, {k_cols}) not aligned to ({NVFP4_TILE_N}, {NVFP4_TILE_K})")
    with torch.cuda.device(device):
        w_c = w_bf16.to(device=device, dtype=torch.bfloat16).contiguous()
        q = torch.empty((n_rows, k_cols // 2), dtype=torch.uint8, device=device)
        sf = torch.empty((n_rows // NVFP4_TILE_N, k_cols // NVFP4_TILE_K, NVFP4_TILE_SF_BYTES), dtype=torch.uint8, device=device)
        amax = torch.empty((1,), dtype=torch.float32, device=device)
        sg = torch.empty((1,), dtype=torch.float32, device=device)
        stream = torch.cuda.current_stream(device).cuda_stream
        rc = lib.nvfp4_quantize_rht16(
            int(device),
            w_c.data_ptr(),
            q.data_ptr(),
            sf.data_ptr(),
            amax.data_ptr(),
            sg.data_ptr(),
            n_rows,
            k_cols,
            n_rows,
            int(bool(do_rht)),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"nvfp4_quantize_rht16 failed with rc={rc} for shape=({n_rows}, {k_cols})")
        torch.cuda.synchronize(device)
        q_cpu = q.cpu().contiguous()
        sf_cpu = sf.cpu().contiguous()
        sg_cpu = sg.cpu().contiguous()
    del w_c, q, sf, amax, sg
    return q_cpu, sf_cpu, sg_cpu


@torch.inference_mode()
def export_h3_single_fp4(
    int8c_path: str | Path,
    lora_dir: str | Path,
    model_root: str | Path,
    output_path: str | Path,
    *,
    device: int = 0,
    do_rht: bool = True,
    verify_lora_sha: bool = True,
) -> dict[str, Any]:
    """Export the universal single-file RH-H3 Infinite NVFP4-RHT16 checkpoint + `.sha256`.

    Unrotates the ConvRot-256 INT8c base weights in FP32, merges the SHA-256-verified release LoRA
    (`exp4c_g080`) in FP32 (including all `token_refiner` weights), quantizes all 50 transformer
    blocks via native SM120 `nvfp4_quantize_rht16(do_rht=True)`, embeds `transformer/config.json`
    in safetensors header metadata, and writes one self-contained `.safetensors` file usable across
    1-GPU, 4-GPU (`TP4xCP1`), and 8-GPU (`TP4xCP2`) with zero online quantization.
    """
    import safetensors.torch as st

    from .dit.h3_int8_convrot import regular_hadamard_cpu

    if not torch.cuda.is_available():
        raise RuntimeError("export_h3_single_fp4 requires an SM120 CUDA GPU for nvfp4_quantize_rht16.")

    t0 = time.perf_counter()
    dev_idx = int(device)
    dev = torch.device(f"cuda:{dev_idx}")

    int8c_file = _resolve_int8c_source(int8c_path)
    lora_file, manifest_file = _resolve_lora_source(lora_dir)
    config_file = _resolve_transformer_config(model_root)
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file else {}
    actual_lora_sha = _sha256_file(lora_file)
    if verify_lora_sha and manifest.get("sha256") and actual_lora_sha != manifest["sha256"]:
        raise RuntimeError(f"LoRA SHA-256 mismatch: {actual_lora_sha} != {manifest['sha256']}")
    lora_scale = float(manifest.get("alpha", 128)) / float(manifest.get("rank", 128))
    release_id = str(manifest.get("release_id") or H3_DEFAULT_RELEASE_ID)
    config_json_str = json.dumps(json.loads(config_file.read_text(encoding="utf-8")), separators=(",", ":"))

    print(
        f"[H3-FP4-Export] Exporting single-file NVFP4-RHT16 checkpoint on cuda:{dev_idx}\n"
        f"  int8c      = {int8c_file}\n"
        f"  lora       = {lora_file} (scale={lora_scale}, sha256={actual_lora_sha[:16]}...)\n"
        f"  config     = {config_file}\n"
        f"  output     = {out_path}",
        flush=True,
    )

    lora_sd: dict[str, torch.Tensor] = st.load_file(str(lora_file), device="cpu")
    all_lora_modules = {
        k.removesuffix(".lora_A.default.weight")
        for k in lora_sd
        if k.endswith(".lora_A.default.weight")
    }
    used_lora_modules: set[str] = set()

    h256 = regular_hadamard_cpu(256).to(device=dev, dtype=torch.float32).contiguous()
    tensors: dict[str, torch.Tensor] = {}

    def _merge_lora_gpu(
        w_fp32: torch.Tensor,
        mod_key: str,
        sd: dict[str, torch.Tensor],
        row_slice: slice | None = None,
    ) -> None:
        ak = f"{mod_key}.lora_A.default.weight"
        bk = f"{mod_key}.lora_B.default.weight"
        if ak not in sd:
            raise KeyError(f"Expected LoRA key missing from {lora_file}: {ak}")
        a_t = sd[ak].to(device=dev, dtype=torch.float32)
        b_t = sd[bk].to(device=dev, dtype=torch.float32)
        if row_slice is None:
            w_fp32.addmm_(b_t, a_t, alpha=lora_scale)
        else:
            w_fp32[row_slice].addmm_(b_t, a_t, alpha=lora_scale)
        used_lora_modules.add(mod_key)
        del a_t, b_t

    with safe_open(str(int8c_file), framework="pt", device="cpu") as f:
        available_keys = set(f.keys())

        # 1. Non-block & Curve-AdaLN tensors (preserving exact dtypes)
        for key in _NON_BLOCK_COPY_KEYS:
            if key not in available_keys:
                raise KeyError(f"Expected non-block key missing from INT8c checkpoint: {key}")
            tensors[key] = f.get_tensor(key).contiguous()

        # 2. Token refiner (2 blocks) with LoRA ALREADY merged in FP32!
        #    Note: `mlp.fc1.weight` is stored in `[gate, val]` order so existing `refiner_state()`
        #    unpacks exact diffusers `[val, gate]` `ff.net.0.proj.weight` bit-for-bit!
        for ri in range(2):
            src_pfx = f"token_refiner.blocks.{ri}."
            lora_pfx = f"token_refiner.refiner_blocks.{ri}."
            for norm_k in ("norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight"):
                tensors[src_pfx + norm_k] = f.get_tensor(src_pfx + norm_k).contiguous()

            w_qkv = f.get_tensor(src_pfx + "attn.qkv_proj.weight").to(device=dev, dtype=torch.float32)
            _merge_lora_gpu(w_qkv, lora_pfx + "attn.to_q", lora_sd, slice(0, H3_INNER_DIM))
            _merge_lora_gpu(w_qkv, lora_pfx + "attn.to_k", lora_sd, slice(H3_INNER_DIM, 2 * H3_INNER_DIM))
            _merge_lora_gpu(w_qkv, lora_pfx + "attn.to_v", lora_sd, slice(2 * H3_INNER_DIM, 3 * H3_INNER_DIM))
            tensors[src_pfx + "attn.qkv_proj.weight"] = w_qkv.to(torch.bfloat16).cpu().contiguous()
            del w_qkv

            w_out = f.get_tensor(src_pfx + "attn.out_proj.weight").to(device=dev, dtype=torch.float32)
            _merge_lora_gpu(w_out, lora_pfx + "attn.to_out.0", lora_sd)
            tensors[src_pfx + "attn.out_proj.weight"] = w_out.to(torch.bfloat16).cpu().contiguous()
            del w_out

            w_fc1_raw = f.get_tensor(src_pfx + "mlp.fc1.weight").to(device=dev, dtype=torch.float32)
            gate, val = w_fc1_raw.chunk(2, dim=0)
            w_up_tr = torch.cat((val, gate), dim=0).contiguous()
            del w_fc1_raw, gate, val
            _merge_lora_gpu(w_up_tr, lora_pfx + "ff.net.0.proj", lora_sd)
            val_m, gate_m = w_up_tr.chunk(2, dim=0)
            tensors[src_pfx + "mlp.fc1.weight"] = torch.cat((gate_m, val_m), dim=0).to(torch.bfloat16).cpu().contiguous()
            del w_up_tr, val_m, gate_m

            w_fc2 = f.get_tensor(src_pfx + "mlp.fc2.weight").to(device=dev, dtype=torch.float32)
            _merge_lora_gpu(w_fc2, lora_pfx + "ff.net.2", lora_sd)
            tensors[src_pfx + "mlp.fc2.weight"] = w_fc2.to(torch.bfloat16).cpu().contiguous()
            del w_fc2

        # 3. 50 Transformer Blocks: unrotate INT8c FP32 -> merge LoRA FP32 -> BF16 -> NVFP4-RHT16
        def _load_unrot_gpu(prefix: str, name: str, h_mat: torch.Tensor) -> torch.Tensor:
            qmeta_key = f"{prefix}{name}.comfy_quant"
            if qmeta_key in available_keys:
                qmeta = json.loads(bytes(f.get_tensor(qmeta_key).tolist()))
                if qmeta != {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}:
                    raise ValueError(f"Unexpected quantization metadata at {qmeta_key}: {qmeta}")
            qi = f.get_tensor(f"{prefix}{name}.weight").to(device=dev, dtype=torch.float32)
            si = f.get_tensor(f"{prefix}{name}.weight_scale").to(device=dev, dtype=torch.float32)
            n_r, k_c = qi.shape
            w_rot = qi * si.view(n_r, 1)
            return (w_rot.view(n_r, k_c // 256, 256) @ h_mat).view(n_r, k_c)

        for li in range(H3_NUM_LAYERS):
            prefix = f"blocks.{li}."
            for small_k in (
                "adaln_proj.linear.weight",
                "adaln_proj.linear.bias",
                "norm1.weight",
                "norm2.weight",
                "attn.q_norm.weight",
                "attn.k_norm.weight",
            ):
                tensors[prefix + small_k] = f.get_tensor(prefix + small_k).contiguous()

            # wqkv: [Q, K, V] = [21504, 5376]
            w_qkv = _load_unrot_gpu(prefix, "attn.qkv_proj", h256)
            _merge_lora_gpu(w_qkv, f"transformer_blocks.{li}.attn.to_q", lora_sd, slice(0, H3_INNER_DIM))
            _merge_lora_gpu(w_qkv, f"transformer_blocks.{li}.attn.to_k", lora_sd, slice(H3_INNER_DIM, 2 * H3_INNER_DIM))
            _merge_lora_gpu(w_qkv, f"transformer_blocks.{li}.attn.to_v", lora_sd, slice(2 * H3_INNER_DIM, 3 * H3_INNER_DIM))
            q_c, sf_c, sg_c = _quantize_bf16_to_nvfp4_cpu(w_qkv, device=dev_idx, do_rht=do_rht)
            tensors[f"{prefix}wqkv.q"] = q_c
            tensors[f"{prefix}wqkv.sf"] = sf_c
            tensors[f"{prefix}wqkv.sg"] = sg_c
            del w_qkv

            # wo: [5376, 7168]
            w_o = _load_unrot_gpu(prefix, "attn.out_proj", h256)
            _merge_lora_gpu(w_o, f"transformer_blocks.{li}.attn.to_out.0", lora_sd)
            q_c, sf_c, sg_c = _quantize_bf16_to_nvfp4_cpu(w_o, device=dev_idx, do_rht=do_rht)
            tensors[f"{prefix}wo.q"] = q_c
            tensors[f"{prefix}wo.sf"] = sf_c
            tensors[f"{prefix}wo.sg"] = sg_c
            del w_o

            # wup: [val, gate] = [28672, 5376] (canonical diffusers order matching 1-GPU and 4/8-GPU!)
            w_fc1 = _load_unrot_gpu(prefix, "mlp.fc1", h256)
            gate, val = w_fc1.chunk(2, dim=0)
            w_up = torch.cat((val, gate), dim=0).contiguous()
            del w_fc1, gate, val
            _merge_lora_gpu(w_up, f"transformer_blocks.{li}.ff.net.0.proj", lora_sd)
            q_c, sf_c, sg_c = _quantize_bf16_to_nvfp4_cpu(w_up, device=dev_idx, do_rht=do_rht)
            tensors[f"{prefix}wup.q"] = q_c
            tensors[f"{prefix}wup.sf"] = sf_c
            tensors[f"{prefix}wup.sg"] = sg_c
            del w_up

            # wdown: [5376, 14336]
            w_dn = _load_unrot_gpu(prefix, "mlp.fc2", h256)
            _merge_lora_gpu(w_dn, f"transformer_blocks.{li}.ff.net.2", lora_sd)
            q_c, sf_c, sg_c = _quantize_bf16_to_nvfp4_cpu(w_dn, device=dev_idx, do_rht=do_rht)
            tensors[f"{prefix}wdown.q"] = q_c
            tensors[f"{prefix}wdown.sf"] = sf_c
            tensors[f"{prefix}wdown.sg"] = sg_c
            del w_dn

            if (li + 1) % 10 == 0:
                print(
                    f"[H3-FP4-Export] Quantized {li + 1}/{H3_NUM_LAYERS} layers ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    if used_lora_modules != all_lora_modules:
        unused = sorted(all_lora_modules - used_lora_modules)
        raise RuntimeError(
            f"LoRA merge mismatch: used {len(used_lora_modules)}/{len(all_lora_modules)} modules; unused={unused[:5]}"
        )

    del lora_sd, h256
    with torch.cuda.device(dev_idx):
        torch.cuda.synchronize(dev_idx)
        torch.cuda.empty_cache()

    metadata = {
        "format": H3_SINGLE_FP4_FORMAT,
        "do_rht": "true" if do_rht else "false",
        "num_layers": str(H3_NUM_LAYERS),
        "hidden_size": str(H3_HIDDEN_SIZE),
        "inner_dim": str(H3_INNER_DIM),
        "ffn_dim": str(H3_FFN_DIM),
        "release_id": release_id,
        "lora_merged": "true",
        "lora_sha256": actual_lora_sha,
        "lora_scale": f"{lora_scale:.6f}",
        "wqkv_order": "q,k,v",
        "wup_order": "val,gate",
        "sf_layout": "swizzle_32_4_4_tile_128x64x512",
        "transformer_config_json": config_json_str,
    }

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    print(f"[H3-FP4-Export] Writing {len(tensors)} tensors to {out_path}...", flush=True)
    st.save_file(tensors, str(tmp_path), metadata=metadata)
    tmp_path.replace(out_path)
    try:
        out_path.chmod(0o644)
    except OSError:
        pass

    del tensors
    gc.collect()
    with torch.cuda.device(dev_idx):
        torch.cuda.empty_cache()

    out_sha = _sha256_file(out_path)
    sha_path = Path(f"{out_path}.sha256")
    sha_path.write_text(f"{out_sha}  {out_path.name}\n", encoding="utf-8")

    size_bytes = out_path.stat().st_size
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[H3-FP4-Export] Done in {elapsed:.2f}s | size={size_bytes / (1024**3):.3f} GiB "
        f"({size_bytes:,} bytes) | sha256={out_sha}",
        flush=True,
    )
    return {
        "output_path": str(out_path),
        "sha256_path": str(sha_path),
        "sha256": out_sha,
        "size_bytes": size_bytes,
        "num_tensors": len(_NON_BLOCK_COPY_KEYS) + 2 * 8 + H3_NUM_LAYERS * 18,
        "release_id": release_id,
        "do_rht": bool(do_rht),
        "seconds": elapsed,
    }


class MergedLoRAAdapterStub:
    """Zero-overhead adapter shim when LoRA weights are already merged into the single-file FP4 checkpoint."""

    def __init__(self, *, release_id: str = H3_DEFAULT_RELEASE_ID, lora_sha256: str = "") -> None:
        self.strength: float = 1.0
        self.release_id: str = release_id
        self.lora_sha256: str = lora_sha256
        self.fused_parts: dict[Any, Any] = {}
        self.merged: bool = True

    def close(self) -> None:
        self.fused_parts.clear()


class H3SingleFP4Resident:
    """Drop-in 4-GPU (`TP4xCP1`) & 8-GPU (`TP4xCP2`) resident H3 DiT loader for single-file NVFP4.

    Replaces `StaticInt8CResident` / `ChainResident` when booting from `H3_NVFP4_PATH`:
      - Reads `transformer_config_json` directly from safetensors metadata (zero `config.json` needed).
      - Builds `CurveEmbedding`, `CurveOutput`, `proj_in/out`, `audio_proj_in/out`, `rope`,
        LoRA-merged `token_refiner`, and `bind_bounded_frontend` across `n_gpus`.
      - Precomputes per-layer Curve-AdaLN tables `store["T", d]` and head table `head_table`,
        and supports dynamic on-the-fly extension for arbitrary unseen timesteps.
      - Places all 50 layers of small norms (`norm1`, `norm2`, `qw`, `kw`) onto all `n_gpus`.
      - Loads ZERO INT8c weights and ZERO LoRA files.
    """

    def __init__(
        self,
        fp4_path: str | Path,
        *,
        n_gpus: int | None = None,
        name: str = "h3-single-fp4",
        native: Any = None,
    ) -> None:
        from .dit.distributed_block import _resolve_n_gpus
        from .dit.native_h3 import Native

        self.name = name
        self.fp4_path = resolve_h3_nvfp4_path(fp4_path)
        if not is_h3_single_fp4(self.fp4_path):
            raise ValueError(
                f"Expected valid single-file H3 NVFP4 checkpoint ({H3_SINGLE_FP4_FORMAT!r}), got: {self.fp4_path}"
            )
        self.n_gpus: int = _resolve_n_gpus(n_gpus)
        self.native = native or Native(n_gpus=self.n_gpus)
        self.store: dict[Any, torch.Tensor] = {}
        self.home: dict[Any, int] = {}
        self.model: Any = None
        self.on_gpu: bool = False
        self.optimized: bool = True
        self.stage: str = "coarse"
        self.metadata: dict[str, str] = {}
        self.curves: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.scalars: list[float] = []
        self.scalar_emb: torch.Tensor | None = None
        self.head_table: torch.Tensor | None = None
        self.tables: dict[str, torch.Tensor] = {}
        self.heads: dict[str, torch.Tensor] = {}
        self.table_banks: dict[str, list[torch.Tensor]] = {}
        self.report: dict[str, Any] = {}

    def _put(self, key: Any, tensor: torch.Tensor, device: int) -> None:
        self.store[key] = tensor
        self.home[key] = device

    def _collect_initial_scalars(
        self,
        extra_sigmas: Sequence[float] | None = None,
        recipe: dict[str, Any] | None = None,
    ) -> list[float]:
        from .dit.live_engine_helpers import (
            AUDIO_SIGMAS,
            VIDEO_SIGMAS,
            f32,
            model_time_f32,
            standard_h3_extra_sigmas,
        )

        sigmas: set[float] = set(VIDEO_SIGMAS[:-1]) | set(AUDIO_SIGMAS[:-1]) | set(standard_h3_extra_sigmas())
        if extra_sigmas is not None:
            sigmas.update(f32(s) for s in extra_sigmas)
        if recipe is not None:
            for st in recipe.get("stages", {}).values():
                sigmas.update(f32(v) for v in st.get("sigmas", {}).get("video", [])[:-1])
                sigmas.update(f32(a) for a in st.get("sigmas", {}).get("audio", [])[:-1])

        values: set[float] = {f32(0.999), f32(1.0)}
        for s in sigmas:
            mt = model_time_f32(s)
            values.add(mt)
            values.add(max(mt, f32(0.999)))
        return sorted(values)

    @torch.inference_mode()
    def _eval_curve_rows_gpu0(self, coords_gpu0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate 50-layer Curve-AdaLN `[50, M, 96768]` BF16 and head `[M, 10752]` BF16 on `cuda:0`."""
        coords_f32 = coords_gpu0.to(device=0, dtype=torch.float32)
        n_rows = int(coords_f32.shape[0])
        table = torch.empty((H3_NUM_LAYERS, n_rows, 96768), dtype=torch.bfloat16, device=0)
        for li in range(H3_NUM_LAYERS):
            w_cpu, b_cpu = self.curves[f"blocks.{li}.adaln_proj.linear"]
            w_g = w_cpu.to(device=0, dtype=torch.float32)
            b_g = b_cpu.to(device=0, dtype=torch.float32)
            table[li].copy_(F.linear(coords_f32, w_g, b_g).to(torch.bfloat16))
            del w_g, b_g
        hw_cpu, hb_cpu = self.curves["final_layer.adaln_proj.linear"]
        head = F.linear(
            coords_f32,
            hw_cpu.to(device=0, dtype=torch.float32),
            hb_cpu.to(device=0, dtype=torch.float32),
        ).to(torch.bfloat16)
        return table, head

    @torch.inference_mode()
    def load(
        self,
        extra_sigmas: Sequence[float] | None = None,
        *,
        recipe: dict[str, Any] | None = None,
    ) -> "H3SingleFP4Resident":
        """Load frontend, Curve-AdaLN tables, and small norms from the single NVFP4 file onto `n_gpus`."""
        from accelerate import init_empty_weights
        from diffusers import MiniMaxH3Transformer3DModel

        from .dit.h3_resident_layout import place_text_frontend
        from .dit.h3_workflow_hot import bind_bounded_frontend
        from .dit.h3_workflow_resident import CurveEmbedding, CurveOutput, refiner_state

        t0 = time.perf_counter()
        with safe_open(str(self.fp4_path), framework="pt", device="cpu") as f:
            self.metadata = {str(k): str(v) for k, v in (f.metadata() or {}).items()}
            if self.metadata.get("format") != H3_SINGLE_FP4_FORMAT:
                raise ValueError(f"Unsupported checkpoint format: {self.metadata.get('format')!r}")
            cfg_json = self.metadata.get("transformer_config_json")
            if not cfg_json:
                raise ValueError(f"Missing `transformer_config_json` in {self.fp4_path} metadata")
            config_dict = json.loads(cfg_json)

            with init_empty_weights():
                m = MiniMaxH3Transformer3DModel.from_config(config_dict)
            m.transformer_blocks = torch.nn.ModuleList()
            m.time_proj = torch.nn.Identity()
            m.time_embedder = CurveEmbedding(f.get_tensor("adaln_t_table"))
            m.norm_out = CurveOutput()

            state: dict[str, torch.Tensor] = {}
            mapping = {
                "video_patch_proj": "proj_in",
                "audio_patch_proj": "audio_proj_in",
                "condition_proj": "context_embedder",
                "final_layer.video_out": "proj_out",
                "final_layer.audio_out": "audio_proj_out",
                "final_layer.norm": "norm_out.norm",
                "token_refiner.final_norm": "token_refiner.final_norm",
            }
            all_keys = list(f.keys())
            for src, dst in mapping.items():
                for key in all_keys:
                    if key.startswith(src + "."):
                        state[dst + key[len(src) :]] = f.get_tensor(key)
            for ri in range(2):
                for k, v in refiner_state(f, f"token_refiner.blocks.{ri}.").items():
                    state[f"token_refiner.refiner_blocks.{ri}.{k}"] = v
            state["time_embedder.table"] = f.get_tensor("adaln_t_table")
            m.load_state_dict(state, strict=True, assign=True)
            m.rope.inv_freq = f.get_tensor("rope.inv_freq")

            self.model = m.to("cuda:0").eval()
            text_dev = min(int(os.environ.get("H3_TEXT_DEV", str(self.n_gpus - 1))), self.n_gpus - 1)
            place_text_frontend(self.model, text_dev)
            object.__setattr__(self.model.norm_out, "owner", self)
            bind_bounded_frontend(self.model)

            # Small per-layer norms replicated across all GPUs + CPU FP16 Curve-AdaLN projections
            self.curves.clear()
            for li in range(H3_NUM_LAYERS):
                pfx = f"blocks.{li}."
                n1 = f.get_tensor(pfx + "norm1.weight")
                n2 = f.get_tensor(pfx + "norm2.weight")
                qw = f.get_tensor(pfx + "attn.q_norm.weight")
                kw = f.get_tensor(pfx + "attn.k_norm.weight")
                for d in range(self.n_gpus):
                    self._put(("norm1", li, d), n1.to(device=d, non_blocking=True), d)
                    self._put(("norm2", li, d), n2.to(device=d, non_blocking=True), d)
                    self._put(("qw", li, d), qw.to(device=d, non_blocking=True), d)
                    self._put(("kw", li, d), kw.to(device=d, non_blocking=True), d)
                self.curves[f"blocks.{li}.adaln_proj.linear"] = (
                    f.get_tensor(pfx + "adaln_proj.linear.weight").contiguous(),
                    f.get_tensor(pfx + "adaln_proj.linear.bias").contiguous(),
                )
            self.curves["final_layer.adaln_proj.linear"] = (
                f.get_tensor("final_layer.adaln_proj.linear.weight").contiguous(),
                f.get_tensor("final_layer.adaln_proj.linear.bias").contiguous(),
            )

        self.scalars = self._collect_initial_scalars(extra_sigmas=extra_sigmas, recipe=recipe)
        ts = torch.tensor(self.scalars, dtype=torch.float32, device=0)
        self.scalar_emb = self.model.time_embedder(ts).detach()
        table_gpu0, head_gpu0 = self._eval_curve_rows_gpu0(self.scalar_emb)

        self.heads = {"coarse": head_gpu0}
        self.tables = {"coarse": table_gpu0.cpu()}
        self.table_banks = {
            "coarse": [table_gpu0 if d == 0 else table_gpu0.to(device=d, non_blocking=True) for d in range(self.n_gpus)]
        }
        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)

        self.set_stage("coarse")
        self.on_gpu = True
        elapsed = round(time.perf_counter() - t0, 2)
        self.report = {
            "format": H3_SINGLE_FP4_FORMAT,
            "fp4_path": str(self.fp4_path),
            "release_id": self.metadata.get("release_id", H3_DEFAULT_RELEASE_ID),
            "lora_merged": True,
            "n_gpus": self.n_gpus,
            "num_scalars": len(self.scalars),
            "load_seconds": elapsed,
            "mem_gib": self.mem_gib(),
        }
        print(
            f"[H3SingleFP4Resident] Loaded frontend + Curve-AdaLN ({len(self.scalars)} timesteps) "
            f"across {self.n_gpus} GPUs in {elapsed:.2f}s (ZERO INT8c / ZERO LoRA)",
            flush=True,
        )
        return self

    def prepare_banks(self) -> None:
        """Compatibility no-op (banks are already resident on all `n_gpus` after `.load()`)."""
        self.set_stage(self.stage)

    def set_stage(self, name: str = "coarse") -> None:
        stage_key = name if name in self.table_banks else "coarse"
        for d in range(self.n_gpus):
            self._put(("T", d), self.table_banks[stage_key][d], d)
        self.head_table = self.heads[stage_key]
        self.stage = stage_key

    @torch.inference_mode()
    def _append_unseen_coords(self, new_coords: torch.Tensor) -> None:
        assert self.scalar_emb is not None and self.head_table is not None
        new_gpu0 = new_coords.to(device=0, dtype=self.scalar_emb.dtype).contiguous()
        add_table0, add_head0 = self._eval_curve_rows_gpu0(new_gpu0)
        self.scalar_emb = torch.cat([self.scalar_emb, new_gpu0], dim=0).contiguous()
        self.head_table = torch.cat([self.head_table, add_head0], dim=0).contiguous()
        self.heads[self.stage] = self.head_table
        bank = self.table_banks[self.stage]
        for d in range(self.n_gpus):
            add_d = add_table0 if d == 0 else add_table0.to(device=d, non_blocking=True)
            bank[d] = torch.cat([bank[d], add_d], dim=1).contiguous()
            self._put(("T", d), bank[d], d)
        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)

    def match_rows(self, coords: torch.Tensor) -> torch.Tensor:
        """Match timestep curve coordinates to precomputed AdaLN table rows (extending dynamically if unseen)."""
        assert self.scalar_emb is not None
        coords_dev = coords.to(device=self.scalar_emb.device, dtype=self.scalar_emb.dtype)
        ids = torch.cdist(
            coords_dev.float(),
            self.scalar_emb.float(),
            compute_mode="donot_use_mm_for_euclid_dist",
        ).argmin(dim=1)
        if not torch.equal(coords_dev, self.scalar_emb[ids]):
            # Dynamically evaluate & append any unseen coordinate rows so arbitrary custom schedules work!
            missing_mask = ~(coords_dev == self.scalar_emb[ids]).all(dim=1)
            unseen = torch.unique(coords_dev[missing_mask], dim=0)
            self._append_unseen_coords(unseen)
            ids = torch.cdist(
                coords_dev.float(),
                self.scalar_emb.float(),
                compute_mode="donot_use_mm_for_euclid_dist",
            ).argmin(dim=1)
        return ids.cpu()

    def _op(self, block: Any, original: Any, r: dict[str, Any], name: str, *args: Any) -> None:
        del block
        original(r, name, *args)

    def mem_gib(self) -> list[float]:
        if not torch.cuda.is_available():
            return []
        return [round(torch.cuda.memory_allocated(d) / (1024**3), 3) for d in range(self.n_gpus)]

    def close(self) -> None:
        self.store.clear()
        self.home.clear()
        self.table_banks.clear()
        self.tables.clear()
        self.heads.clear()
        self.curves.clear()
        self.head_table = None
        self.scalar_emb = None
        self.model = None
        self.on_gpu = False
        gc.collect()
        if torch.cuda.is_available():
            for d in range(min(self.n_gpus, torch.cuda.device_count())):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()


def load_h3_single_fp4_multi_gpu(
    fp4_path: str | Path,
    *,
    n_gpus: int = 8,
    do_rht: bool | None = None,
    extra_sigmas: Sequence[float] | None = None,
    name: str = "h3-single-fp4",
) -> tuple[H3SingleFP4Resident, MergedLoRAAdapterStub, Any]:
    """One-call fast boot for 4-GPU (`TP4xCP1`) and 8-GPU (`TP4xCP2`) from a single NVFP4 checkpoint.

    Returns:
        `(dit, adapter_stub, wstore)` ready for `NVFP4CanvasStack` and `sample_omni_window`.
    """
    from kernels.nvfp4_linear.tp4_nvfp4_pipeline import NVFP4WeightStore

    dit = H3SingleFP4Resident(fp4_path, n_gpus=n_gpus, name=name).load(extra_sigmas=extra_sigmas)
    wstore = NVFP4WeightStore.from_single_fp4(dit.fp4_path, n_gpus=dit.n_gpus, do_rht=do_rht)
    adapter = MergedLoRAAdapterStub(
        release_id=dit.metadata.get("release_id", H3_DEFAULT_RELEASE_ID),
        lora_sha256=dit.metadata.get("lora_sha256", ""),
    )
    return dit, adapter, wstore


__all__ = [
    "H3_DEFAULT_RELEASE_ID",
    "H3_FFN_DIM",
    "H3_HIDDEN_SIZE",
    "H3_INNER_DIM",
    "H3_NUM_LAYERS",
    "H3_SINGLE_FP4_FORMAT",
    "H3SingleFP4Resident",
    "MergedLoRAAdapterStub",
    "NVFP4_TILE_K",
    "NVFP4_TILE_N",
    "NVFP4_TILE_SF_BYTES",
    "export_h3_single_fp4",
    "is_h3_single_fp4",
    "load_h3_single_fp4_multi_gpu",
    "read_h3_fp4_metadata",
    "resolve_h3_single_fp4_file",
    "slice_nvfp4_gather",
    "slice_nvfp4_row",
]
