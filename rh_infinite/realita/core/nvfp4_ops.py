"""Universal Single-File / Legacy / BF16 SM120 NVFP4-RHT16 Weight Store & Dynamic-M TP1/TP2/TP4/TP8 Pipeline.

Loads either:
  1. Universal single-file SM120 NVFP4-RHT16 safetensors (`sensenova_realita_v1_nvfp4.safetensors`,
     ~12 GB, topology-agnostic across `tp_size in {1, 2, 4, 8}`, zero online quantization, ~1.5s load),
  2. Legacy pre-quantized TP-sharded directory (`nvfp4_manifest.json`), or
  3. Direct BF16 `transformer_realita/*.safetensors` fallback (quantizing online on GPU).

Tile contract (`kernels/realita_sm120/realita_nvfp4.cu`):
  - `q`: `uint8` shape `[N, K // 2]`
  - `sf`: `uint8` SWIZZLE_32_4_4 tiled buffer, exact logical tile view `[N // 128, K // 64, 512]`
  - `sg`: `float32` shape `[1]` (`s_glob`)
"""
from __future__ import annotations

import ctypes
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from kernels._lib_resolver import resolve_kernel_so

from .compat import (
    DEFAULT_REALITA_NVFP4_FILENAME,
    resolve_realita_model_dir,
    resolve_realita_nvfp4_path,
    resolve_realita_transformer_dir,
)

REALITA_SINGLE_FP4_FORMAT: str = "sensenova_realita_nvfp4_rht16_v1"

_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = resolve_kernel_so("librealita_nvfp4.so")
    lib = ctypes.CDLL(str(lib_path))
    lib.realita_enable_p2p.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.realita_engine_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p)]
    lib.realita_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.realita_quantize_rht16.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.realita_gemm.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.realita_tp_create.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.realita_tp_bind_buffers.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.realita_tp_set_weight_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.realita_tp_set_weight_row.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.realita_tp_reset_sync.argtypes = [ctypes.c_void_p]
    lib.realita_tp_destroy.argtypes = [ctypes.c_void_p]
    lib.realita_tp_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.realita_tp_gather_dual.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.realita_tp_gather_dual.restype = ctypes.c_int
    lib.realita_tp_row_project_dual.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.realita_tp_row_project_dual.restype = ctypes.c_int
    lib.realita_tp_row_project.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    _LIB = lib
    return lib


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with rc={rc}")


def _read_safetensors_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def resolve_realita_single_fp4_file(path: str | Path | None) -> Path | None:
    """Return the universal single-file NVFP4 `.safetensors` path if `path` is one (or a dir containing it)."""
    if path is None or not str(path).strip():
        return None
    p = Path(path).expanduser()
    cand: Path | None = None
    if p.is_file():
        cand = p
    elif p.is_dir():
        c = p / DEFAULT_REALITA_NVFP4_FILENAME
        if c.is_file():
            cand = c
    if cand is None:
        return None
    try:
        meta = _read_safetensors_metadata(cand)
    except Exception:
        return None
    if meta.get("format") == REALITA_SINGLE_FP4_FORMAT:
        return cand
    return None


def is_realita_single_fp4(path: str | Path) -> bool:
    """Return True iff `path` is a universal single-file SenseNova-Realita NVFP4-RHT16 checkpoint."""
    return resolve_realita_single_fp4_file(path) is not None


def read_realita_transformer_config(path: str | Path) -> dict[str, Any]:
    """Read Realita transformer `config.json` from embedded single-FP4 metadata or disk `config.json`."""
    fp4 = resolve_realita_single_fp4_file(path)
    if fp4 is not None:
        meta = _read_safetensors_metadata(fp4)
        cfg_raw = meta.get("transformer_config_json", "").strip()
        if cfg_raw:
            return json.loads(cfg_raw)
    p = Path(path).expanduser()
    cfg_p = (p / "config.json") if p.is_dir() else (p.parent / "config.json")
    if cfg_p.is_file():
        return json.loads(cfg_p.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Missing Realita transformer config at '{path}' (expected embedded 'transformer_config_json' "
        "in single-file NVFP4 metadata or 'config.json' on disk)."
    )


def slice_realita_nvfp4_gather(
    q: torch.Tensor,
    sf: torch.Tensor,
    sg: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    num_parts: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch N-tile gather slicer for topology-agnostic SM120 NVFP4-RHT16 weights.

    Slices `[N, K // 2]` packed FP4 data and `[N // 128, K // 64, 512]` SWIZZLE_32_4_4 scale tiles
    for column-parallel projections (`num_parts=3` for `[Q, K, V]`, `num_parts=2` for `[val, gate]`,
    `num_parts=1` for contiguous column-parallel). Works on CPU and CUDA without kernel calls.
    """
    if q.ndim != 2:
        raise ValueError(f"Expected 2D packed FP4 weight q [N, K//2], got shape {tuple(q.shape)}")
    N, k_half = int(q.shape[0]), int(q.shape[1])
    K = k_half * 2
    if N % 128 != 0 or K % 64 != 0:
        raise ValueError(f"NVFP4 gather weight shape {(N, K)} must satisfy N % 128 == 0 and K % 64 == 0")
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}")
    if num_parts < 1 or N % (num_parts * tp_size) != 0:
        raise ValueError(f"N={N} is not divisible by num_parts*tp_size ({num_parts}*{tp_size})")

    part_rows = N // num_parts
    local_part_rows = part_rows // tp_size
    if local_part_rows % 128 != 0:
        raise ValueError(
            f"Per-rank part row count {local_part_rows} (N={N}, num_parts={num_parts}, tp={tp_size}) "
            "must be divisible by 128 for SWIZZLE_32_4_4 tile slicing"
        )

    expected_sf = N * (K // 16)
    if int(sf.numel()) != expected_sf:
        raise ValueError(f"Expected sf numel={expected_sf} for {(N, K)}, got {int(sf.numel())}")
    sf_3d = sf.reshape(N // 128, K // 64, 512)

    if tp_size == 1:
        return q.contiguous(), sf_3d.contiguous(), sg.contiguous()

    part_mt = part_rows // 128
    local_mt = local_part_rows // 128
    if num_parts == 1:
        r0 = tp_rank * local_part_rows
        mt0 = tp_rank * local_mt
        return (
            q[r0 : r0 + local_part_rows].contiguous(),
            sf_3d[mt0 : mt0 + local_mt].contiguous(),
            sg.contiguous(),
        )

    q_parts = []
    sf_parts = []
    for p in range(num_parts):
        r0 = p * part_rows + tp_rank * local_part_rows
        mt0 = p * part_mt + tp_rank * local_mt
        q_parts.append(q[r0 : r0 + local_part_rows])
        sf_parts.append(sf_3d[mt0 : mt0 + local_mt])
    return (
        torch.cat(q_parts, dim=0).contiguous(),
        torch.cat(sf_parts, dim=0).contiguous(),
        sg.contiguous(),
    )


def slice_realita_nvfp4_row(
    q: torch.Tensor,
    sf: torch.Tensor,
    sg: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch K-tile row-parallel slicer for topology-agnostic SM120 NVFP4-RHT16 weights (`wo`, `wdown`).

    Slices `[N, K // 2]` packed FP4 data along columns (`K // tp_size`) and `[N // 128, K // 64, 512]`
    SWIZZLE_32_4_4 scale tiles along `K`-tiles (`(K // tp_size) // 64`). Works on CPU and CUDA.
    """
    if q.ndim != 2:
        raise ValueError(f"Expected 2D packed FP4 weight q [N, K//2], got shape {tuple(q.shape)}")
    N, k_half = int(q.shape[0]), int(q.shape[1])
    K = k_half * 2
    if N % 128 != 0 or K % 64 != 0:
        raise ValueError(f"NVFP4 row weight shape {(N, K)} must satisfy N % 128 == 0 and K % 64 == 0")
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}")
    if K % tp_size != 0 or (K // tp_size) % 64 != 0:
        raise ValueError(
            f"Per-rank K={K // tp_size} (K={K}, tp={tp_size}) must be divisible by 64 for SWIZZLE_32_4_4 tile slicing"
        )

    expected_sf = N * (K // 16)
    if int(sf.numel()) != expected_sf:
        raise ValueError(f"Expected sf numel={expected_sf} for {(N, K)}, got {int(sf.numel())}")
    sf_3d = sf.reshape(N // 128, K // 64, 512)

    if tp_size == 1:
        return q.contiguous(), sf_3d.contiguous(), sg.contiguous()

    local_k = K // tp_size
    local_k_half = local_k // 2
    local_kt = local_k // 64
    k0 = tp_rank * local_k_half
    kt0 = tp_rank * local_kt
    return (
        q[:, k0 : k0 + local_k_half].contiguous(),
        sf_3d[:, kt0 : kt0 + local_kt, :].contiguous(),
        sg.contiguous(),
    )


def quantize_weight_nvfp4(w_bf16: torch.Tensor, dev: int, do_rht: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight matrix `[N, K]` on GPU `dev` directly to SM120 NVFP4-RHT16 `(q, sf, s_glob)`."""
    N, K = w_bf16.shape
    assert N % 128 == 0 and K % 64 == 0, f"Invalid NVFP4 weight shape {(N, K)}"
    with torch.cuda.device(dev):
        w_c = w_bf16.to(device=dev, dtype=torch.bfloat16, non_blocking=False).contiguous()
        q = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
        sf = torch.empty((N * (K // 16),), dtype=torch.uint8, device=dev)
        amax = torch.empty((1,), dtype=torch.float32, device=dev)
        s_glob = torch.empty((1,), dtype=torch.float32, device=dev)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _check(
            _lib().realita_quantize_rht16(
                dev, w_c.data_ptr(), q.data_ptr(), sf.data_ptr(), amax.data_ptr(), s_glob.data_ptr(),
                N, K, N, int(do_rht), stream,
            ),
            "realita_quantize_rht16(weight)",
        )
        torch.cuda.current_stream(dev).synchronize()
    return q, sf, s_glob


class RealitaNVFP4WeightStore:
    """Loads 50-layer SenseNova-Realita weights into TP1/TP2/TP4/TP8 SM120 NVFP4-RHT16 + per-layer norms.

    Supports:
      1. Universal single-file `.safetensors` (`sensenova_realita_v1_nvfp4.safetensors`, any `tp_size in {1, 2, 4, 8}`)
      2. Legacy TP-sharded directory (`nvfp4_manifest.json`)
      3. Direct BF16 `transformer_realita/` fallback
    """

    @staticmethod
    def is_single_fp4(path: str | Path) -> bool:
        return is_realita_single_fp4(path)

    def __init__(
        self,
        transformer_dir: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        *,
        do_rht: bool = True,
        keep_bf16_layers: set[int] | None = None,
    ):
        t0 = time.perf_counter()
        self.tr_dir = Path(transformer_dir) if transformer_dir is not None else resolve_realita_transformer_dir()
        self.devs = tuple(int(d) for d in devs)
        self.tp_size = len(self.devs)
        assert self.tp_size in (1, 2, 4, 8), f"Expected tp_size in (1, 2, 4, 8), got {self.tp_size}"
        self.do_rht = bool(do_rht)
        self.keep_bf16_layers = set(keep_bf16_layers or ())

        fp4_file = resolve_realita_single_fp4_file(self.tr_dir)
        if fp4_file is None and not self.tr_dir.exists():
            env_fp4 = resolve_realita_single_fp4_file(resolve_realita_nvfp4_path())
            if env_fp4 is not None:
                self.tr_dir = env_fp4
                fp4_file = env_fp4

        cfg = read_realita_transformer_config(fp4_file if fp4_file is not None else self.tr_dir)
        self.cfg: dict[str, Any] = dict(cfg)
        self.source_format: str = "bf16"
        self.single_fp4_path: Path | None = None

        self.num_layers = int(cfg["num_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.head_dim = int(cfg["attention_head_dim"])
        self.ffn_dim = int(cfg["ffn_dim"])
        self.heads_local = self.num_heads // self.tp_size
        self.inner_local = self.heads_local * self.head_dim
        self.ffn_local = self.ffn_dim // self.tp_size

        dev_arr = (ctypes.c_int * self.tp_size)(*self.devs)
        if self.tp_size > 1:
            _check(_lib().realita_enable_p2p(self.tp_size, dev_arr), "realita_enable_p2p")
        self.eng = ctypes.c_void_p()
        _check(_lib().realita_engine_create(self.tp_size, dev_arr, ctypes.byref(self.eng)), "realita_engine_create")

        # Fast-path 1: Universal single-file SM120 NVFP4-RHT16 checkpoint (supports ANY tp_size in 1/2/4/8!)
        if fp4_file is not None and not self.keep_bf16_layers:
            meta = _read_safetensors_metadata(fp4_file)
            file_do_rht = meta.get("do_rht", "true").strip().lower() == "true"
            if file_do_rht == self.do_rht:
                self.source_format = "single_fp4"
                self.single_fp4_path = fp4_file
                self._load_single_fp4(fp4_file, t0)
                return
            print(
                f"[RealitaNVFP4WeightStore] Single-file FP4 do_rht={file_do_rht} != requested do_rht={self.do_rht}; "
                "falling back to BF16 source if available",
                flush=True,
            )

        # Fast-path 2: Legacy TP-sharded pre-quantized SM120 NVFP4-RHT16 directory (~1.5s, fixed TP)
        manifest_path = (self.tr_dir / "nvfp4_manifest.json") if self.tr_dir.is_dir() else Path("__nonexistent__")
        if manifest_path.is_file() and not self.keep_bf16_layers:
            manifest = json.loads(manifest_path.read_text())
            if int(manifest.get("tp_size", -1)) == self.tp_size and bool(manifest.get("do_rht", True)) == self.do_rht:
                self.source_format = "legacy_prequantized"
                self._load_prequantized(manifest, t0)
                return
            src_fb = manifest.get("source_bf16_dir")
            env_bf16 = resolve_realita_model_dir() / "transformer_realita"
            if src_fb and Path(src_fb).is_dir():
                print(
                    f"[RealitaNVFP4WeightStore] Pre-quantized tp={manifest.get('tp_size')} != requested tp={self.tp_size}; "
                    f"falling back to BF16 source {src_fb}",
                    flush=True,
                )
                self.tr_dir = Path(src_fb)
            elif env_bf16.is_dir():
                print(
                    f"[RealitaNVFP4WeightStore] Pre-quantized tp={manifest.get('tp_size')} != requested tp={self.tp_size}; "
                    f"falling back to REALITA_MODEL_DIR BF16 source {env_bf16}",
                    flush=True,
                )
                self.tr_dir = env_bf16

        index_file = (
            (self.tr_dir / "diffusion_pytorch_model.safetensors.index.json")
            if self.tr_dir.is_dir()
            else Path("__nonexistent__")
        )
        if not index_file.is_file():
            env_bf16 = resolve_realita_model_dir() / "transformer_realita"
            if (env_bf16 / "diffusion_pytorch_model.safetensors.index.json").is_file():
                self.tr_dir = env_bf16
                index_file = self.tr_dir / "diffusion_pytorch_model.safetensors.index.json"
            else:
                raise FileNotFoundError(
                    f"Missing BF16 safetensors index '{index_file}' for tp_size={self.tp_size}. "
                    "Set REALITA_NVFP4_PATH to your universal single-file sensenova_realita_v1_nvfp4.safetensors "
                    "or set REALITA_MODEL_DIR to your SenseNova-Realita-V1.0 directory."
                )

        idx = json.loads(index_file.read_text())["weight_map"]
        shard_handles: dict[str, object] = {}

        def get_t(key: str) -> torch.Tensor:
            sh = idx[key]
            if sh not in shard_handles:
                shard_handles[sh] = safe_open(str(self.tr_dir / sh), framework="pt", device="cpu")
            return shard_handles[sh].get_tensor(key)

        self.w_nvfp4: dict = {}
        self.w_bf16: dict = {}
        self.norms: dict = {}
        self.non_block_sd: dict[str, torch.Tensor] = {}

        for k in idx:
            if (
                not k.startswith("transformer_blocks.")
                and not k.startswith("time_embedder.")
                and k not in ("norm_out.linear.weight", "norm_out.linear.bias")
            ):
                self.non_block_sd[k] = get_t(k).clone()

        for layer in range(self.num_layers):
            p = f"transformer_blocks.{layer}"
            wq = get_t(f"{p}.attn.to_q.weight")
            wk = get_t(f"{p}.attn.to_k.weight")
            wv = get_t(f"{p}.attn.to_v.weight")
            wo = get_t(f"{p}.attn.to_out.0.weight")
            wup_full = get_t(f"{p}.ff.net.0.proj.weight")
            wdown = get_t(f"{p}.ff.net.2.weight")
            n1 = get_t(f"{p}.norm1.weight")
            n2 = get_t(f"{p}.norm2.weight")
            nq = get_t(f"{p}.attn.norm_q.weight")
            nk = get_t(f"{p}.attn.norm_k.weight")

            w_val, w_gate = wup_full.chunk(2, dim=0)
            is_bf16 = layer in self.keep_bf16_layers

            for t, dev in enumerate(self.devs):
                with torch.cuda.device(dev):
                    self.norms[layer, t] = {
                        "norm1": n1.to(device=dev, dtype=torch.bfloat16).contiguous(),
                        "norm2": n2.to(device=dev, dtype=torch.bfloat16).contiguous(),
                        "norm_q": nq.to(device=dev, dtype=torch.bfloat16).contiguous(),
                        "norm_k": nk.to(device=dev, dtype=torch.bfloat16).contiguous(),
                    }
                    i0, i1 = t * self.inner_local, (t + 1) * self.inner_local
                    wqkv_t = torch.cat([wq[i0:i1], wk[i0:i1], wv[i0:i1]], dim=0).contiguous()
                    f0, f1 = t * self.ffn_local, (t + 1) * self.ffn_local
                    wup_t = torch.cat([w_val[f0:f1], w_gate[f0:f1]], dim=0).contiguous()

                    if is_bf16:
                        self.w_bf16[layer, t, "wqkv"] = wqkv_t.to(device=dev, dtype=torch.bfloat16)
                        self.w_bf16[layer, t, "wup"] = wup_t.to(device=dev, dtype=torch.bfloat16)
                        self.w_bf16[layer, t, "wo"] = wo.to(device=dev, dtype=torch.bfloat16).contiguous()
                        self.w_bf16[layer, t, "wdown"] = wdown.to(device=dev, dtype=torch.bfloat16).contiguous()
                    else:
                        self.w_nvfp4[layer, t, "wqkv"] = quantize_weight_nvfp4(wqkv_t, dev, do_rht)
                        self.w_nvfp4[layer, t, "wup"] = quantize_weight_nvfp4(wup_t, dev, do_rht)
                        if t == 0:
                            wo_shards = []
                            wd_shards = []
                            for ts in range(self.tp_size):
                                wo_s = wo[:, ts * self.inner_local : (ts + 1) * self.inner_local].contiguous()
                                wd_s = wdown[:, ts * self.ffn_local : (ts + 1) * self.ffn_local].contiguous()
                                wo_shards.append(quantize_weight_nvfp4(wo_s, dev, do_rht))
                                wd_shards.append(quantize_weight_nvfp4(wd_s, dev, do_rht))
                            self.w_nvfp4[layer, 0, "wo"] = tuple(wo_shards)
                            self.w_nvfp4[layer, 0, "wdown"] = tuple(wd_shards)
                        else:
                            self.w_nvfp4[layer, t, "wo"] = tuple(
                                (q.to(dev), sf.to(dev), sg.to(dev)) for (q, sf, sg) in self.w_nvfp4[layer, 0, "wo"]
                            )
                            self.w_nvfp4[layer, t, "wdown"] = tuple(
                                (q.to(dev), sf.to(dev), sg.to(dev)) for (q, sf, sg) in self.w_nvfp4[layer, 0, "wdown"]
                            )

            del wq, wk, wv, wo, wup_full, wdown, w_val, w_gate
            if layer % 10 == 9:
                for dev in self.devs:
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()

        shard_handles.clear()
        for dev in self.devs:
            torch.cuda.synchronize(dev)
        self.load_s = round(time.perf_counter() - t0, 2)
        vram_gb = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        print(
            f"[RealitaNVFP4WeightStore] Loaded {self.num_layers}L directly from BF16 -> NVFP4-RHT16 "
            f"(tp={self.tp_size}, devs={self.devs}, bf16_layers={sorted(self.keep_bf16_layers)}) "
            f"in {self.load_s}s | VRAM/GPU={vram_gb} GiB",
            flush=True,
        )

    def _load_single_fp4(self, fp4_file: Path, t0: float) -> None:
        """Fast topology-agnostic loader for universal single-file SM120 NVFP4-RHT16 checkpoint (tp in 1/2/4/8)."""
        self.w_nvfp4 = {}
        self.w_bf16 = {}
        self.norms = {}
        self.non_block_sd = {}

        # 1. Load non-block weights (proj_in/out, audio_proj, context_embedder, norm_out.norm, token_refiner) on CPU.
        # Embedded time_embedder.* and norm_out.linear.* stay in the safetensors file for RealitaAdaLNCache.
        with safe_open(str(fp4_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("non_block."):
                    continue
                sub = k[len("non_block."):]
                if sub.startswith("time_embedder.") or sub in ("norm_out.linear.weight", "norm_out.linear.bias"):
                    continue
                self.non_block_sd[sub] = f.get_tensor(k).clone()

        # 2. TP1 zero-slice fast-path: stream directly from safetensors -> GPU with zero CPU intermediate copies!
        if self.tp_size == 1:
            dev = self.devs[0]
            with torch.cuda.device(dev):
                with safe_open(str(fp4_file), framework="pt", device=f"cuda:{dev}") as f:
                    for li in range(self.num_layers):
                        p = f"blocks.{li}"
                        self.norms[li, 0] = {
                            nm: f.get_tensor(f"{p}.{nm}").to(dtype=torch.bfloat16).contiguous()
                            for nm in ("norm1", "norm2", "norm_q", "norm_k")
                        }
                        for kind in ("wqkv", "wup"):
                            self.w_nvfp4[li, 0, kind] = (
                                f.get_tensor(f"{p}.{kind}.q").contiguous(),
                                f.get_tensor(f"{p}.{kind}.sf").contiguous(),
                                f.get_tensor(f"{p}.{kind}.sg").contiguous(),
                            )
                        for kind in ("wo", "wdown"):
                            self.w_nvfp4[li, 0, kind] = (
                                (
                                    f.get_tensor(f"{p}.{kind}.q").contiguous(),
                                    f.get_tensor(f"{p}.{kind}.sf").contiguous(),
                                    f.get_tensor(f"{p}.{kind}.sg").contiguous(),
                                ),
                            )
                torch.cuda.synchronize(dev)
        else:
            # 3. TP2 / TP4 / TP8 parallel N-tile gather slicing directly from safetensors mmap per GPU rank
            inner = self.num_heads * self.head_dim
            inner_mt = inner // 128
            ffn = self.ffn_dim
            ffn_mt = ffn // 128

            def _load_gather_rank(t: int) -> None:
                dev = self.devs[t]
                i0, i1 = t * self.inner_local, (t + 1) * self.inner_local
                imt0, imt1 = i0 // 128, i1 // 128
                f0, f1 = t * self.ffn_local, (t + 1) * self.ffn_local
                fmt0, fmt1 = f0 // 128, f1 // 128
                with torch.cuda.device(dev):
                    with safe_open(str(fp4_file), framework="pt", device="cpu") as f:
                        for li in range(self.num_layers):
                            p = f"blocks.{li}"
                            self.norms[li, t] = {
                                nm: f.get_tensor(f"{p}.{nm}").to(device=dev, dtype=torch.bfloat16, non_blocking=True).contiguous()
                                for nm in ("norm1", "norm2", "norm_q", "norm_k")
                            }
                            # wqkv: [Q, K, V] -> slice each of 3 parts along N-tiles
                            q_sl = f.get_slice(f"{p}.wqkv.q")
                            sf_sl = f.get_slice(f"{p}.wqkv.sf")
                            sg = f.get_tensor(f"{p}.wqkv.sg").to(device=dev, non_blocking=True).contiguous()
                            if len(sf_sl.get_shape()) == 3:
                                q_loc = torch.cat(
                                    [q_sl[part * inner + i0 : part * inner + i1] for part in range(3)], dim=0
                                ).to(device=dev, non_blocking=True).contiguous()
                                sf_loc = torch.cat(
                                    [sf_sl[part * inner_mt + imt0 : part * inner_mt + imt1] for part in range(3)], dim=0
                                ).to(device=dev, non_blocking=True).contiguous()
                            else:
                                q_loc, sf_loc, _ = slice_realita_nvfp4_gather(
                                    f.get_tensor(f"{p}.wqkv.q"),
                                    f.get_tensor(f"{p}.wqkv.sf"),
                                    sg.cpu(),
                                    t,
                                    self.tp_size,
                                    num_parts=3,
                                )
                                q_loc = q_loc.to(device=dev, non_blocking=True).contiguous()
                                sf_loc = sf_loc.to(device=dev, non_blocking=True).contiguous()
                            self.w_nvfp4[li, t, "wqkv"] = (q_loc, sf_loc, sg)

                            # wup: [val, gate] -> slice each of 2 parts along N-tiles
                            q_sl = f.get_slice(f"{p}.wup.q")
                            sf_sl = f.get_slice(f"{p}.wup.sf")
                            sg = f.get_tensor(f"{p}.wup.sg").to(device=dev, non_blocking=True).contiguous()
                            if len(sf_sl.get_shape()) == 3:
                                q_loc = torch.cat(
                                    [q_sl[part * ffn + f0 : part * ffn + f1] for part in range(2)], dim=0
                                ).to(device=dev, non_blocking=True).contiguous()
                                sf_loc = torch.cat(
                                    [sf_sl[part * ffn_mt + fmt0 : part * ffn_mt + fmt1] for part in range(2)], dim=0
                                ).to(device=dev, non_blocking=True).contiguous()
                            else:
                                q_loc, sf_loc, _ = slice_realita_nvfp4_gather(
                                    f.get_tensor(f"{p}.wup.q"),
                                    f.get_tensor(f"{p}.wup.sf"),
                                    sg.cpu(),
                                    t,
                                    self.tp_size,
                                    num_parts=2,
                                )
                                q_loc = q_loc.to(device=dev, non_blocking=True).contiguous()
                                sf_loc = sf_loc.to(device=dev, non_blocking=True).contiguous()
                            self.w_nvfp4[li, t, "wup"] = (q_loc, sf_loc, sg)
                    torch.cuda.synchronize(dev)

            with ThreadPoolExecutor(max_workers=self.tp_size) as ex:
                list(ex.map(_load_gather_rank, range(self.tp_size)))

            # 4. Row-parallel weights (wo, wdown): stream directly onto dev0, slice K-tiles at HBM speed, then P2P clone
            dev0 = self.devs[0]
            with torch.cuda.device(dev0):
                with safe_open(str(fp4_file), framework="pt", device=f"cuda:{dev0}") as f:
                    for li in range(self.num_layers):
                        p = f"blocks.{li}"
                        for kind in ("wo", "wdown"):
                            q_full = f.get_tensor(f"{p}.{kind}.q")
                            sf_full = f.get_tensor(f"{p}.{kind}.sf")
                            sg_full = f.get_tensor(f"{p}.{kind}.sg")
                            self.w_nvfp4[li, 0, kind] = tuple(
                                slice_realita_nvfp4_row(q_full, sf_full, sg_full, ts, self.tp_size)
                                for ts in range(self.tp_size)
                            )
                            del q_full, sf_full, sg_full
                torch.cuda.synchronize(dev0)

            def _clone_row_to(t: int) -> None:
                dev = self.devs[t]
                with torch.cuda.device(dev):
                    for li in range(self.num_layers):
                        self.w_nvfp4[li, t, "wo"] = tuple(
                            (q.to(dev, non_blocking=True), sf.to(dev, non_blocking=True), sg.to(dev, non_blocking=True))
                            for (q, sf, sg) in self.w_nvfp4[li, 0, "wo"]
                        )
                        self.w_nvfp4[li, t, "wdown"] = tuple(
                            (q.to(dev, non_blocking=True), sf.to(dev, non_blocking=True), sg.to(dev, non_blocking=True))
                            for (q, sf, sg) in self.w_nvfp4[li, 0, "wdown"]
                        )
                    torch.cuda.synchronize(dev)

            with ThreadPoolExecutor(max_workers=self.tp_size - 1) as ex:
                list(ex.map(_clone_row_to, range(1, self.tp_size)))

        self.load_s = round(time.perf_counter() - t0, 2)
        vram_gb = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        print(
            f"[RealitaNVFP4WeightStore] SINGLE-FILE FAST-LOADED {self.num_layers}L NVFP4-RHT16 "
            f"({fp4_file.name}, tp={self.tp_size}, devs={self.devs}) in {self.load_s}s | VRAM/GPU={vram_gb} GiB",
            flush=True,
        )

    def _load_prequantized(self, manifest: dict, t0: float) -> None:
        files = manifest["files"]
        self.w_nvfp4 = {}
        self.w_bf16 = {}
        self.norms = {}
        self.non_block_sd = {}

        norms_cpu: dict[tuple[int, str], torch.Tensor] = {}
        with safe_open(str(self.tr_dir / files["non_block"]), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("l") and "." in k and k.split(".", 1)[0][1:].isdigit():
                    lp, nm = k.split(".", 1)
                    norms_cpu[(int(lp[1:]), nm)] = f.get_tensor(k)
                else:
                    self.non_block_sd[k] = f.get_tensor(k).clone()

        gather_files = files["gather_ranks"]

        def _load_rank(t: int) -> None:
            dev = self.devs[t]
            with torch.cuda.device(dev):
                for li in range(self.num_layers):
                    self.norms[li, t] = {
                        nm: norms_cpu[(li, nm)].to(device=dev, dtype=torch.bfloat16, non_blocking=True).contiguous()
                        for nm in ("norm1", "norm2", "norm_q", "norm_k")
                    }
                with safe_open(str(self.tr_dir / gather_files[t]), framework="pt", device=f"cuda:{dev}") as f:
                    for li in range(self.num_layers):
                        self.w_nvfp4[li, t, "wqkv"] = (
                            f.get_tensor(f"l{li}.wqkv.q"),
                            f.get_tensor(f"l{li}.wqkv.sf"),
                            f.get_tensor(f"l{li}.wqkv.sg"),
                        )
                        self.w_nvfp4[li, t, "wup"] = (
                            f.get_tensor(f"l{li}.wup.q"),
                            f.get_tensor(f"l{li}.wup.sf"),
                            f.get_tensor(f"l{li}.wup.sg"),
                        )
                torch.cuda.synchronize(dev)

        with ThreadPoolExecutor(max_workers=self.tp_size) as ex:
            list(ex.map(_load_rank, range(self.tp_size)))

        dev0 = self.devs[0]
        with torch.cuda.device(dev0):
            with safe_open(str(self.tr_dir / files["row_shards"]), framework="pt", device=f"cuda:{dev0}") as f:
                for li in range(self.num_layers):
                    self.w_nvfp4[li, 0, "wo"] = tuple(
                        (f.get_tensor(f"l{li}.wo.s{ts}.q"), f.get_tensor(f"l{li}.wo.s{ts}.sf"), f.get_tensor(f"l{li}.wo.s{ts}.sg"))
                        for ts in range(self.tp_size)
                    )
                    self.w_nvfp4[li, 0, "wdown"] = tuple(
                        (f.get_tensor(f"l{li}.wdown.s{ts}.q"), f.get_tensor(f"l{li}.wdown.s{ts}.sf"), f.get_tensor(f"l{li}.wdown.s{ts}.sg"))
                        for ts in range(self.tp_size)
                    )
            torch.cuda.synchronize(dev0)

        if self.tp_size > 1:
            def _clone_row_to(t: int) -> None:
                dev = self.devs[t]
                with torch.cuda.device(dev):
                    for li in range(self.num_layers):
                        self.w_nvfp4[li, t, "wo"] = tuple(
                            (q.to(dev, non_blocking=True), sf.to(dev, non_blocking=True), sg.to(dev, non_blocking=True))
                            for (q, sf, sg) in self.w_nvfp4[li, 0, "wo"]
                        )
                        self.w_nvfp4[li, t, "wdown"] = tuple(
                            (q.to(dev, non_blocking=True), sf.to(dev, non_blocking=True), sg.to(dev, non_blocking=True))
                            for (q, sf, sg) in self.w_nvfp4[li, 0, "wdown"]
                        )
                    torch.cuda.synchronize(dev)

            with ThreadPoolExecutor(max_workers=self.tp_size - 1) as ex:
                list(ex.map(_clone_row_to, range(1, self.tp_size)))

        self.load_s = round(time.perf_counter() - t0, 2)
        vram_gb = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        print(
            f"[RealitaNVFP4WeightStore] FAST-LOADED {self.num_layers}L Pre-Quantized NVFP4-RHT16 "
            f"(tp={self.tp_size}, devs={self.devs}) in {self.load_s}s | VRAM/GPU={vram_gb} GiB",
            flush=True,
        )

    def clone_to_devs(self, new_devs: tuple[int, ...]) -> "RealitaNVFP4WeightStore":
        """Fast P2P clone of already-quantized 4-bit weights & norms onto a second PCIe switch."""
        t0 = time.perf_counter()
        new_devs = tuple(int(d) for d in new_devs)
        assert len(new_devs) == self.tp_size
        obj = object.__new__(RealitaNVFP4WeightStore)
        obj.tr_dir = self.tr_dir
        obj.cfg = dict(self.cfg)
        obj.source_format = self.source_format
        obj.single_fp4_path = self.single_fp4_path
        obj.devs = new_devs
        obj.tp_size = self.tp_size
        obj.do_rht = self.do_rht
        obj.keep_bf16_layers = set(self.keep_bf16_layers)
        obj.num_layers = self.num_layers
        obj.hidden_size = self.hidden_size
        obj.num_heads = self.num_heads
        obj.head_dim = self.head_dim
        obj.ffn_dim = self.ffn_dim
        obj.heads_local = self.heads_local
        obj.inner_local = self.inner_local
        obj.ffn_local = self.ffn_local

        dev_arr = (ctypes.c_int * obj.tp_size)(*obj.devs)
        if obj.tp_size > 1:
            _check(_lib().realita_enable_p2p(obj.tp_size, dev_arr), "realita_enable_p2p(clone)")
        obj.eng = ctypes.c_void_p()
        _check(_lib().realita_engine_create(obj.tp_size, dev_arr, ctypes.byref(obj.eng)), "realita_engine_create(clone)")

        obj.w_nvfp4 = {}
        obj.w_bf16 = {}
        obj.norms = {}
        obj.non_block_sd = self.non_block_sd

        for layer in range(self.num_layers):
            for t, dev in enumerate(new_devs):
                with torch.cuda.device(dev):
                    obj.norms[layer, t] = {k: v.to(dev) for k, v in self.norms[layer, t].items()}
                    if layer in self.keep_bf16_layers:
                        for kind in ("wqkv", "wup", "wo", "wdown"):
                            obj.w_bf16[layer, t, kind] = self.w_bf16[layer, t, kind].to(dev)
                    else:
                        for kind in ("wqkv", "wup"):
                            q, sf, sg = self.w_nvfp4[layer, t, kind]
                            obj.w_nvfp4[layer, t, kind] = (q.to(dev), sf.to(dev), sg.to(dev))
                        for kind in ("wo", "wdown"):
                            obj.w_nvfp4[layer, t, kind] = tuple(
                                (q.to(dev), sf.to(dev), sg.to(dev)) for (q, sf, sg) in self.w_nvfp4[layer, t, kind]
                            )
        for dev in new_devs:
            torch.cuda.synchronize(dev)
        obj.load_s = round(time.perf_counter() - t0, 2)
        vram_gb = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in new_devs]
        print(f"[RealitaNVFP4WeightStore] Cloned 50L NVFP4 -> devs={new_devs} in {obj.load_s}s | VRAM/GPU={vram_gb} GiB", flush=True)
        return obj

    def nvfp4_tensors(self) -> list[torch.Tensor]:
        """Return flat list of GPU-resident NVFP4 weight tensors (for pinned-memory offloading / swap)."""
        out: list[torch.Tensor] = []
        for (_li, _t, kind), val in self.w_nvfp4.items():
            if kind in ("wqkv", "wup"):
                out.extend(val)
            else:
                for tup in val:
                    out.extend(tup)
        return out

    def close(self) -> None:
        if self.eng:
            _lib().realita_engine_destroy(self.eng)
            self.eng = ctypes.c_void_p()
        self.w_nvfp4.clear()
        self.w_bf16.clear()
        self.norms.clear()


class RealitaTPPipeline:
    """Dynamic-M TP1/TP2/TP4/TP8 NVFP4-RHT16 linear pipeline bound to preallocated per-rank workspaces."""

    def __init__(self, store: RealitaNVFP4WeightStore, *, max_m: int = 8192):
        self.store = store
        self.devs = store.devs
        self.tp_size = store.tp_size
        self.max_m = int(max_m)
        self.max_rows = (self.max_m + self.tp_size - 1) // self.tp_size + 128

        self.compute_streams: list[torch.cuda.Stream] = []
        self.copy_streams: list[torch.cuda.Stream] = []
        self.bufs: list[dict[str, torch.Tensor]] = []

        dev_arr = (ctypes.c_int * self.tp_size)(*self.devs)
        self.pipe = ctypes.c_void_p()
        _check(
            _lib().realita_tp_create(
                store.eng, self.tp_size, dev_arr, self.max_rows, store.num_layers, int(store.do_rht),
                ctypes.byref(self.pipe),
            ),
            "realita_tp_create",
        )

        for t, dev in enumerate(self.devs):
            with torch.cuda.device(dev):
                cs = torch.cuda.Stream(device=dev)
                cps = torch.cuda.Stream(device=dev)
                self.compute_streams.append(cs)
                self.copy_streams.append(cps)
                b = {
                    "x": torch.empty((self.max_rows, store.hidden_size), dtype=torch.bfloat16, device=dev),
                    "local_norm": torch.empty((self.max_rows, store.hidden_size), dtype=torch.bfloat16, device=dev),
                    "qkv": torch.empty((self.max_m, 3 * store.inner_local), dtype=torch.bfloat16, device=dev),
                    "up": torch.empty((self.max_m, 2 * store.ffn_local), dtype=torch.bfloat16, device=dev),
                    "packed_attention": torch.empty((self.max_m, store.inner_local), dtype=torch.bfloat16, device=dev),
                    "act": torch.empty((self.max_m, store.ffn_local), dtype=torch.bfloat16, device=dev),
                    "local_projection": torch.empty((self.max_rows, store.hidden_size), dtype=torch.float32, device=dev),
                }
                self.bufs.append(b)
                _check(
                    _lib().realita_tp_bind_buffers(
                        self.pipe, t,
                        b["local_norm"].data_ptr(), b["qkv"].data_ptr(), b["up"].data_ptr(),
                        b["packed_attention"].data_ptr(), b["act"].data_ptr(), b["local_projection"].data_ptr(),
                        cs.cuda_stream, cps.cuda_stream,
                    ),
                    "realita_tp_bind_buffers",
                )

        for layer in range(store.num_layers):
            if layer in store.keep_bf16_layers:
                continue
            for t in range(self.tp_size):
                for stage, kind in ((0, "wqkv"), (1, "wup")):
                    q, sf, sg = store.w_nvfp4[layer, t, kind]
                    _check(
                        _lib().realita_tp_set_weight_gather(
                            self.pipe, layer, t, stage, q.data_ptr(), sf.data_ptr(), sg.data_ptr()
                        ),
                        "realita_tp_set_weight_gather",
                    )
                for key, kind in ((0, "wo"), (1, "wdown")):
                    shards = store.w_nvfp4[layer, t, kind]
                    for ts, (q, sf, sg) in enumerate(shards):
                        _check(
                            _lib().realita_tp_set_weight_row(
                                self.pipe, layer, t, key, ts, q.data_ptr(), sf.data_ptr(), sg.data_ptr()
                            ),
                            "realita_tp_set_weight_row",
                        )

    def split_rows(self, M: int) -> tuple[list[int], list[int]]:
        """Balanced row partition across TP ranks (every rank gets >=1 row when M >= tp_size)."""
        base = M // self.tp_size
        rem = M % self.tp_size
        rows = [base + (1 if t < rem else 0) for t in range(self.tp_size)]
        offs = []
        cur = 0
        for r in rows:
            offs.append(cur)
            cur += r
        return rows, offs

    def _row_arrays(self, rows: list[int], offs: list[int]):
        cache = getattr(self, "_arr_cache", None)
        if cache is None:
            cache = self._arr_cache = {}
        key = (tuple(rows), tuple(offs))
        val = cache.get(key)
        if val is None:
            val = ((ctypes.c_int * self.tp_size)(*rows), (ctypes.c_int * self.tp_size)(*offs))
            cache[key] = val
        return val

    def gather(self, layer: int, stage: int, rows: list[int], offs: list[int]) -> None:
        r_arr, o_arr = self._row_arrays(rows, offs)
        _check(_lib().realita_tp_gather(self.pipe, layer, stage, r_arr, o_arr), "realita_tp_gather")

    def row_project(self, layer: int, key: int, rows: list[int], offs: list[int]) -> None:
        r_arr, o_arr = self._row_arrays(rows, offs)
        _check(_lib().realita_tp_row_project(self.pipe, layer, key, r_arr, o_arr), "realita_tp_row_project")

    def reset_sync(self) -> None:
        _check(_lib().realita_tp_reset_sync(self.pipe), "realita_tp_reset_sync")

    def synchronize(self) -> None:
        for cs, cps in zip(self.compute_streams, self.copy_streams):
            cs.synchronize()
            cps.synchronize()

    def close(self) -> None:
        if self.pipe:
            _lib().realita_tp_destroy(self.pipe)
            self.pipe = ctypes.c_void_p()


def gather_dual(
    pipe0: RealitaTPPipeline, pipe1: RealitaTPPipeline,
    layer: int, stage: int,
    rows0: list[int], offs0: list[int],
    rows1: list[int], offs1: list[int],
) -> None:
    r0, o0 = pipe0._row_arrays(rows0, offs0)
    r1, o1 = pipe1._row_arrays(rows1, offs1)
    _check(_lib().realita_tp_gather_dual(pipe0.pipe, pipe1.pipe, layer, stage, r0, o0, r1, o1), "realita_tp_gather_dual")


def row_project_dual(
    pipe0: RealitaTPPipeline, pipe1: RealitaTPPipeline,
    layer: int, key: int,
    rows0: list[int], offs0: list[int],
    rows1: list[int], offs1: list[int],
) -> None:
    r0, o0 = pipe0._row_arrays(rows0, offs0)
    r1, o1 = pipe1._row_arrays(rows1, offs1)
    _check(_lib().realita_tp_row_project_dual(pipe0.pipe, pipe1.pipe, layer, key, r0, o0, r1, o1), "realita_tp_row_project_dual")
