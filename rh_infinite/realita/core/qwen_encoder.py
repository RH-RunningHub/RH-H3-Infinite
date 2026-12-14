"""Consolidated 50-Layer SM120 Qwen3-VL Encoders for SenseNova-Realita.

Provides four zero-copy / low-VRAM encoders matching official `SenseNova-Realita` `hidden_states[50]`:
  1. `Qwen3VLNVFP4PP4Encoder4GPU` : 4-GPU Pipeline-Parallel SM120 NVFP4-RHT16 (+ L0..2 FP8) + 4-Graph S=128 (~12-18ms live)
  2. `Qwen3VLNVFP4TP4Encoder`     : 4-GPU Tensor-Parallel SM120 NVFP4-RHT16 + C++ P2P AllReduce
  3. `Qwen3VLFP8Encoder4GPU`      : 4-GPU Pipeline-Parallel Rowwise-FP8 (~42ms live)
  4. `Qwen3VLSingleGPUEncoder`    : 1-GPU stage-streaming NVFP4-PP4 or Rowwise-FP8 (~3.6-6.5 GiB peak VRAM!)
"""
from __future__ import annotations

import ctypes
import gc
import json
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open

from kernels._lib_resolver import resolve_kernel_so

from .compat import (
    require_sensenova_realita,
    resolve_h3_model_dir,
    resolve_realita_nvfp4_dir,
    resolve_realita_qwen_nvfp4_dir,
)
from .cp2_transformer_sm120 import _peer_copy_async
from .nvfp4_ops import _check, _lib as _nvfp4_lib


def _find_qwen_manifest_dir(
    explicit_root: str | Path | None,
    manifest_name: str,
    subdir_name: str,
) -> Path | None:
    """Locate a pre-quantized Qwen3-VL directory containing `manifest_name` (checks `REALITA_QWEN_NVFP4_DIR`)."""
    candidates: list[Path] = []
    if explicit_root is not None and str(explicit_root).strip():
        p = Path(explicit_root).expanduser()
        if p.is_file():
            p = p.parent
        candidates.extend([p, p / subdir_name])
    env_qwen = resolve_realita_qwen_nvfp4_dir()
    if env_qwen is not None:
        candidates.extend([env_qwen, env_qwen / subdir_name, env_qwen.parent / subdir_name])
    legacy = resolve_realita_nvfp4_dir()
    candidates.extend([legacy, legacy / subdir_name])
    seen: set[Path] = set()
    for c in candidates:
        try:
            rc = c.resolve()
        except Exception:
            rc = c
        if rc in seen:
            continue
        seen.add(rc)
        if (rc / manifest_name).is_file():
            return rc
    return None

_QLIB = None


def _qlib():
    global _QLIB
    if _QLIB is not None:
        return _QLIB
    lib_path = resolve_kernel_so("libqwen_tp4_ops.so")
    lib = ctypes.CDLL(str(lib_path))
    vp_p = ctypes.POINTER(ctypes.c_void_p)
    i_p = ctypes.POINTER(ctypes.c_int)

    lib.qwen_ar_create.argtypes = [ctypes.c_int, i_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.qwen_ar_create.restype = ctypes.c_int
    lib.qwen_ar_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen_ar_destroy.restype = ctypes.c_int

    lib.qwen_rmsnorm_batch.argtypes = [
        ctypes.c_int, i_p, vp_p, vp_p, vp_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, vp_p,
    ]
    lib.qwen_rmsnorm_batch.restype = ctypes.c_int

    lib.qwen_qkv_qknorm_rope_batch.argtypes = [
        ctypes.c_int, i_p, vp_p, vp_p, vp_p, vp_p, vp_p, vp_p, vp_p, vp_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, vp_p,
    ]
    lib.qwen_qkv_qknorm_rope_batch.restype = ctypes.c_int

    lib.qwen_swiglu_batch.argtypes = [ctypes.c_int, i_p, vp_p, vp_p, ctypes.c_int, ctypes.c_int, vp_p]
    lib.qwen_swiglu_batch.restype = ctypes.c_int

    lib.qwen_nvfp4_linear_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, i_p,
        vp_p, vp_p, vp_p, vp_p, vp_p,
        vp_p, vp_p, vp_p,
        vp_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp_p,
    ]
    lib.qwen_nvfp4_linear_batch.restype = ctypes.c_int

    lib.qwen_p2p_allreduce_res_rmsnorm_batch.argtypes = [
        ctypes.c_void_p, vp_p, vp_p, vp_p, vp_p, vp_p, vp_p, vp_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, vp_p,
    ]
    lib.qwen_p2p_allreduce_res_rmsnorm_batch.restype = ctypes.c_int

    _QLIB = lib
    return lib


def _import_qwen_transformers():
    from transformers import Qwen2TokenizerFast, Qwen3VLConfig, Qwen3VLProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLModel,
        Qwen3VLTextRotaryEmbedding,
        Qwen3VLVisionModel,
        apply_rotary_pos_emb,
    )

    return (
        Qwen2TokenizerFast,
        Qwen3VLConfig,
        Qwen3VLProcessor,
        Qwen3VLModel,
        Qwen3VLTextRotaryEmbedding,
        Qwen3VLVisionModel,
        apply_rotary_pos_emb,
    )


def _fp8_mm(x_bf16: torch.Tensor, w_fp8_t: torch.Tensor, w_scale_1n: torch.Tensor) -> torch.Tensor:
    """Rowwise-FP8 linear: x [..., K] bf16 @ w_fp8_t [K, N] col-major fp8 -> [..., N] bf16."""
    orig_shape = x_bf16.shape
    x2 = x_bf16.reshape(-1, orig_shape[-1])
    M, _ = x2.shape
    pad = (-M) % 16
    if pad:
        x2 = F.pad(x2, (0, 0, 0, pad))
    am = x2.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).float()
    xs = am / 448.0
    x_fp8 = (x2.float() / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(x_fp8, w_fp8_t, scale_a=xs, scale_b=w_scale_1n, out_dtype=torch.bfloat16)
    if pad:
        out = out[:M]
    return out.reshape(*orig_shape[:-1], out.shape[-1])


class _PP4QwenLayer:
    __slots__ = ("is_fp8", "in_norm", "post_norm", "q_norm", "k_norm", "wqkv", "wo", "wgu", "wd")

    def __init__(self, f: Any, li: int, is_fp8: bool) -> None:
        self.is_fp8 = is_fp8
        self.in_norm = f.get_tensor(f"l{li}.in_norm")
        self.post_norm = f.get_tensor(f"l{li}.post_norm")
        self.q_norm = f.get_tensor(f"l{li}.q_norm")
        self.k_norm = f.get_tensor(f"l{li}.k_norm")
        if is_fp8:
            self.wqkv = (f.get_tensor(f"l{li}.wqkv.fp8").T, f.get_tensor(f"l{li}.wqkv.s"))
            self.wo = (f.get_tensor(f"l{li}.wo.fp8").T, f.get_tensor(f"l{li}.wo.s"))
            self.wgu = (f.get_tensor(f"l{li}.wgu.fp8").T, f.get_tensor(f"l{li}.wgu.s"))
            self.wd = (f.get_tensor(f"l{li}.wd.fp8").T, f.get_tensor(f"l{li}.wd.s"))
        else:
            self.wqkv = (f.get_tensor(f"l{li}.wqkv.q"), f.get_tensor(f"l{li}.wqkv.sf"), f.get_tensor(f"l{li}.wqkv.sg"))
            self.wo = (f.get_tensor(f"l{li}.wo.q"), f.get_tensor(f"l{li}.wo.sf"), f.get_tensor(f"l{li}.wo.sg"))
            self.wgu = (f.get_tensor(f"l{li}.wgu.q"), f.get_tensor(f"l{li}.wgu.sf"), f.get_tensor(f"l{li}.wgu.sg"))
            self.wd = (f.get_tensor(f"l{li}.wd.q"), f.get_tensor(f"l{li}.wd.sf"), f.get_tensor(f"l{li}.wd.sg"))


class _NVFP4QwenLayer:
    __slots__ = (
        "in_norm", "post_norm", "q_norm", "k_norm",
        "wqkv_q", "wqkv_sf", "wqkv_sg",
        "wo_q", "wo_sf", "wo_sg",
        "wgu_q", "wgu_sf", "wgu_sg",
        "wd_q", "wd_sf", "wd_sg",
    )

    def __init__(self, f: Any, li: int) -> None:
        self.in_norm = f.get_tensor(f"l{li}.in_norm")
        self.post_norm = f.get_tensor(f"l{li}.post_norm")
        self.q_norm = f.get_tensor(f"l{li}.q_norm")
        self.k_norm = f.get_tensor(f"l{li}.k_norm")
        self.wqkv_q = f.get_tensor(f"l{li}.wqkv.q")
        self.wqkv_sf = f.get_tensor(f"l{li}.wqkv.sf")
        self.wqkv_sg = f.get_tensor(f"l{li}.wqkv.sg")
        self.wo_q = f.get_tensor(f"l{li}.wo.q")
        self.wo_sf = f.get_tensor(f"l{li}.wo.sf")
        self.wo_sg = f.get_tensor(f"l{li}.wo.sg")
        self.wgu_q = f.get_tensor(f"l{li}.wgu.q")
        self.wgu_sf = f.get_tensor(f"l{li}.wgu.sf")
        self.wgu_sg = f.get_tensor(f"l{li}.wgu.sg")
        self.wd_q = f.get_tensor(f"l{li}.wd.q")
        self.wd_sf = f.get_tensor(f"l{li}.wd.sf")
        self.wd_sg = f.get_tensor(f"l{li}.wd.sg")


class _FP8QwenLayer:
    __slots__ = (
        "in_norm", "post_norm", "q_norm", "k_norm",
        "wqkv_t", "wqkv_s", "wo_t", "wo_s",
        "wgu_t", "wgu_s", "wd_t", "wd_s",
    )

    def __init__(self, f: Any, li: int) -> None:
        self.in_norm = f.get_tensor(f"l{li}.in_norm")
        self.post_norm = f.get_tensor(f"l{li}.post_norm")
        self.q_norm = f.get_tensor(f"l{li}.q_norm")
        self.k_norm = f.get_tensor(f"l{li}.k_norm")
        self.wqkv_t = f.get_tensor(f"l{li}.wqkv.fp8").T
        self.wqkv_s = f.get_tensor(f"l{li}.wqkv.s")
        self.wo_t = f.get_tensor(f"l{li}.wo.fp8").T
        self.wo_s = f.get_tensor(f"l{li}.wo.s")
        self.wgu_t = f.get_tensor(f"l{li}.wgu.fp8").T
        self.wgu_s = f.get_tensor(f"l{li}.wgu.s")
        self.wd_t = f.get_tensor(f"l{li}.wd.fp8").T
        self.wd_s = f.get_tensor(f"l{li}.wd.s")


def _compute_qwen_rope_index(
    config: Any,
    visual: Any,
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
) -> torch.Tensor:
    _, _, _, Qwen3VLModel, _, _, _ = _import_qwen_transformers()
    shim = object.__new__(Qwen3VLModel)
    shim.config = config
    shim._modules = {"visual": visual}
    pos_ids, _ = Qwen3VLModel.get_rope_index(
        shim,
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        attention_mask=attention_mask,
    )
    return pos_ids


class Qwen3VLNVFP4PP4Encoder4GPU:
    """Co-resident 4-GPU PP4 SM120 NVFP4-RHT16 (+ L0..2 FP8) + 4-Graph Qwen3-VL Encoder."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        h3_root: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        *,
        graph_len: int = 128,
        cache_size: int = 128,
    ) -> None:
        (
            Qwen2TokenizerFast,
            Qwen3VLConfig,
            Qwen3VLProcessor,
            _,
            Qwen3VLTextRotaryEmbedding,
            Qwen3VLVisionModel,
            _,
        ) = _import_qwen_transformers()

        t0 = time.perf_counter()
        resolved_pp4 = _find_qwen_manifest_dir(model_dir, "qwen_nvfp4_pp4_manifest.json", "qwen3vl_50l_nvfp4_pp4")
        if resolved_pp4 is not None:
            self.model_dir = resolved_pp4
        elif model_dir is not None:
            self.model_dir = Path(model_dir)
        else:
            self.model_dir = resolve_realita_nvfp4_dir() / "qwen3vl_50l_nvfp4_pp4"
        self.h3_root = Path(h3_root) if h3_root is not None else resolve_h3_model_dir()
        self.devs = tuple(int(d) for d in devs)
        assert len(self.devs) == 4
        self.graph_len = int(graph_len)
        assert self.graph_len % 128 == 0

        manifest = json.loads((self.model_dir / "qwen_nvfp4_pp4_manifest.json").read_text())
        self.stage_ranges: list[tuple[int, int]] = [tuple(r) for r in manifest["stage_ranges"]]
        self.num_layers = int(manifest["num_layers"])
        self.fp8_first_n = int(manifest.get("fp8_first_n", 3))
        self.do_rht = 1 if manifest.get("do_rht", True) else 0

        self.config = Qwen3VLConfig.from_pretrained(self.model_dir, local_files_only=True)
        tc = self.config.text_config
        self.hidden_size = int(tc.hidden_size)
        self.n_heads = int(tc.num_attention_heads)
        self.n_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(tc.head_dim)
        self.rms_eps = float(tc.rms_norm_eps)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.qkv_dim = self.q_dim + 2 * self.kv_dim
        self.inter_dim = int(tc.intermediate_size)
        self.image_token_id = int(self.config.image_token_id)

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(self.h3_root), subfolder="tokenizer", local_files_only=True)
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(self.h3_root), subfolder="processor", tokenizer_type="qwen2", local_files_only=True
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config=tc).to(f"cuda:{self.devs[0]}")

        with safe_open(str(self.model_dir / manifest["embed_file"]), framework="pt", device="cpu") as f:
            self.embed_weight_cpu = f.get_tensor("embed_tokens.weight")

        self.visual = Qwen3VLVisionModel._from_config(self.config.vision_config)
        vis_sd = {}
        with safe_open(str(self.model_dir / manifest["visual_file"]), framework="pt", device="cpu") as f:
            for k in f.keys():
                vis_sd[k] = f.get_tensor(k)
        self.visual.load_state_dict(vis_sd, strict=True, assign=True)
        self.visual.requires_grad_(False).eval()
        del vis_sd

        self._dev_arr = (ctypes.c_int * 4)(*self.devs)
        self._eng_handle = ctypes.c_void_p()
        _check(_nvfp4_lib().realita_engine_create(4, self._dev_arr, ctypes.byref(self._eng_handle)), "qwen_pp4_eng")
        _check(_nvfp4_lib().realita_enable_p2p(4, self._dev_arr), "qwen_pp4_p2p")

        self.stages: list[list[tuple[int, _PP4QwenLayer]]] = [[] for _ in range(4)]

        def _load_stage(si: int) -> None:
            dev = self.devs[si]
            l0, l1 = self.stage_ranges[si]
            fn = self.model_dir / manifest["stage_files"][si]
            with torch.cuda.device(dev):
                with safe_open(str(fn), framework="pt", device=f"cuda:{dev}") as f:
                    self.stages[si] = [(li, _PP4QwenLayer(f, li, is_fp8=(li < self.fp8_first_n))) for li in range(l0, l1)]
                torch.cuda.synchronize(dev)

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_load_stage, range(4)))

        self._streams: list[torch.cuda.Stream] = []
        self._g_bufs: list[dict[str, torch.Tensor]] = []
        self._graphs: list[torch.cuda.CUDAGraph] = []
        self._events: list[torch.cuda.Event] = []
        S = self.graph_len
        with torch.cuda.device(self.devs[0]):
            pos128 = torch.arange(S, dtype=torch.long, device=f"cuda:{self.devs[0]}").view(1, 1, S).expand(3, 1, S)
            dummy = torch.empty((1, S, self.hidden_size), dtype=torch.bfloat16, device=f"cuda:{self.devs[0]}")
            cos128, sin128 = self.rotary_emb(dummy, pos128)
            cos128_f = cos128[0].float().contiguous()
            sin128_f = sin128[0].float().contiguous()
            self._out_buf0 = torch.empty((S, self.hidden_size), dtype=torch.bfloat16, device=f"cuda:{self.devs[0]}")

        for si, d in enumerate(self.devs):
            dev = torch.device(f"cuda:{d}")
            with torch.inference_mode(), torch.cuda.device(dev):
                st = torch.cuda.Stream(device=dev)
                bufs = self._alloc_stage_bufs(dev, S)
                bufs["cos"].copy_(cos128_f.to(dev))
                bufs["sin"].copy_(sin128_f.to(dev))
                st.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(st):
                    for _ in range(2):
                        self._run_stage_inplace(si, d, st, bufs, S)
                st.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st):
                    self._run_stage_inplace(si, d, st, bufs, S)
                st.synchronize()
                self._streams.append(st)
                self._g_bufs.append(bufs)
                self._graphs.append(g)
                self._events.append(torch.cuda.Event())

        self._text_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._cache_size = int(cache_size)
        vram = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Qwen3VLNVFP4PP4Encoder4GPU] Ready ({self.num_layers}L PP4 NVFP4-RHT16 + L0..{self.fp8_first_n - 1} FP8, "
            f"4-Graph S={self.graph_len}, CPU embed+visual) in {self.load_s}s | total VRAM/GPU={vram} GiB",
            flush=True,
        )

    def _alloc_stage_bufs(self, dev: torch.device, S: int) -> dict[str, torch.Tensor]:
        Mp = ((S + 127) // 128) * 128
        max_k = self.inter_dim
        return {
            "x": torch.zeros((Mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
            "norm": torch.empty((Mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
            "qkv": torch.empty((Mp, self.qkv_dim), dtype=torch.bfloat16, device=dev),
            "q": torch.empty((self.n_heads, S, self.head_dim), dtype=torch.bfloat16, device=dev),
            "k": torch.empty((self.n_kv_heads, S, self.head_dim), dtype=torch.bfloat16, device=dev),
            "v": torch.empty((self.n_kv_heads, S, self.head_dim), dtype=torch.bfloat16, device=dev),
            "ao": torch.empty((Mp, self.q_dim), dtype=torch.bfloat16, device=dev),
            "gu": torch.empty((Mp, 2 * self.inter_dim), dtype=torch.bfloat16, device=dev),
            "act": torch.empty((Mp, self.inter_dim), dtype=torch.bfloat16, device=dev),
            "out": torch.empty((Mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
            "cos": torch.empty((S, self.head_dim), dtype=torch.float32, device=dev),
            "sin": torch.empty((S, self.head_dim), dtype=torch.float32, device=dev),
            "xq": torch.empty((Mp, max_k // 2), dtype=torch.uint8, device=dev),
            "xsf": torch.empty((Mp * (max_k // 16),), dtype=torch.uint8, device=dev),
            "amax": torch.empty((1,), dtype=torch.float32, device=dev),
            "sglob": torch.empty((1,), dtype=torch.float32, device=dev),
        }

    def _nvfp4_lin_1gpu(
        self, dev_idx: int, st_ptr: int, bufs: dict[str, torch.Tensor],
        x_in: torch.Tensor, w_tup: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        out_buf: torch.Tensor, S: int, N: int, K: int, Mp: int,
    ) -> None:
        lib = _nvfp4_lib()
        _check(lib.realita_quantize_rht16(
            dev_idx, x_in.data_ptr(), bufs["xq"].data_ptr(), bufs["xsf"].data_ptr(),
            bufs["amax"].data_ptr(), bufs["sglob"].data_ptr(), S, K, Mp, self.do_rht, st_ptr,
        ), "qwen_pp4_quant")
        _check(lib.realita_gemm(
            self._eng_handle, dev_idx,
            bufs["xq"].data_ptr(), bufs["xsf"].data_ptr(), bufs["sglob"].data_ptr(),
            w_tup[0].data_ptr(), w_tup[1].data_ptr(), w_tup[2].data_ptr(),
            out_buf.data_ptr(), Mp, N, K, 0, 0, 0, st_ptr,
        ), "qwen_pp4_gemm")

    def _run_stage_inplace(
        self,
        si: int,
        dev_idx: int,
        st: torch.cuda.Stream,
        bufs: dict[str, torch.Tensor],
        S: int,
        visual_mask_1d: torch.Tensor | None = None,
        ds_feats: list[torch.Tensor] | None = None,
    ) -> None:
        Mp = ((S + 127) // 128) * 128
        D = self.hidden_size
        qlib = _qlib()
        d_arr = (ctypes.c_int * 1)(dev_idx)
        st_ptr = st.cuda_stream
        vp_st = (ctypes.c_void_p * 1)(st_ptr)
        vp_x = (ctypes.c_void_p * 1)(bufs["x"].data_ptr())
        vp_norm = (ctypes.c_void_p * 1)(bufs["norm"].data_ptr())
        vp_qkv = (ctypes.c_void_p * 1)(bufs["qkv"].data_ptr())
        vp_cos = (ctypes.c_void_p * 1)(bufs["cos"].data_ptr())
        vp_sin = (ctypes.c_void_p * 1)(bufs["sin"].data_ptr())
        vp_q = (ctypes.c_void_p * 1)(bufs["q"].data_ptr())
        vp_k = (ctypes.c_void_p * 1)(bufs["k"].data_ptr())
        vp_v = (ctypes.c_void_p * 1)(bufs["v"].data_ptr())
        vp_gu = (ctypes.c_void_p * 1)(bufs["gu"].data_ptr())
        vp_act = (ctypes.c_void_p * 1)(bufs["act"].data_ptr())

        x_s = bufs["x"][:S]
        norm_s = bufs["norm"][:S]
        ao_s = bufs["ao"][:S]
        act_s = bufs["act"][:S]
        q_v = bufs["q"].unsqueeze(0)
        k_v = bufs["k"].unsqueeze(0)
        v_v = bufs["v"].unsqueeze(0)

        for li, blk in self.stages[si]:
            vp_in = (ctypes.c_void_p * 1)(blk.in_norm.data_ptr())
            vp_pn = (ctypes.c_void_p * 1)(blk.post_norm.data_ptr())
            vp_qn = (ctypes.c_void_p * 1)(blk.q_norm.data_ptr())
            vp_kn = (ctypes.c_void_p * 1)(blk.k_norm.data_ptr())

            _check(qlib.qwen_rmsnorm_batch(1, d_arr, vp_x, vp_in, vp_norm, S, D, self.rms_eps, vp_st), "rmsnorm1")
            if blk.is_fp8:
                bufs["qkv"][:S].copy_(_fp8_mm(norm_s, blk.wqkv[0], blk.wqkv[1]))
            else:
                self._nvfp4_lin_1gpu(dev_idx, st_ptr, bufs, bufs["norm"], blk.wqkv, bufs["qkv"], S, self.qkv_dim, D, Mp)

            _check(qlib.qwen_qkv_qknorm_rope_batch(
                1, d_arr, vp_qkv, vp_qn, vp_kn, vp_cos, vp_sin, vp_q, vp_k, vp_v,
                S, self.n_heads, self.n_kv_heads, self.rms_eps, vp_st,
            ), "qknorm_rope")
            ao = F.scaled_dot_product_attention(q_v, k_v, v_v, is_causal=True, enable_gqa=True)
            ao_s.copy_(ao[0].transpose(0, 1).reshape(S, self.q_dim))

            if blk.is_fp8:
                x_s.add_(_fp8_mm(ao_s, blk.wo[0], blk.wo[1]))
            else:
                self._nvfp4_lin_1gpu(dev_idx, st_ptr, bufs, bufs["ao"], blk.wo, bufs["out"], S, D, self.q_dim, Mp)
                x_s.add_(bufs["out"][:S])

            _check(qlib.qwen_rmsnorm_batch(1, d_arr, vp_x, vp_pn, vp_norm, S, D, self.rms_eps, vp_st), "rmsnorm2")
            if blk.is_fp8:
                bufs["gu"][:S].copy_(_fp8_mm(norm_s, blk.wgu[0], blk.wgu[1]))
            else:
                self._nvfp4_lin_1gpu(dev_idx, st_ptr, bufs, bufs["norm"], blk.wgu, bufs["gu"], S, 2 * self.inter_dim, D, Mp)

            _check(qlib.qwen_swiglu_batch(1, d_arr, vp_gu, vp_act, S, self.inter_dim, vp_st), "swiglu")

            if blk.is_fp8:
                x_s.add_(_fp8_mm(act_s, blk.wd[0], blk.wd[1]))
            else:
                self._nvfp4_lin_1gpu(dev_idx, st_ptr, bufs, bufs["act"], blk.wd, bufs["out"], S, D, self.inter_dim, Mp)
                x_s.add_(bufs["out"][:S])

            if ds_feats is not None and visual_mask_1d is not None and li < len(ds_feats):
                x_s[visual_mask_1d] = x_s[visual_mask_1d] + ds_feats[li]

    @torch.inference_mode()
    def _run_128_graphed(self, hidden_128: torch.Tensor) -> torch.Tensor:
        S = self.graph_len
        nbytes = S * self.hidden_size * 2
        d0 = self.devs[0]

        with torch.cuda.device(d0):
            self._streams[0].wait_stream(torch.cuda.current_stream(d0))
            with torch.cuda.stream(self._streams[0]):
                self._g_bufs[0]["x"][:S].copy_(hidden_128[0], non_blocking=True)
                self._graphs[0].replay()
                self._events[0].record(self._streams[0])

        for si in range(1, 4):
            d_cur = self.devs[si]
            d_prev = self.devs[si - 1]
            st = self._streams[si]
            with torch.cuda.device(d_cur), torch.cuda.stream(st):
                st.wait_event(self._events[si - 1])
                _peer_copy_async(self._g_bufs[si]["x"], d_cur, self._g_bufs[si - 1]["x"], d_prev, nbytes, st)
                self._graphs[si].replay()
                self._events[si].record(st)

        with torch.cuda.device(d0), torch.cuda.stream(self._streams[0]):
            self._streams[0].wait_event(self._events[3])
            _peer_copy_async(self._out_buf0, d0, self._g_bufs[3]["x"], self.devs[3], nbytes, self._streams[0])
            ev_done = torch.cuda.Event()
            ev_done.record(self._streams[0])
        with torch.cuda.device(d0):
            torch.cuda.current_stream(d0).wait_event(ev_done)
            return self._out_buf0.clone().unsqueeze(0)

    @torch.inference_mode()
    def _run_50_layers_eager(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        _, S, _ = hidden.shape
        d0 = self.devs[0]
        with torch.cuda.device(d0):
            cos0, sin0 = self.rotary_emb(hidden, position_ids.to(d0))
            cos_f = cos0[0].float().contiguous()
            sin_f = sin0[0].float().contiguous()
            cur_x = hidden[0].contiguous()

        m1d = visual_pos_masks[0] if visual_pos_masks is not None else None
        for si, d in enumerate(self.devs):
            dev = torch.device(f"cuda:{d}")
            with torch.cuda.device(dev):
                st = torch.cuda.current_stream(dev)
                bufs = self._alloc_stage_bufs(dev, S)
                bufs["x"][:S].copy_(cur_x.to(dev))
                bufs["cos"].copy_(cos_f.to(dev))
                bufs["sin"].copy_(sin_f.to(dev))
                self._run_stage_inplace(
                    si, d, st, bufs, S,
                    visual_mask_1d=(m1d if si == 0 else None),
                    ds_feats=(deepstack_visual_embeds if si == 0 else None),
                )
                cur_x = bufs["x"][:S].clone()
                del bufs
                torch.cuda.empty_cache()

        return cur_x.to(f"cuda:{d0}").unsqueeze(0)

    @torch.inference_mode()
    def encode_text(self, prompt: str, *, bucket_len: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        ckey = f"{bucket_len}:{prompt}"
        cached = self._text_cache.get(ckey)
        if cached is not None:
            self._text_cache.move_to_end(ckey)
            dev0 = f"cuda:{self.devs[0]}"
            return cached[0].to(dev0), cached[1].to(dev0)

        token_ids = list(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        real_len = len(token_ids)
        use_graph = (bucket_len > 0 and real_len <= self.graph_len)
        if use_graph:
            if not hasattr(self, "_pad_nl"):
                self._pad_nl = self.tokenizer.encode(chr(10), add_special_tokens=False)[-1]
            if real_len < self.graph_len:
                token_ids = token_ids + [self._pad_nl] * (self.graph_len - real_len)

        dev0 = torch.device(f"cuda:{self.devs[0]}")
        ids_cpu = torch.tensor([token_ids], dtype=torch.long)
        S = ids_cpu.shape[1]
        hidden = F.embedding(ids_cpu, self.embed_weight_cpu).to(dev0, dtype=torch.bfloat16)

        if use_graph and S == self.graph_len:
            embeds = self._run_128_graphed(hidden)[:, :real_len].contiguous().to(torch.bfloat16)
        else:
            pos_ids = torch.arange(S, dtype=torch.long, device=dev0).view(1, 1, S).expand(3, 1, S)
            embeds = self._run_50_layers_eager(hidden, pos_ids).to(torch.bfloat16)

        tags = torch.ones((real_len,), dtype=torch.long, device=dev0)
        self._text_cache[ckey] = (embeds.cpu(), tags.cpu())
        while len(self._text_cache) > self._cache_size:
            self._text_cache.popitem(last=False)
        return embeds, tags

    @torch.inference_mode()
    def encode_reference_prompt(
        self,
        prompt: str,
        reference_images: list[Any],
        num_audio_references: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        build_image_presentation = require_sensenova_realita("packing").build_image_presentation
        vision = self.processor.image_processor(images=reference_images, return_tensors="pt")
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge_size = self.processor.image_processor.merge_size ** 2
        image_token_counts = [int(grid.prod()) // merge_size for grid in image_grid_thw]
        token_ids, token_tags = build_image_presentation(
            self.tokenizer, prompt, image_token_counts, num_audio_references
        )
        dev0 = torch.device(f"cuda:{self.devs[0]}")
        dev_vis = torch.device(f"cuda:{self.devs[-1]}")

        ids_cpu = torch.tensor([token_ids], dtype=torch.long)
        input_ids = ids_cpu.to(dev0)
        mm_token_type_ids = torch.tensor(
            self.processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=dev0
        )
        attn_mask = torch.ones_like(input_ids)

        with torch.cuda.device(dev_vis):
            self.visual.to(dev_vis)
            try:
                vis_out = self.visual(
                    pixel_values.to(dev_vis, dtype=torch.bfloat16),
                    grid_thw=image_grid_thw.to(dev_vis),
                    return_dict=True,
                )
                img_embeds = vis_out.pooler_output.to(dev0, dtype=torch.bfloat16)
                ds_feats = [f.to(dev0, dtype=torch.bfloat16) for f in vis_out.deepstack_features]
            finally:
                self.visual.to("cpu")
                torch.cuda.empty_cache()

        with torch.cuda.device(dev0):
            hidden = F.embedding(ids_cpu, self.embed_weight_cpu).to(dev0, dtype=torch.bfloat16)
            image_mask = (input_ids == self.image_token_id)
            hidden = hidden.masked_scatter(image_mask.unsqueeze(-1).expand_as(hidden), img_embeds)
            pos_ids = _compute_qwen_rope_index(
                self.config, self.visual, input_ids, image_grid_thw.to(dev0), attn_mask, mm_token_type_ids
            )

        embeds = self._run_50_layers_eager(hidden, pos_ids, visual_pos_masks=image_mask, deepstack_visual_embeds=ds_feats)
        tags = torch.tensor(token_tags, dtype=torch.long, device=dev0)
        return embeds.to(torch.bfloat16), tags

    def close(self) -> None:
        self._graphs.clear()
        self._g_bufs.clear()
        if self._eng_handle is not None:
            _nvfp4_lib().realita_engine_destroy(self._eng_handle)
            self._eng_handle = None


class Qwen3VLNVFP4TP4Encoder:
    """Co-resident 4-GPU TP4 50-layer SM120 NVFP4-RHT16 Qwen3-VL encoder matching SenseNova-Realita."""

    def __init__(
        self,
        nvfp4_dir: str | Path | None = None,
        h3_root: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        *,
        max_seq_len: int = 2048,
        cache_size: int = 128,
    ) -> None:
        (
            Qwen2TokenizerFast,
            Qwen3VLConfig,
            Qwen3VLProcessor,
            _,
            Qwen3VLTextRotaryEmbedding,
            Qwen3VLVisionModel,
            _,
        ) = _import_qwen_transformers()

        t0 = time.perf_counter()
        resolved_tp4 = _find_qwen_manifest_dir(nvfp4_dir, "qwen_nvfp4_manifest.json", "qwen3vl_50l_nvfp4_tp4")
        if resolved_tp4 is not None:
            self.nvfp4_dir = resolved_tp4
        elif nvfp4_dir is not None:
            self.nvfp4_dir = Path(nvfp4_dir)
        else:
            self.nvfp4_dir = resolve_realita_nvfp4_dir() / "qwen3vl_50l_nvfp4_tp4"
        self.h3_root = Path(h3_root) if h3_root is not None else resolve_h3_model_dir()
        self.devs = tuple(int(d) for d in devs)
        assert len(self.devs) == 4, f"Expected 4 GPUs, got {self.devs}"
        self.max_seq_len = int(max_seq_len)
        self.max_mp = ((self.max_seq_len + 127) // 128) * 128

        manifest = json.loads((self.nvfp4_dir / "qwen_nvfp4_manifest.json").read_text())
        self.num_layers = int(manifest["num_layers"])
        self.do_rht = 1 if manifest.get("do_rht", True) else 0

        self.config = Qwen3VLConfig.from_pretrained(self.nvfp4_dir, local_files_only=True)
        tc = self.config.text_config
        self.hidden_size = int(tc.hidden_size)
        self.n_heads = int(tc.num_attention_heads)
        self.n_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(tc.head_dim)
        self.rms_eps = float(tc.rms_norm_eps)
        self.n_q_loc = self.n_heads // 4
        self.n_kv_loc = self.n_kv_heads // 4
        self.q_loc = self.n_q_loc * self.head_dim
        self.kv_loc = self.n_kv_loc * self.head_dim
        self.qkv_loc = self.q_loc + 2 * self.kv_loc
        self.inter_loc = int(tc.intermediate_size) // 4
        self.image_token_id = int(self.config.image_token_id)

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(
            str(self.h3_root), subfolder="tokenizer", local_files_only=True
        )
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(self.h3_root), subfolder="processor", tokenizer_type="qwen2", local_files_only=True
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config=tc).to(f"cuda:{self.devs[0]}")

        with safe_open(str(self.nvfp4_dir / manifest["embed_file"]), framework="pt", device="cpu") as f:
            self.embed_weight_cpu = f.get_tensor("embed_tokens.weight")

        self.visual = Qwen3VLVisionModel._from_config(self.config.vision_config)
        vis_sd = {}
        with safe_open(str(self.nvfp4_dir / manifest["visual_file"]), framework="pt", device="cpu") as f:
            for k in f.keys():
                vis_sd[k] = f.get_tensor(k)
        self.visual.load_state_dict(vis_sd, strict=True, assign=True)
        self.visual.requires_grad_(False).eval()
        del vis_sd

        self._dev_arr = (ctypes.c_int * 4)(*self.devs)
        self._eng_handle = ctypes.c_void_p()
        _check(_nvfp4_lib().realita_engine_create(4, self._dev_arr, ctypes.byref(self._eng_handle)), "qwen_eng_create")
        self._ar_state = ctypes.c_void_p()
        _check(_qlib().qwen_ar_create(4, self._dev_arr, ctypes.byref(self._ar_state)), "qwen_ar_create")

        self.layers_by_rank: list[list[_NVFP4QwenLayer]] = [[] for _ in range(4)]

        def _load_rank(t: int) -> None:
            dev = self.devs[t]
            fn = self.nvfp4_dir / manifest["tp_files"][t]
            with torch.cuda.device(dev):
                with safe_open(str(fn), framework="pt", device=f"cuda:{dev}") as f:
                    self.layers_by_rank[t] = [_NVFP4QwenLayer(f, li) for li in range(self.num_layers)]
                torch.cuda.synchronize(dev)

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_load_rank, range(4)))

        self.streams: list[torch.cuda.Stream] = []
        self._bufs: list[dict[str, torch.Tensor]] = []
        max_k = max(self.hidden_size, self.inter_loc)
        for d in self.devs:
            dev = torch.device(f"cuda:{d}")
            with torch.cuda.device(dev):
                self.streams.append(torch.cuda.Stream(device=dev))
                self._bufs.append({
                    "x": torch.empty((self.max_mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "norm": torch.empty((self.max_mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "qkv": torch.empty((self.max_mp, self.qkv_loc), dtype=torch.bfloat16, device=dev),
                    "q": torch.empty((self.n_q_loc, self.max_seq_len, self.head_dim), dtype=torch.bfloat16, device=dev),
                    "k": torch.empty((self.n_kv_loc, self.max_seq_len, self.head_dim), dtype=torch.bfloat16, device=dev),
                    "v": torch.empty((self.n_kv_loc, self.max_seq_len, self.head_dim), dtype=torch.bfloat16, device=dev),
                    "ao": torch.empty((self.max_mp, self.q_loc), dtype=torch.bfloat16, device=dev),
                    "gu": torch.empty((self.max_mp, 2 * self.inter_loc), dtype=torch.bfloat16, device=dev),
                    "act": torch.empty((self.max_mp, self.inter_loc), dtype=torch.bfloat16, device=dev),
                    "partial": torch.empty((self.max_mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "peer0": torch.empty((self.max_mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "peer1": torch.empty((self.max_mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "peer2": torch.empty((self.max_mp, self.hidden_size), dtype=torch.bfloat16, device=dev),
                    "cos": torch.empty((self.max_seq_len, self.head_dim), dtype=torch.float32, device=dev),
                    "sin": torch.empty((self.max_seq_len, self.head_dim), dtype=torch.float32, device=dev),
                    "xq": torch.empty((self.max_mp, max_k // 2), dtype=torch.uint8, device=dev),
                    "xsf": torch.empty((self.max_mp * (max_k // 16),), dtype=torch.uint8, device=dev),
                    "amax": torch.empty((1,), dtype=torch.float32, device=dev),
                    "sglob": torch.empty((1,), dtype=torch.float32, device=dev),
                })

        VP4 = ctypes.c_void_p * 4
        self._vp_streams = VP4(*[st.cuda_stream for st in self.streams])
        self._vp = {k: VP4(*[b[k].data_ptr() for b in self._bufs]) for k in self._bufs[0].keys()}
        self._lp: list[dict[str, Any]] = []
        for li in range(self.num_layers):
            blks = [self.layers_by_rank[t][li] for t in range(4)]
            self._lp.append({
                "in_norm": VP4(*[b.in_norm.data_ptr() for b in blks]),
                "post_norm": VP4(*[b.post_norm.data_ptr() for b in blks]),
                "q_norm": VP4(*[b.q_norm.data_ptr() for b in blks]),
                "k_norm": VP4(*[b.k_norm.data_ptr() for b in blks]),
                "wqkv_q": VP4(*[b.wqkv_q.data_ptr() for b in blks]),
                "wqkv_sf": VP4(*[b.wqkv_sf.data_ptr() for b in blks]),
                "wqkv_sg": VP4(*[b.wqkv_sg.data_ptr() for b in blks]),
                "wo_q": VP4(*[b.wo_q.data_ptr() for b in blks]),
                "wo_sf": VP4(*[b.wo_sf.data_ptr() for b in blks]),
                "wo_sg": VP4(*[b.wo_sg.data_ptr() for b in blks]),
                "wgu_q": VP4(*[b.wgu_q.data_ptr() for b in blks]),
                "wgu_sf": VP4(*[b.wgu_sf.data_ptr() for b in blks]),
                "wgu_sg": VP4(*[b.wgu_sg.data_ptr() for b in blks]),
                "wd_q": VP4(*[b.wd_q.data_ptr() for b in blks]),
                "wd_sf": VP4(*[b.wd_sf.data_ptr() for b in blks]),
                "wd_sg": VP4(*[b.wd_sg.data_ptr() for b in blks]),
            })

        self._text_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._cache_size = int(cache_size)
        vram = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Qwen3VLNVFP4TP4Encoder] Ready ({self.num_layers}L TP4 NVFP4-RHT16 across devs={self.devs}, "
            f"CPU embed+visual) in {self.load_s}s | total VRAM/GPU={vram} GiB",
            flush=True,
        )

    @torch.inference_mode()
    def _run_50_layers(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        _, S, D = hidden.shape
        assert S <= self.max_seq_len, f"S={S} exceeds max_seq_len={self.max_seq_len}"
        Mp = ((S + 127) // 128) * 128
        dev0 = self.devs[0]
        qlib = _qlib()
        vp = self._vp
        st_vp = self._vp_streams

        with torch.cuda.device(dev0):
            cos0, sin0 = self.rotary_emb(hidden, position_ids.to(dev0))
            cos_f = cos0[0].float().contiguous()
            sin_f = sin0[0].float().contiguous()
            h0 = hidden[0].contiguous()
            ev_init = torch.cuda.Event()
            ev_init.record(torch.cuda.current_stream(dev0))

        ds_by_rank = None
        mask_by_rank = None
        if deepstack_visual_embeds is not None and visual_pos_masks is not None:
            m1d = visual_pos_masks[0]
            mask_by_rank = [m1d.to(f"cuda:{d}") for d in self.devs]
            ds_by_rank = [[f.to(f"cuda:{d}", dtype=torch.bfloat16) for f in deepstack_visual_embeds] for d in self.devs]

        for t, d in enumerate(self.devs):
            st = self.streams[t]
            with torch.cuda.device(d), torch.cuda.stream(st):
                st.wait_event(ev_init)
                self._bufs[t]["x"][:S].copy_(h0, non_blocking=True)
                self._bufs[t]["cos"][:S].copy_(cos_f, non_blocking=True)
                self._bufs[t]["sin"][:S].copy_(sin_f, non_blocking=True)

        _check(qlib.qwen_rmsnorm_batch(
            4, self._dev_arr, vp["x"], self._lp[0]["in_norm"], vp["norm"], S, D, self.rms_eps, st_vp
        ), "qwen_l0_norm")

        has_ds = ds_by_rank is not None
        n_ds = len(deepstack_visual_embeds) if has_ds else 0

        for li in range(self.num_layers):
            lp = self._lp[li]
            _check(qlib.qwen_nvfp4_linear_batch(
                self._eng_handle, 4, self._dev_arr,
                vp["norm"], vp["xq"], vp["xsf"], vp["amax"], vp["sglob"],
                lp["wqkv_q"], lp["wqkv_sf"], lp["wqkv_sg"],
                vp["qkv"], S, self.qkv_loc, D, Mp, self.do_rht, st_vp,
            ), "qwen_qkv")

            _check(qlib.qwen_qkv_qknorm_rope_batch(
                4, self._dev_arr, vp["qkv"], lp["q_norm"], lp["k_norm"],
                vp["cos"], vp["sin"], vp["q"], vp["k"], vp["v"],
                S, self.n_q_loc, self.n_kv_loc, self.rms_eps, st_vp,
            ), "qwen_qknorm_rope")

            for t, d in enumerate(self.devs):
                st = self.streams[t]
                b = self._bufs[t]
                with torch.cuda.device(d), torch.cuda.stream(st):
                    q_v = b["q"].view(-1)[: self.n_q_loc * S * self.head_dim].view(1, self.n_q_loc, S, self.head_dim)
                    k_v = b["k"].view(-1)[: self.n_kv_loc * S * self.head_dim].view(1, self.n_kv_loc, S, self.head_dim)
                    v_v = b["v"].view(-1)[: self.n_kv_loc * S * self.head_dim].view(1, self.n_kv_loc, S, self.head_dim)
                    ao = F.scaled_dot_product_attention(q_v, k_v, v_v, is_causal=True, enable_gqa=True)
                    b["ao"][:S].copy_(ao[0].transpose(0, 1).reshape(S, self.q_loc))

            _check(qlib.qwen_nvfp4_linear_batch(
                self._eng_handle, 4, self._dev_arr,
                vp["ao"], vp["xq"], vp["xsf"], vp["amax"], vp["sglob"],
                lp["wo_q"], lp["wo_sf"], lp["wo_sg"],
                vp["partial"], S, D, self.q_loc, Mp, self.do_rht, st_vp,
            ), "qwen_wo")

            _check(qlib.qwen_p2p_allreduce_res_rmsnorm_batch(
                self._ar_state, vp["x"], vp["partial"], vp["peer0"], vp["peer1"], vp["peer2"],
                lp["post_norm"], vp["norm"], S, D, self.rms_eps, st_vp,
            ), "qwen_ar_attn")

            _check(qlib.qwen_nvfp4_linear_batch(
                self._eng_handle, 4, self._dev_arr,
                vp["norm"], vp["xq"], vp["xsf"], vp["amax"], vp["sglob"],
                lp["wgu_q"], lp["wgu_sf"], lp["wgu_sg"],
                vp["gu"], S, 2 * self.inter_loc, D, Mp, self.do_rht, st_vp,
            ), "qwen_wgu")

            _check(qlib.qwen_swiglu_batch(4, self._dev_arr, vp["gu"], vp["act"], S, self.inter_loc, st_vp), "qwen_swiglu")

            _check(qlib.qwen_nvfp4_linear_batch(
                self._eng_handle, 4, self._dev_arr,
                vp["act"], vp["xq"], vp["xsf"], vp["amax"], vp["sglob"],
                lp["wd_q"], lp["wd_sf"], lp["wd_sg"],
                vp["partial"], S, D, self.inter_loc, Mp, self.do_rht, st_vp,
            ), "qwen_wd")

            inject_ds_now = has_ds and (li < n_ds)
            fuse_next = (li + 1 < self.num_layers) and (not inject_ds_now)
            _check(qlib.qwen_p2p_allreduce_res_rmsnorm_batch(
                self._ar_state, vp["x"], vp["partial"], vp["peer0"], vp["peer1"], vp["peer2"],
                self._lp[li + 1]["in_norm"] if fuse_next else None,
                vp["norm"] if fuse_next else None,
                S, D, self.rms_eps, st_vp,
            ), "qwen_ar_mlp")

            if inject_ds_now:
                for t, d in enumerate(self.devs):
                    st = self.streams[t]
                    with torch.cuda.device(d), torch.cuda.stream(st):
                        xt = self._bufs[t]["x"][:S]
                        xt[mask_by_rank[t]] = xt[mask_by_rank[t]] + ds_by_rank[t][li]
                if li + 1 < self.num_layers:
                    _check(qlib.qwen_rmsnorm_batch(
                        4, self._dev_arr, vp["x"], self._lp[li + 1]["in_norm"], vp["norm"], S, D, self.rms_eps, st_vp
                    ), "qwen_ds_next_norm")

        with torch.cuda.device(dev0):
            ev_done = torch.cuda.Event()
            ev_done.record(self.streams[0])
            torch.cuda.current_stream(dev0).wait_event(ev_done)
            return self._bufs[0]["x"][:S].clone().unsqueeze(0)

    @torch.inference_mode()
    def encode_text(self, prompt: str, *, bucket_len: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        ckey = f"{bucket_len}:{prompt}"
        cached = self._text_cache.get(ckey)
        if cached is not None:
            self._text_cache.move_to_end(ckey)
            dev0 = f"cuda:{self.devs[0]}"
            return cached[0].to(dev0), cached[1].to(dev0)

        token_ids = list(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if bucket_len > 0:
            target = bucket_len if len(token_ids) <= bucket_len else ((len(token_ids) + 63) // 64) * 64
            if not hasattr(self, "_fill_ids"):
                _fill = ("natural", "candid", "clear", "vivid", "crisp", "lively", "real", "fresh", "clean", "sharp")
                self._fill_ids = [self.tokenizer.encode(" " + w, add_special_tokens=False)[-1] for w in _fill]
            fi = 0
            while len(token_ids) < target:
                token_ids.append(self._fill_ids[fi % len(self._fill_ids)])
                fi += 1

        dev0 = torch.device(f"cuda:{self.devs[0]}")
        ids_cpu = torch.tensor([token_ids], dtype=torch.long)
        S = ids_cpu.shape[1]
        hidden = F.embedding(ids_cpu, self.embed_weight_cpu).to(dev0, dtype=torch.bfloat16)
        pos_ids = torch.arange(S, dtype=torch.long, device=dev0).view(1, 1, S).expand(3, 1, S)
        embeds = self._run_50_layers(hidden, pos_ids).to(torch.bfloat16)
        tags = torch.ones((S,), dtype=torch.long, device=dev0)

        self._text_cache[ckey] = (embeds.cpu(), tags.cpu())
        while len(self._text_cache) > self._cache_size:
            self._text_cache.popitem(last=False)
        return embeds, tags

    @torch.inference_mode()
    def encode_reference_prompt(
        self,
        prompt: str,
        reference_images: list[Any],
        num_audio_references: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        build_image_presentation = require_sensenova_realita("packing").build_image_presentation
        vision = self.processor.image_processor(images=reference_images, return_tensors="pt")
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge_size = self.processor.image_processor.merge_size ** 2
        image_token_counts = [int(grid.prod()) // merge_size for grid in image_grid_thw]
        token_ids, token_tags = build_image_presentation(
            self.tokenizer, prompt, image_token_counts, num_audio_references
        )
        dev0 = torch.device(f"cuda:{self.devs[0]}")
        dev_vis = torch.device(f"cuda:{self.devs[-1]}")

        ids_cpu = torch.tensor([token_ids], dtype=torch.long)
        input_ids = ids_cpu.to(dev0)
        mm_token_type_ids = torch.tensor(
            self.processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=dev0
        )
        attn_mask = torch.ones_like(input_ids)

        with torch.cuda.device(dev_vis):
            self.visual.to(dev_vis)
            try:
                vis_out = self.visual(
                    pixel_values.to(dev_vis, dtype=torch.bfloat16),
                    grid_thw=image_grid_thw.to(dev_vis),
                    return_dict=True,
                )
                img_embeds = vis_out.pooler_output.to(dev0, dtype=torch.bfloat16)
                ds_feats = [f.to(dev0, dtype=torch.bfloat16) for f in vis_out.deepstack_features]
            finally:
                self.visual.to("cpu")
                torch.cuda.empty_cache()

        with torch.cuda.device(dev0):
            hidden = F.embedding(ids_cpu, self.embed_weight_cpu).to(dev0, dtype=torch.bfloat16)
            image_mask = (input_ids == self.image_token_id)
            hidden = hidden.masked_scatter(image_mask.unsqueeze(-1).expand_as(hidden), img_embeds)
            pos_ids = _compute_qwen_rope_index(
                self.config, self.visual, input_ids, image_grid_thw.to(dev0), attn_mask, mm_token_type_ids
            )

        embeds = self._run_50_layers(hidden, pos_ids, visual_pos_masks=image_mask, deepstack_visual_embeds=ds_feats)
        tags = torch.tensor(token_tags, dtype=torch.long, device=dev0)
        return embeds.to(torch.bfloat16), tags

    def close(self) -> None:
        if self._ar_state is not None:
            _qlib().qwen_ar_destroy(self._ar_state)
            self._ar_state = None
        if self._eng_handle is not None:
            _nvfp4_lib().realita_engine_destroy(self._eng_handle)
            self._eng_handle = None


class Qwen3VLFP8Encoder4GPU:
    """Co-resident 4-GPU 50-layer Rowwise-FP8 Qwen3-VL encoder matching SenseNova-Realita PromptEncoder."""

    def __init__(
        self,
        fp8_dir: str | Path | None = None,
        h3_root: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        *,
        cache_size: int = 128,
    ) -> None:
        (
            Qwen2TokenizerFast,
            Qwen3VLConfig,
            Qwen3VLProcessor,
            _,
            Qwen3VLTextRotaryEmbedding,
            Qwen3VLVisionModel,
            apply_rotary_pos_emb,
        ) = _import_qwen_transformers()
        self._apply_rope = apply_rotary_pos_emb

        t0 = time.perf_counter()
        resolved_fp8 = _find_qwen_manifest_dir(fp8_dir, "qwen_fp8_manifest.json", "qwen3vl_50l_fp8")
        if resolved_fp8 is not None:
            self.fp8_dir = resolved_fp8
        elif fp8_dir is not None:
            self.fp8_dir = Path(fp8_dir)
        else:
            self.fp8_dir = resolve_realita_nvfp4_dir() / "qwen3vl_50l_fp8"
        self.h3_root = Path(h3_root) if h3_root is not None else resolve_h3_model_dir()
        self.devs = tuple(int(d) for d in devs)
        assert len(self.devs) == 4, f"Expected 4 GPUs, got {self.devs}"

        manifest = json.loads((self.fp8_dir / "qwen_fp8_manifest.json").read_text())
        self.stage_ranges: list[tuple[int, int]] = [tuple(r) for r in manifest["stage_ranges"]]
        self.num_layers = int(manifest["num_layers"])

        self.config = Qwen3VLConfig.from_pretrained(self.fp8_dir, local_files_only=True)
        tc = self.config.text_config
        self.hidden_size = int(tc.hidden_size)
        self.n_heads = int(tc.num_attention_heads)
        self.n_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(tc.head_dim)
        self.rms_eps = float(tc.rms_norm_eps)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.inter_dim = int(tc.intermediate_size)
        self.image_token_id = int(self.config.image_token_id)

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(
            str(self.h3_root), subfolder="tokenizer", local_files_only=True
        )
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(self.h3_root), subfolder="processor", tokenizer_type="qwen2", local_files_only=True
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config=tc).to(f"cuda:{self.devs[0]}")

        self.visual = Qwen3VLVisionModel._from_config(self.config.vision_config)
        vis_sd = {}
        with safe_open(str(self.fp8_dir / manifest["visual_file"]), framework="pt", device="cpu") as f:
            for k in f.keys():
                vis_sd[k] = f.get_tensor(k)
        self.visual.load_state_dict(vis_sd, strict=True, assign=True)
        self.visual.requires_grad_(False).eval()
        del vis_sd

        self.embed_weight: torch.Tensor | None = None
        self.stages: list[list[tuple[int, _FP8QwenLayer]]] = [[] for _ in range(4)]

        def _load_stage(si: int) -> None:
            dev = self.devs[si]
            l0, l1 = self.stage_ranges[si]
            fn = self.fp8_dir / manifest["stage_files"][si]
            with torch.cuda.device(dev):
                with safe_open(str(fn), framework="pt", device=f"cuda:{dev}") as f:
                    if si == 0:
                        self.embed_weight = f.get_tensor("embed_tokens.weight")
                    self.stages[si] = [(li, _FP8QwenLayer(f, li)) for li in range(l0, l1)]
                torch.cuda.synchronize(dev)

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_load_stage, range(4)))

        self._text_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._cache_size = int(cache_size)
        vram = [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs]
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Qwen3VLFP8Encoder4GPU] Ready ({self.num_layers}L Rowwise-FP8 across devs={self.devs}) "
            f"in {self.load_s}s | total VRAM/GPU={vram} GiB",
            flush=True,
        )

    @torch.inference_mode()
    def _run_50_layers(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev0 = self.devs[0]
        with torch.cuda.device(dev0):
            cos0, sin0 = self.rotary_emb(hidden, position_ids.to(dev0))

        for si in range(4):
            dev = self.devs[si]
            with torch.cuda.device(dev):
                if si > 0:
                    hidden = hidden.to(dev, non_blocking=False)
                cos = cos0 if si == 0 else cos0.to(dev, non_blocking=False)
                sin = sin0 if si == 0 else sin0.to(dev, non_blocking=False)
                B, S, D = hidden.shape
                for li, blk in self.stages[si]:
                    normed = F.rms_norm(hidden.float(), (D,), blk.in_norm.float(), self.rms_eps).to(torch.bfloat16)
                    qkv = _fp8_mm(normed, blk.wqkv_t, blk.wqkv_s)
                    q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
                    q = q.view(B, S, self.n_heads, self.head_dim)
                    k = k.view(B, S, self.n_kv_heads, self.head_dim)
                    v = v.view(B, S, self.n_kv_heads, self.head_dim)
                    q = F.rms_norm(q.float(), (self.head_dim,), blk.q_norm.float(), self.rms_eps).to(torch.bfloat16).transpose(1, 2)
                    k = F.rms_norm(k.float(), (self.head_dim,), blk.k_norm.float(), self.rms_eps).to(torch.bfloat16).transpose(1, 2)
                    v = v.transpose(1, 2)
                    q, k = self._apply_rope(q, k, cos, sin)
                    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                    attn_out = attn_out.transpose(1, 2).reshape(B, S, self.q_dim)
                    hidden = hidden + _fp8_mm(attn_out, blk.wo_t, blk.wo_s)

                    normed2 = F.rms_norm(hidden.float(), (D,), blk.post_norm.float(), self.rms_eps).to(torch.bfloat16)
                    gu = _fp8_mm(normed2, blk.wgu_t, blk.wgu_s)
                    gate, up = gu.split((self.inter_dim, self.inter_dim), dim=-1)
                    act = F.silu(gate) * up
                    hidden = hidden + _fp8_mm(act, blk.wd_t, blk.wd_s)

                    if deepstack_visual_embeds is not None and li < len(deepstack_visual_embeds):
                        ds = deepstack_visual_embeds[li].to(hidden.device, hidden.dtype)
                        hidden = hidden.clone()
                        hidden[visual_pos_masks] = hidden[visual_pos_masks] + ds

        return hidden.to(dev0, non_blocking=False)

    @torch.inference_mode()
    def encode_text(self, prompt: str, *, bucket_len: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        ckey = f"{bucket_len}:{prompt}"
        cached = self._text_cache.get(ckey)
        if cached is not None:
            self._text_cache.move_to_end(ckey)
            dev0 = f"cuda:{self.devs[0]}"
            return cached[0].to(dev0), cached[1].to(dev0)

        token_ids = list(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if bucket_len > 0:
            target = bucket_len if len(token_ids) <= bucket_len else ((len(token_ids) + 63) // 64) * 64
            if not hasattr(self, "_fill_ids"):
                _fill_prose = (
                    " The camera framing, composition, and natural lighting remain completely steady and consistent throughout the shot."
                    " Facial identity, hair, outfit, and background stay preserved without sudden changes."
                )
                self._fill_ids = list(self.tokenizer(_fill_prose, add_special_tokens=False)["input_ids"])
                self._pad_nl = self.tokenizer.encode(chr(10), add_special_tokens=False)[-1]
            need = target - len(token_ids)
            if need > 0:
                if need <= len(self._fill_ids):
                    token_ids.extend(self._fill_ids[:need])
                else:
                    token_ids.extend(self._fill_ids)
                    token_ids.extend([self._pad_nl] * (target - len(token_ids)))

        dev0 = torch.device(f"cuda:{self.devs[0]}")
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=dev0)
        S = input_ids.shape[1]
        pos_ids = torch.arange(S, dtype=torch.long, device=dev0).view(1, 1, S).expand(3, 1, S)
        with torch.cuda.device(dev0):
            hidden = F.embedding(input_ids, self.embed_weight)
        embeds = self._run_50_layers(hidden, pos_ids).to(torch.bfloat16)
        tags = torch.ones((S,), dtype=torch.long, device=dev0)

        self._text_cache[ckey] = (embeds.cpu(), tags.cpu())
        while len(self._text_cache) > self._cache_size:
            self._text_cache.popitem(last=False)
        return embeds, tags

    @torch.inference_mode()
    def encode_reference_prompt(
        self,
        prompt: str,
        reference_images: list[Any],
        num_audio_references: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        build_image_presentation = require_sensenova_realita("packing").build_image_presentation
        vision = self.processor.image_processor(images=reference_images, return_tensors="pt")
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge_size = self.processor.image_processor.merge_size ** 2
        image_token_counts = [int(grid.prod()) // merge_size for grid in image_grid_thw]
        token_ids, token_tags = build_image_presentation(
            self.tokenizer, prompt, image_token_counts, num_audio_references
        )
        dev0 = torch.device(f"cuda:{self.devs[0]}")
        dev_vis = torch.device(f"cuda:{self.devs[-1]}")

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=dev0)
        mm_token_type_ids = torch.tensor(
            self.processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=dev0
        )
        attn_mask = torch.ones_like(input_ids)

        with torch.cuda.device(dev_vis):
            self.visual.to(dev_vis)
            try:
                vis_out = self.visual(
                    pixel_values.to(dev_vis, dtype=torch.bfloat16),
                    grid_thw=image_grid_thw.to(dev_vis),
                    return_dict=True,
                )
                img_embeds = vis_out.pooler_output.to(dev0, dtype=torch.bfloat16)
                ds_feats = [f.to(dev0, dtype=torch.bfloat16) for f in vis_out.deepstack_features]
            finally:
                self.visual.to("cpu")
                torch.cuda.empty_cache()

        with torch.cuda.device(dev0):
            hidden = F.embedding(input_ids, self.embed_weight)
            image_mask = (input_ids == self.image_token_id)
            hidden = hidden.masked_scatter(image_mask.unsqueeze(-1).expand_as(hidden), img_embeds)
            pos_ids = _compute_qwen_rope_index(
                self.config, self.visual, input_ids, image_grid_thw.to(dev0), attn_mask, mm_token_type_ids
            )

        embeds = self._run_50_layers(hidden, pos_ids, visual_pos_masks=image_mask, deepstack_visual_embeds=ds_feats)
        tags = torch.tensor(token_tags, dtype=torch.long, device=dev0)
        return embeds.to(torch.bfloat16), tags

    def close(self) -> None:
        self.stages.clear()
        self.embed_weight = None


class Qwen3VLSingleGPUEncoder:
    """1-GPU Stage-Streaming 50-Layer Qwen3-VL Encoder (~4-7 GiB peak VRAM on 1x RTX 5090).

    Streams pre-quantized `qwen3vl_50l_nvfp4_pp4` (preferred, ~3.8 GiB peak) or `qwen3vl_50l_fp8`
    (~6.9 GiB peak) one stage file at a time on a single GPU, freeing each stage immediately after use.
    """

    def __init__(
        self,
        quant_root: str | Path | None = None,
        h3_root: str | Path | None = None,
        device: int = 0,
    ) -> None:
        (
            Qwen2TokenizerFast,
            Qwen3VLConfig,
            Qwen3VLProcessor,
            _,
            Qwen3VLTextRotaryEmbedding,
            Qwen3VLVisionModel,
            apply_rotary_pos_emb,
        ) = _import_qwen_transformers()
        self._apply_rope = apply_rotary_pos_emb

        pp4_dir = _find_qwen_manifest_dir(quant_root, "qwen_nvfp4_pp4_manifest.json", "qwen3vl_50l_nvfp4_pp4")
        fp8_dir = _find_qwen_manifest_dir(quant_root, "qwen_fp8_manifest.json", "qwen3vl_50l_fp8")

        if pp4_dir is not None:
            self.mode = "nvfp4_pp4"
            self.model_dir = pp4_dir
            self.manifest = json.loads((pp4_dir / "qwen_nvfp4_pp4_manifest.json").read_text())
        elif fp8_dir is not None:
            self.mode = "fp8"
            self.model_dir = fp8_dir
            self.manifest = json.loads((fp8_dir / "qwen_fp8_manifest.json").read_text())
        else:
            raise FileNotFoundError(
                f"Missing quantized Qwen3-VL checkpoints (quant_root={quant_root!r}). "
                "Set REALITA_QWEN_NVFP4_DIR to your 'qwen3vl_50l_nvfp4_pp4/' directory, "
                "or use create_realita_qwen_encoder() to fall back to H3_MODEL_DIR/text_encoder."
            )

        self.h3_root = Path(h3_root) if h3_root is not None else resolve_h3_model_dir()
        self.dev_idx = int(device)
        self.dev = torch.device(f"cuda:{self.dev_idx}")
        self.stage_ranges: list[tuple[int, int]] = [tuple(r) for r in self.manifest["stage_ranges"]]
        self.num_layers = int(self.manifest["num_layers"])
        self.fp8_first_n = int(self.manifest.get("fp8_first_n", 3))
        self.do_rht = 1 if self.manifest.get("do_rht", True) else 0

        self.config = Qwen3VLConfig.from_pretrained(self.model_dir, local_files_only=True)
        tc = self.config.text_config
        self.hidden_size = int(tc.hidden_size)
        self.n_heads = int(tc.num_attention_heads)
        self.n_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(tc.head_dim)
        self.rms_eps = float(tc.rms_norm_eps)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.qkv_dim = self.q_dim + 2 * self.kv_dim
        self.inter_dim = int(tc.intermediate_size)
        self.image_token_id = int(self.config.image_token_id)

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(self.h3_root), subfolder="tokenizer", local_files_only=True)
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(self.h3_root), subfolder="processor", tokenizer_type="qwen2", local_files_only=True
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config=tc).to(self.dev)

        embed_file = self.manifest.get("embed_file")
        if embed_file:
            with safe_open(str(self.model_dir / embed_file), framework="pt", device="cpu") as f:
                self.embed_weight_cpu = f.get_tensor("embed_tokens.weight")
        else:
            with safe_open(str(self.model_dir / self.manifest["stage_files"][0]), framework="pt", device="cpu") as f:
                self.embed_weight_cpu = f.get_tensor("embed_tokens.weight")

        self.visual = Qwen3VLVisionModel._from_config(self.config.vision_config)
        vis_sd = {}
        with safe_open(str(self.model_dir / self.manifest["visual_file"]), framework="pt", device="cpu") as f:
            for k in f.keys():
                vis_sd[k] = f.get_tensor(k)
        self.visual.load_state_dict(vis_sd, strict=True, assign=True)
        self.visual.requires_grad_(False).eval()
        del vis_sd

        self._eng_handle = None
        if self.mode == "nvfp4_pp4":
            self._dev_arr = (ctypes.c_int * 1)(self.dev_idx)
            self._eng_handle = ctypes.c_void_p()
            _check(_nvfp4_lib().realita_engine_create(1, self._dev_arr, ctypes.byref(self._eng_handle)), "qwen_1g_eng")

    @torch.inference_mode()
    def _run_50_layers(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        _, S, D = hidden.shape
        with torch.cuda.device(self.dev):
            cos0, sin0 = self.rotary_emb(hidden, position_ids.to(self.dev))
            if self.mode == "nvfp4_pp4":
                Mp = ((S + 127) // 128) * 128
                max_k = self.inter_dim
                bufs = {
                    "x": torch.zeros((Mp, D), dtype=torch.bfloat16, device=self.dev),
                    "norm": torch.empty((Mp, D), dtype=torch.bfloat16, device=self.dev),
                    "qkv": torch.empty((Mp, self.qkv_dim), dtype=torch.bfloat16, device=self.dev),
                    "q": torch.empty((self.n_heads, S, self.head_dim), dtype=torch.bfloat16, device=self.dev),
                    "k": torch.empty((self.n_kv_heads, S, self.head_dim), dtype=torch.bfloat16, device=self.dev),
                    "v": torch.empty((self.n_kv_heads, S, self.head_dim), dtype=torch.bfloat16, device=self.dev),
                    "ao": torch.empty((Mp, self.q_dim), dtype=torch.bfloat16, device=self.dev),
                    "gu": torch.empty((Mp, 2 * self.inter_dim), dtype=torch.bfloat16, device=self.dev),
                    "act": torch.empty((Mp, self.inter_dim), dtype=torch.bfloat16, device=self.dev),
                    "out": torch.empty((Mp, D), dtype=torch.bfloat16, device=self.dev),
                    "cos": cos0[0].float().contiguous(),
                    "sin": sin0[0].float().contiguous(),
                    "xq": torch.empty((Mp, max_k // 2), dtype=torch.uint8, device=self.dev),
                    "xsf": torch.empty((Mp * (max_k // 16),), dtype=torch.uint8, device=self.dev),
                    "amax": torch.empty((1,), dtype=torch.float32, device=self.dev),
                    "sglob": torch.empty((1,), dtype=torch.float32, device=self.dev),
                }
                bufs["x"][:S].copy_(hidden[0])
                st = torch.cuda.current_stream(self.dev)
                st_ptr = st.cuda_stream
                qlib = _qlib()
                nvlib = _nvfp4_lib()
                d_arr = (ctypes.c_int * 1)(self.dev_idx)
                vp_st = (ctypes.c_void_p * 1)(st_ptr)
                vp_x = (ctypes.c_void_p * 1)(bufs["x"].data_ptr())
                vp_norm = (ctypes.c_void_p * 1)(bufs["norm"].data_ptr())
                vp_qkv = (ctypes.c_void_p * 1)(bufs["qkv"].data_ptr())
                vp_cos = (ctypes.c_void_p * 1)(bufs["cos"].data_ptr())
                vp_sin = (ctypes.c_void_p * 1)(bufs["sin"].data_ptr())
                vp_q = (ctypes.c_void_p * 1)(bufs["q"].data_ptr())
                vp_k = (ctypes.c_void_p * 1)(bufs["k"].data_ptr())
                vp_v = (ctypes.c_void_p * 1)(bufs["v"].data_ptr())
                vp_gu = (ctypes.c_void_p * 1)(bufs["gu"].data_ptr())
                vp_act = (ctypes.c_void_p * 1)(bufs["act"].data_ptr())
                x_s = bufs["x"][:S]
                norm_s = bufs["norm"][:S]
                ao_s = bufs["ao"][:S]
                act_s = bufs["act"][:S]
                q_v = bufs["q"].unsqueeze(0)
                k_v = bufs["k"].unsqueeze(0)
                v_v = bufs["v"].unsqueeze(0)
                m1d = visual_pos_masks[0] if visual_pos_masks is not None else None

                def _nv_lin(x_in: torch.Tensor, w_tup, out_buf: torch.Tensor, N: int, K: int) -> None:
                    _check(nvlib.realita_quantize_rht16(
                        self.dev_idx, x_in.data_ptr(), bufs["xq"].data_ptr(), bufs["xsf"].data_ptr(),
                        bufs["amax"].data_ptr(), bufs["sglob"].data_ptr(), S, K, Mp, self.do_rht, st_ptr,
                    ), "qwen_1g_quant")
                    _check(nvlib.realita_gemm(
                        self._eng_handle, self.dev_idx,
                        bufs["xq"].data_ptr(), bufs["xsf"].data_ptr(), bufs["sglob"].data_ptr(),
                        w_tup[0].data_ptr(), w_tup[1].data_ptr(), w_tup[2].data_ptr(),
                        out_buf.data_ptr(), Mp, N, K, 0, 0, 0, st_ptr,
                    ), "qwen_1g_gemm")

                for si, (l0, l1) in enumerate(self.stage_ranges):
                    fn = self.model_dir / self.manifest["stage_files"][si]
                    with safe_open(str(fn), framework="pt", device=f"cuda:{self.dev_idx}") as f:
                        stage_layers = [(li, _PP4QwenLayer(f, li, is_fp8=(li < self.fp8_first_n))) for li in range(l0, l1)]
                    for li, blk in stage_layers:
                        vp_in = (ctypes.c_void_p * 1)(blk.in_norm.data_ptr())
                        vp_pn = (ctypes.c_void_p * 1)(blk.post_norm.data_ptr())
                        vp_qn = (ctypes.c_void_p * 1)(blk.q_norm.data_ptr())
                        vp_kn = (ctypes.c_void_p * 1)(blk.k_norm.data_ptr())

                        _check(qlib.qwen_rmsnorm_batch(1, d_arr, vp_x, vp_in, vp_norm, S, D, self.rms_eps, vp_st), "rmsnorm1")
                        if blk.is_fp8:
                            bufs["qkv"][:S].copy_(_fp8_mm(norm_s, blk.wqkv[0], blk.wqkv[1]))
                        else:
                            _nv_lin(bufs["norm"], blk.wqkv, bufs["qkv"], self.qkv_dim, D)

                        _check(qlib.qwen_qkv_qknorm_rope_batch(
                            1, d_arr, vp_qkv, vp_qn, vp_kn, vp_cos, vp_sin, vp_q, vp_k, vp_v,
                            S, self.n_heads, self.n_kv_heads, self.rms_eps, vp_st,
                        ), "qknorm_rope")
                        ao = F.scaled_dot_product_attention(q_v, k_v, v_v, is_causal=True, enable_gqa=True)
                        ao_s.copy_(ao[0].transpose(0, 1).reshape(S, self.q_dim))

                        if blk.is_fp8:
                            x_s.add_(_fp8_mm(ao_s, blk.wo[0], blk.wo[1]))
                        else:
                            _nv_lin(bufs["ao"], blk.wo, bufs["out"], D, self.q_dim)
                            x_s.add_(bufs["out"][:S])

                        _check(qlib.qwen_rmsnorm_batch(1, d_arr, vp_x, vp_pn, vp_norm, S, D, self.rms_eps, vp_st), "rmsnorm2")
                        if blk.is_fp8:
                            bufs["gu"][:S].copy_(_fp8_mm(norm_s, blk.wgu[0], blk.wgu[1]))
                        else:
                            _nv_lin(bufs["norm"], blk.wgu, bufs["gu"], 2 * self.inter_dim, D)

                        _check(qlib.qwen_swiglu_batch(1, d_arr, vp_gu, vp_act, S, self.inter_dim, vp_st), "swiglu")

                        if blk.is_fp8:
                            x_s.add_(_fp8_mm(act_s, blk.wd[0], blk.wd[1]))
                        else:
                            _nv_lin(bufs["act"], blk.wd, bufs["out"], D, self.inter_dim)
                            x_s.add_(bufs["out"][:S])

                        if deepstack_visual_embeds is not None and m1d is not None and li < len(deepstack_visual_embeds):
                            x_s[m1d] = x_s[m1d] + deepstack_visual_embeds[li]
                    del stage_layers
                    torch.cuda.empty_cache()

                out = bufs["x"][:S].clone().unsqueeze(0)
                del bufs
                torch.cuda.empty_cache()
                return out

            # Rowwise-FP8 stage-streaming fallback
            for si, (l0, l1) in enumerate(self.stage_ranges):
                fn = self.model_dir / self.manifest["stage_files"][si]
                with safe_open(str(fn), framework="pt", device=f"cuda:{self.dev_idx}") as f:
                    stage_layers = [(li, _FP8QwenLayer(f, li)) for li in range(l0, l1)]
                for li, blk in stage_layers:
                    normed = F.rms_norm(hidden.float(), (D,), blk.in_norm.float(), self.rms_eps).to(torch.bfloat16)
                    qkv = _fp8_mm(normed, blk.wqkv_t, blk.wqkv_s)
                    q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
                    q = q.view(1, S, self.n_heads, self.head_dim)
                    k = k.view(1, S, self.n_kv_heads, self.head_dim)
                    v = v.view(1, S, self.n_kv_heads, self.head_dim)
                    q = F.rms_norm(q.float(), (self.head_dim,), blk.q_norm.float(), self.rms_eps).to(torch.bfloat16).transpose(1, 2)
                    k = F.rms_norm(k.float(), (self.head_dim,), blk.k_norm.float(), self.rms_eps).to(torch.bfloat16).transpose(1, 2)
                    v = v.transpose(1, 2)
                    q, k = self._apply_rope(q, k, cos0, sin0)
                    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                    attn_out = attn_out.transpose(1, 2).reshape(1, S, self.q_dim)
                    hidden = hidden + _fp8_mm(attn_out, blk.wo_t, blk.wo_s)

                    normed2 = F.rms_norm(hidden.float(), (D,), blk.post_norm.float(), self.rms_eps).to(torch.bfloat16)
                    gu = _fp8_mm(normed2, blk.wgu_t, blk.wgu_s)
                    gate, up = gu.split((self.inter_dim, self.inter_dim), dim=-1)
                    hidden = hidden + _fp8_mm(F.silu(gate) * up, blk.wd_t, blk.wd_s)

                    if deepstack_visual_embeds is not None and visual_pos_masks is not None and li < len(deepstack_visual_embeds):
                        ds = deepstack_visual_embeds[li].to(hidden.device, hidden.dtype)
                        hidden = hidden.clone()
                        hidden[visual_pos_masks] = hidden[visual_pos_masks] + ds
                del stage_layers
                torch.cuda.empty_cache()
            return hidden

    @torch.inference_mode()
    def encode_text(self, prompt: str, *, bucket_len: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        del bucket_len
        token_ids = list(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        ids_cpu = torch.tensor([token_ids], dtype=torch.long)
        S = ids_cpu.shape[1]
        hidden = F.embedding(ids_cpu, self.embed_weight_cpu).to(self.dev, dtype=torch.bfloat16)
        pos_ids = torch.arange(S, dtype=torch.long, device=self.dev).view(1, 1, S).expand(3, 1, S)
        embeds = self._run_50_layers(hidden, pos_ids).to(torch.bfloat16)
        tags = torch.ones((S,), dtype=torch.long, device=self.dev)
        return embeds, tags

    @torch.inference_mode()
    def encode_reference_prompt(
        self,
        prompt: str,
        reference_images: list[Any],
        num_audio_references: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        build_image_presentation = require_sensenova_realita("packing").build_image_presentation
        vision = self.processor.image_processor(images=reference_images, return_tensors="pt")
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge_size = self.processor.image_processor.merge_size ** 2
        image_token_counts = [int(grid.prod()) // merge_size for grid in image_grid_thw]
        token_ids, token_tags = build_image_presentation(
            self.tokenizer, prompt, image_token_counts, num_audio_references
        )
        ids_cpu = torch.tensor([token_ids], dtype=torch.long)
        input_ids = ids_cpu.to(self.dev)
        mm_token_type_ids = torch.tensor(
            self.processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=self.dev
        )
        attn_mask = torch.ones_like(input_ids)

        with torch.cuda.device(self.dev):
            self.visual.to(self.dev)
            try:
                vis_out = self.visual(
                    pixel_values.to(self.dev, dtype=torch.bfloat16),
                    grid_thw=image_grid_thw.to(self.dev),
                    return_dict=True,
                )
                img_embeds = vis_out.pooler_output.to(self.dev, dtype=torch.bfloat16)
                ds_feats = [f.to(self.dev, dtype=torch.bfloat16) for f in vis_out.deepstack_features]
            finally:
                self.visual.to("cpu")
                torch.cuda.empty_cache()

            hidden = F.embedding(ids_cpu, self.embed_weight_cpu).to(self.dev, dtype=torch.bfloat16)
            image_mask = (input_ids == self.image_token_id)
            hidden = hidden.masked_scatter(image_mask.unsqueeze(-1).expand_as(hidden), img_embeds)
            pos_ids = _compute_qwen_rope_index(
                self.config, self.visual, input_ids, image_grid_thw.to(self.dev), attn_mask, mm_token_type_ids
            )

        embeds = self._run_50_layers(hidden, pos_ids, visual_pos_masks=image_mask, deepstack_visual_embeds=ds_feats)
        tags = torch.tensor(token_tags, dtype=torch.long, device=self.dev)
        return embeds.to(torch.bfloat16), tags

    def close(self) -> None:
        if self._eng_handle is not None:
            _nvfp4_lib().realita_engine_destroy(self._eng_handle)
            self._eng_handle = None
        gc.collect()
        if torch.cuda.is_available():
            with torch.cuda.device(self.dev):
                torch.cuda.empty_cache()


class Qwen3VLBF16FallbackEncoder:
    """Standalone BF16 Qwen3-VL encoder backed by `H3_MODEL_DIR/text_encoder` (zero `REALITA_MODEL_DIR` required).

    Used automatically whenever `REALITA_QWEN_NVFP4_DIR` / pre-quantized Qwen shards are absent.
    Runs safely on CPU (`dtype=bfloat16`) to avoid 65 GiB GPU OOM while returning tensors on `output_device`.
    """

    def __init__(
        self,
        h3_root: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        output_device: int | str | torch.device | None = None,
        cache_size: int = 128,
    ) -> None:
        t0 = time.perf_counter()
        self.h3_root = Path(h3_root).expanduser().resolve() if h3_root is not None else resolve_h3_model_dir()
        if not (self.h3_root / "text_encoder").is_dir():
            raise FileNotFoundError(
                f"Missing Qwen3-VL text_encoder under H3_MODEL_DIR '{self.h3_root}'. "
                "Set H3_MODEL_DIR to your MiniMax-H3 directory or set REALITA_QWEN_NVFP4_DIR."
            )
        self.device = torch.device(device)
        self.dtype = dtype
        if output_device is None:
            self.output_device = self.device
        elif isinstance(output_device, int):
            self.output_device = torch.device(f"cuda:{output_device}") if torch.cuda.is_available() else torch.device("cpu")
        else:
            self.output_device = torch.device(output_device)

        te_mod = require_sensenova_realita("models.text_encoder")
        self._enc = te_mod.PromptEncoder(str(self.h3_root), self.dtype, self.device)
        self._text_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._cache_size = int(cache_size)
        self.load_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Qwen3VLBF16FallbackEncoder] Ready from H3_MODEL_DIR/text_encoder ({self.h3_root}) "
            f"on {self.device} in {self.load_s}s",
            flush=True,
        )

    @torch.inference_mode()
    def encode_text(self, prompt: str, *, bucket_len: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        del bucket_len
        cached = self._text_cache.get(prompt)
        if cached is not None:
            self._text_cache.move_to_end(prompt)
            return cached[0].to(self.output_device, dtype=torch.bfloat16), cached[1].to(self.output_device, dtype=torch.long)
        embeds, tags = self._enc.encode_text(prompt)
        emb_cpu = embeds.to(device="cpu", dtype=torch.bfloat16).contiguous()
        tag_cpu = tags.to(device="cpu", dtype=torch.long).contiguous()
        self._text_cache[prompt] = (emb_cpu, tag_cpu)
        while len(self._text_cache) > self._cache_size:
            self._text_cache.popitem(last=False)
        return emb_cpu.to(self.output_device), tag_cpu.to(self.output_device)

    @torch.inference_mode()
    def encode_reference_prompt(
        self,
        prompt: str,
        reference_images: list[Any],
        num_audio_references: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeds, tags = self._enc.encode_reference_prompt(prompt, reference_images, num_audio_references)
        return (
            embeds.to(self.output_device, dtype=torch.bfloat16).contiguous(),
            tags.to(self.output_device, dtype=torch.long).contiguous(),
        )

    def close(self) -> None:
        self._text_cache.clear()
        if getattr(self, "_enc", None) is not None:
            del self._enc
            self._enc = None
        gc.collect()


def create_realita_qwen_encoder(
    *,
    devs: tuple[int, ...] = (0,),
    h3_root: str | Path | None = None,
    quant_root: str | Path | None = None,
    precision: str = "nvfp4",
) -> Any:
    """Create the fastest available 50-layer Qwen3-VL encoder for Realita (1 / 4 / 8 GPUs).

    Resolution order:
      1. Optional pre-quantized `REALITA_QWEN_NVFP4_DIR` (or quantized Qwen dir under `quant_root`)
         - 4/8 GPUs: `Qwen3VLNVFP4PP4Encoder4GPU` -> `Qwen3VLNVFP4TP4Encoder` -> `Qwen3VLFP8Encoder4GPU`
         - 1 GPU:    `Qwen3VLSingleGPUEncoder` (stage-streaming NVFP4-PP4 or Rowwise-FP8)
      2. Standalone `Qwen3VLBF16FallbackEncoder` backed by `H3_MODEL_DIR/text_encoder` (zero `REALITA_MODEL_DIR`!)
    """
    dev_t = tuple(int(d) for d in devs)
    h3_p = Path(h3_root) if h3_root is not None else resolve_h3_model_dir()
    pp4_dir = _find_qwen_manifest_dir(quant_root, "qwen_nvfp4_pp4_manifest.json", "qwen3vl_50l_nvfp4_pp4")
    tp4_dir = _find_qwen_manifest_dir(quant_root, "qwen_nvfp4_manifest.json", "qwen3vl_50l_nvfp4_tp4")
    fp8_dir = _find_qwen_manifest_dir(quant_root, "qwen_fp8_manifest.json", "qwen3vl_50l_fp8")

    if len(dev_t) >= 4:
        qwen_devs = dev_t[:4]
        if precision == "fp8" and fp8_dir is not None:
            return Qwen3VLFP8Encoder4GPU(fp8_dir, h3_root=h3_p, devs=qwen_devs)
        if pp4_dir is not None:
            return Qwen3VLNVFP4PP4Encoder4GPU(pp4_dir, h3_root=h3_p, devs=qwen_devs)
        if tp4_dir is not None:
            return Qwen3VLNVFP4TP4Encoder(tp4_dir, h3_root=h3_p, devs=qwen_devs)
        if fp8_dir is not None:
            return Qwen3VLFP8Encoder4GPU(fp8_dir, h3_root=h3_p, devs=qwen_devs)
        return Qwen3VLBF16FallbackEncoder(h3_root=h3_p, output_device=dev_t[0])

    if pp4_dir is not None or fp8_dir is not None:
        return Qwen3VLSingleGPUEncoder(quant_root=(pp4_dir or fp8_dir), h3_root=h3_p, device=dev_t[0])
    return Qwen3VLBF16FallbackEncoder(h3_root=h3_p, output_device=dev_t[0])


# Compatibility alias
Qwen3VLNVFP4Encoder4GPU = Qwen3VLNVFP4TP4Encoder

__all__ = [
    "Qwen3VLBF16FallbackEncoder",
    "Qwen3VLFP8Encoder4GPU",
    "Qwen3VLNVFP4Encoder4GPU",
    "Qwen3VLNVFP4PP4Encoder4GPU",
    "Qwen3VLNVFP4TP4Encoder",
    "Qwen3VLSingleGPUEncoder",
    "create_realita_qwen_encoder",
]
