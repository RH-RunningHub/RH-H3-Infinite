"""4-GPU (TP4xCP1) & 8-GPU (TP4xCP2) Native Blackwell CUDA NVFP4-RHT16 Linear Pipeline (`libnvfp4_engine.so`).

Zero Python per-layer dispatch overhead, direct cuBLASLt FP32 split-K accumulation, zero copies.
Strictly isolated from `rh_infinite` (resolves `libnvfp4_engine.so` via `kernels._lib_resolver`).
"""

from __future__ import annotations

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from kernels._lib_resolver import resolve_kernel_so

_H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
_H3_SINGLE_FP4_FORMAT = "rh_h3_infinite_nvfp4_rht16_v1"


def regular_hadamard_cpu(n: int) -> torch.Tensor:
    """Construct an `n x n` normalized regular Hadamard matrix via Kronecker products of H4."""
    h4 = torch.tensor(_H4, dtype=torch.float32)
    h = h4
    while h.shape[0] < n:
        h = torch.kron(h, h4)
    assert h.shape[0] == n, f"regular_hadamard_cpu requires a power of 4, got n={n}"
    return h / (n ** 0.5)


def _get_lib_path() -> Path:
    return resolve_kernel_so("libnvfp4_engine.so", env_var="RH_NVFP4_ENGINE_SO")


class RankInitDesc(ctypes.Structure):
    _fields_ = [
        ("dev", ctypes.c_int),
        ("rows", ctypes.c_int),
        ("offset", ctypes.c_int),
        ("m", ctypes.c_int),
        ("local_norm", ctypes.c_void_p),
        ("qkv", ctypes.c_void_p),
        ("up", ctypes.c_void_p),
        ("packed_attention", ctypes.c_void_p),
        ("act", ctypes.c_void_p),
        ("local_projection", ctypes.c_void_p),
        ("compute_stream", ctypes.c_void_p),
        ("copy_stream", ctypes.c_void_p),
    ]


_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    """Lazy-load `libnvfp4_engine.so` on first GPU call so CPU-only imports never fail."""
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_get_lib_path()))
    lib.nvfp4_engine_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.nvfp4_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.nvfp4_quantize_rht16.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.nvfp4_tp4_create.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(RankInitDesc), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.nvfp4_tp4_set_weight_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nvfp4_tp4_set_weight_row.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nvfp4_tp4_destroy.argtypes = [ctypes.c_void_p]
    lib.nvfp4_tp4_gather.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.nvfp4_tp4_row_project.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    _LIB = lib
    return lib


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with rc={rc}")


def _quantize_weight_cuda(w_bf16: torch.Tensor, dev: int, do_rht: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _get_lib()
    N, K = w_bf16.shape
    assert N % 128 == 0 and K % 64 == 0
    with torch.cuda.device(dev):
        w_c = w_bf16.contiguous()
        q = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
        sf = torch.empty((N * (K // 16),), dtype=torch.uint8, device=dev)
        amax = torch.empty((1,), dtype=torch.float32, device=dev)
        s_glob = torch.empty((1,), dtype=torch.float32, device=dev)
        s = torch.cuda.current_stream(dev).cuda_stream
        _check(
            lib.nvfp4_quantize_rht16(
                dev, w_c.data_ptr(), q.data_ptr(), sf.data_ptr(), amax.data_ptr(), s_glob.data_ptr(),
                N, K, N, int(do_rht), s,
            ),
            "quantize_weight",
        )
    return q, sf, s_glob


class NVFP4WeightStore:
    """Shared across geometry rebuilds. Holds EngineHandle + 50L x `n_gpus` (4 or 8) merged NVFP4-RHT16 weights."""

    def __init__(self, dit: Any, adapter: Any, *, do_rht: bool = True, n_gpus: int | None = None):
        lib = _get_lib()
        t0 = time.perf_counter()
        self.n_gpus = int(n_gpus or getattr(dit, "n_gpus", 8))
        assert self.n_gpus in (4, 8), f"NVFP4WeightStore supports n_gpus in (4, 8), got {self.n_gpus}"
        self.do_rht = do_rht
        self.eng = ctypes.c_void_p()
        _check(lib.nvfp4_engine_create(self.n_gpus, ctypes.byref(self.eng)), "nvfp4_engine_create")
        self.w: dict[tuple[int, int, str], Any] = {}
        h256_cpu = regular_hadamard_cpu(256)
        h256_by_dev = {d: h256_cpu.to(device=d, dtype=torch.float32).contiguous() for d in range(self.n_gpus)}
        strength = float(adapter.strength)

        for layer in range(50):
            for d in range(self.n_gpus):
                with torch.cuda.device(d):
                    H = h256_by_dev[d]
                    for kind in ("wqkv", "wup", "wo", "wdown"):
                        q_i8 = dit.store["q", layer, d, kind]
                        s_i8 = dit.store["s", layer, d, kind]
                        N, K = q_i8.shape
                        w_rot = q_i8.float() * s_i8.float().view(N, 1)
                        w_raw = (w_rot.view(N, K // 256, 256) @ H).view(N, K)
                        del w_rot

                        parts = adapter.fused_parts[layer, d, kind]
                        for _key, (a, sa, b, sb, scale, _k_exp) in parts:
                            rank = a.shape[0]
                            pad_r = b.shape[1]
                            a_rot = a.float() * sa.float().view(rank, 1)
                            a_raw = (a_rot.view(rank, K // 256, 256) @ H).view(rank, K)
                            b_rot = b.float() * sb.float().view(N, 1)
                            b_raw = (b_rot.view(N, pad_r // 256, 256) @ H).view(N, pad_r)[:, :rank]
                            w_raw.addmm_(b_raw, a_raw, alpha=float(scale) * strength)
                            del a_rot, a_raw, b_rot, b_raw

                        w_bf16 = w_raw.to(torch.bfloat16).contiguous()
                        del w_raw

                        if kind in ("wqkv", "wup"):
                            self.w[layer, d, kind] = _quantize_weight_cuda(w_bf16, d, do_rht)
                        else:
                            c_sh = K // 4
                            shards = []
                            for t in range(4):
                                ws = w_bf16[:, t * c_sh : (t + 1) * c_sh].contiguous()
                                shards.append(_quantize_weight_cuda(ws, d, do_rht))
                            self.w[layer, d, kind] = tuple(shards)
                        del w_bf16
            if layer % 10 == 9:
                for d in range(self.n_gpus):
                    with torch.cuda.device(d):
                        torch.cuda.empty_cache()

        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)
        self.build_s = round(time.perf_counter() - t0, 2)
        print(
            f"[nvfp4_store] Built 50-layer x {self.n_gpus}-GPU CUDA NVFP4-RHT16 weights "
            f"in {self.build_s}s (do_rht={do_rht})",
            flush=True,
        )

    @classmethod
    def from_single_fp4(
        cls,
        fp4_path: str | Path,
        *,
        n_gpus: int = 8,
        do_rht: bool | None = None,
    ) -> "NVFP4WeightStore":
        """Load pre-quantized 50-layer NVFP4-RHT16 weights directly from a single `.safetensors` file.

        Slices `N`-tiles (`[N//128, K//64, 512]`) for gather weights (`wqkv` 3-chunk `[Q,K,V]`,
        `wup` 2-chunk `[val,gate]`) and `K`-tiles for row-projection weights (`wo`, `wdown`) per TP4
        rank, replicating across CP groups when `n_gpus=8`, with ZERO online quantization.
        """
        from safetensors import safe_open

        path = Path(fp4_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Single-file H3 NVFP4 checkpoint not found: {path}")

        n_gpus_int = int(n_gpus)
        if n_gpus_int not in (4, 8):
            raise ValueError(f"NVFP4WeightStore.from_single_fp4 supports n_gpus in (4, 8), got {n_gpus_int}")

        t0 = time.perf_counter()
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            fmt = meta.get("format")
            if fmt != _H3_SINGLE_FP4_FORMAT:
                raise ValueError(
                    f"Unsupported single-file FP4 format {fmt!r} in {path} (expected {_H3_SINGLE_FP4_FORMAT!r})"
                )
            ckpt_rht = meta.get("do_rht", "true").strip().lower() == "true"
            if do_rht is not None and bool(do_rht) != ckpt_rht:
                raise ValueError(f"Checkpoint do_rht={ckpt_rht} does not match requested do_rht={bool(do_rht)}")
            num_layers = int(meta.get("num_layers", "50"))

            lib = _get_lib()
            self = cls.__new__(cls)
            self.n_gpus = n_gpus_int
            self.do_rht = ckpt_rht
            self.eng = ctypes.c_void_p()
            _check(lib.nvfp4_engine_create(self.n_gpus, ctypes.byref(self.eng)), "nvfp4_engine_create")
            self.w = {}

            with ThreadPoolExecutor(max_workers=self.n_gpus) as pool:
                for layer in range(num_layers):
                    pfx = f"blocks.{layer}."

                    # Gather weights: slice N-tiles per TP4 rank t in 0..3, replicate across CP groups
                    for kind, num_chunks in (("wqkv", 3), ("wup", 2)):
                        q_full = f.get_tensor(f"{pfx}{kind}.q")
                        sf_full = f.get_tensor(f"{pfx}{kind}.sf")
                        sg_full = f.get_tensor(f"{pfx}{kind}.sg").reshape(1).to(torch.float32).contiguous()

                        n_rows = int(q_full.shape[0])
                        k_cols = int(q_full.shape[1]) * 2
                        sf_3d = sf_full.reshape(n_rows // 128, k_cols // 64, 512)
                        chunk_rows = n_rows // num_chunks
                        shard_rows = chunk_rows // 4
                        chunk_tiles = (n_rows // 128) // num_chunks
                        shard_tiles = chunk_tiles // 4

                        per_tp: list[tuple[torch.Tensor, torch.Tensor]] = []
                        for t in range(4):
                            q_t = torch.cat(
                                [
                                    q_full[c * chunk_rows + t * shard_rows : c * chunk_rows + (t + 1) * shard_rows]
                                    for c in range(num_chunks)
                                ],
                                dim=0,
                            ).contiguous()
                            sf_t = (
                                torch.cat(
                                    [
                                        sf_3d[c * chunk_tiles + t * shard_tiles : c * chunk_tiles + (t + 1) * shard_tiles]
                                        for c in range(num_chunks)
                                    ],
                                    dim=0,
                                )
                                .reshape(-1)
                                .contiguous()
                            )
                            per_tp.append((q_t, sf_t))
                        del q_full, sf_full, sf_3d

                        def _upload_gather(
                            d: int,
                            _per_tp: list[tuple[torch.Tensor, torch.Tensor]] = per_tp,
                            _sg: torch.Tensor = sg_full,
                        ) -> tuple[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
                            q_cpu, sf_cpu = _per_tp[d % 4]
                            with torch.cuda.device(d):
                                return d, (
                                    q_cpu.to(device=d, non_blocking=True),
                                    sf_cpu.to(device=d, non_blocking=True),
                                    _sg.to(device=d, non_blocking=True),
                                )

                        for d, triple in pool.map(_upload_gather, range(self.n_gpus)):
                            self.w[layer, d, kind] = triple
                        del per_tp, sg_full

                    # Row-projection weights: slice 4 K-shards and upload all 4 shards to every GPU
                    for kind in ("wo", "wdown"):
                        q_full = f.get_tensor(f"{pfx}{kind}.q")
                        sf_full = f.get_tensor(f"{pfx}{kind}.sf")
                        sg_full = f.get_tensor(f"{pfx}{kind}.sg").reshape(1).to(torch.float32).contiguous()

                        n_rows = int(q_full.shape[0])
                        k_cols = int(q_full.shape[1]) * 2
                        sf_3d = sf_full.reshape(n_rows // 128, k_cols // 64, 512)
                        shard_k_bytes = int(q_full.shape[1]) // 4
                        shard_k_tiles = (k_cols // 64) // 4

                        k_shards: list[tuple[torch.Tensor, torch.Tensor]] = []
                        for t in range(4):
                            q_s = q_full[:, t * shard_k_bytes : (t + 1) * shard_k_bytes].contiguous()
                            sf_s = sf_3d[:, t * shard_k_tiles : (t + 1) * shard_k_tiles, :].reshape(-1).contiguous()
                            k_shards.append((q_s, sf_s))
                        del q_full, sf_full, sf_3d

                        def _upload_row(
                            d: int,
                            _k_shards: list[tuple[torch.Tensor, torch.Tensor]] = k_shards,
                            _sg: torch.Tensor = sg_full,
                        ) -> tuple[int, tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]]:
                            with torch.cuda.device(d):
                                sg_d = _sg.to(device=d, non_blocking=True)
                                shards_d = tuple(
                                    (
                                        q_cpu.to(device=d, non_blocking=True),
                                        sf_cpu.to(device=d, non_blocking=True),
                                        sg_d,
                                    )
                                    for q_cpu, sf_cpu in _k_shards
                                )
                                return d, shards_d

                        for d, shards_d in pool.map(_upload_row, range(self.n_gpus)):
                            self.w[layer, d, kind] = shards_d
                        del k_shards, sg_full

        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)
        self.build_s = round(time.perf_counter() - t0, 2)
        print(
            f"[nvfp4_store] Loaded {num_layers}-layer x {self.n_gpus}-GPU single-file NVFP4-RHT16 weights "
            f"in {self.build_s}s (do_rht={self.do_rht}, zero online quant)",
            flush=True,
        )
        return self

    def close(self) -> None:
        if self.eng:
            _get_lib().nvfp4_engine_destroy(self.eng)
            self.eng = ctypes.c_void_p()
        self.w.clear()


class NVFP4LinearPipeline:
    """Drop-in C++ replacement for Int8Pipeline on `DistributedBlock` supporting 4-GPU (TP4xCP1) & 8-GPU (TP4xCP2)."""

    def __init__(self, block: Any, weight_store: NVFP4WeightStore, *, profile_stages: bool = False):
        lib = _get_lib()
        n_gpus = len(block.ranks)
        assert n_gpus in (4, 8), f"NVFP4LinearPipeline supports 4 or 8 GPUs, got {n_gpus}"
        assert n_gpus == weight_store.n_gpus, f"block ranks ({n_gpus}) != weight_store.n_gpus ({weight_store.n_gpus})"
        assert block.row_projection
        block.synchronize()
        self.n_gpus = n_gpus
        self.block = block
        self.ws = weight_store
        self.profile_stages = profile_stages
        self.stage_ms: dict[str, list[float]] = {"qkv": [], "wup": [], "wo": [], "wdown": []}
        self.original = {name: getattr(block, name) for name in ("gather", "row_project", "project_qkv", "project_ffn")}

        descs = (RankInitDesc * n_gpus)()
        for d, r in enumerate(block.ranks):
            descs[d].dev = d
            descs[d].rows = int(r["rows"])
            descs[d].offset = int(r["offset"])
            descs[d].m = int(r["m"])
            descs[d].local_norm = r["local_norm"].data_ptr()
            descs[d].qkv = r["qkv"].data_ptr()
            descs[d].up = r["up"].data_ptr()
            descs[d].packed_attention = r["packed_attention"].data_ptr()
            descs[d].act = r["act"].data_ptr()
            descs[d].local_projection = r["local_projection"].data_ptr()
            descs[d].compute_stream = r["compute"].cuda_stream
            descs[d].copy_stream = r["copy"].cuda_stream

        self.pipe = ctypes.c_void_p()
        _check(lib.nvfp4_tp4_create(weight_store.eng, descs, 50, int(weight_store.do_rht), ctypes.byref(self.pipe)), "nvfp4_tp4_create")

        for layer in range(50):
            for d in range(n_gpus):
                for stage, kind in ((0, "wqkv"), (1, "wup")):
                    q, sf, sg = weight_store.w[layer, d, kind]
                    lib.nvfp4_tp4_set_weight_gather(self.pipe, layer, d, stage, q.data_ptr(), sf.data_ptr(), sg.data_ptr())
                for key_id, kind in ((0, "wo"), (1, "wdown")):
                    for t in range(4):
                        q, sf, sg = weight_store.w[layer, d, kind][t]
                        lib.nvfp4_tp4_set_weight_row(self.pipe, layer, d, key_id, t, q.data_ptr(), sf.data_ptr(), sg.data_ptr())

        for r in block.ranks:
            with torch.cuda.device(r["device"]):
                r["local_norm"].zero_()
                r["packed_attention"].zero_()
                r["act"].zero_()
        _check(lib.nvfp4_tp4_gather(self.pipe, 0, 0), "warmup_gather_0")
        _check(lib.nvfp4_tp4_gather(self.pipe, 0, 1), "warmup_gather_1")
        _check(lib.nvfp4_tp4_row_project(self.pipe, 0, 0), "warmup_rp_0")
        _check(lib.nvfp4_tp4_row_project(self.pipe, 0, 1), "warmup_rp_1")
        block.synchronize()

        block.gather = self.gather
        block.row_project = self.row_project
        block.project_qkv = lambda r: None
        block.project_ffn = lambda r: None

    def gather(self, producer: str, complete: str) -> None:
        lib = _get_lib()
        stage = 0 if producer == "norm_ready" else 1
        layer = int(self.block.current_layer)
        if self.profile_stages:
            self.block.synchronize()
            t0 = time.perf_counter()

        _check(lib.nvfp4_tp4_gather(self.pipe, layer, stage), "nvfp4_tp4_gather")
        if stage == 1:
            for d, r in enumerate(self.block.ranks):
                with torch.cuda.device(d):
                    self.block.op(r, "swiglu", r["up"], r["act"], r["m"], 3584)
                    r[complete].record(r["compute"])
        else:
            for d, r in enumerate(self.block.ranks):
                with torch.cuda.device(d):
                    r[complete].record(r["compute"])

        if self.profile_stages:
            self.block.synchronize()
            self.stage_ms["qkv" if stage == 0 else "wup"].append((time.perf_counter() - t0) * 1000.0)

    def row_project(self, key: str, weight: str, producer: str, complete: str, residual: str, target: str, gate: int) -> None:
        lib = _get_lib()
        key_id = 0 if key == "packed_attention" else 1
        layer = int(self.block.current_layer)
        if self.profile_stages:
            self.block.synchronize()
            t0 = time.perf_counter()

        _check(lib.nvfp4_tp4_row_project(self.pipe, layer, key_id), "nvfp4_tp4_row_project")
        for d, r in enumerate(self.block.ranks):
            with torch.cuda.device(d):
                self.block.op(r, "local_residual", r["local_projection"], r[residual], r["mod"], r["indices"], r[target], r["rows"], 5376, gate)
                r[complete].record(r["compute"])

        if self.profile_stages:
            self.block.synchronize()
            self.stage_ms[weight].append((time.perf_counter() - t0) * 1000.0)

    def close(self) -> None:
        self.block.synchronize()
        for name, orig in self.original.items():
            setattr(self.block, name, orig)
        if self.pipe:
            _get_lib().nvfp4_tp4_destroy(self.pipe)
            self.pipe = ctypes.c_void_p()
