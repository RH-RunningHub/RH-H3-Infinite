"""Opt-in native INT8c tiled dataflow pipeline (`h3_int8_pipeline.py`)."""

from __future__ import annotations

import ctypes

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib

POINTER_FIELDS = (
    "input source_q source_s maxima full_q full_s tiles weight weight_s "
    "lora_a lora_as lora_b lora_bs z zq zs projection activation residual "
    "modulation indices output compute copy producer complete"
).split()


class Int8TileRank(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in ("device", "m", "rows", "offset", "rank", "padded_rank")]
    _fields_ += [("alpha", ctypes.c_float), ("reserved", ctypes.c_int)]
    _fields_ += [(k, ctypes.c_void_p) for k in POINTER_FIELDS]


assert ctypes.sizeof(Int8TileRank) == 240


class Int8Pipeline:
    def __init__(self, block, dit, adapter, tile_rows: int = 4096) -> None:
        if not dit.optimized or not block.row_projection or hasattr(block, "tile_pipeline"):
            raise ValueError("Requires the native INT8c TP4/CP2 row-projection path")
        if hasattr(block, "int8_pipeline"):
            raise ValueError("INT8 pipeline already installed")
        if tile_rows < 64 or tile_rows % 64:
            raise ValueError("tile_rows must be a positive multiple of 64")
        self.block, self.dit, self.adapter = block, dit, adapter
        self.tile_rows = tile_rows
        self.lib = ctypes.CDLL(str(resolve_kernel_lib("libh3_int8_pipeline.so")))
        self.lib.h3_int8_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.h3_int8_destroy.argtypes = [ctypes.c_void_p]
        for name in ("h3_int8_gather", "h3_int8_project"):
            getattr(self.lib, name).argtypes = [ctypes.c_void_p, ctypes.POINTER(Int8TileRank), ctypes.c_int]
        self.handle = ctypes.c_void_p()
        n_ranks = len(block.ranks)
        self.descriptors = [(Int8TileRank * n_ranks)() for _ in range(4)]
        self.buffers = []
        self.original = {name: getattr(block, name) for name in ("gather", "row_project", "project_qkv", "project_ffn")}
        block.synchronize()
        self.check(self.lib.h3_int8_create(tile_rows, max(r["m"] for r in block.ranks), ctypes.byref(self.handle)))
        try:
            for d, r in enumerate(block.ranks):
                with torch.cuda.device(d):
                    self.buffers.append(
                        dict(
                            maxima=torch.empty(4, r["m"], device=d, dtype=torch.float32),
                            scale=torch.empty(r["m"], device=d, dtype=torch.float32),
                            z=torch.empty(tile_rows, adapter.rank, device=d, dtype=torch.bfloat16),
                            zq=torch.empty(tile_rows, (adapter.rank + 255) // 256 * 256, device=d, dtype=torch.int8),
                            zs=torch.empty(tile_rows, device=d, dtype=torch.float32),
                        )
                    )
                    for key in (
                        "norm_ready",
                        "ag_done",
                        "norm2_ready",
                        "ag2_done",
                        "proj_ready",
                        "rs_done",
                        "down_ready",
                        "rs2_done",
                    ):
                        r[key].record(r["copy"])
            block.synchronize()
        except Exception:
            self.lib.h3_int8_destroy(self.handle)
            self.handle = ctypes.c_void_p()
            raise
        block.gather = self.gather
        block.row_project = self.row_project
        block.project_qkv = lambda r: None
        block.project_ffn = lambda r: None
        block.int8_pipeline = self
        self.backends = {"baseline": (self.lib, self.handle)}
        self.backend = "baseline"

    def select_backend(self, name: str) -> None:
        if name not in ("baseline", "m64n128", "m128n128", "m128n64"):
            raise ValueError("Unknown exact GEMM backend")
        self.block.synchronize()
        if name not in self.backends:
            lib = ctypes.CDLL(str(resolve_kernel_lib(f"libh3_int8_pipeline_{name}.so")))
            lib.h3_int8_create.argtypes = self.lib.h3_int8_create.argtypes
            lib.h3_int8_destroy.argtypes = self.lib.h3_int8_destroy.argtypes
            for entry in ("h3_int8_gather", "h3_int8_project"):
                getattr(lib, entry).argtypes = getattr(self.lib, entry).argtypes
                getattr(lib, entry).restype = ctypes.c_int
            handle = ctypes.c_void_p()
            self.check(lib.h3_int8_create(self.tile_rows, max(r["m"] for r in self.block.ranks), ctypes.byref(handle)))
            self.backends[name] = (lib, handle)
        self.lib, self.handle = self.backends[name]
        self.backend = name

    @staticmethod
    def check(status: int) -> None:
        if status:
            raise RuntimeError(f"Native INT8 pipeline CUDA {status}")

    def base(self, stage: int, producer: str, complete: str, kind: str):
        values = self.descriptors[stage]
        layer = self.block.current_layer
        for d, r in enumerate(self.block.ranks):
            v, work = values[d], self.buffers[d]
            for key in ("device", "m", "rows", "offset"):
                setattr(v, key, r[key])
            v.rank = self.adapter.rank
            v.padded_rank = (v.rank + 255) // 256 * 256
            v.compute, v.copy = r["compute"].cuda_stream, r["copy"].cuda_stream
            v.producer, v.complete = r[producer].cuda_event, r[complete].cuda_event
            v.weight = self.dit.store["q", layer, d, kind].data_ptr()
            v.weight_s = self.dit.store["s", layer, d, kind].data_ptr()
            parts = self.adapter.fused_parts[layer, d, kind]
            if len(parts) != 1:
                raise ValueError("Pipeline requires canonical fused QKV and one packed adapter per projection")
            key, factors = parts[0]
            a, sa, b, sb, scale, k = factors
            assert a.shape[0] == v.rank and b.shape[1] == v.padded_rank and a.shape[1] == k
            v.lora_a, v.lora_as = a.data_ptr(), sa.data_ptr()
            v.lora_b, v.lora_bs = b.data_ptr(), sb.data_ptr()
            v.alpha = scale * self.adapter.strength
            for name in ("z", "zq", "zs"):
                setattr(v, name, work[name].data_ptr())
            self.adapter.target_calls.update(key.split("|"))
            self.adapter.calls += 1
        return values

    def gather(self, producer: str, complete: str) -> None:
        stage = {"norm_ready": 0, "norm2_ready": 1}[producer]
        kind = "wqkv" if stage == 0 else "wup"
        values = self.base(stage, producer, complete, kind)
        for d, r in enumerate(self.block.ranks):
            v = values[d]
            for dest, source in (
                ("input", "local_norm"),
                ("source_q", "local_q"),
                ("source_s", "local_qs"),
                ("full_q", "full_q"),
                ("full_s", "full_qs"),
                ("output", "qkv" if stage == 0 else "up"),
                ("activation", "act"),
            ):
                setattr(v, dest, r[source].data_ptr())
        self.check(self.lib.h3_int8_gather(self.handle, values, stage))

    def row_project(self, key: str, weight: str, producer: str, complete: str, residual: str, target: str, gate: int) -> None:
        stage = {"packed_attention": 2, "act": 3}[key]
        assert gate == (2 if stage == 2 else 5)
        values = self.base(stage, producer, complete, weight)
        for d, r in enumerate(self.block.ranks):
            v, work = values[d], self.buffers[d]
            v.input = r[key].data_ptr()
            v.source_q = r["qkv"].data_ptr()
            v.source_s = work["scale"].data_ptr()
            v.maxima = work["maxima"].data_ptr()
            v.full_q = r[key + "_full"].data_ptr()
            v.full_s = work["scale"].data_ptr()
            v.tiles = r[key + "_tiles"].data_ptr()
            for dest, source in (
                ("projection", "local_projection"),
                ("residual", residual),
                ("modulation", "mod"),
                ("indices", "indices"),
                ("output", target),
            ):
                setattr(v, dest, r[source].data_ptr())
        self.check(self.lib.h3_int8_project(self.handle, values, stage))

    def close(self) -> None:
        if not self.handle.value:
            return
        self.block.synchronize()
        for name, original in self.original.items():
            setattr(self.block, name, original)
        del self.block.int8_pipeline
        for lib, handle in self.backends.values():
            self.check(lib.h3_int8_destroy(handle))
        self.backends.clear()
        self.handle = ctypes.c_void_p()
        self.buffers.clear()
