"""Resident H3 DiT supporting both 8-GPU (TP4xCP2) and 4-GPU (TP4xCP1) topologies (`resident_dit.py`)."""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import torch

from .distributed_block import DistributedBlock, _resolve_n_gpus, shard_weights
from .h3_dit_optimized import configure_v6
from .h3_int8_convrot_c import ConvRotC
from .h3_native_stack_adapter import load_frontend
from .h3_resident_layout import place_text_frontend
from .h3_turbo_lora import TurboWeights
from .native_h3 import Native

os.environ.setdefault("H3_INT8C", "1")
os.environ.setdefault("H3_ALL_INT8", "1")

SIGNATURES = {
    (5376, 5376, 0): "wqkv",
    (5376, 7168, 1): "wo",
    (7168, 5376, 0): "wup",
    (5376, 14336, 1): "wdown",
}
KEYS = tuple(SIGNATURES.values())
SMALL = ("norm1", "norm2", "qw", "kw")
LAYERS = int(os.environ.get("H3_LAYERS", "50"))
RANKS = 8


class ResidentBlock(DistributedBlock):
    """DistributedBlock buffers for one geometry (4-GPU TP4xCP1 or 8-GPU TP4xCP2); weights injected per layer."""

    def __init__(self, native: Native, fixture, *, n_gpus: int | None = None) -> None:
        self.n_gpus = _resolve_n_gpus(n_gpus if n_gpus is not None else getattr(native, "n_gpus", None))
        self.cp_size = self.n_gpus // 4
        self.row_projection = True
        self.cyclic_peers = False
        self.native = native
        self.ranks = []
        self.calls = 0
        self.barrier = None
        self.reference_attention = False
        self.precomputed_modulation = None
        self.current_layer = 0
        x, temb, indices, rope = fixture
        self.tokens = x.shape[1]
        self.timesteps = temb.shape[0]
        assert self.tokens >= self.n_gpus and x.shape[-1] == 5376
        self.slices = []
        if self.cp_size == 2:
            split = (self.tokens + 1) // 2
            cp_bounds = [(0, split), (split, self.tokens)]
        else:
            cp_bounds = [(0, self.tokens)]
        for d in range(self.n_gpus):
            begin, end = cp_bounds[d // 4]
            m = end - begin
            t = d % 4
            counts = [m // 4 + (i < m % 4) for i in range(4)]
            offset = sum(counts[:t])
            rows = counts[t]
            first = begin + offset
            last = first + rows
            self.slices.append((first, last))
            with torch.cuda.device(d):

                def empty(shape, dtype=torch.bfloat16):
                    return torch.empty(shape, device=d, dtype=dtype)

                r = dict(
                    device=d,
                    t=t,
                    m=m,
                    rows=rows,
                    offset=offset,
                    counts=counts,
                    x=x[0, first:last].contiguous().to(d),
                    indices=indices[first:last].contiguous().to(d),
                    temb=temb.to(d),
                    cos=rope[0][begin:end].to(torch.bfloat16).contiguous().to(d),
                    sin=rope[1][begin:end].to(torch.bfloat16).contiguous().to(d),
                    temb_act=empty(temb.shape),
                    mod_float=empty((self.timesteps, 24192), torch.float32),
                    mod_shard=empty((self.timesteps, 24192)),
                    mod=empty((self.timesteps, 96768)),
                    local_norm=empty((rows, 5376)),
                    full_norm=empty((m, 5376)),
                    qkv=empty((m, 5376)),
                    q=empty((14, m, 128)),
                    k=empty((14, m, 128)),
                    v=empty((14, m, 128)),
                    local_o=empty((14, m, 128), torch.float32),
                    local_lse=empty((14, m), torch.float32),
                    attention=empty((14, m, 128)),
                    packed_attention=empty((m, 1792)),
                    partial=None,
                    scratch=None,
                    up=empty((m, 7168)),
                    act=empty((m, 3584)),
                    after_attn=empty((rows, 5376)),
                    out=empty((rows, 5376)),
                    compute=torch.cuda.Stream(),
                    copy=torch.cuda.Stream(),
                )
                if self.cp_size == 2:
                    other = cp_bounds[1 - d // 4]
                    r["rk"] = empty((14, other[1] - other[0], 128))
                    r["rv"] = empty((14, other[1] - other[0], 128))
                    r["remote_o"] = empty((14, m, 128), torch.float32)
                    r["remote_lse"] = empty((14, m), torch.float32)
                else:
                    r["rk"] = None
                    r["rv"] = None
                    r["remote_o"] = None
                    r["remote_lse"] = None
                for key, channels in [("packed_attention", 1792), ("act", 3584)]:
                    r[key + "_tiles"] = empty((4, rows, channels))
                    r[key + "_full"] = empty((rows, 4 * channels))
                r["local_projection"] = empty((rows, 5376), torch.float32)
                for event in [
                    "mod_ready",
                    "mod_done",
                    "norm_ready",
                    "ag_done",
                    "kv_ready",
                    "kv_received",
                    "proj_ready",
                    "rs_done",
                    "norm2_ready",
                    "ag2_done",
                    "down_ready",
                    "rs2_done",
                    "done",
                ]:
                    r[event] = torch.cuda.Event()
                for key in KEYS + ("wm", "bm") + SMALL:
                    r[key] = None
                self.ranks.append(r)
        self.synchronize()
        self.mod_buffers = [r["mod"] for r in self.ranks]


def _pin(t: torch.Tensor) -> torch.Tensor:
    h = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
    h.copy_(t)
    return h


class ResidentDiT:
    """Resident H3 DiT: frontend + 50 layers + AdaLN scalar tables across 4 or 8 GPUs."""

    def __init__(
        self,
        name: str,
        model_dir,
        lora_path=None,
        lora_sha=None,
        native: Native | None = None,
        *,
        n_gpus: int | None = None,
    ) -> None:
        self.name = name
        self.model_dir = Path(model_dir)
        self.lora_path = lora_path
        self.lora_sha = lora_sha
        self.n_gpus = _resolve_n_gpus(n_gpus)
        self.native = native or Native(n_gpus=self.n_gpus)
        self.convrot = ConvRotC(256)
        self.store: dict = {}
        self.home: dict = {}
        self.frontend_home: dict = {}
        self.model = None
        self.on_gpu = False
        self.report: dict = {}

    def _put(self, key, tensor, device: int) -> None:
        self.store[key] = tensor
        self.home[key] = device

    @torch.inference_mode()
    def load(self, video_scheduler, audio_scheduler, steps: int = 5) -> None:
        start = time.perf_counter()
        kwargs = {}
        if self.lora_path is not None:
            kwargs = dict(lora_path=self.lora_path, model_dir=self.model_dir, expected_sha=self.lora_sha)
        lora = TurboWeights(**kwargs)
        model = load_frontend(lora.transform, model_dir=self.model_dir)
        place_text_frontend(model, self.n_gpus - 1)
        self.model = model
        self.lora_report = None

        video_scheduler.set_timesteps(steps, device="cuda:0")
        audio_scheduler.set_timesteps(steps, device="cuda:0")
        scalars = set()
        for vt, at in zip(video_scheduler.timesteps, audio_scheduler.timesteps):
            vt, at = float(vt), float(at)
            scalars |= {torch.tensor(v, dtype=torch.float32).item() for v in (vt, at, max(vt, 0.999), 1.0)}
        self.scalars = sorted(scalars)
        ts = torch.tensor(self.scalars, dtype=torch.float32)
        emb = model.time_embedder(model.time_proj(ts.cuda()).to(torch.float32))
        self.scalar_emb = emb.detach().float()
        n = len(self.scalars)

        fixture = (
            torch.zeros(1, 64, 5376, dtype=torch.bfloat16),
            emb.detach().cpu(),
            torch.zeros(64, dtype=torch.long),
            (torch.zeros(64, 128), torch.zeros(64, 128)),
        )
        runner = ResidentBlock(self.native, fixture, n_gpus=self.n_gpus)
        runner.cyclic_peers = True
        tables = [[None] * LAYERS for _ in range(self.n_gpus)]
        quant_seconds = 0.0
        for layer in range(LAYERS):
            weights = lora.load_block(layer)
            placed = [shard_weights(weights, d, True) for d in range(self.n_gpus)]
            del weights
            for d, r in enumerate(runner.ranks):
                r.update(placed[d])
            runner.synchronize()
            runner.timesteps = n
            for d, r in enumerate(runner.ranks):
                with torch.cuda.device(d):
                    r["temb"] = emb.detach().to(d)
                    r["temb_act"] = torch.empty((n, 2688), device=d, dtype=torch.bfloat16)
                    r["mod_float"] = torch.empty((n, 24192), device=d, dtype=torch.float32)
                    r["mod_shard"] = torch.empty((n, 24192), device=d, dtype=torch.bfloat16)
                    r["mod"] = torch.empty((n, 96768), device=d, dtype=torch.bfloat16)
            runner.synchronize()
            for d, r in enumerate(runner.ranks):
                with torch.cuda.device(d):
                    runner.op(r, "silu_cast", r["temb"], r["temb_act"], r["temb"].numel())
                    runner.op(r, "gemm_bf16", r["temb_act"], r["wm"], r["mod_float"], n, 24192, 2688, 1)
                    runner.op(r, "bias_cast", r["mod_float"], r["bm"], r["mod_shard"], n, 24192)
                    r["mod_ready"].record(r["compute"])
            runner.gather_mod()
            runner.synchronize()
            for d, r in enumerate(runner.ranks):
                tables[d][layer] = r["mod"].clone()
            q0 = time.perf_counter()
            for d in range(self.n_gpus):
                with torch.cuda.device(d):
                    for key in KEYS:
                        q, scale, _ = self.convrot.fold_quant_w8(placed[d][key])
                        self._put(("q", layer, d, key), q, d)
                        self._put(("s", layer, d, key), scale, d)
                    for key in SMALL:
                        self._put((key, layer, d), placed[d][key], d)
            runner.synchronize()
            quant_seconds += time.perf_counter() - q0
            for d, r in enumerate(runner.ranks):
                for key in KEYS + ("wm", "bm") + SMALL:
                    r[key] = None
            del placed
            for d in range(self.n_gpus):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()
        for d in range(self.n_gpus):
            self._put(("T", d), torch.stack(tables[d]), d)
        del tables, runner
        gc.collect()
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        self.on_gpu = True
        self.lora_report = lora.report() if lora.used else None
        self.report = dict(
            load_seconds=time.perf_counter() - start,
            quant_seconds=quant_seconds,
            scalars=self.scalars,
            mem_gib=self.mem_gib(),
            n_gpus=self.n_gpus,
        )

    def mem_gib(self) -> list[float]:
        return [round(torch.cuda.memory_allocated(d) / 2**30, 3) for d in range(self.n_gpus)]

    def _tensors(self):
        for key, t in self.store.items():
            yield key, self.home[key], t
        for name, p in list(self.model.named_parameters()) + list(self.model.named_buffers()):
            yield ("fe", name), p.device.index, p.data

    @torch.inference_mode()
    def pack(self) -> float:
        assert self.on_gpu and not hasattr(self, "host")
        start = time.perf_counter()
        align = 512
        cursor = [0] * self.n_gpus
        self.layout = {d: [] for d in range(self.n_gpus)}
        items = list(self._tensors())
        for key, d, t in items:
            off = (cursor[d] + align - 1) // align * align
            nbytes = t.numel() * t.element_size()
            self.layout[d].append((key, off, tuple(t.shape), t.dtype, nbytes))
            cursor[d] = off + nbytes
        self.host = {d: torch.empty(max(cursor[d], 1), dtype=torch.uint8, pin_memory=True) for d in range(self.n_gpus)}
        index = {key: (d, off, nbytes) for d in range(self.n_gpus) for key, off, _, _, nbytes in self.layout[d]}
        for key, d, t in items:
            _, off, nbytes = index[key]
            self.host[d][off : off + nbytes].copy_(t.contiguous().view(torch.uint8).reshape(-1))
        self.packed_bytes = cursor
        self._drop_gpu()
        return time.perf_counter() - start

    CACHE_VERSION = 1

    def _cache_key(self):
        mod_file = Path(sys.modules[ConvRotC.__module__].__file__)
        return dict(
            version=self.CACHE_VERSION,
            n_gpus=self.n_gpus,
            model_dir=str(self.model_dir),
            lora_path=str(self.lora_path),
            lora_sha=self.lora_sha,
            kernel=str(mod_file.stat().st_mtime),
        )

    def save_cache(self, cache_dir) -> float:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        for d in range(self.n_gpus):
            with open(cache_dir / f"card{d}.bin.tmp", "wb") as f:
                f.write(memoryview(self.host[d].numpy()))
            (cache_dir / f"card{d}.bin.tmp").rename(cache_dir / f"card{d}.bin")
        meta = dict(
            key=self._cache_key(),
            layout=self.layout,
            packed_bytes=self.packed_bytes,
            scalars=self.scalars,
            scalar_emb=self.scalar_emb.cpu(),
            report=self.report,
        )
        torch.save(meta, cache_dir / "meta.pt")
        return time.perf_counter() - start

    @classmethod
    def from_cache(cls, name, model_dir, cache_dir, lora_path=None, lora_sha=None, native=None, *, n_gpus: int | None = None):
        import threading

        cache_dir = Path(cache_dir)
        if not (cache_dir / "meta.pt").exists():
            return None
        self = cls(name, model_dir, lora_path, lora_sha, native, n_gpus=n_gpus)
        meta = torch.load(cache_dir / "meta.pt", weights_only=False)
        if meta["key"] != self._cache_key():
            return None
        start = time.perf_counter()
        self.layout = meta["layout"]
        self.packed_bytes = meta["packed_bytes"]
        self.scalars = meta["scalars"]
        self.scalar_emb = meta["scalar_emb"].to("cuda:0")
        self.report = dict(meta["report"], from_cache=True)
        model = load_frontend(None, model_dir=self.model_dir)
        place_text_frontend(model, self.n_gpus - 1)
        self.model = model
        self.on_gpu = True
        self._drop_gpu()
        self.host = {}

        def read(d: int) -> None:
            buf = torch.empty(max(self.packed_bytes[d], 1), dtype=torch.uint8, pin_memory=True)
            with open(cache_dir / f"card{d}.bin", "rb") as f:
                f.readinto(memoryview(buf.numpy()))
            self.host[d] = buf

        threads = [threading.Thread(target=read, args=(d,)) for d in range(self.n_gpus)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.report["cache_load_seconds"] = time.perf_counter() - start
        return self

    @classmethod
    def open(cls, name, model_dir, cache_dir, video_scheduler, audio_scheduler, lora_path=None, lora_sha=None, native=None, *, n_gpus: int | None = None):
        self = cls.from_cache(name, model_dir, cache_dir, lora_path, lora_sha, native, n_gpus=n_gpus)
        if self is not None:
            return self
        self = cls(name, model_dir, lora_path, lora_sha, native, n_gpus=n_gpus)
        self.load(video_scheduler, audio_scheduler)
        self.pack()
        self.report["cache_save_seconds"] = self.save_cache(cache_dir)
        return self

    def _drop_gpu(self) -> None:
        for key in list(self.store):
            self.store[key] = None
        for _, p in list(self.model.named_parameters()) + list(self.model.named_buffers()):
            p.data = torch.empty(0, dtype=p.dtype, device="cpu")
        self.gpu = {}
        gc.collect()
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        self.on_gpu = False

    def offload(self) -> float:
        assert self.on_gpu
        start = time.perf_counter()
        self._drop_gpu()
        return time.perf_counter() - start

    @torch.inference_mode()
    def onload(self) -> float:
        assert not self.on_gpu
        start = time.perf_counter()
        streams = {d: torch.cuda.Stream(device=d) for d in range(self.n_gpus)}
        self.gpu = {}
        for d in range(self.n_gpus):
            with torch.cuda.device(d), torch.cuda.stream(streams[d]):
                self.gpu[d] = torch.empty(self.host[d].numel(), dtype=torch.uint8, device=d)
                self.gpu[d].copy_(self.host[d], non_blocking=True)
        for d in range(self.n_gpus):
            streams[d].synchronize()
        params = dict(list(self.model.named_parameters()) + list(self.model.named_buffers()))
        for d in range(self.n_gpus):
            for key, off, shape, dtype, nbytes in self.layout[d]:
                view = self.gpu[d][off : off + nbytes].view(dtype).reshape(shape)
                if key[0] == "fe":
                    params[key[1]].data = view
                else:
                    self.store[key] = view
        self.on_gpu = True
        return time.perf_counter() - start

    def match_rows(self, temb: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(temb.detach().float().to(self.scalar_emb.device), self.scalar_emb)
        best, idx = dist.min(dim=1)
        scale = self.scalar_emb.norm(dim=1).max()
        assert bool((best <= 1e-3 * scale).all()), f"timestep embedding not in AdaLN tables: {best.tolist()}"
        return idx.cpu()

    def _op(self, block, original, r, name, *args) -> None:
        if name == "gemm_bf16":
            key = SIGNATURES.get((args[4], args[5], int(args[6]) if len(args) >= 7 else 0))
            if key is not None:
                layer, d = block.current_layer, r["device"]
                x, out = args[0], args[2]
                with torch.cuda.stream(r["compute"]):
                    self.convrot.gemm_w8a8(x, self.store[("q", layer, d, key)], self.store[("s", layer, d, key)], out=out)
                return
        original(r, name, *args)

    def stack(self) -> "ResidentStack":
        return ResidentStack(self)


class ResidentStack(torch.nn.Module):
    """Drop-in main block for the diffusers denoiser; geometry comes from step 0's arguments."""

    def __init__(self, dit: ResidentDiT) -> None:
        super().__init__()
        self.dit = dit
        self.block = None
        self.calls = 0
        self.stack_times: list[float] = []
        self.build_seconds = 0.0
        self.workspace_rebuilds = 0

    def begin_request(self) -> None:
        self.end_request()
        self.calls = 0
        self.stack_times = []
        self.build_seconds = 0.0
        self.workspace_rebuilds = 0

    def end_request(self) -> None:
        if self.block is not None:
            self.block.synchronize()
            self.block = None
            self.activations = None
            self.gathered = None
            gc.collect()

    def _build(self, hidden_states, temb, adaln_indices, rotary_emb) -> None:
        t0 = time.perf_counter()
        dit = self.dit
        fixture = (
            hidden_states.detach().cpu(),
            temb.detach().cpu(),
            adaln_indices.detach().cpu(),
            tuple(x.detach().cpu() for x in rotary_emb),
        )
        block = ResidentBlock(dit.native, fixture, n_gpus=dit.n_gpus)
        configure_v6(block)
        original = block.op
        block.op = lambda r, name, *args: dit._op(block, original, r, name, *args)
        self.block = block
        self.activations = [(r["x"], r["out"]) for r in block.ranks]
        self.gathered = torch.empty_like(hidden_states, device="cuda:0")
        self.gather_stream = torch.cuda.Stream(device=0)
        self.build_seconds += time.perf_counter() - t0
        self.workspace_rebuilds += 1

    @torch.inference_mode()
    def forward(self, hidden_states, temb, adaln_indices, rotary_emb):
        dit = self.dit
        if self.calls == 0:
            self.t_first = time.perf_counter()
        if self.block is None:
            self._build(hidden_states, temb, adaln_indices, rotary_emb)
        block = self.block
        n_gpus = dit.n_gpus
        block.synchronize()
        rows = dit.match_rows(temb)
        idx_cpu = adaln_indices.detach().cpu()
        selected = []
        for d in range(n_gpus):
            with torch.cuda.device(d):
                selected.append(dit.store[("T", d)].index_select(1, rows.to(d)))
        for d, r in enumerate(block.ranks):
            lo, hi = block.slices[d]
            with torch.cuda.device(d):
                r["indices"] = idx_cpu[lo:hi].contiguous().to(d)
                block.native.copy(self.activations[d][0], hidden_states[0, lo:hi], r["copy"])
        block.synchronize()
        begin = time.perf_counter()
        for layer in range(LAYERS):
            block.current_layer = layer
            for d, r in enumerate(block.ranks):
                for key in SMALL:
                    r[key] = dit.store[(key, layer, d)]
                r["x"] = self.activations[d][layer % 2]
                r["out"] = self.activations[d][1 - layer % 2]
            block.precomputed_modulation = [selected[d][layer] for d in range(n_gpus)]
            block.run()
        block.synchronize()
        self.stack_times.append(time.perf_counter() - begin)
        with torch.cuda.device(0):
            for r, (lo, hi) in zip(block.ranks, block.slices):
                block.native.copy(self.gathered[0, lo:hi], r["out"], self.gather_stream)
            self.gather_stream.synchronize()
        self.calls += 1
        result = self.gathered
        if block.tokens > 60000:
            self.block = None
            self.activations = None
            self.gathered = None
            del block
            gc.collect()
            # Do NOT call `torch.cuda.empty_cache()` here: boot-time CUDAGraphs (`QwenTP` + `DecodeGraph`)
            # rely on allocator pools staying mapped.
        return result
