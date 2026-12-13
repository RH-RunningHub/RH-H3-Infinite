"""Base-only TP4/CP2 (or TP4/CP1) resident INT8c adapter (`static_int8c_resident.py`)."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .distributed_block import shard_weights
from .h3_resident_layout import place_text_frontend
from .resident_dit import KEYS, LAYERS, SMALL, ResidentBlock, ResidentDiT
from .static_int8c_model import QuantizedWeights, file_hash, load_frontend


def shard_scales(weights: dict[str, torch.Tensor], device: int) -> dict[str, torch.Tensor]:
    t = device % 4
    a = t * 1792
    b = t * 3584
    return dict(
        wqkv=torch.cat([weights[f"attn.to_{k}.weight_scale"][a : a + 1792] for k in ("q", "k", "v")])
        .contiguous()
        .to(device),
        wo=weights["attn.to_out.0.weight_scale"].to(device),
        wup=torch.cat(
            [
                weights["ff.net.0.proj.weight_scale"][b : b + 3584],
                weights["ff.net.0.proj.weight_scale"][14336 + b : 14336 + b + 3584],
            ]
        )
        .contiguous()
        .to(device),
        wdown=weights["ff.net.2.weight_scale"].to(device),
    )


class StaticInt8CResident(ResidentDiT):
    def __init__(self, name, model_dir, native=None, *, n_gpus: int | None = None) -> None:
        super().__init__(name, model_dir, native=native, n_gpus=n_gpus)
        self.weights = QuantizedWeights(model_dir)
        self.schedule = dict(points=20, video_shift=12.0, audio_shift=3.0)

    def _cache_key(self):
        return dict(
            schema="h3.static_int8c.native_cache.v1",
            lora=None,
            n_gpus=self.n_gpus,
            quant_manifest_sha256=file_hash(self.model_dir / "int8c-manifest.json"),
            schedule=self.schedule,
            layout=f"TP4-CP{self.n_gpus // 4}-full-K-row-projection",
            adapter_sha256=file_hash(__file__),
            resident_sha256=file_hash(Path(__file__).with_name("resident_dit.py")),
            loader_sha256=file_hash(Path(__file__).with_name("static_int8c_model.py")),
            int8c_sha256=file_hash(Path(__file__).resolve().parent / "h3_int8_convrot_c.py"),
            torch_version=torch.__version__,
            cuda=torch.version.cuda,
            capability=torch.cuda.get_device_capability(0),
        )

    @torch.inference_mode()
    def load(self, video_scheduler, audio_scheduler, steps: int = 20):
        assert steps == 20 and video_scheduler.config.shift == 12.0 and audio_scheduler.config.shift == 3.0
        started = time.perf_counter()
        model = load_frontend(self.weights)
        place_text_frontend(model, self.n_gpus - 1)
        self.model = model
        for s in (video_scheduler, audio_scheduler):
            s.set_timesteps(steps, device="cuda:0")
        values = set()
        for vt, at in zip(video_scheduler.timesteps, audio_scheduler.timesteps):
            vt, at = float(vt), float(at)
            values |= {float(torch.tensor(v, dtype=torch.float32)) for v in (vt, at, max(vt, 0.999), 1.0)}
        self.scalars = sorted(values)
        ts = torch.tensor(self.scalars, device="cuda:0", dtype=torch.float32)
        emb = model.time_embedder(model.time_proj(ts).float())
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
        tables = [[] for _ in range(self.n_gpus)]
        for layer in range(LAYERS):
            weights = self.weights.block(layer)
            placed = [shard_weights(weights, d, True) for d in range(self.n_gpus)]
            scales = [shard_scales(weights, d) for d in range(self.n_gpus)]
            del weights
            for d, r in enumerate(runner.ranks):
                r.update(placed[d])
                with torch.cuda.device(d):
                    r["temb"] = emb.detach().to(d)
                    for name, shape, dtype in [
                        ("temb_act", (n, 2688), torch.bfloat16),
                        ("mod_float", (n, 24192), torch.float32),
                        ("mod_shard", (n, 24192), torch.bfloat16),
                        ("mod", (n, 96768), torch.bfloat16),
                    ]:
                        r[name] = torch.empty(shape, device=d, dtype=dtype)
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
                tables[d].append(r["mod"].clone())
                for key in KEYS:
                    assert placed[d][key].dtype == torch.int8
                    self._put(("q", layer, d, key), placed[d][key], d)
                    self._put(("s", layer, d, key), scales[d][key], d)
                for key in SMALL:
                    self._put((key, layer, d), placed[d][key], d)
                for key in KEYS + ("wm", "bm") + SMALL:
                    r[key] = None
            del placed, scales
        for d in range(self.n_gpus):
            self._put(("T", d), torch.stack(tables[d]), d)
        del tables, runner
        gc.collect()
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        self.on_gpu = True
        self.lora_report = None
        self.report = dict(
            load_seconds=time.perf_counter() - started,
            quant_seconds=0.0,
            quantized_once_in_canonical_package=True,
            scalars=self.scalars,
            mem_gib=self.mem_gib(),
            lora=None,
        )

    @classmethod
    def read_cache(cls, name, model_dir, cache_dir, native=None, *, n_gpus: int | None = None):
        cache_dir = Path(cache_dir)
        self = cls(name, model_dir, native, n_gpus=n_gpus)
        meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)
        if meta["key"] != self._cache_key():
            raise ValueError("INT8c native cache identity/schedule differs")
        started = time.perf_counter()
        self.layout = meta["layout"]
        self.packed_bytes = meta["packed_bytes"]
        self.scalars = meta["scalars"]
        self.scalar_emb = meta["scalar_emb"].to("cuda:0")
        self.report = dict(meta["report"], from_cache=True)
        self.model = load_frontend(self.weights)
        place_text_frontend(self.model, self.n_gpus - 1)
        self.on_gpu = True
        self._drop_gpu()
        self.host = {}
        expected = json.loads((cache_dir / "cache-bytehashes.json").read_text())

        def read(d: int) -> None:
            size = max(self.packed_bytes[d], 1)
            path = cache_dir / f"card{d}.bin"
            assert path.stat().st_size == size
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            with path.open("rb") as f:
                assert f.readinto(memoryview(buf.numpy())) == size
            assert hashlib.sha256(memoryview(buf.numpy())).hexdigest() == expected[str(d)], path
            self.host[d] = buf

        with ThreadPoolExecutor(max_workers=self.n_gpus) as pool:
            list(pool.map(read, range(self.n_gpus)))
        self.report["cache_load_seconds"] = time.perf_counter() - started
        return self
