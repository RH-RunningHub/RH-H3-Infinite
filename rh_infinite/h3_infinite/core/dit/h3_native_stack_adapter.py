"""Frontend loader and native stack adapter for MiniMax-H3 (`h3_native_stack_adapter.py`)."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
from safetensors import safe_open

from rh_infinite.common.kernel_loader import resolve_model_path

from .distributed_block import DistributedBlock, load_weights, shard_weights


def default_transformer_dir() -> Path:
    return resolve_model_path("h3") / "transformer"


def load_frontend(state_transform=None, model_dir=None):
    model_dir = default_transformer_dir() if model_dir is None else Path(model_dir)
    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel.from_config(model_dir / "config.json")
    model.transformer_blocks = torch.nn.ModuleList()
    mapping = json.loads((model_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in mapping if not k.startswith("transformer_blocks.")]
    state = {}
    for filename in sorted({mapping[k] for k in keys}):
        with safe_open(model_dir / filename, framework="pt", device="cpu") as f:
            for k in keys:
                if mapping[k] == filename:
                    state[k] = f.get_tensor(k)
    if state_transform is not None:
        state = state_transform(state, "")
    model.load_state_dict(state, strict=True, assign=True)
    model.to("cuda:0").eval()
    assert not any(p.is_meta for p in model.parameters())
    return model


class NativeStackAdapter(torch.nn.Module):
    def __init__(
        self,
        model,
        video_scheduler,
        audio_scheduler,
        steps,
        run_dir,
        weight_loader=None,
        validate_original=False,
        fixture=None,
        inputs=None,
        tables=None,
        skip_adaln=False,
        n_gpus: int | None = None,
    ) -> None:
        super().__init__()
        self.validate_original = validate_original
        weight_loader = load_weights if weight_loader is None else weight_loader
        if skip_adaln:
            _base_loader = weight_loader

            def weight_loader(layer, _base=_base_loader):
                w = dict(_base(layer))
                for k in ("adaln_proj.linear.weight", "adaln_proj.linear.bias"):
                    w.pop(k, None)
                return w

        if fixture is None or inputs is None:
            raise ValueError("NativeStackAdapter requires explicit fixture and inputs tensors")
        self.run_dir = Path(run_dir)
        self.calls = 0
        self.first_validated = False
        self.stack_times: list[float] = []
        self.entry_times: list[float] = []
        start = time.perf_counter()
        self.packed_shape = tuple(fixture[0].shape)
        video_scheduler.set_timesteps(steps, device="cuda:0")
        audio_scheduler.set_timesteps(steps, device="cuda:0")
        self.plans = []
        self.embeddings = []
        cond_v = int(inputs.get("num_condition_video_rows", 0))
        cond_a = int(inputs.get("num_condition_audio_rows", 0))
        for vt, at in zip(video_scheduler.timesteps, audio_scheduler.timesteps):
            ts, idx = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                inputs["video_indices"],
                inputs["audio_indices"],
                cond_v,
                cond_a,
                inputs["text_indices"].numel(),
                float(vt),
                float(at),
                max(float(vt), 0.999),
                1.0,
            )
            emb = model.time_embedder(model.time_proj(ts.cuda()).to(torch.float32))
            self.plans.append((ts, idx * 3 + inputs["token_tags"]))
            self.embeddings.append(emb.cpu())
        assert len(self.plans) == steps - 1
        self.runner = DistributedBlock(weight_loader(0), fixture, row_projection=True, n_gpus=n_gpus)
        runner = self.runner
        self.n_gpus = runner.n_gpus
        self.positions = [x.cpu() for x in fixture[3]]
        self.first_packed = fixture[0]
        self.layers = []
        self.tables = [[] for _ in self.plans]
        names = ["norm1", "norm2", "qw", "kw", "wqkv", "wo", "wup", "wdown", "wm", "bm"]
        table_seconds = 0.0
        for layer in range(50):
            if layer == 0:
                placed = [{name: r[name] for name in names} for r in runner.ranks]
            else:
                weights = weight_loader(layer)
                placed = [shard_weights(weights, d, True) for d in range(self.n_gpus)]
                del weights
            for d, r in enumerate(runner.ranks):
                r.update(placed[d])
            runner.synchronize()
            if tables is not None:
                for step in range(len(self.embeddings)):
                    self.tables[step].append([t.to(f"cuda:{d}") for d, t in enumerate(tables[step][layer])])
            else:
                begin = time.perf_counter()
                for step, emb in enumerate(self.embeddings):
                    n = emb.shape[0]
                    runner.timesteps = n
                    for d, r in enumerate(runner.ranks):
                        with torch.cuda.device(d):
                            r["temb"] = emb.to(d)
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
                    self.tables[step].append([r["mod"] for r in runner.ranks])
                table_seconds += time.perf_counter() - begin
            if not skip_adaln:
                for r, w in zip(runner.ranks, placed):
                    for key in ["wm", "bm"]:
                        del r[key]
                        del w[key]
            self.layers.append(placed)
        self.activations = [(r["x"], r["out"]) for r in runner.ranks]
        self.gathered = torch.empty_like(fixture[0], device="cuda:0")
        self.gather_stream = torch.cuda.Stream(device=0)
        self.indices = []
        for _, idx in self.plans:
            self.indices.append([idx[lo:hi].contiguous().to(d) for d, (lo, hi) in enumerate(runner.slices)])
        runner.synchronize()
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        self.preparation = dict(
            seconds=time.perf_counter() - start,
            table_precompute_seconds=table_seconds,
            unique_time_counts=[len(ts) for ts, _ in self.plans],
            timesteps=[ts.tolist() for ts, _ in self.plans],
            table_bytes_per_rank=sum(t[0].numel() * t[0].element_size() for step in self.tables for t in step),
        )

    def forward(self, hidden_states, temb, adaln_indices, rotary_emb):
        runner = self.runner
        runner.synchronize()
        entry = time.perf_counter()
        step = self.calls
        assert step < len(self.plans)
        assert tuple(hidden_states.shape) == self.packed_shape
        for d, r in enumerate(runner.ranks):
            lo, hi = runner.slices[d]
            with torch.cuda.device(d):
                r["indices"] = self.indices[step][d]
                runner.native.copy(self.activations[d][0], hidden_states[0, lo:hi], r["copy"])
        runner.synchronize()
        begin = time.perf_counter()
        for layer in range(50):
            for d, r in enumerate(runner.ranks):
                r.update(self.layers[layer][d])
                r["x"] = self.activations[d][layer % 2]
                r["out"] = self.activations[d][1 - layer % 2]
            runner.precomputed_modulation = self.tables[step][layer]
            runner.run()
        runner.synchronize()
        self.stack_times.append(time.perf_counter() - begin)
        with torch.cuda.device(0):
            for r, (lo, hi) in zip(runner.ranks, runner.slices):
                runner.native.copy(self.gathered[0, lo:hi], r["out"], self.gather_stream)
            self.gather_stream.synchronize()
        self.first_validated = True
        self.entry_times.append(time.perf_counter() - entry)
        self.calls += 1
        return self.gathered

    def release(self) -> None:
        self.runner.synchronize()
        for key in ["runner", "layers", "tables", "activations", "indices", "gathered", "gather_stream"]:
            delattr(self, key)
        gc.collect()
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
