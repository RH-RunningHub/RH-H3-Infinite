"""Multi-adapter INT8c LoRA factor bank (`h3_workflow_lora.py`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from rh_infinite.common.kernel_loader import resolve_model_path, resolve_repo_root

from .h3_int8_convrot import regular_hadamard_cpu
from .h3_native_lora_int8c import Kernels, NativeInt8CAdapter

ROOT = resolve_repo_root()
ASSETS = Path(os.environ.get("H3_WORKFLOW_ASSETS", str(resolve_model_path("h3_int8c")))).expanduser()
REPORT = ROOT / "reports/h3-workflow-repro-v1"


def canonical(module: str, a: torch.Tensor, b: torch.Tensor):
    module = module.removeprefix("diffusion_model.")
    if module.startswith("blocks."):
        idx, tail = module.removeprefix("blocks.").split(".", 1)
        prefix = f"transformer_blocks.{idx}."
    elif module.startswith("token_refiner.blocks."):
        idx, tail = module.removeprefix("token_refiner.blocks.").split(".", 1)
        prefix = f"token_refiner.refiner_blocks.{idx}."
    else:
        raise ValueError(f"Unsupported ordinary LoRA target {module}")
    if tail == "attn.qkv_proj":
        assert b.shape[0] == 21504
        return [(prefix + f"attn.to_{q}", a, v.contiguous()) for q, v in zip("qkv", b.split(7168))]
    if tail == "attn.out_proj":
        return [(prefix + "attn.to_out.0", a, b)]
    if tail == "mlp.fc1":
        gate, value = b.chunk(2)
        return [(prefix + "ff.net.0.proj", a, torch.cat((value, gate)))]
    if tail == "mlp.fc2":
        return [(prefix + "ff.net.2", a, b)]
    raise ValueError(module)


class WorkflowFactors:
    def __init__(self, tags=()) -> None:
        self.models: dict = {}
        self.records: dict = {}
        for tag in tags:
            rec = json.loads((REPORT / f"{tag}-source.json").read_text())
            done = json.loads((REPORT / f"{tag}-download.json").read_text())
            assert done["status"] == "complete" and done["sha256"] == rec["sha256"]
            path = ASSETS / Path(rec["filename"]).name
            assert path.stat().st_size == rec["size"]
            ordinary = {}
            curves = {}
            with safe_open(path, framework="pt", device="cpu") as f:
                self.records[tag] = dict(
                    sha256=rec["sha256"], metadata=f.metadata(), path=str(path), revision=rec.get("revision")
                )
                seen = set()
                for key in f.keys():
                    if not key.endswith(".lora_A.weight"):
                        continue
                    module = key.removesuffix(".lora_A.weight")
                    bk = module + ".lora_B.weight"
                    a, b = f.get_tensor(key).float(), f.get_tensor(bk).float()
                    seen |= {key, bk}
                    assert a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1]
                    alpha = module + ".alpha"
                    coef = float(f.get_tensor(alpha)) / a.shape[0] if alpha in f.keys() else 1.0
                    if alpha in f.keys():
                        seen.add(alpha)
                    b = b * coef
                    if ".adaln_proj.linear" in module:
                        bias = module + ".diff_b"
                        assert bias in f.keys()
                        curves[module.removeprefix("diffusion_model.")] = (a, b, f.get_tensor(bias).float())
                        seen.add(bias)
                    else:
                        for target, aa, bb in canonical(module, a, b):
                            ordinary[target] = (aa, bb)
                assert seen == set(f.keys()), f"{tag}: unhandled keys {set(f.keys()) - seen}"
            assert len(ordinary) == 312
            self.models[tag] = dict(ordinary=ordinary, curves=curves)

    def stage_pairs(self, strengths: dict[str, float]):
        assert all(tag in self.models for tag in strengths)
        keys = set(self.models[next(iter(strengths))]["ordinary"])
        output = {}
        for target in keys:
            aa = []
            bb = []
            for tag, scale in strengths.items():
                if not scale:
                    continue
                a, b = self.models[tag]["ordinary"][target]
                aa.append(a)
                bb.append(b * scale)
            output[target] = (torch.cat(aa, dim=0).contiguous(), torch.cat(bb, dim=1).contiguous())
        return output


class WorkflowInt8CAdapter(NativeInt8CAdapter):
    def __init__(self, factors: WorkflowFactors, strengths: dict[str, float], name: str) -> None:
        self.name = name
        self.sha = "independent-multi-adapter"
        self.metadata = factors.records
        self.devices = {}
        self.handles = []
        self.strength = 1.0
        self.calls = 0
        self.target_calls: set[str] = set()
        self.algebra_checks = {}
        self.kernels = Kernels()
        self.prepared = {}
        self.workspaces = {}
        self.weight_errors = []
        pairs = factors.stage_pairs(strengths)
        ranks = {a.shape[0] for a, b in pairs.values()}
        assert len(ranks) == 1
        self.rank = ranks.pop()
        self.alpha = self.rank
        self.stage_strengths = strengths
        h = regular_hadamard_cpu(256)
        for key, (a, b) in pairs.items():
            self.prepared[key] = (self.quantize(a, h), self.quantize(b, h))
        self.pairs = {}

    def workspace(self, x: torch.Tensor):
        m, k = x.shape
        stream = torch.cuda.current_stream(x.device)
        tag = (x.device.index, stream.cuda_stream)
        old = self.workspaces.get(tag)
        if old is None or old["m"] < m or old["k"] < k:
            mm = max(m, old["m"] if old else 0)
            kk = max((k + 255) // 256 * 256, old["k"] if old else 0)
            self.workspaces[tag] = dict(
                m=mm,
                k=kk,
                xq=torch.empty(mm, kk, device=x.device, dtype=torch.int8),
                xs=torch.empty(mm, device=x.device, dtype=torch.float32),
                z=torch.empty(mm, self.rank, device=x.device, dtype=torch.bfloat16),
                zq=torch.empty(mm, (self.rank + 255) // 256 * 256, device=x.device, dtype=torch.int8),
                zs=torch.empty(mm, device=x.device, dtype=torch.float32),
            )
        return self.workspaces[tag], stream.cuda_stream

    def report(self) -> dict:
        r = super().report()
        r.update(
            rank=self.rank,
            stage_strengths=self.stage_strengths,
            curve_modules=51,
        )
        return r
