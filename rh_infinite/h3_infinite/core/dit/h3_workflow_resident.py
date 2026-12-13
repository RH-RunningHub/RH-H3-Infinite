"""Curve-pruned INT8c base DiT loader supporting 4-GPU (TP4xCP1) and 8-GPU (TP4xCP2) (`h3_workflow_resident.py`)."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import MiniMaxH3Transformer3DModel
from safetensors import safe_open

from rh_infinite.common.kernel_loader import resolve_model_path

from .distributed_block import shard_weights
from .h3_int8_convrot import regular_hadamard_cpu
from .h3_native_lora_int8c import Kernels, NativeInt8CAdapter
from .h3_resident_layout import place_text_frontend
from .h3_workflow_clock import model_time
from .resident_dit import KEYS, SMALL, ResidentDiT
from .static_int8c_resident import shard_scales

DEFAULT_BASE_FILENAME = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8_r.safetensors"


def convert_linear_state(f, prefix: str) -> dict[str, torch.Tensor]:
    out = {}
    for suffix in ("weight", "weight_scale"):

        def read(name):
            return f.get_tensor(prefix + name + "." + suffix)

        for q, t in zip("qkv", read("attn.qkv_proj").split(7168)):
            out[f"attn.to_{q}.{suffix}"] = t.contiguous()
        out["attn.to_out.0." + suffix] = read("attn.out_proj")
        gate, value = read("mlp.fc1").chunk(2)
        out["ff.net.0.proj." + suffix] = torch.cat((value, gate)).contiguous()
        out["ff.net.2." + suffix] = read("mlp.fc2")
    for name in ("norm1", "norm2"):
        out[name + ".weight"] = f.get_tensor(prefix + name + ".weight")
    for q in ("q", "k"):
        out[f"attn.norm_{q}.weight"] = f.get_tensor(prefix + f"attn.{q}_norm.weight")
    return out


def refiner_state(f, prefix: str) -> dict[str, torch.Tensor]:
    out = {}
    for q, t in zip("qkv", f.get_tensor(prefix + "attn.qkv_proj.weight").split(7168)):
        out[f"attn.to_{q}.weight"] = t.contiguous()
    out["attn.to_out.0.weight"] = f.get_tensor(prefix + "attn.out_proj.weight")
    gate, value = f.get_tensor(prefix + "mlp.fc1.weight").chunk(2)
    out["ff.net.0.proj.weight"] = torch.cat((value, gate))
    out["ff.net.2.weight"] = f.get_tensor(prefix + "mlp.fc2.weight")
    for n in ("norm1", "norm2"):
        out[n + ".weight"] = f.get_tensor(prefix + n + ".weight")
    for q in ("q", "k"):
        out[f"attn.norm_{q}.weight"] = f.get_tensor(prefix + f"attn.{q}_norm.weight")
    return out


class CurveEmbedding(torch.nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = torch.nn.Parameter(table, requires_grad=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        pos = t.float().clamp(0, 1) * (self.table.shape[0] - 1)
        idx = pos.floor().long().clamp(max=self.table.shape[0] - 2)
        return torch.lerp(self.table[idx], self.table[idx + 1], (pos - idx).unsqueeze(1))


class CurveOutput(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.RMSNorm(5376, eps=1e-6)
        self.owner = None

    def forward(self, x: torch.Tensor, coords: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        ids = self.owner.match_rows(coords).to(x.device)
        mod = self.owner.head_table.index_select(0, ids)
        shift, scale = mod.chunk(2, dim=-1)
        x = self.norm(x)
        return x * (1 + scale.index_select(0, indices)) + shift.index_select(0, indices)


class CurveDelta(NativeInt8CAdapter):
    """Preparation-only native INT8c delta for the 8-coordinate curve projections."""

    def __init__(self) -> None:
        self.kernels = Kernels()
        self.prepared = {}
        self.devices = {}
        self.workspaces = {}
        self.weight_errors = []
        self.alpha = self.rank = 16
        self.strength = 1.0
        self.calls = 0
        self.target_calls = set()

    def evaluate(self, a: torch.Tensor, b: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        h = regular_hadamard_cpu(256)
        self.prepared = {"curve": (self.quantize(a, h), self.quantize(b, h))}
        factors = self.factors("curve", 0)
        x = coords.to(device=0, dtype=torch.bfloat16).contiguous()
        output = torch.zeros(x.shape[0], b.shape[0], device=0, dtype=torch.float32)
        self.apply("curve", x, output, factors)
        torch.cuda.synchronize(0)
        result = output.cpu()
        self.devices.clear()
        self.prepared.clear()
        return result

    def workspace(self, x: torch.Tensor):
        m, k = x.shape
        stream = torch.cuda.current_stream(x.device)
        tag = (x.device.index, stream.cuda_stream)
        if tag not in self.workspaces:
            self.workspaces[tag] = dict(
                m=m,
                k=256,
                xq=torch.empty(m, 256, device=x.device, dtype=torch.int8),
                xs=torch.empty(m, device=x.device),
                z=torch.empty(m, 16, device=x.device, dtype=torch.bfloat16),
                zq=torch.empty(m, 256, device=x.device, dtype=torch.int8),
                zs=torch.empty(m, device=x.device),
            )
        return self.workspaces[tag], stream.cuda_stream


def resolve_dit_base_path(dit_base_path=None) -> Path:
    """Resolve `minimax_h3_hybrid_fl2va_ref2va_b25-49-int8_r.safetensors` via `H3_INT8C_DIR` / `H3_DIT_BASE_PATH`."""
    candidates: list[Path] = []
    for raw in (
        dit_base_path,
        os.environ.get("H3_DIT_BASE_PATH"),
        os.environ.get("H3_INT8C_DIR"),
        os.environ.get("H3_WORKFLOW_ASSETS"),
    ):
        if not raw:
            continue
        p = Path(str(raw)).expanduser()
        if p.is_file():
            return p
        candidates.append(p / DEFAULT_BASE_FILENAME)

    int8c_default = resolve_model_path("h3_int8c")
    if int8c_default.is_file():
        return int8c_default
    candidates.append(int8c_default / DEFAULT_BASE_FILENAME)

    model_root = resolve_model_path("h3")
    candidates.append(model_root / DEFAULT_BASE_FILENAME)
    candidates.append(model_root / "transformer" / DEFAULT_BASE_FILENAME)
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Cannot locate H3 INT8c base DiT checkpoint '{DEFAULT_BASE_FILENAME}'. "
        "Download it via `rh-infinite download --target h3` and set H3_INT8C_DIR=/path/to/dir "
        "(or H3_DIT_BASE_PATH=/path/to/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8_r.safetensors)."
    )


_resolve_dit_base_path = resolve_dit_base_path


class WorkflowResident(ResidentDiT):
    @torch.inference_mode()
    def load_workflow(self, recipe: dict, factors, dit_base_path=None):
        t = time.perf_counter()
        self.recipe = recipe
        self.factors = factors
        path = resolve_dit_base_path(dit_base_path)
        self.base_sha = "resolved:" + path.name
        self.curves = {}
        self.tables = {}
        self.heads = {}
        orig_transformer = (self.model_dir if (self.model_dir / "transformer").is_dir() else resolve_model_path("h3")) / "transformer"
        with safe_open(path, framework="pt", device="cpu") as f:
            with init_empty_weights():
                m = MiniMaxH3Transformer3DModel.from_config(orig_transformer / "config.json")
            m.transformer_blocks = torch.nn.ModuleList()
            m.time_proj = torch.nn.Identity()
            m.time_embedder = CurveEmbedding(f.get_tensor("adaln_t_table"))
            m.norm_out = CurveOutput()
            state = {}
            mapping = {
                "video_patch_proj": "proj_in",
                "audio_patch_proj": "audio_proj_in",
                "condition_proj": "context_embedder",
                "final_layer.video_out": "proj_out",
                "final_layer.audio_out": "audio_proj_out",
                "final_layer.norm": "norm_out.norm",
                "token_refiner.final_norm": "token_refiner.final_norm",
            }
            for src, dst in mapping.items():
                for key in f.keys():
                    if key.startswith(src + "."):
                        state[dst + key[len(src) :]] = f.get_tensor(key)
            for i in range(2):
                state.update(
                    {f"token_refiner.refiner_blocks.{i}." + k: v for k, v in refiner_state(f, f"token_refiner.blocks.{i}.").items()}
                )
            state["time_embedder.table"] = f.get_tensor("adaln_t_table")
            m.load_state_dict(state, strict=True, assign=True)
            m.rope.inv_freq = f.get_tensor("rope.inv_freq")
            self.model = m.to("cuda:0").eval()
            text_dev = min(int(os.environ.get("H3_TEXT_DEV", str(self.n_gpus - 1))), self.n_gpus - 1)
            place_text_frontend(m, text_dev)
            object.__setattr__(m.norm_out, "owner", self)
            for layer in range(50):
                prefix = f"blocks.{layer}."
                w = convert_linear_state(f, prefix)
                for kind in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                    qmeta = json.loads(bytes(f.get_tensor(prefix + kind + ".comfy_quant").tolist()))
                    assert qmeta == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                placed = [shard_weights(w, d, True, skip_adaln=True) for d in range(self.n_gpus)]
                scales = [shard_scales(w, d) for d in range(self.n_gpus)]
                for d in range(self.n_gpus):
                    for k in KEYS:
                        assert placed[d][k].dtype == torch.int8
                        self._put(("q", layer, d, k), placed[d][k], d)
                        self._put(("s", layer, d, k), scales[d][k], d)
                    for k in SMALL:
                        self._put((k, layer, d), placed[d][k], d)
                self.curves[f"blocks.{layer}.adaln_proj.linear"] = (
                    f.get_tensor(prefix + "adaln_proj.linear.weight").float(),
                    f.get_tensor(prefix + "adaln_proj.linear.bias").float(),
                )
                del w, placed, scales
            self.curves["final_layer.adaln_proj.linear"] = (
                f.get_tensor("final_layer.adaln_proj.linear.weight").float(),
                f.get_tensor("final_layer.adaln_proj.linear.bias").float(),
            )
        values = {1.0, 0.999}
        for st in recipe["stages"].values():
            values.update(model_time(v) for v in st["sigmas"]["video"][:-1])
            values.update(model_time(a) for a in st["sigmas"]["audio"][:-1])
            values.update(max(model_time(v), 0.999) for v in st["sigmas"]["video"][:-1])
        self.scalars = sorted(values)
        self.scalar_emb = m.time_embedder(torch.tensor(self.scalars, device=0)).detach()
        coords = self.scalar_emb.cpu()
        deltas = {}
        curve_tags = [tag for tag, md in factors.models.items() if md.get("curves")]
        errors = [0.0]
        if curve_tags:
            quant = CurveDelta()
            errors = []
            for tag in curve_tags:
                for key, (a, b, bias) in factors.models[tag]["curves"].items():
                    actual = quant.evaluate(a, b, coords)
                    ref = F.linear(F.linear(coords, a), b)
                    errors.append(float((actual - ref).norm() / ref.norm().clamp_min(1e-30)))
                    deltas[tag, key] = actual + bias
            del quant
        for name, stage in recipe["stages"].items():
            strengths = {a["tag"]: a["strength"] for a in stage["adapters"] if a["state"] == "active"}
            rows = []
            for key, (w, b) in self.curves.items():
                value = F.linear(coords, w, b)
                for tag in curve_tags:
                    if strengths.get(tag, 0.0):
                        value = value + strengths[tag] * deltas[tag, key]
                if key.startswith("blocks."):
                    rows.append(value.to(torch.bfloat16))
                else:
                    self.heads[name] = value.to(device=0, dtype=torch.bfloat16)
            self.tables[name] = torch.stack(rows)
        self.on_gpu = True
        self.report = dict(
            load_prepare_seconds=time.perf_counter() - t,
            base_sha256=self.base_sha,
            n_gpus=self.n_gpus,
            curve_delta_relative_l2=dict(min=min(errors), max=max(errors)),
        )
        del deltas
        gc.collect()
        self.set_stage("coarse")
        return self

    def set_stage(self, name: str) -> None:
        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)
            self._put(("T", d), self.tables[name].to(d), d)
        self.head_table = self.heads[name]
        self.stage = name

    def match_rows(self, coords: torch.Tensor) -> torch.Tensor:
        ids = torch.cdist(coords.float(), self.scalar_emb, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
        assert torch.equal(coords, self.scalar_emb[ids]), "Unknown curve coordinate vector"
        return ids.cpu()
