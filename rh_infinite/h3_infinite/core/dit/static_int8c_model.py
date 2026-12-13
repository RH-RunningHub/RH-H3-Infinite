"""Loader for the base-only H3 INT8 ConvRot checkpoint format (`static_int8c_model.py`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import MiniMaxH3Transformer3DModel
from safetensors import safe_open

from .h3_frontend_memory import chunk_convrot
from .h3_int8_convrot_c import ConvRotC

SUFFIXES = (
    "attn.to_q.weight",
    "attn.to_k.weight",
    "attn.to_v.weight",
    "attn.to_out.0.weight",
    "ff.net.0.proj.weight",
    "ff.net.2.weight",
)
SCHEMA = "h3.static_base.int8c.v1"


def eligible(key: str) -> bool:
    return key.startswith("transformer_blocks.") and any(key.endswith("." + s) for s in SUFFIXES)


def scale_key(key: str) -> str:
    return key.removesuffix(".weight") + ".weight_scale"


def tensor_hash(value: torch.Tensor) -> str:
    return hashlib.sha256(memoryview(value.contiguous().view(torch.uint8).numpy())).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class QuantizedWeights:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.manifest = json.loads((self.path / "int8c-manifest.json").read_text())
        assert self.manifest["schema"] == SCHEMA and self.manifest["lora"] is None
        self.mapping = json.loads((self.path / "quantized-model.index.json").read_text())["weight_map"]

    def read(self, keys) -> dict[str, torch.Tensor]:
        keys = list(keys)
        result = {}
        for filename in sorted({self.mapping[k] for k in keys}):
            with safe_open(self.path / filename, framework="pt", device="cpu") as f:
                for key in keys:
                    if self.mapping[key] == filename:
                        result[key] = f.get_tensor(key)
        return result

    def block(self, index: int) -> dict[str, torch.Tensor]:
        prefix = f"transformer_blocks.{index}."
        return {k.removeprefix(prefix): v for k, v in self.read(k for k in self.mapping if k.startswith(prefix)).items()}


class Int8CLinear(torch.nn.Module):
    def __init__(self, outputs: int, inputs: int, operator) -> None:
        super().__init__()
        self.in_features = inputs
        self.out_features = outputs
        self.operator = operator
        self.weight = torch.nn.Parameter(torch.empty(outputs, inputs, dtype=torch.int8, device="meta"), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.empty(outputs, 1, dtype=torch.float32, device="meta"), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.bfloat16
        shape = x.shape
        with torch.cuda.device(self.weight.device):
            y = self.operator.gemm_w8a8(x.reshape(-1, shape[-1]).contiguous(), self.weight, self.weight_scale)
        return y.reshape(*shape[:-1], self.out_features)


def empty_model(weights: QuantizedWeights):
    with init_empty_weights():
        model = MiniMaxH3Transformer3DModel.from_config(json.loads((weights.path / "config.json").read_text()))
    return model


def load_frontend(weights: QuantizedWeights):
    model = empty_model(weights)
    model.transformer_blocks = torch.nn.ModuleList()
    state = weights.read(k for k in weights.mapping if not k.startswith("transformer_blocks."))
    model.load_state_dict(state, strict=True, assign=True)
    return model.to("cuda:0").eval()


def load_reference(path: str | Path):
    weights = QuantizedWeights(path)
    model = empty_model(weights)
    operator = ConvRotC(256)
    chunk_convrot(operator)
    targets = [k for k in weights.mapping if eligible(k)]
    assert len(targets) == 300
    for key in targets:
        module_name = key.removesuffix(".weight")
        module = model.get_submodule(module_name)
        assert isinstance(module, torch.nn.Linear) and module.bias is None
        parent, _, name = module_name.rpartition(".")
        setattr(model.get_submodule(parent), name, Int8CLinear(module.out_features, module.in_features, operator))
    from accelerate.utils import set_module_tensor_to_device

    n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 8
    for filename in sorted(set(weights.mapping.values())):
        with safe_open(weights.path / filename, framework="pt", device="cpu") as f:
            for key in f.keys():
                device = int(key.split(".")[1]) * n_gpus // 50 if key.startswith("transformer_blocks.") else 0
                value = f.get_tensor(key)
                set_module_tensor_to_device(model, key, device, value=value, dtype=value.dtype)
    assert set(model.state_dict()) == set(weights.mapping)
    model.rope.to("cuda:0")
    model.time_proj.to("cuda:0")
    model.requires_grad_(False).eval()
    for i, block in enumerate(model.transformer_blocks):
        add_hook_to_module(block, AlignDevicesHook(execution_device=torch.device("cuda", i * n_gpus // 50)))
    for name in ("proj_in", "audio_proj_in", "context_embedder", "time_embedder", "token_refiner", "norm_out", "proj_out", "audio_proj_out"):
        add_hook_to_module(getattr(model, name), AlignDevicesHook(execution_device=torch.device("cuda:0")))
    assert all(p.device.type == "cuda" for p in model.parameters())
    model._int8c_operator = operator
    return model
