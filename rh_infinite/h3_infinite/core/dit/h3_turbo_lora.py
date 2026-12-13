"""Offline CPU LoRA fusion for the native H3 runner (`h3_turbo_lora.py`)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open

from rh_infinite.common.kernel_loader import resolve_adapter_dir

from .distributed_block import load_weights
from .h3_native_stack_adapter import default_transformer_dir

SHA256 = "1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c"


def _default_lora_path() -> Path:
    env = os.environ.get("H3_TURBO_LORA", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    ad = resolve_adapter_dir()
    return ad if ad.is_file() else (ad / "adapter.safetensors")


class TurboWeights:
    def __init__(self, lora_path=None, model_dir=None, expected_sha=None) -> None:
        self.lora_path = Path(lora_path) if lora_path is not None else _default_lora_path()
        self.model_dir = Path(model_dir) if model_dir is not None else default_transformer_dir()
        expected_sha = SHA256 if expected_sha is None else expected_sha
        start = time.perf_counter()
        h = hashlib.sha256()
        with self.lora_path.open("rb") as f:
            for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(data)
        if expected_sha is not None:
            assert h.hexdigest() == expected_sha, "LoRA hash differs from pinned candidate"
        self.sha256 = h.hexdigest()
        mapping = json.loads((self.model_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        self.pairs = {}
        self.used = set()
        self.merges = []
        self.seconds = 0.0
        with safe_open(self.lora_path, framework="pt", device="cpu") as f:
            self.metadata = f.metadata()
            keys = set(f.keys())
            self.alpha = float(self.metadata["alpha"])
            for key in sorted(keys):
                if not key.endswith(".lora_A.default.weight"):
                    continue
                module = key.removesuffix(".lora_A.default.weight")
                bkey = module + ".lora_B.default.weight"
                assert bkey in keys
                a = f.get_tensor(key)
                b = f.get_tensor(bkey)
                weight = module + ".weight"
                assert weight in mapping and a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1] == 128
                with safe_open(self.model_dir / mapping[weight], framework="pt", device="cpu") as base:
                    assert base.get_slice(weight).get_shape() == [b.shape[0], a.shape[1]], weight
                self.pairs[weight] = (a, b)
            expected = {
                w.removesuffix(".weight") + suffix
                for w in self.pairs
                for suffix in [".lora_A.default.weight", ".lora_B.default.weight"]
            }
            assert keys == expected and len(self.pairs) == 312, (len(keys), len(self.pairs))
        self.validation_seconds = time.perf_counter() - start

    @torch.inference_mode()
    def transform(self, state, prefix):
        for key in list(state):
            name = prefix + key
            if name not in self.pairs:
                continue
            assert name not in self.used, name
            start = time.perf_counter()
            a, b = self.pairs[name]
            weight = state[key]
            delta = (b.float() @ a.float()).mul_(self.alpha / a.shape[0])
            value = (weight.float() + delta).to(weight.dtype)
            assert bool(torch.isfinite(value).all()), name
            rows = torch.tensor([0, weight.shape[0] // 2, weight.shape[0] - 1])
            exact = (weight[rows].double() + (b[rows].double() @ a.double()) * (self.alpha / a.shape[0])).to(weight.dtype)
            difference = (value[rows].float() - exact.float()).abs()
            self.merges.append(
                dict(
                    name=name,
                    shape=list(weight.shape),
                    rank=a.shape[0],
                    alpha=self.alpha,
                    scale=1.0,
                    effective_scale=self.alpha / a.shape[0],
                    sample_fp64_max_abs=difference.max().item(),
                    sample_fp64_relative_l2=((value[rows].float() - exact.float()).norm() / exact.float().norm()).item(),
                )
            )
            state[key] = value
            self.used.add(name)
            self.seconds += time.perf_counter() - start
        return state

    def load_block(self, index: int):
        base = load_weights(index, model_dir=self.model_dir)
        return self.transform(base, f"transformer_blocks.{index}.")

    def report(self):
        assert self.used == set(self.pairs), (len(self.used), len(self.pairs), set(self.pairs) - self.used)
        return dict(
            path=str(self.lora_path),
            sha256=self.sha256,
            metadata=self.metadata,
            target_count=len(self.used),
            tensor_count=len(self.pairs) * 2,
            validation_seconds=self.validation_seconds,
            fusion_seconds=self.seconds,
            targets=self.merges,
        )
