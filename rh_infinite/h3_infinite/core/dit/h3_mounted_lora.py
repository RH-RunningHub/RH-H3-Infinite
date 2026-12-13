"""Unmerged H3 LoRA adapter base class (`h3_mounted_lora.py`)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from rh_infinite.common.kernel_loader import resolve_adapter_dir

from .resident_dit import SIGNATURES
from .static_int8c_model import file_hash


def _default_adapters() -> dict[str, tuple[Path, str]]:
    root = resolve_adapter_dir()
    base = root.parent if root.is_file() else root
    return {
        "fl": (
            base / "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
            "1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c",
        ),
        "ref": (
            base / "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
            "e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43",
        ),
    }


class Adapter:
    def __init__(self, name: str) -> None:
        self.name = name
        self.path, self.sha = _default_adapters()[name]
        assert file_hash(self.path) == self.sha
        self.pairs = {}
        self.devices = {}
        self.handles = []
        self.strength = 1.0
        self.calls = 0
        self.target_calls: set[str] = set()
        self.algebra_checks = {}
        with safe_open(self.path, framework="pt", device="cpu") as f:
            self.metadata = f.metadata()
            self.alpha = float(self.metadata["alpha"])
            for key in f.keys():
                if not key.endswith(".lora_A.default.weight"):
                    continue
                module = key.removesuffix(".lora_A.default.weight")
                other = module + ".lora_B.default.weight"
                a, b = f.get_tensor(key).float(), f.get_tensor(other).float()
                assert a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1]
                self.pairs[module] = (a, b)
            assert len(self.pairs) == 312 and len(list(f.keys())) == 624

    def factors(self, key: str, device: int, rows=None):
        tag = (key, int(device), None if rows is None else tuple(rows))
        if tag not in self.devices:
            a, b = self.pairs[key]
            if rows is not None:
                b = b[torch.tensor(rows, dtype=torch.long)]
            self.devices[tag] = (a.contiguous().to(device), b.contiguous().to(device), self.alpha / a.shape[0])
        return self.devices[tag]

    def delta(self, key: str, x: torch.Tensor, factors):
        a, b, scale = factors
        self.calls += 1
        self.target_calls.add(key)
        value = F.linear(F.linear(x.float(), a), b).mul_(scale * self.strength)
        if key not in self.algebra_checks and (
            key.startswith("transformer_blocks.0.") or key == "token_refiner.refiner_blocks.0.attn.to_q"
        ):
            sample = x.reshape(-1, x.shape[-1])[:4].double().cpu()
            exact = F.linear(F.linear(sample, a.double().cpu()), b[:8].double().cpu()) * (scale * self.strength)
            actual = value.reshape(-1, b.shape[0])[:4, :8].double().cpu()
            self.algebra_checks[key] = dict(
                relative_l2=float((actual - exact).norm() / exact.norm().clamp_min(1e-30)),
                max_abs=float((actual - exact).abs().max()),
            )
        return value

    def hook(self, key: str, factors):
        def apply(module, args, out):
            if self.strength == 0:
                return None
            with torch.cuda.device(out.device):
                return (out.float() + self.delta(key, args[0], factors)).to(out.dtype)

        return apply

    def mount_reference(self, model) -> None:
        for key in self.pairs:
            module = model.get_submodule(key)
            device = next(module.parameters()).device.index
            a, b = self.pairs[key]
            assert list(module.weight.shape) == [b.shape[0], a.shape[1]], key
            self.handles.append(module.register_forward_hook(self.hook(key, self.factors(key, device))))

    def mount_native(self, dit) -> None:
        self.dit = dit
        self.original_op = dit._op
        self.native_parts = {}
        n_gpus = int(getattr(dit, "n_gpus", 8))
        for key in self.pairs:
            if not key.startswith("token_refiner."):
                continue
            module = dit.model.get_submodule(key.replace("token_refiner.", "context_embedder.refiner.", 1))
            device = next(module.parameters()).device.index
            self.handles.append(module.register_forward_hook(self.hook(key, self.factors(key, device))))
        for layer in range(50):
            prefix = f"transformer_blocks.{layer}."
            for d in range(n_gpus):
                t = d % 4
                a = t * 1792
                b = t * 3584
                qs = []
                for q in ("q", "k", "v"):
                    key = prefix + f"attn.to_{q}"
                    qs.append((key, self.factors(key, d, range(a, a + 1792))))
                self.native_parts[layer, d, "wqkv"] = qs
                for kind, suffix, rows in [
                    ("wo", "attn.to_out.0", None),
                    ("wup", "ff.net.0.proj", list(range(b, b + 3584)) + list(range(14336 + b, 14336 + b + 3584))),
                    ("wdown", "ff.net.2", None),
                ]:
                    key = prefix + suffix
                    self.native_parts[layer, d, kind] = [(key, self.factors(key, d, rows))]
        dit._op = self.op

    def op(self, block, original, r, name, *args) -> None:
        self.original_op(block, original, r, name, *args)
        if self.strength == 0 or name != "gemm_bf16":
            return
        kind = SIGNATURES.get((args[4], args[5], int(args[6]) if len(args) > 6 else 0))
        if kind is None:
            return
        x, out = args[0], args[2]
        with torch.cuda.device(r["device"]), torch.cuda.stream(r["compute"]):
            parts = self.native_parts[block.current_layer, r["device"], kind]
            delta = (
                torch.cat([self.delta(key, x, f) for key, f in parts], dim=-1)
                if len(parts) > 1
                else self.delta(parts[0][0], x, parts[0][1])
            )
            base = out.to(torch.bfloat16).float()
            out.copy_((base + delta).to(torch.bfloat16).to(out.dtype))

    def close(self) -> None:
        n_gpus = int(getattr(getattr(self, "dit", None), "n_gpus", 8))
        for d in range(n_gpus):
            torch.cuda.synchronize(d)
        if hasattr(self, "dit"):
            self.dit._op = self.original_op
        for h in self.handles:
            h.remove()
        self.handles = []
        self.devices.clear()
        if hasattr(self, "native_parts"):
            self.native_parts.clear()

    def report(self) -> dict:
        ranks = sorted(set(a.shape[0] for a, b in self.pairs.values()))
        return dict(
            name=self.name,
            path=str(self.path),
            sha256=self.sha,
            metadata=self.metadata,
            ranks=ranks,
            effective_scales=[self.alpha / r for r in ranks],
            strength=self.strength,
            targets=len(self.pairs),
            used_targets=len(self.target_calls),
            calls=self.calls,
            sampled_fp64_checks=self.algebra_checks,
        )
