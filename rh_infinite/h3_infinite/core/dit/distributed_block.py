"""Distributed TP4xCP2 (8-GPU) / TP4xCP1 (4-GPU) native CUDA transformer block (`distributed_block.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from rh_infinite.common.kernel_loader import resolve_model_path

from .native_h3 import Native


def _resolve_n_gpus(n_gpus: int | None = None) -> int:
    if n_gpus is not None:
        g = int(n_gpus)
        if g not in (4, 8):
            raise ValueError(f"DistributedBlock supports n_gpus in (4, 8), got {g}")
        return g
    if torch.cuda.is_available():
        cnt = torch.cuda.device_count()
        if cnt == 4:
            return 4
        if cnt >= 8:
            return 8
    return 8


def shard_weights(
    weights: dict[str, torch.Tensor],
    d: int,
    row_projection: bool = False,
    skip_adaln: bool = False,
) -> dict[str, Any]:
    """Shard one MiniMax-H3 block's weights for TP rank `t = d % 4` onto CUDA device `d`."""
    t = d % 4
    a = t * 1792
    b = t * 3584
    c = t * 24192
    return dict(
        norm1=weights["norm1.weight"].to(d),
        norm2=weights["norm2.weight"].to(d),
        qw=weights["attn.norm_q.weight"].to(d),
        kw=weights["attn.norm_k.weight"].to(d),
        wqkv=torch.cat([weights[f"attn.to_{name}.weight"][a : a + 1792] for name in ("q", "k", "v")], dim=0)
        .contiguous()
        .to(d),
        wo=(weights["attn.to_out.0.weight"] if row_projection else weights["attn.to_out.0.weight"][:, a : a + 1792])
        .contiguous()
        .to(d),
        wup=torch.cat(
            [
                weights["ff.net.0.proj.weight"][b : b + 3584],
                weights["ff.net.0.proj.weight"][14336 + b : 14336 + b + 3584],
            ],
            dim=0,
        )
        .contiguous()
        .to(d),
        wdown=(weights["ff.net.2.weight"] if row_projection else weights["ff.net.2.weight"][:, b : b + 3584])
        .contiguous()
        .to(d),
        wm=(
            None
            if (skip_adaln or "adaln_proj.linear.weight" not in weights)
            else weights["adaln_proj.linear.weight"][c : c + 24192].contiguous().to(d)
        ),
        bm=(
            None
            if (skip_adaln or "adaln_proj.linear.bias" not in weights)
            else weights["adaln_proj.linear.bias"][c : c + 24192].contiguous().to(d)
        ),
    )


class DistributedBlock:
    """Native CUDA TP4xCP2 (8-GPU) / TP4xCP1 (4-GPU) H3 transformer block runner."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        fixture: tuple[Any, ...],
        row_projection: bool = False,
        *,
        n_gpus: int | None = None,
    ) -> None:
        self.n_gpus = _resolve_n_gpus(n_gpus)
        self.cp_size = self.n_gpus // 4
        self.row_projection = row_projection
        self.cyclic_peers = False
        self.native = Native(n_gpus=self.n_gpus)
        self.ranks: list[dict[str, Any]] = []
        self.calls = 0
        self.barrier = None
        self.reference_attention = False
        self.precomputed_modulation = None
        x, temb, indices, rope = fixture
        self.tokens = x.shape[1]
        self.timesteps = temb.shape[0]
        assert self.tokens >= self.n_gpus and x.shape[-1] == 5376
        self.slices: list[tuple[int, int]] = []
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

                r: dict[str, Any] = dict(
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
                    partial=None if row_projection else empty((m, 5376), torch.float32),
                    scratch=None if row_projection else empty((4, rows, 5376), torch.float32),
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
                r.update(shard_weights(weights, d, row_projection))
                if row_projection:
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
                self.ranks.append(r)
        self.synchronize()
        self.mod_buffers = [r["mod"] for r in self.ranks]

    def synchronize(self) -> None:
        n = len(self.ranks) if getattr(self, "ranks", None) else getattr(self, "n_gpus", 8)
        for d in range(n):
            torch.cuda.synchronize(d)

    def op(self, r: dict[str, Any], name: str, *args: Any) -> None:
        self.native.launch(name, *args, stream=r["compute"])

    def fence(self, name: str) -> None:
        if self.barrier == name:
            self.synchronize()

    def peers(self, device: int):
        start = (device // 4) * 4
        return [start + (device % 4 + i) % 4 for i in range(4)] if self.cyclic_peers else range(start, start + 4)

    def gather_mod(self) -> None:
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                r["copy"].wait_event(r["mod_ready"])
                for peer in self.peers(d):
                    source = self.ranks[peer]
                    r["copy"].wait_event(source["mod_ready"])
                    for step in range(self.timesteps):
                        self.native.copy(
                            r["mod"][step, source["t"] * 24192 : (source["t"] + 1) * 24192],
                            source["mod_shard"][step],
                            r["copy"],
                        )
                r["mod_done"].record(r["copy"])
                r["compute"].wait_event(r["mod_done"])

    def gather(self, norm_event: str, done_event: str) -> None:
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                r["copy"].wait_event(r[norm_event])
                for peer in self.peers(d):
                    source = self.ranks[peer]
                    r["copy"].wait_event(source[norm_event])
                    self.native.copy(
                        r["full_norm"][source["offset"] : source["offset"] + source["rows"]],
                        source["local_norm"],
                        r["copy"],
                    )
                r[done_event].record(r["copy"])
                r["compute"].wait_event(r[done_event])

    def scatter(self, producer: str, done: str, residual: str, target: str, gate: int) -> None:
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                r["copy"].wait_event(r[producer])
                for peer in self.peers(d):
                    source = self.ranks[peer]
                    r["copy"].wait_event(source[producer])
                    if peer != d:
                        self.native.copy(
                            r["scratch"][source["t"]],
                            source["partial"][r["offset"] : r["offset"] + r["rows"]],
                            r["copy"],
                        )
                r[done].record(r["copy"])
                r["compute"].wait_event(r[done])
                self.op(
                    r,
                    "reduce_residual4",
                    r["partial"][r["offset"] : r["offset"] + r["rows"]],
                    r["scratch"],
                    r[residual],
                    r["mod"],
                    r["indices"],
                    r[target],
                    r["rows"],
                    5376,
                    r["t"],
                    gate,
                )

    def run(self) -> None:
        if self.precomputed_modulation is not None:
            for d, r in enumerate(self.ranks):
                r["mod"] = self.precomputed_modulation[d]
        else:
            for d, r in enumerate(self.ranks):
                r["mod"] = self.mod_buffers[d]
                with torch.cuda.device(d):
                    self.op(r, "silu_cast", r["temb"], r["temb_act"], r["temb"].numel())
                    self.op(r, "gemm_bf16", r["temb_act"], r["wm"], r["mod_float"], self.timesteps, 24192, 2688, 1)
                    self.op(r, "bias_cast", r["mod_float"], r["bm"], r["mod_shard"], self.timesteps, 24192)
                    r["mod_ready"].record(r["compute"])
            self.fence("mod")
            self.gather_mod()
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                self.op(r, "norm_mod", r["x"], r["norm1"], r["mod"], r["indices"], r["local_norm"], r["rows"], 5376, 0, 1e-5)
                r["norm_ready"].record(r["compute"])
        self.gather("norm_ready", "ag_done")
        self.fence("norm")
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                self.project_qkv(r)
                if self.calls and self.cp_size == 2:
                    r["compute"].wait_event(self.ranks[d ^ 4]["kv_received"])
                self.op(r, "qkv_pack", r["qkv"], r["qw"], r["kw"], r["cos"], r["sin"], r["q"], r["k"], r["v"], r["m"], 14, 1e-5)
                r["kv_ready"].record(r["compute"])
        self.fence("qkv")
        self.attention_stage()
        self.fence("attn")
        if self.row_projection:
            self.row_project("packed_attention", "wo", "proj_ready", "rs_done", "x", "after_attn", 2)
        else:
            self.scatter("proj_ready", "rs_done", "x", "after_attn", 2)
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                self.op(r, "norm_mod", r["after_attn"], r["norm2"], r["mod"], r["indices"], r["local_norm"], r["rows"], 5376, 3, 1e-5)
                r["norm2_ready"].record(r["compute"])
        self.gather("norm2_ready", "ag2_done")
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                self.project_ffn(r)
                if not self.row_projection:
                    self.op(r, "gemm_bf16", r["act"], r["wdown"], r["partial"], r["m"], 5376, 3584, 1)
                r["down_ready"].record(r["compute"])
        self.fence("ffn")
        if self.row_projection:
            self.row_project("act", "wdown", "down_ready", "rs2_done", "after_attn", "out", 5)
        else:
            self.scatter("down_ready", "rs2_done", "after_attn", "out", 5)
        for r in self.ranks:
            r["done"].record(r["compute"])
        self.calls += 1
        self.fence("end")

    def attention_stage(self) -> None:
        if self.cp_size == 1:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            for d, r in enumerate(self.ranks):
                with torch.cuda.device(d):
                    with torch.cuda.stream(r["compute"]), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        attention = torch.nn.functional.scaled_dot_product_attention(
                            r["q"][None], r["k"][None], r["v"][None]
                        )[0]
                        r["attention"].copy_(attention)
                    self.op(r, "unpack_heads", r["attention"], r["packed_attention"], r["m"], 14)
                    if not self.row_projection:
                        self.op(r, "gemm_bf16", r["packed_attention"], r["wo"], r["partial"], r["m"], 5376, 1792, 1)
                    r["proj_ready"].record(r["compute"])
            return

        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                source = self.ranks[d ^ 4]
                r["copy"].wait_event(r["kv_ready"])
                r["copy"].wait_event(source["kv_ready"])
                self.native.copy(r["rk"], source["k"], r["copy"])
                self.native.copy(r["rv"], source["v"], r["copy"])
                r["kv_received"].record(r["copy"])
                if self.reference_attention:
                    from torch.nn.attention import SDPBackend, sdpa_kernel

                    r["compute"].wait_event(r["kv_received"])
                    with torch.cuda.stream(r["compute"]), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        keys = [r["k"], r["rk"]] if d < 4 else [r["rk"], r["k"]]
                        values = [r["v"], r["rv"]] if d < 4 else [r["rv"], r["v"]]
                        key = torch.cat(keys, dim=1)
                        value = torch.cat(values, dim=1)
                        attention = torch.nn.functional.scaled_dot_product_attention(r["q"][None], key[None], value[None])[0]
                        r["attention"].copy_(attention)
                else:
                    self.op(r, "attention_v2_partial", r["q"], r["k"], r["v"], r["local_o"], r["local_lse"], 14, r["m"], r["m"], 1 / math.sqrt(128))
                    r["compute"].wait_event(r["kv_received"])
                    self.op(r, "attention_v2_partial", r["q"], r["rk"], r["rv"], r["remote_o"], r["remote_lse"], 14, r["m"], source["m"], 1 / math.sqrt(128))
                    self.op(r, "attention_v2_merge", r["local_o"], r["remote_o"], r["local_lse"], r["remote_lse"], r["attention"], 14, r["m"])
                self.op(r, "unpack_heads", r["attention"], r["packed_attention"], r["m"], 14)
                if not self.row_projection:
                    self.op(r, "gemm_bf16", r["packed_attention"], r["wo"], r["partial"], r["m"], 5376, 1792, 1)
                r["proj_ready"].record(r["compute"])

    def project_qkv(self, r: dict[str, Any]) -> None:
        self.op(r, "gemm_bf16", r["full_norm"], r["wqkv"], r["qkv"], r["m"], 5376, 5376, 0)

    def project_ffn(self, r: dict[str, Any]) -> None:
        self.op(r, "gemm_bf16", r["full_norm"], r["wup"], r["up"], r["m"], 7168, 5376, 0)
        self.op(r, "swiglu", r["up"], r["act"], r["m"], 3584)

    def row_project(
        self,
        source_key: str,
        weight: str,
        producer: str,
        ready: str,
        residual: str,
        target: str,
        gate: int,
    ) -> None:
        for d, r in enumerate(self.ranks):
            with torch.cuda.device(d):
                r["copy"].wait_event(r[producer])
                for peer in self.peers(d):
                    source = self.ranks[peer]
                    r["copy"].wait_event(source[producer])
                    self.native.copy(
                        r[source_key + "_tiles"][source["t"]],
                        source[source_key][r["offset"] : r["offset"] + r["rows"]],
                        r["copy"],
                    )
                r[ready].record(r["copy"])
                r["compute"].wait_event(r[ready])
                channels = r[source_key].shape[-1]
                self.op(r, "channel_gather4", r[source_key + "_tiles"], r[source_key + "_full"], r["rows"], channels)
                self.op(r, "gemm_bf16", r[source_key + "_full"], r[weight], r["local_projection"], r["rows"], 5376, 4 * channels, 1)
                self.op(r, "local_residual", r["local_projection"], r[residual], r["mod"], r["indices"], r[target], r["rows"], 5376, gate)


def load_weights(
    block: int,
    skip_prefixes: tuple[str, ...] = (),
    *,
    model_dir: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Load one MiniMax-H3 transformer block's weights from safetensors shards."""
    model = Path(model_dir) if model_dir is not None else (resolve_model_path("h3") / "transformer")
    mapping = json.loads((model / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"transformer_blocks.{block}."
    keys = [k for k in mapping if k.startswith(prefix) and not any(k.startswith(sp) for sp in skip_prefixes)]
    result: dict[str, torch.Tensor] = {}
    for filename in sorted({mapping[k] for k in keys}):
        with safe_open(model / filename, framework="pt", device="cpu") as f:
            for name in keys:
                if mapping[name] == filename:
                    result[name[len(prefix) :]] = f.get_tensor(name)
    return result


__all__ = ["DistributedBlock", "load_weights", "shard_weights"]
