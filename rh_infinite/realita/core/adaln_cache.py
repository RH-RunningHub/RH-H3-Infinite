"""Exact Precomputed AdaLN Cache for SenseNova-Realita (eliminates 23.2 GiB adaln_proj from GPU).

Realita uses only a small discrete set of scalar timestep values across all condition prefills,
4-step Renoise denoising (standard 5-fwd and b4_4fwd schedules), and clean KV cache passes:
  - condition / clean / RefA2V: t = 1.0, 0.999
  - 4-step video (shift=5.0): 1 - [1.0, 0.9375, 0.8333333, 0.625] = [0.0, 0.0625, 0.16666667, 0.375]
  - 4-step audio (shift=3.0): 1 - [1.0, 0.90, 0.75, 0.50] = [0.0, 0.10, 0.25, 0.50]
  - b4_4fwd video: 1 - [1.0, 0.91, 0.72, 0.05] = [0.0, 0.09, 0.28, 0.95]
  - b4_4fwd audio: 1 - [1.0, 0.86, 0.60, 0.05] = [0.0, 0.14, 0.40, 0.95]

Precomputing `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)` for all 50 layers
and `(shift_out, scale_out)` for `norm_out` shrinks 23.2 GiB BF16 weights to ~87-135 MiB with
0.00 ms runtime AdaLN projection overhead and exact bit-level parity with diffusers.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .compat import (
    resolve_realita_cache_dir,
    resolve_realita_model_dir,
    resolve_realita_nvfp4_path,
    resolve_realita_transformer_dir,
)
from .nvfp4_ops import read_realita_transformer_config, resolve_realita_single_fp4_file

B4_VIDEO_SIGMAS: tuple[float, ...] = (1.0, 0.91, 0.72, 0.05, 0.0)
B4_AUDIO_SIGMAS: tuple[float, ...] = (1.0, 0.86, 0.60, 0.05, 0.0)


def realita_schedule_timesteps(
    num_steps: int = 4,
    video_shift: float = 5.0,
    audio_shift: float = 3.0,
    extra_timesteps: Iterable[float] = (1.0, 0.999),
    include_b4: bool = True,
) -> list[float]:
    """Return exact sorted unique float32 timesteps used by Realita RenoiseScheduler, b4_4fwd, & condition prefills."""
    base = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)[:-1]
    v_sig = video_shift * base / (1.0 + (video_shift - 1.0) * base)
    a_sig = audio_shift * base / (1.0 + (audio_shift - 1.0) * base)
    vals: set[float] = set()
    for t in extra_timesteps:
        vals.add(float(torch.tensor(float(t), dtype=torch.float32).item()))
    for s in v_sig.tolist():
        vals.add(float(torch.tensor(1.0 - float(s), dtype=torch.float32).item()))
    for s in a_sig.tolist():
        vals.add(float(torch.tensor(1.0 - float(s), dtype=torch.float32).item()))
    if include_b4:
        for s in B4_VIDEO_SIGMAS[:-1]:
            vals.add(float(torch.tensor(1.0 - float(s), dtype=torch.float32).item()))
        for s in B4_AUDIO_SIGMAS[:-1]:
            vals.add(float(torch.tensor(1.0 - float(s), dtype=torch.float32).item()))
    return sorted(vals)


def _t_key(t: float) -> int:
    """Exact IEEE-754 float32 bit pattern key (avoids float rounding collisions)."""
    return int(torch.tensor(float(t), dtype=torch.float32).view(torch.int32).item())


def _sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    num_channels: int,
    *,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """Exact match for `diffusers.models.embeddings.Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)`."""
    half_dim = num_channels // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if num_channels % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class RealitaAdaLNCache:
    """GPU-resident compact AdaLN modulation table for all 50 layers + norm_out."""

    def __init__(self, payload: dict, device: torch.device | int | None = None):
        self.timesteps: list[float] = [float(x) for x in payload["timesteps"]]
        self.t_to_slot: dict[int, int] = {_t_key(t): i for i, t in enumerate(self.timesteps)}
        self.num_layers: int = int(payload["blocks"].shape[0])
        self.hidden_size: int = int(payload["blocks"].shape[-1])
        self._blocks_cpu: torch.Tensor = payload["blocks"]       # [50, N_t*3, 6, 5376] bf16
        self._norm_out_cpu: torch.Tensor = payload["norm_out"]   # [N_t, 2, 5376] bf16
        self.per_dev: dict[int, dict] = {}
        if device is not None:
            self.to_device(device)

    @staticmethod
    def merge_payloads(primary: dict, secondary: dict) -> dict:
        """Merge two AdaLN cache payloads so both `b4_4fwd` and standard `5fwd` timesteps coexist."""
        ts_a = [float(x) for x in primary["timesteps"]]
        ts_b = [float(x) for x in secondary["timesteps"]]
        extra_idx = [i for i, t in enumerate(ts_b) if all(abs(t - ta) > 1e-6 for ta in ts_a)]
        if not extra_idx:
            return primary
        na = len(ts_a)
        nb = len(ts_b)
        n_layers = int(primary["blocks"].shape[0])
        hidden = int(primary["blocks"].shape[-1])
        ba = primary["blocks"].view(n_layers, na, 3, 6, hidden)
        bb = secondary["blocks"].view(n_layers, nb, 3, 6, hidden)[:, extra_idx]
        blocks_merged = torch.cat([ba, bb], dim=1).reshape(n_layers, (na + len(extra_idx)) * 3, 6, hidden).contiguous()

        no_a = primary["norm_out"]
        no_b = secondary["norm_out"]
        if int(no_a.shape[0]) == na and int(no_b.shape[0]) == nb:
            no_merged = torch.cat([no_a, no_b[extra_idx]], dim=0).contiguous()
        elif int(no_a.shape[0]) == na * 3 and int(no_b.shape[0]) == nb * 3:
            no_merged = torch.cat(
                [no_a.view(na, 3, 2, hidden), no_b.view(nb, 3, 2, hidden)[extra_idx]], dim=0
            ).reshape((na + len(extra_idx)) * 3, 2, hidden).contiguous()
        else:
            # Handle mixed [N_t, 2, D] vs [N_t*3, 2, D] safely by taking per-timestep slot 0
            na_norm = no_a.view(na, -1, 2, hidden)[:, 0]
            nb_norm = no_b.view(nb, -1, 2, hidden)[extra_idx, 0]
            no_merged = torch.cat([na_norm, nb_norm], dim=0).contiguous()

        return {
            "timesteps": ts_a + [ts_b[i] for i in extra_idx],
            "blocks": blocks_merged,
            "norm_out": no_merged,
        }

    def to_device(self, dev: torch.device | int) -> dict:
        d = dev.index if isinstance(dev, torch.device) else int(dev)
        if d in self.per_dev:
            return self.per_dev[d]
        with torch.cuda.device(d):
            layers = []
            for li in range(self.num_layers):
                blk = self._blocks_cpu[li].to(device=d, dtype=torch.bfloat16)
                layers.append(tuple(blk[:, k, :].contiguous() for k in range(6)))
            no = self._norm_out_cpu.to(device=d, dtype=torch.bfloat16)
            entry = {
                "layers": layers,
                "out_shift": no[:, 0, :].contiguous(),
                "out_scale": no[:, 1, :].contiguous(),
            }
            self.per_dev[d] = entry
        return entry

    def map_timesteps(
        self,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map per-call `timestep` [N_local] -> global cache slot indices for blocks (`adaln_idx`) and `norm_out` (`t_idx`)."""
        t_list = [float(x) for x in timestep.detach().cpu().tolist()]
        local_to_global = []
        for t in t_list:
            k = _t_key(t)
            if k not in self.t_to_slot:
                best = min(range(len(self.timesteps)), key=lambda i: abs(self.timesteps[i] - t))
                if abs(self.timesteps[best] - t) > 1e-5:
                    raise KeyError(f"Timestep {t} not in precomputed AdaLN cache {self.timesteps}")
                local_to_global.append(best)
            else:
                local_to_global.append(self.t_to_slot[k])
        lut = torch.tensor(local_to_global, dtype=torch.int32, device=timestep_indices.device)
        global_t_idx = lut.index_select(0, timestep_indices.long())
        global_adaln_idx = (global_t_idx * 3 + token_tags.to(torch.int32)).contiguous()
        return global_adaln_idx, global_t_idx.contiguous()

    @classmethod
    def eval_embedded_norm_out(
        cls,
        fp4_path: str | Path,
        timesteps: Iterable[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(t_act_f32 [N_t, te_dim], norm_out_bf16 [N_t, 2, hidden_size])` standalone from single-file FP4."""
        fp4_file = resolve_realita_single_fp4_file(fp4_path)
        if fp4_file is None:
            raise FileNotFoundError(f"Not a valid single-file Realita NVFP4 checkpoint: '{fp4_path}'")
        cfg = read_realita_transformer_config(fp4_file)
        hidden_size = int(cfg["hidden_size"])
        freq_dim = int(cfg["freq_dim"])
        ts_list = [float(torch.tensor(float(t), dtype=torch.float32).item()) for t in timesteps]

        with safe_open(str(fp4_file), framework="pt", device="cpu") as f:
            w1 = f.get_tensor("non_block.time_embedder.linear_1.weight").float()
            b1 = f.get_tensor("non_block.time_embedder.linear_1.bias").float()
            w2 = f.get_tensor("non_block.time_embedder.linear_2.weight").float()
            b2 = f.get_tensor("non_block.time_embedder.linear_2.bias").float()
            wno = f.get_tensor("non_block.norm_out.linear.weight")
            bno = f.get_tensor("non_block.norm_out.linear.bias")

        with torch.no_grad():
            t_tensor = torch.tensor(ts_list, dtype=torch.float32)
            proj = _sinusoidal_timestep_embedding(t_tensor, freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0.0)
            h = F.silu(F.linear(proj, w1, b1))
            t_emb = F.linear(h, w2, b2)
            t_act_f32 = F.silu(t_emb)
            x_in = t_act_f32.to(wno.dtype)
            no_y = F.linear(x_in.float(), wno.float(), bno.float()).to(torch.bfloat16)
            norm_out_tbl = no_y.view(len(ts_list), 2, hidden_size).contiguous()
        return t_act_f32, norm_out_tbl

    @classmethod
    def from_single_fp4(
        cls,
        fp4_path: str | Path,
        *,
        step_mode: str = "all",
        timesteps: list[float] | None = None,
    ) -> "RealitaAdaLNCache":
        """Load precomputed AdaLN tables directly from embedded tensors inside `sensenova_realita_v1_nvfp4.safetensors`."""
        fp4_file = resolve_realita_single_fp4_file(fp4_path)
        if fp4_file is None:
            raise FileNotFoundError(f"Not a valid single-file Realita NVFP4 checkpoint: '{fp4_path}'")

        with safe_open(str(fp4_file), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            adaln_meta = json.loads(meta.get("adaln_meta_json", "{}") or "{}")
            keys = set(f.keys())

            def _read_table(tag: str) -> dict | None:
                bk = f"adaln_{tag}.blocks"
                nk = f"adaln_{tag}.norm_out"
                if bk not in keys or nk not in keys:
                    return None
                tk = f"adaln_{tag}.timesteps"
                if tk in keys:
                    ts = [float(x) for x in f.get_tensor(tk).float().tolist()]
                else:
                    entry = adaln_meta.get(tag, {})
                    ts = [float(x) for x in entry.get("timesteps", [])]
                return {
                    "timesteps": ts,
                    "blocks": f.get_tensor(bk).clone(),
                    "norm_out": f.get_tensor(nk).clone(),
                }

            if timesteps is None:
                if step_mode == "5fwd":
                    p_std = _read_table("std")
                    if p_std is not None:
                        return cls(p_std)
                p_b4 = _read_table("b4")
                p_std = _read_table("std")
                if p_b4 is not None and p_std is not None:
                    return cls(cls.merge_payloads(p_b4, p_std))
                if p_b4 is not None:
                    return cls(p_b4)
                if p_std is not None:
                    return cls(p_std)
                raise KeyError(
                    f"Single-file FP4 '{fp4_file}' does not contain embedded 'adaln_b4.*' or 'adaln_std.*' caches."
                )

            p_b4 = _read_table("b4")
            p_std = _read_table("std")
            if p_b4 is not None and p_std is not None:
                merged = cls.merge_payloads(p_b4, p_std)
            elif p_b4 is not None:
                merged = p_b4
            elif p_std is not None:
                merged = p_std
            else:
                raise KeyError(f"Single-file FP4 '{fp4_file}' has no embedded AdaLN tables.")

            req_ts = sorted(
                {_t_key(t): float(torch.tensor(float(t), dtype=torch.float32).item()) for t in timesteps}.values()
            )
            avail_ts: list[float] = [float(x) for x in merged["timesteps"]]
            avail_map = {_t_key(t): i for i, t in enumerate(avail_ts)}
            sel_idx: list[int] = []
            missing: list[float] = []
            exact_all = True
            for t in req_ts:
                tk = _t_key(t)
                if tk in avail_map:
                    sel_idx.append(avail_map[tk])
                else:
                    best = min(range(len(avail_ts)), key=lambda i: abs(avail_ts[i] - t))
                    if abs(avail_ts[best] - t) <= 1e-5:
                        sel_idx.append(best)
                        exact_all = False
                    else:
                        missing.append(t)
            if missing:
                raise KeyError(
                    f"Requested timesteps {missing} not present in embedded single-file AdaLN table {avail_ts}"
                )

            n_layers = int(merged["blocks"].shape[0])
            hidden = int(merged["blocks"].shape[-1])
            b_view = merged["blocks"].view(n_layers, len(avail_ts), 3, 6, hidden)
            b_sel = b_view[:, sel_idx].reshape(n_layers, len(sel_idx) * 3, 6, hidden).contiguous()
            if (not exact_all) and "non_block.time_embedder.linear_1.weight" in keys and "non_block.norm_out.linear.weight" in keys:
                _, no_sel = cls.eval_embedded_norm_out(fp4_file, req_ts)
            else:
                no_sel = merged["norm_out"][sel_idx].contiguous()
            return cls({"timesteps": req_ts, "blocks": b_sel, "norm_out": no_sel})

    @classmethod
    def build_or_load(
        cls,
        transformer_dir: str | Path | None = None,
        timesteps: list[float] | None = None,
        cache_dir: str | Path | None = None,
        force_rebuild: bool = False,
        step_mode: str = "all",
    ) -> "RealitaAdaLNCache":
        tr_dir = Path(transformer_dir) if transformer_dir is not None else resolve_realita_transformer_dir()

        # Fast-path 0: Load embedded AdaLN tables straight from universal single-file NVFP4 (<0.05s, zero BF16!)
        fp4_file = resolve_realita_single_fp4_file(tr_dir)
        if fp4_file is None and not tr_dir.exists():
            fp4_file = resolve_realita_single_fp4_file(resolve_realita_nvfp4_path())
        if fp4_file is not None and not force_rebuild:
            try:
                return cls.from_single_fp4(fp4_file, step_mode=step_mode, timesteps=timesteps)
            except KeyError:
                if timesteps is None:
                    raise
                # Custom timestep outside embedded table: allow fallback to BF16 if present on disk
                env_bf16 = resolve_realita_model_dir() / "transformer_realita"
                if not (env_bf16 / "diffusion_pytorch_model.safetensors.index.json").is_file():
                    raise

        b4_pt = (tr_dir / "adaln_cache_b4.pt") if tr_dir.is_dir() else Path("__nonexistent__")
        direct_pt = (tr_dir / "adaln_cache.pt") if tr_dir.is_dir() else Path("__nonexistent__")

        if not force_rebuild and timesteps is None:
            if step_mode == "b4_4fwd" and b4_pt.is_file():
                p_b4 = torch.load(b4_pt, map_location="cpu", weights_only=True)
                if direct_pt.is_file():
                    p_def = torch.load(direct_pt, map_location="cpu", weights_only=True)
                    return cls(cls.merge_payloads(p_b4, p_def))
                return cls(p_b4)
            if step_mode == "5fwd" and direct_pt.is_file():
                return cls(torch.load(direct_pt, map_location="cpu", weights_only=True))
            if b4_pt.is_file() and direct_pt.is_file():
                p_b4 = torch.load(b4_pt, map_location="cpu", weights_only=True)
                p_def = torch.load(direct_pt, map_location="cpu", weights_only=True)
                return cls(cls.merge_payloads(p_b4, p_def))
            if b4_pt.is_file():
                return cls(torch.load(b4_pt, map_location="cpu", weights_only=True))
            if direct_pt.is_file() and step_mode != "b4_4fwd":
                return cls(torch.load(direct_pt, map_location="cpu", weights_only=True))

        # Resolve BF16 source if tr_dir is a pre-quantized directory or single FP4 file without safetensors index
        bf16_dir = tr_dir if tr_dir.is_dir() else (resolve_realita_model_dir() / "transformer_realita")
        if not (bf16_dir / "diffusion_pytorch_model.safetensors.index.json").is_file():
            manifest_p = (tr_dir / "nvfp4_manifest.json") if tr_dir.is_dir() else Path("__nonexistent__")
            if manifest_p.is_file():
                src_fb = json.loads(manifest_p.read_text()).get("source_bf16_dir")
                if src_fb and (Path(src_fb) / "diffusion_pytorch_model.safetensors.index.json").is_file():
                    bf16_dir = Path(src_fb)
            if not (bf16_dir / "diffusion_pytorch_model.safetensors.index.json").is_file():
                env_bf16 = resolve_realita_model_dir() / "transformer_realita"
                if (env_bf16 / "diffusion_pytorch_model.safetensors.index.json").is_file():
                    bf16_dir = env_bf16

        c_dir = Path(cache_dir) if cache_dir is not None else resolve_realita_cache_dir()
        c_dir.mkdir(parents=True, exist_ok=True)
        if timesteps is None:
            timesteps = realita_schedule_timesteps(include_b4=(step_mode != "5fwd"))
        timesteps = sorted(
            {_t_key(t): float(torch.tensor(float(t), dtype=torch.float32).item()) for t in timesteps}.values()
        )
        sig = hashlib.sha256(
            json.dumps({"dir": str(bf16_dir.resolve()), "t": [_t_key(t) for t in timesteps]}).encode()
        ).hexdigest()[:12]
        cache_path = c_dir / f"adaln_cache_{sig}.pt"
        if cache_path.is_file() and not force_rebuild:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            return cls(payload)

        from diffusers.models.embeddings import TimestepEmbedding, Timesteps

        t0 = time.perf_counter()
        cfg = json.loads((bf16_dir / "config.json").read_text())
        idx = json.loads((bf16_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        num_layers = int(cfg["num_layers"])
        hidden_size = int(cfg["hidden_size"])
        freq_dim = int(cfg["freq_dim"])
        te_hidden = int(cfg["time_embed_hidden_dim"])
        te_dim = int(cfg["time_embed_dim"])

        needed = [
            "time_embedder.linear_1.weight", "time_embedder.linear_1.bias",
            "time_embedder.linear_2.weight", "time_embedder.linear_2.bias",
            "norm_out.linear.weight", "norm_out.linear.bias",
        ]
        for li in range(num_layers):
            needed.append(f"transformer_blocks.{li}.adaln_proj.linear.weight")
            needed.append(f"transformer_blocks.{li}.adaln_proj.linear.bias")

        by_shard: dict[str, list[str]] = {}
        for k in needed:
            by_shard.setdefault(idx[k], []).append(k)

        te_sd = {}
        for k in (
            "time_embedder.linear_1.weight", "time_embedder.linear_1.bias",
            "time_embedder.linear_2.weight", "time_embedder.linear_2.bias",
        ):
            with safe_open(str(bf16_dir / idx[k]), framework="pt", device="cpu") as f:
                te_sd[k] = f.get_tensor(k)

        time_proj = Timesteps(num_channels=freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        time_embedder = TimestepEmbedding(in_channels=freq_dim, time_embed_dim=te_hidden, out_dim=te_dim)
        time_embedder.linear_1.weight.data.copy_(te_sd["time_embedder.linear_1.weight"].float())
        time_embedder.linear_1.bias.data.copy_(te_sd["time_embedder.linear_1.bias"].float())
        time_embedder.linear_2.weight.data.copy_(te_sd["time_embedder.linear_2.weight"].float())
        time_embedder.linear_2.bias.data.copy_(te_sd["time_embedder.linear_2.bias"].float())
        time_embedder.float().eval()

        with torch.no_grad():
            t_tensor = torch.tensor(timesteps, dtype=torch.float32)
            t_emb = time_embedder(time_proj(t_tensor).float())
            t_act_f32 = F.silu(t_emb)

        n_t = len(timesteps)
        blocks_out = torch.empty((num_layers, n_t * 3, 6, hidden_size), dtype=torch.bfloat16)
        norm_out_tbl = torch.empty((n_t, 2, hidden_size), dtype=torch.bfloat16)

        with torch.no_grad():
            for shard_name, keys in sorted(by_shard.items()):
                with safe_open(str(bf16_dir / shard_name), framework="pt", device="cpu") as f:
                    if "norm_out.linear.weight" in keys:
                        w = f.get_tensor("norm_out.linear.weight")
                        b = f.get_tensor("norm_out.linear.bias")
                        x_in = t_act_f32.to(w.dtype)
                        y = F.linear(x_in.float(), w.float(), b.float()).to(torch.bfloat16)
                        norm_out_tbl.copy_(y.view(n_t, 2, hidden_size))
                    for k in keys:
                        if k.endswith(".adaln_proj.linear.weight"):
                            li = int(k.split(".")[1])
                            w = f.get_tensor(k)
                            b = f.get_tensor(f"transformer_blocks.{li}.adaln_proj.linear.bias")
                            x_in = t_act_f32.to(w.dtype)
                            y = F.linear(x_in.float(), w.float(), b.float()).to(torch.bfloat16)
                            blocks_out[li].copy_(y.view(n_t * 3, 6, hidden_size))

        payload = {
            "timesteps": timesteps,
            "blocks": blocks_out,
            "norm_out": norm_out_tbl,
        }
        torch.save(payload, cache_path)
        dt = time.perf_counter() - t0
        sz_mb = cache_path.stat().st_size / (1024 * 1024)
        print(f"[AdaLNCache] Built {num_layers}L x {n_t} timesteps -> {cache_path} ({sz_mb:.1f} MiB) in {dt:.2f}s", flush=True)
        return cls(payload)
