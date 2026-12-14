"""CLI-Callable SM120 NVFP4-RHT16 & Rowwise-FP8 Quantization Utilities for SenseNova-Realita.

Exports BF16 SenseNova-Realita DiT & MiniMax-H3 Qwen3-VL (layers 0..49) into compact,
fast-loading SM120 NVFP4 / Rowwise-FP8 checkpoints with zero hardcoded machine paths:

  python -m rh_infinite.realita.core.quantize single   [--src ...] [--output ...] [--dev 0]
  python -m rh_infinite.realita.core.quantize dit      [--src ...] [--dst ...] [--tp 4]
  python -m rh_infinite.realita.core.quantize qwen-pp4 [--src ...] [--dst ...]
  python -m rh_infinite.realita.core.quantize qwen-tp4 [--src ...] [--dst ...]
  python -m rh_infinite.realita.core.quantize qwen-fp8 [--src ...] [--dst ...]
  python -m rh_infinite.realita.core.quantize all      [--tp 4] [--dev 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .adaln_cache import RealitaAdaLNCache, realita_schedule_timesteps
from .compat import (
    DEFAULT_REALITA_NVFP4_FILENAME,
    resolve_h3_model_dir,
    resolve_realita_model_dir,
    resolve_realita_nvfp4_dir,
    resolve_realita_nvfp4_path,
)
from .nvfp4_ops import (
    REALITA_SINGLE_FP4_FORMAT,
    is_realita_single_fp4,
    quantize_weight_nvfp4,
    read_realita_transformer_config,
    resolve_realita_single_fp4_file,
    slice_realita_nvfp4_gather,
    slice_realita_nvfp4_row,
)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def export_realita_single_fp4(
    bf16_transformer_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    adaln_dir: str | Path | None = None,
    do_rht: bool = True,
    device: int = 0,
) -> Path:
    """Export BF16 SenseNova-Realita DiT -> Universal Single-File SM120 NVFP4-RHT16 `.safetensors` (+ `.sha256`).

    Produces a single topology-agnostic ~12 GB checkpoint (`sensenova_realita_v1_nvfp4.safetensors`)
    compatible with `tp_size in {1, 2, 4, 8}` (1 / 4 / 8-GPU) with embedded `config.json` metadata,
    all non-block weights (`token_refiner`, `proj_in/out`, `time_embedder`, `norm_out.linear`),
    per-layer norms, `[N//128, K//64, 512]` SWIZZLE_32_4_4 NVFP4-RHT16 linear weights, and
    precomputed `adaln_b4` / `adaln_std` tables — zero online quantization and zero BF16 folder at inference.
    """
    t0 = time.perf_counter()
    if bf16_transformer_dir is not None and str(bf16_transformer_dir).strip():
        src_p = Path(bf16_transformer_dir).expanduser().resolve()
        if (src_p / "transformer_realita" / "config.json").is_file() and not (src_p / "config.json").is_file():
            src_p = src_p / "transformer_realita"
    else:
        src_p = (resolve_realita_model_dir() / "transformer_realita").resolve()

    if output_path is not None and str(output_path).strip():
        out_p = Path(output_path).expanduser().resolve()
        if out_p.is_dir() or out_p.suffix != ".safetensors":
            out_p = out_p / DEFAULT_REALITA_NVFP4_FILENAME
    else:
        out_p = resolve_realita_nvfp4_path()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src_p / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_layers"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg["attention_head_dim"])
    inner = num_heads * head_dim
    ffn_dim = int(cfg["ffn_dim"])

    # Verify exact SWIZZLE_32_4_4 tile divisibility across all supported TP topologies (1, 2, 4, 8)
    assert hidden_size % 128 == 0 and hidden_size % 64 == 0, f"hidden_size={hidden_size} invalid for NVFP4"
    for tp_check in (1, 2, 4, 8):
        assert inner % tp_check == 0 and (inner // tp_check) % 128 == 0 and (inner // tp_check) % 64 == 0, (
            f"inner={inner} not tile-divisible for tp={tp_check}"
        )
        assert ffn_dim % tp_check == 0 and (ffn_dim // tp_check) % 128 == 0 and (ffn_dim // tp_check) % 64 == 0, (
            f"ffn_dim={ffn_dim} not tile-divisible for tp={tp_check}"
        )

    # 1. Load or compute precomputed AdaLN tables (both b4_4fwd and standard 5fwd)
    adaln_root = Path(adaln_dir).expanduser().resolve() if (adaln_dir is not None and str(adaln_dir).strip()) else None
    p_b4: dict | None = None
    p_std: dict | None = None
    if adaln_root is not None:
        if (adaln_root / "adaln_cache_b4.pt").is_file():
            p_b4 = torch.load(adaln_root / "adaln_cache_b4.pt", map_location="cpu", weights_only=True)
        if (adaln_root / "adaln_cache.pt").is_file():
            p_std = torch.load(adaln_root / "adaln_cache.pt", map_location="cpu", weights_only=True)

    if p_b4 is None:
        c_b4 = RealitaAdaLNCache.build_or_load(
            src_p,
            timesteps=realita_schedule_timesteps(include_b4=True),
            force_rebuild=True,
        )
        p_b4 = {"timesteps": c_b4.timesteps, "blocks": c_b4._blocks_cpu, "norm_out": c_b4._norm_out_cpu}
    if p_std is None:
        c_std = RealitaAdaLNCache.build_or_load(
            src_p,
            timesteps=realita_schedule_timesteps(include_b4=False),
            force_rebuild=True,
        )
        p_std = {"timesteps": c_std.timesteps, "blocks": c_std._blocks_cpu, "norm_out": c_std._norm_out_cpu}

    tensors: dict[str, torch.Tensor] = {}
    tensors["adaln_b4.timesteps"] = torch.tensor(p_b4["timesteps"], dtype=torch.float32).contiguous()
    tensors["adaln_b4.blocks"] = p_b4["blocks"].to(torch.bfloat16).contiguous()
    tensors["adaln_b4.norm_out"] = p_b4["norm_out"].to(torch.bfloat16).contiguous()
    tensors["adaln_std.timesteps"] = torch.tensor(p_std["timesteps"], dtype=torch.float32).contiguous()
    tensors["adaln_std.blocks"] = p_std["blocks"].to(torch.bfloat16).contiguous()
    tensors["adaln_std.norm_out"] = p_std["norm_out"].to(torch.bfloat16).contiguous()

    adaln_meta = {
        "b4": {
            "timesteps": [float(x) for x in p_b4["timesteps"]],
            "timesteps_key": "adaln_b4.timesteps",
            "blocks_key": "adaln_b4.blocks",
            "norm_out_key": "adaln_b4.norm_out",
        },
        "std": {
            "timesteps": [float(x) for x in p_std["timesteps"]],
            "timesteps_key": "adaln_std.timesteps",
            "blocks_key": "adaln_std.blocks",
            "norm_out_key": "adaln_std.norm_out",
        },
    }

    # 2. Load ALL non-block tensors (including time_embedder.* and norm_out.linear.*)
    idx = json.loads((src_p / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = idx[key]
        if sh not in shard_handles:
            shard_handles[sh] = safe_open(str(src_p / sh), framework="pt", device="cpu")
        return shard_handles[sh].get_tensor(key)

    non_block_count = 0
    for k in sorted(idx.keys()):
        if not k.startswith("transformer_blocks."):
            tensors[f"non_block.{k}"] = get_t(k).clone().contiguous()
            non_block_count += 1

    print(
        f"[Export-Realita-Single-FP4] Exporting {num_layers}L BF16 -> single-file NVFP4-RHT16 "
        f"(do_rht={do_rht}, non_block={non_block_count}) on cuda:{device} -> {out_p}...",
        flush=True,
    )

    # 3. Quantize all 50 transformer blocks in full topology-agnostic NVFP4-RHT16 [N//128, K//64, 512] layout
    def _store_quant(prefix: str, w_bf16: torch.Tensor) -> None:
        N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        q, sf, sg = quantize_weight_nvfp4(w_bf16, int(device), do_rht=do_rht)
        tensors[f"{prefix}.q"] = q.cpu().contiguous()
        tensors[f"{prefix}.sf"] = sf.view(N // 128, K // 64, 512).cpu().contiguous()
        tensors[f"{prefix}.sg"] = sg.cpu().contiguous()
        del q, sf, sg

    for li in range(num_layers):
        p = f"transformer_blocks.{li}"
        bp = f"blocks.{li}"
        tensors[f"{bp}.norm1"] = get_t(f"{p}.norm1.weight").to(torch.bfloat16).contiguous()
        tensors[f"{bp}.norm2"] = get_t(f"{p}.norm2.weight").to(torch.bfloat16).contiguous()
        tensors[f"{bp}.norm_q"] = get_t(f"{p}.attn.norm_q.weight").to(torch.bfloat16).contiguous()
        tensors[f"{bp}.norm_k"] = get_t(f"{p}.attn.norm_k.weight").to(torch.bfloat16).contiguous()

        wq = get_t(f"{p}.attn.to_q.weight")
        wk = get_t(f"{p}.attn.to_k.weight")
        wv = get_t(f"{p}.attn.to_v.weight")
        wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()
        _store_quant(f"{bp}.wqkv", wqkv)
        del wq, wk, wv, wqkv

        wo = get_t(f"{p}.attn.to_out.0.weight").contiguous()
        _store_quant(f"{bp}.wo", wo)
        del wo

        wup_full = get_t(f"{p}.ff.net.0.proj.weight")
        w_val, w_gate = wup_full.chunk(2, dim=0)
        wup = torch.cat([w_val, w_gate], dim=0).contiguous()
        _store_quant(f"{bp}.wup", wup)
        del wup_full, w_val, w_gate, wup

        wdown = get_t(f"{p}.ff.net.2.weight").contiguous()
        _store_quant(f"{bp}.wdown", wdown)
        del wdown

        if (li + 1) % 5 == 0 or li == num_layers - 1:
            with torch.cuda.device(int(device)):
                torch.cuda.empty_cache()
            if (li + 1) % 10 == 0 or li == num_layers - 1:
                print(f"  quantized {li + 1}/{num_layers} layers ({time.perf_counter() - t0:.1f}s)", flush=True)

    shard_handles.clear()

    metadata = {
        "format": REALITA_SINGLE_FP4_FORMAT,
        "do_rht": "true" if do_rht else "false",
        "num_layers": str(num_layers),
        "transformer_config_json": json.dumps(cfg, separators=(",", ":")),
        "adaln_meta_json": json.dumps(adaln_meta, separators=(",", ":")),
    }
    tmp_p = out_p.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_p), metadata=metadata)
    os.replace(tmp_p, out_p)
    try:
        os.chmod(out_p, 0o644)
    except OSError:
        pass

    sha_hex = _sha256_file(out_p)
    sha_p = Path(f"{out_p}.sha256")
    sha_p.write_text(f"{sha_hex}  {out_p.name}\n", encoding="utf-8")

    with torch.cuda.device(int(device)):
        torch.cuda.empty_cache()

    sz_bytes = out_p.stat().st_size
    print(
        f"[Export-Realita-Single-FP4 DONE] {out_p} | {sz_bytes / (1024**3):.2f} GiB ({sz_bytes:,} B) | "
        f"sha256={sha_hex} | {len(tensors)} tensors in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_p


def quant_fp8_rowwise_gpu(w_bf16: torch.Tensor, dev: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 -> contiguous `[N, K]` float8_e4m3fn + `[1, N]` float32 scale on GPU."""
    with torch.no_grad(), torch.cuda.device(dev):
        w = w_bf16.to(device=dev, dtype=torch.float32)
        am = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        ws = am / 448.0
        wf = (w / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return wf.cpu(), ws.T.contiguous().cpu()


def quantize_realita_dit_nvfp4(
    src: str | Path | None = None,
    dst: str | Path | None = None,
    *,
    tp: int = 4,
    dev: int = 0,
    do_rht: bool = True,
    include_b4_adaln: bool = True,
) -> Path:
    """Export SenseNova-Realita BF16 DiT -> Pre-Quantized SM120 NVFP4-RHT16 checkpoint (~10.4 GiB)."""
    t0 = time.perf_counter()
    src_p = Path(src).expanduser().resolve() if src is not None else (resolve_realita_model_dir() / "transformer_realita")
    dst_p = Path(dst).expanduser().resolve() if dst is not None else resolve_realita_nvfp4_dir()
    dst_p.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src_p / "config.json").read_text())
    shutil.copy2(src_p / "config.json", dst_p / "config.json")
    num_layers = int(cfg["num_layers"])
    num_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg["attention_head_dim"])
    ffn_dim = int(cfg["ffn_dim"])
    inner_local = (num_heads // tp) * head_dim
    ffn_local = ffn_dim // tp

    # 1. Bake both standard (5fwd) and b4_4fwd AdaLN caches (~87-135 MiB, eliminates 23.2 GiB adaln_proj!)
    adaln_default = dst_p / "adaln_cache.pt"
    if not adaln_default.is_file():
        cache_5 = RealitaAdaLNCache.build_or_load(
            src_p,
            timesteps=realita_schedule_timesteps(include_b4=False),
            cache_dir=dst_p,
            force_rebuild=True,
        )
        torch.save(
            {"timesteps": cache_5.timesteps, "blocks": cache_5._blocks_cpu, "norm_out": cache_5._norm_out_cpu},
            adaln_default,
        )
        print(f"[Quantize-DiT] Saved {adaln_default}", flush=True)

    if include_b4_adaln:
        adaln_b4 = dst_p / "adaln_cache_b4.pt"
        if not adaln_b4.is_file():
            cache_b4 = RealitaAdaLNCache.build_or_load(
                src_p,
                timesteps=realita_schedule_timesteps(include_b4=True),
                cache_dir=dst_p,
                force_rebuild=True,
            )
            torch.save(
                {"timesteps": cache_b4.timesteps, "blocks": cache_b4._blocks_cpu, "norm_out": cache_b4._norm_out_cpu},
                adaln_b4,
            )
            print(f"[Quantize-DiT] Saved {adaln_b4}", flush=True)

    # Clean up temporary hash-named cache files written inside dst_p if any
    for tmp_pt in dst_p.glob("adaln_cache_*.pt"):
        if tmp_pt.name not in ("adaln_cache.pt", "adaln_cache_b4.pt"):
            tmp_pt.unlink(missing_ok=True)

    idx = json.loads((src_p / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    shard_handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = idx[key]
        if sh not in shard_handles:
            shard_handles[sh] = safe_open(str(src_p / sh), framework="pt", device="cpu")
        return shard_handles[sh].get_tensor(key)

    non_block: dict[str, torch.Tensor] = {}
    for k in idx:
        if (
            not k.startswith("transformer_blocks.")
            and not k.startswith("time_embedder.")
            and k not in ("norm_out.linear.weight", "norm_out.linear.bias")
        ):
            non_block[k] = get_t(k).clone().contiguous()

    gather_by_rank: list[dict[str, torch.Tensor]] = [{} for _ in range(tp)]
    row_shards: dict[str, torch.Tensor] = {}

    print(f"[Quantize-DiT] Quantizing {num_layers}L BF16 -> SM120 NVFP4-RHT16 (tp={tp}, rht={do_rht}) on cuda:{dev}...", flush=True)
    for layer in range(num_layers):
        p = f"transformer_blocks.{layer}"
        wq = get_t(f"{p}.attn.to_q.weight")
        wk = get_t(f"{p}.attn.to_k.weight")
        wv = get_t(f"{p}.attn.to_v.weight")
        wo = get_t(f"{p}.attn.to_out.0.weight")
        wup_full = get_t(f"{p}.ff.net.0.proj.weight")
        wdown = get_t(f"{p}.ff.net.2.weight")

        non_block[f"l{layer}.norm1"] = get_t(f"{p}.norm1.weight").to(torch.bfloat16).contiguous()
        non_block[f"l{layer}.norm2"] = get_t(f"{p}.norm2.weight").to(torch.bfloat16).contiguous()
        non_block[f"l{layer}.norm_q"] = get_t(f"{p}.attn.norm_q.weight").to(torch.bfloat16).contiguous()
        non_block[f"l{layer}.norm_k"] = get_t(f"{p}.attn.norm_k.weight").to(torch.bfloat16).contiguous()

        w_val, w_gate = wup_full.chunk(2, dim=0)

        for t in range(tp):
            i0, i1 = t * inner_local, (t + 1) * inner_local
            wqkv_t = torch.cat([wq[i0:i1], wk[i0:i1], wv[i0:i1]], dim=0).contiguous()
            q, sf, sg = quantize_weight_nvfp4(wqkv_t, dev, do_rht)
            gather_by_rank[t][f"l{layer}.wqkv.q"] = q.cpu()
            gather_by_rank[t][f"l{layer}.wqkv.sf"] = sf.cpu()
            gather_by_rank[t][f"l{layer}.wqkv.sg"] = sg.cpu()

            f0, f1 = t * ffn_local, (t + 1) * ffn_local
            wup_t = torch.cat([w_val[f0:f1], w_gate[f0:f1]], dim=0).contiguous()
            q, sf, sg = quantize_weight_nvfp4(wup_t, dev, do_rht)
            gather_by_rank[t][f"l{layer}.wup.q"] = q.cpu()
            gather_by_rank[t][f"l{layer}.wup.sf"] = sf.cpu()
            gather_by_rank[t][f"l{layer}.wup.sg"] = sg.cpu()

            wo_s = wo[:, i0:i1].contiguous()
            q, sf, sg = quantize_weight_nvfp4(wo_s, dev, do_rht)
            row_shards[f"l{layer}.wo.s{t}.q"] = q.cpu()
            row_shards[f"l{layer}.wo.s{t}.sf"] = sf.cpu()
            row_shards[f"l{layer}.wo.s{t}.sg"] = sg.cpu()

            wd_s = wdown[:, f0:f1].contiguous()
            q, sf, sg = quantize_weight_nvfp4(wd_s, dev, do_rht)
            row_shards[f"l{layer}.wdown.s{t}.q"] = q.cpu()
            row_shards[f"l{layer}.wdown.s{t}.sf"] = sf.cpu()
            row_shards[f"l{layer}.wdown.s{t}.sg"] = sg.cpu()

        del wq, wk, wv, wo, wup_full, wdown, w_val, w_gate
        if (layer + 1) % 10 == 0:
            torch.cuda.empty_cache()
            print(f"  quantized {layer + 1}/{num_layers} layers ({time.perf_counter() - t0:.1f}s)", flush=True)

    shard_handles.clear()
    files: dict[str, object] = {"non_block": "non_block.safetensors", "row_shards": f"tp{tp}_row_shards.safetensors"}
    save_file(non_block, str(dst_p / "non_block.safetensors"))
    save_file(row_shards, str(dst_p / f"tp{tp}_row_shards.safetensors"))
    gather_files = []
    for t in range(tp):
        fn = f"tp{tp}_rank{t}_gather.safetensors"
        save_file(gather_by_rank[t], str(dst_p / fn))
        gather_files.append(fn)
    files["gather_ranks"] = gather_files

    total_bytes = sum((dst_p / fn).stat().st_size for fn in ["non_block.safetensors", f"tp{tp}_row_shards.safetensors", *gather_files])
    manifest = {
        "format": "realita_nvfp4_rht16_v1",
        "tp_size": tp,
        "do_rht": do_rht,
        "num_layers": num_layers,
        "source_bf16_dir": str(src_p),
        "adaln_cache": "adaln_cache.pt",
        "adaln_cache_b4": "adaln_cache_b4.pt" if include_b4_adaln else "",
        "files": files,
        "total_bytes": total_bytes,
    }
    (dst_p / "nvfp4_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"[Quantize-DiT DONE] {dst_p} | {total_bytes / (1024**3):.2f} GiB on disk in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return dst_p


def quantize_qwen3vl_fp8(
    src: str | Path | None = None,
    dst: str | Path | None = None,
    *,
    dev: int = 0,
    num_layers: int = 50,
) -> Path:
    """Export MiniMax-H3 Qwen3-VL (layers 0..49) -> 4-Stage Rowwise-FP8 checkpoint."""
    t0 = time.perf_counter()
    src_p = Path(src).expanduser().resolve() if src is not None else (resolve_h3_model_dir() / "text_encoder")
    dst_p = Path(dst).expanduser().resolve() if dst is not None else (resolve_realita_nvfp4_dir() / "qwen3vl_50l_fp8")
    dst_p.mkdir(parents=True, exist_ok=True)
    stage_ranges = [(0, 10), (10, 23), (23, 37), (37, int(num_layers))]

    shutil.copy2(src_p / "config.json", dst_p / "config.json")
    idx = json.loads((src_p / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = idx[key]
        if sh not in handles:
            handles[sh] = safe_open(str(src_p / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(key)

    vis_sd = {k[len("model.visual."):]: get_t(k).to(torch.bfloat16).contiguous() for k in idx if k.startswith("model.visual.")}
    save_file(vis_sd, str(dst_p / "visual.safetensors"))
    del vis_sd

    stage_files = []
    total_bytes = (dst_p / "visual.safetensors").stat().st_size
    for si, (l0, l1) in enumerate(stage_ranges):
        sd: dict[str, torch.Tensor] = {}
        if si == 0:
            sd["embed_tokens.weight"] = get_t("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
        for li in range(l0, l1):
            p = f"model.language_model.layers.{li}"
            sd[f"l{li}.in_norm"] = get_t(f"{p}.input_layernorm.weight").to(torch.bfloat16).contiguous()
            sd[f"l{li}.post_norm"] = get_t(f"{p}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
            sd[f"l{li}.q_norm"] = get_t(f"{p}.self_attn.q_norm.weight").to(torch.bfloat16).contiguous()
            sd[f"l{li}.k_norm"] = get_t(f"{p}.self_attn.k_norm.weight").to(torch.bfloat16).contiguous()

            wqkv = torch.cat([
                get_t(f"{p}.self_attn.q_proj.weight"),
                get_t(f"{p}.self_attn.k_proj.weight"),
                get_t(f"{p}.self_attn.v_proj.weight"),
            ], dim=0)
            sd[f"l{li}.wqkv.fp8"], sd[f"l{li}.wqkv.s"] = quant_fp8_rowwise_gpu(wqkv, dev)
            del wqkv

            wo = get_t(f"{p}.self_attn.o_proj.weight")
            sd[f"l{li}.wo.fp8"], sd[f"l{li}.wo.s"] = quant_fp8_rowwise_gpu(wo, dev)
            del wo

            wgu = torch.cat([get_t(f"{p}.mlp.gate_proj.weight"), get_t(f"{p}.mlp.up_proj.weight")], dim=0)
            sd[f"l{li}.wgu.fp8"], sd[f"l{li}.wgu.s"] = quant_fp8_rowwise_gpu(wgu, dev)
            del wgu

            wd = get_t(f"{p}.mlp.down_proj.weight")
            sd[f"l{li}.wd.fp8"], sd[f"l{li}.wd.s"] = quant_fp8_rowwise_gpu(wd, dev)
            del wd
            torch.cuda.empty_cache()

        fn = f"stage{si}.safetensors"
        save_file(sd, str(dst_p / fn))
        sz = (dst_p / fn).stat().st_size
        total_bytes += sz
        stage_files.append(fn)
        print(f"  [Qwen-FP8 Stage {si}] L{l0}..{l1 - 1} -> {fn} ({sz / 1e9:.2f} GB, elapsed={time.perf_counter() - t0:.1f}s)", flush=True)
        del sd

    handles.clear()
    manifest = {
        "format": "qwen3vl_50l_rowwise_fp8_v1",
        "num_layers": int(num_layers),
        "stage_ranges": stage_ranges,
        "stage_files": stage_files,
        "visual_file": "visual.safetensors",
        "source_dir": str(src_p),
        "total_bytes": total_bytes,
    }
    (dst_p / "qwen_fp8_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[Quantize-Qwen-FP8 DONE] {dst_p} | {total_bytes / (1024**3):.2f} GiB in {time.perf_counter() - t0:.1f}s", flush=True)
    return dst_p


def quantize_qwen3vl_nvfp4_pp4(
    src: str | Path | None = None,
    dst: str | Path | None = None,
    *,
    fp8_dir: str | Path | None = None,
    dev: int = 0,
    fp8_first_n: int = 3,
    num_layers: int = 50,
) -> Path:
    """Export MiniMax-H3 Qwen3-VL (50L) -> 4-Stage Pipeline-Parallel SM120 NVFP4-RHT16 (+ L0..2 FP8)."""
    t0 = time.perf_counter()
    src_p = Path(src).expanduser().resolve() if src is not None else (resolve_h3_model_dir() / "text_encoder")
    dst_p = Path(dst).expanduser().resolve() if dst is not None else (resolve_realita_nvfp4_dir() / "qwen3vl_50l_nvfp4_pp4")
    fp8_p = Path(fp8_dir).expanduser().resolve() if fp8_dir is not None else (dst_p.parent / "qwen3vl_50l_fp8")
    dst_p.mkdir(parents=True, exist_ok=True)

    stage_ranges = [(0, 10), (10, 23), (23, 37), (37, int(num_layers))]
    shutil.copy2(src_p / "config.json", dst_p / "config.json")
    idx = json.loads((src_p / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = idx[key]
        if sh not in handles:
            handles[sh] = safe_open(str(src_p / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(key)

    vis_dst = dst_p / "visual.safetensors"
    vis_fp8 = fp8_p / "visual.safetensors"
    if not vis_dst.exists():
        if vis_fp8.is_file():
            os.symlink(vis_fp8.resolve(), vis_dst)
        else:
            vis_sd = {k[len("model.visual."):]: get_t(k).to(torch.bfloat16).contiguous() for k in idx if k.startswith("model.visual.")}
            save_file(vis_sd, str(vis_dst))
            del vis_sd

    emb_dst = dst_p / "embed_tokens.safetensors"
    emb_tp4 = dst_p.parent / "qwen3vl_50l_nvfp4_tp4" / "embed_tokens.safetensors"
    if not emb_dst.exists():
        if emb_tp4.is_file():
            os.symlink(emb_tp4.resolve(), emb_dst)
        else:
            save_file(
                {"embed_tokens.weight": get_t("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()},
                str(emb_dst),
            )

    stage_files = []
    total_bytes = 0
    for si, (l0, l1) in enumerate(stage_ranges):
        sd: dict[str, torch.Tensor] = {}
        for li in range(l0, l1):
            p = f"model.language_model.layers.{li}"
            sd[f"l{li}.in_norm"] = get_t(f"{p}.input_layernorm.weight").to(torch.bfloat16).contiguous()
            sd[f"l{li}.post_norm"] = get_t(f"{p}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
            sd[f"l{li}.q_norm"] = get_t(f"{p}.self_attn.q_norm.weight").to(torch.bfloat16).contiguous()
            sd[f"l{li}.k_norm"] = get_t(f"{p}.self_attn.k_norm.weight").to(torch.bfloat16).contiguous()

            wqkv = torch.cat([
                get_t(f"{p}.self_attn.q_proj.weight"),
                get_t(f"{p}.self_attn.k_proj.weight"),
                get_t(f"{p}.self_attn.v_proj.weight"),
            ], dim=0).contiguous()
            wo = get_t(f"{p}.self_attn.o_proj.weight").contiguous()
            wgu = torch.cat([get_t(f"{p}.mlp.gate_proj.weight"), get_t(f"{p}.mlp.up_proj.weight")], dim=0).contiguous()
            wd = get_t(f"{p}.mlp.down_proj.weight").contiguous()

            if li < int(fp8_first_n):
                for nm, wt in (("wqkv", wqkv), ("wo", wo), ("wgu", wgu), ("wd", wd)):
                    wf, ws = quant_fp8_rowwise_gpu(wt, dev)
                    sd[f"l{li}.{nm}.fp8"] = wf
                    sd[f"l{li}.{nm}.s"] = ws
            else:
                for nm, wt in (("wqkv", wqkv), ("wo", wo), ("wgu", wgu), ("wd", wd)):
                    q, sf, sg = quantize_weight_nvfp4(wt, dev, do_rht=True)
                    sd[f"l{li}.{nm}.q"] = q.cpu()
                    sd[f"l{li}.{nm}.sf"] = sf.cpu()
                    sd[f"l{li}.{nm}.sg"] = sg.cpu()

            del wqkv, wo, wgu, wd
            torch.cuda.empty_cache()

        fn = f"stage{si}.safetensors"
        save_file(sd, str(dst_p / fn))
        sz = (dst_p / fn).stat().st_size
        total_bytes += sz
        stage_files.append(fn)
        print(f"  [Qwen-PP4 Stage {si}] L{l0}..{l1 - 1} -> {fn} ({sz / (1024**3):.2f} GiB, elapsed={time.perf_counter() - t0:.1f}s)", flush=True)
        del sd

    handles.clear()
    manifest = {
        "format": "qwen3vl_50l_nvfp4_pp4_v1",
        "num_layers": int(num_layers),
        "fp8_first_n": int(fp8_first_n),
        "do_rht": True,
        "stage_ranges": stage_ranges,
        "stage_files": stage_files,
        "embed_file": "embed_tokens.safetensors",
        "visual_file": "visual.safetensors",
        "total_bytes": total_bytes,
    }
    (dst_p / "qwen_nvfp4_pp4_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[Quantize-Qwen-PP4 DONE] {dst_p} | {total_bytes / (1024**3):.2f} GiB in {time.perf_counter() - t0:.1f}s", flush=True)
    return dst_p


def quantize_qwen3vl_nvfp4_tp4(
    src: str | Path | None = None,
    dst: str | Path | None = None,
    *,
    fp8_dir: str | Path | None = None,
    dev: int = 0,
    num_layers: int = 50,
) -> Path:
    """Export MiniMax-H3 Qwen3-VL (50L) -> 4-Way TP4 SM120 NVFP4-RHT16 checkpoint."""
    t0 = time.perf_counter()
    src_p = Path(src).expanduser().resolve() if src is not None else (resolve_h3_model_dir() / "text_encoder")
    dst_p = Path(dst).expanduser().resolve() if dst is not None else (resolve_realita_nvfp4_dir() / "qwen3vl_50l_nvfp4_tp4")
    fp8_p = Path(fp8_dir).expanduser().resolve() if fp8_dir is not None else (dst_p.parent / "qwen3vl_50l_fp8")
    dst_p.mkdir(parents=True, exist_ok=True)
    tp = 4

    shutil.copy2(src_p / "config.json", dst_p / "config.json")
    idx = json.loads((src_p / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = idx[key]
        if sh not in handles:
            handles[sh] = safe_open(str(src_p / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(key)

    vis_dst = dst_p / "visual.safetensors"
    vis_fp8 = fp8_p / "visual.safetensors"
    if not vis_dst.exists():
        if vis_fp8.is_file():
            os.symlink(vis_fp8.resolve(), vis_dst)
        else:
            vis_sd = {k[len("model.visual."):]: get_t(k).to(torch.bfloat16).contiguous() for k in idx if k.startswith("model.visual.")}
            save_file(vis_sd, str(vis_dst))
            del vis_sd

    emb_dst = dst_p / "embed_tokens.safetensors"
    save_file(
        {"embed_tokens.weight": get_t("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()},
        str(emb_dst),
    )

    tp_dicts: list[dict[str, torch.Tensor]] = [{} for _ in range(tp)]

    def _q_store(sd: dict[str, torch.Tensor], name: str, w_cpu: torch.Tensor) -> None:
        q, sf, sg = quantize_weight_nvfp4(w_cpu, dev, do_rht=True)
        sd[f"{name}.q"] = q.cpu()
        sd[f"{name}.sf"] = sf.cpu()
        sd[f"{name}.sg"] = sg.cpu()

    for li in range(int(num_layers)):
        p = f"model.language_model.layers.{li}"
        in_n = get_t(f"{p}.input_layernorm.weight").to(torch.bfloat16).contiguous()
        post_n = get_t(f"{p}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous()
        q_n = get_t(f"{p}.self_attn.q_norm.weight").to(torch.bfloat16).contiguous()
        k_n = get_t(f"{p}.self_attn.k_norm.weight").to(torch.bfloat16).contiguous()

        wq = get_t(f"{p}.self_attn.q_proj.weight")
        wk = get_t(f"{p}.self_attn.k_proj.weight")
        wv = get_t(f"{p}.self_attn.v_proj.weight")
        wo = get_t(f"{p}.self_attn.o_proj.weight")
        wg = get_t(f"{p}.mlp.gate_proj.weight")
        wu = get_t(f"{p}.mlp.up_proj.weight")
        wd = get_t(f"{p}.mlp.down_proj.weight")

        q_sh = wq.shape[0] // tp
        kv_sh = wk.shape[0] // tp
        i_sh = wg.shape[0] // tp

        for t in range(tp):
            sd = tp_dicts[t]
            sd[f"l{li}.in_norm"] = in_n
            sd[f"l{li}.post_norm"] = post_n
            sd[f"l{li}.q_norm"] = q_n
            sd[f"l{li}.k_norm"] = k_n

            wqkv_t = torch.cat([
                wq[t * q_sh : (t + 1) * q_sh],
                wk[t * kv_sh : (t + 1) * kv_sh],
                wv[t * kv_sh : (t + 1) * kv_sh],
            ], dim=0).contiguous()
            _q_store(sd, f"l{li}.wqkv", wqkv_t)

            wo_t = wo[:, t * q_sh : (t + 1) * q_sh].contiguous()
            _q_store(sd, f"l{li}.wo", wo_t)

            wgu_t = torch.cat([wg[t * i_sh : (t + 1) * i_sh], wu[t * i_sh : (t + 1) * i_sh]], dim=0).contiguous()
            _q_store(sd, f"l{li}.wgu", wgu_t)

            wd_t = wd[:, t * i_sh : (t + 1) * i_sh].contiguous()
            _q_store(sd, f"l{li}.wd", wd_t)

        del wq, wk, wv, wo, wg, wu, wd
        torch.cuda.empty_cache()
        if (li + 1) % 10 == 0 or li == 0:
            print(f"  [Qwen-TP4] Quantized L0..{li} ({time.perf_counter() - t0:.1f}s)", flush=True)

    handles.clear()
    tp_files = []
    total_tp_bytes = 0
    for t in range(tp):
        fn = f"tp{t}.safetensors"
        save_file(tp_dicts[t], str(dst_p / fn))
        sz = (dst_p / fn).stat().st_size
        total_tp_bytes += sz
        tp_files.append(fn)
        tp_dicts[t].clear()

    manifest = {
        "format": "qwen3vl_50l_nvfp4_rht16_tp4_v1",
        "tp_size": tp,
        "num_layers": int(num_layers),
        "do_rht": True,
        "tp_files": tp_files,
        "embed_file": "embed_tokens.safetensors",
        "visual_file": "visual.safetensors",
        "source_dir": str(src_p),
        "total_tp_bytes": total_tp_bytes,
    }
    (dst_p / "qwen_nvfp4_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[Quantize-Qwen-TP4 DONE] {dst_p} | {total_tp_bytes / (1024**3):.2f} GiB in {time.perf_counter() - t0:.1f}s", flush=True)
    return dst_p


def main(argv: list[str] | None = None) -> None:
    try:
        from rh_infinite.common.env_loader import load_dotenv_if_present

        load_dotenv_if_present()
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="SenseNova-Realita SM120 NVFP4 / FP8 Weight Quantization CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser(
        "single",
        help="Export universal single-file SM120 NVFP4-RHT16 checkpoint (sensenova_realita_v1_nvfp4.safetensors)",
    )
    p_single.add_argument(
        "--src",
        type=Path,
        default=None,
        help="BF16 transformer_realita directory (defaults to REALITA_MODEL_DIR/transformer_realita)",
    )
    p_single.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output single .safetensors file path (defaults to REALITA_NVFP4_PATH)",
    )
    p_single.add_argument(
        "--adaln-dir",
        type=Path,
        default=None,
        help="Optional directory with precomputed adaln_cache_b4.pt / adaln_cache.pt",
    )
    p_single.add_argument("--dev", type=int, default=0)
    p_single.add_argument("--no-rht", action="store_true")

    p_dit = sub.add_parser("dit", help="Quantize SenseNova-Realita BF16 DiT -> Legacy TP-sharded SM120 NVFP4-RHT16")
    p_dit.add_argument("--src", type=Path, default=None, help="BF16 transformer_realita directory (defaults to REALITA_MODEL_DIR/transformer_realita)")
    p_dit.add_argument("--dst", type=Path, default=None, help="Output NVFP4 directory (defaults to REALITA_NVFP4_DIR)")
    p_dit.add_argument("--tp", type=int, default=4, choices=(1, 2, 4, 8))
    p_dit.add_argument("--dev", type=int, default=0)
    p_dit.add_argument("--no-rht", action="store_true")

    p_pp4 = sub.add_parser("qwen-pp4", help="Quantize 50L Qwen3-VL -> PP4 NVFP4-RHT16 (+ L0..2 FP8)")
    p_pp4.add_argument("--src", type=Path, default=None)
    p_pp4.add_argument("--dst", type=Path, default=None)
    p_pp4.add_argument("--fp8-dir", type=Path, default=None)
    p_pp4.add_argument("--dev", type=int, default=0)
    p_pp4.add_argument("--fp8-first-n", type=int, default=3)
    p_pp4.add_argument("--num-layers", type=int, default=50)

    p_tp4 = sub.add_parser("qwen-tp4", help="Quantize 50L Qwen3-VL -> TP4 NVFP4-RHT16")
    p_tp4.add_argument("--src", type=Path, default=None)
    p_tp4.add_argument("--dst", type=Path, default=None)
    p_tp4.add_argument("--fp8-dir", type=Path, default=None)
    p_tp4.add_argument("--dev", type=int, default=0)
    p_tp4.add_argument("--num-layers", type=int, default=50)

    p_fp8 = sub.add_parser("qwen-fp8", help="Quantize 50L Qwen3-VL -> 4-Stage Rowwise-FP8")
    p_fp8.add_argument("--src", type=Path, default=None)
    p_fp8.add_argument("--dst", type=Path, default=None)
    p_fp8.add_argument("--dev", type=int, default=0)
    p_fp8.add_argument("--num-layers", type=int, default=50)

    p_all = sub.add_parser("all", help="Quantize DiT NVFP4 + Qwen3-VL PP4 NVFP4 in one command")
    p_all.add_argument("--tp", type=int, default=4, choices=(1, 2, 4, 8))
    p_all.add_argument("--dev", type=int, default=0)

    args = ap.parse_args(argv)
    if args.cmd == "single":
        export_realita_single_fp4(
            args.src,
            args.output,
            adaln_dir=args.adaln_dir,
            do_rht=not args.no_rht,
            device=int(args.dev),
        )
    elif args.cmd == "dit":
        quantize_realita_dit_nvfp4(args.src, args.dst, tp=args.tp, dev=args.dev, do_rht=not args.no_rht)
    elif args.cmd == "qwen-pp4":
        quantize_qwen3vl_nvfp4_pp4(
            args.src, args.dst, fp8_dir=args.fp8_dir, dev=args.dev, fp8_first_n=args.fp8_first_n, num_layers=args.num_layers
        )
    elif args.cmd == "qwen-tp4":
        quantize_qwen3vl_nvfp4_tp4(args.src, args.dst, fp8_dir=args.fp8_dir, dev=args.dev, num_layers=args.num_layers)
    elif args.cmd == "qwen-fp8":
        quantize_qwen3vl_fp8(args.src, args.dst, dev=args.dev, num_layers=args.num_layers)
    elif args.cmd == "all":
        dst = quantize_realita_dit_nvfp4(tp=args.tp, dev=args.dev)
        quantize_qwen3vl_nvfp4_pp4(dst=dst / "qwen3vl_50l_nvfp4_pp4", dev=args.dev)


__all__ = [
    "DEFAULT_REALITA_NVFP4_FILENAME",
    "REALITA_SINGLE_FP4_FORMAT",
    "export_realita_single_fp4",
    "is_realita_single_fp4",
    "main",
    "quant_fp8_rowwise_gpu",
    "quantize_qwen3vl_fp8",
    "quantize_qwen3vl_nvfp4_pp4",
    "quantize_qwen3vl_nvfp4_tp4",
    "quantize_realita_dit_nvfp4",
    "read_realita_transformer_config",
    "resolve_realita_single_fp4_file",
    "slice_realita_nvfp4_gather",
    "slice_realita_nvfp4_row",
]


if __name__ == "__main__":
    main()
