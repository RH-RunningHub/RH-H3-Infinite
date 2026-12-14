"""Unified Kernel, Model Path, DeCo-Attention, and Persistent JIT Cache Resolver (`rh_infinite/common/kernel_loader.py`).

Eliminates all hardcoded machine paths and external `sys.path` hacks across both engines
(`RH-H3 Infinite` and `SenseNova-Realita SM120`).

Single-file universal NVFP4 checkpoints (`H3_NVFP4_PATH`, `REALITA_NVFP4_PATH`) take top
priority across 1 / 4 / 8-GPU topologies; legacy/export-only directories (`H3_INT8C_DIR`,
`H3_LORA_PATH`, `REALITA_MODEL_DIR`, `REALITA_NVFP4_DIR`) remain supported solely as
optional export sources or legacy fallbacks.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from kernels._lib_resolver import resolve_kernel_build_dir, resolve_kernel_so
from .env_loader import resolve_repo_root

REPO_ROOT: Path = resolve_repo_root()
KERNELS_DIR: Path = REPO_ROOT / "kernels"
THIRD_PARTY_DIR: Path = REPO_ROOT / "third_party"
CONFIGS_DIR: Path = REPO_ROOT / "configs"
SKILLS_DIR: Path = REPO_ROOT / "skills"

DEFAULT_H3_NVFP4_FILENAME: str = "rh_h3_infinite_exp4c_g080_nvfp4.safetensors"
DEFAULT_REALITA_NVFP4_FILENAME: str = "sensenova_realita_v1_nvfp4.safetensors"

_MODEL_ENV_SPECS: dict[str, tuple[tuple[str, ...], str]] = {
    # First-class single-file NVFP4 checkpoints (top priority for 1/4/8-GPU inference)
    "h3_nvfp4": (("H3_NVFP4_PATH",), f"models/{DEFAULT_H3_NVFP4_FILENAME}"),
    "realita_nvfp4_file": (("REALITA_NVFP4_PATH",), f"models/{DEFAULT_REALITA_NVFP4_FILENAME}"),
    "realita_nvfp4_path": (("REALITA_NVFP4_PATH",), f"models/{DEFAULT_REALITA_NVFP4_FILENAME}"),
    # Shared multimodal backbone (VAE + Qwen3-VL) & optional pre-quantized Qwen NVFP4 shards
    "h3": (("H3_MODEL_DIR", "H3_MODEL_ROOT"), "models/MiniMax-H3"),
    "h3_model": (("H3_MODEL_DIR", "H3_MODEL_ROOT"), "models/MiniMax-H3"),
    "h3_upscaler": (("H3_UPSCALER_PATH",), "models/lbh_upscaler_2d.safetensors"),
    "upscaler": (("H3_UPSCALER_PATH",), "models/lbh_upscaler_2d.safetensors"),
    "realita_qwen_nvfp4": (("REALITA_QWEN_NVFP4_DIR",), "models/qwen3vl_50l_nvfp4_pp4"),
    # Optional / export-only & legacy fallback sources
    "h3_lora": (("H3_LORA_PATH", "H3_ADAPTER_DIR"), "checkpoints/release_v1"),
    "adapter": (("H3_LORA_PATH", "H3_ADAPTER_DIR"), "checkpoints/release_v1"),
    "h3_int8c": (("H3_INT8C_DIR", "H3_DIT_BASE_PATH"), "models/MiniMax-H3-INT8c"),
    "dit_base": (("H3_INT8C_DIR", "H3_DIT_BASE_PATH"), "models/MiniMax-H3-INT8c"),
    "realita": (("REALITA_MODEL_DIR",), "models/SenseNova-Realita"),
    "realita_model": (("REALITA_MODEL_DIR",), "models/SenseNova-Realita"),
    "realita_nvfp4": (("REALITA_NVFP4_DIR",), "models/SenseNova-Realita-NVFP4"),
    "realita_nvfp4_dir": (("REALITA_NVFP4_DIR",), "models/SenseNova-Realita-NVFP4"),
}


def _resolve_rel_or_abs(raw: str | Path) -> Path:
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (resolve_repo_root() / p).resolve()


def _resolve_single_fp4_candidate(raw: str | Path, default_filename: str) -> Path:
    p = _resolve_rel_or_abs(raw)
    if p.is_dir():
        cand = p / default_filename
        if cand.is_file():
            return cand
    return p


def resolve_kernel_lib(filename: str, env_var: str | None = None) -> Path:
    """Resolve a compiled SM120 CUDA/C++ shared library via `kernels._lib_resolver`."""
    return resolve_kernel_so(filename, env_var=env_var)


def resolve_model_path(kind: str = "h3", *, env_var: str | None = None) -> Path:
    """Resolve model weights or checkpoint path by logical kind or explicit `env_var`.

    Supported kinds:
      - `h3_nvfp4` (`H3_NVFP4_PATH`, single-file universal NVFP4 checkpoint — top priority)
      - `realita_nvfp4_file` / `realita_nvfp4_path` (`REALITA_NVFP4_PATH`, single-file universal NVFP4 — top priority)
      - `h3` / `h3_model` (`H3_MODEL_DIR`, shared VAE + Qwen3-VL)
      - `h3_upscaler` / `upscaler` (`H3_UPSCALER_PATH`)
      - `realita_qwen_nvfp4` (`REALITA_QWEN_NVFP4_DIR`, optional pre-quantized Qwen3-VL PP4/TP4)
      - `h3_lora` / `adapter` (`H3_LORA_PATH`, optional export-only / legacy fallback)
      - `h3_int8c` / `dit_base` (`H3_INT8C_DIR`, optional export-only / legacy fallback)
      - `realita` / `realita_model` (`REALITA_MODEL_DIR`, optional export-only / legacy BF16 fallback)
      - `realita_nvfp4` / `realita_nvfp4_dir` (`REALITA_NVFP4_DIR`, legacy 6-file TP4 shard dir fallback)
    """
    if env_var:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            return _resolve_rel_or_abs(raw)

    key = kind.strip().lower()
    if key not in _MODEL_ENV_SPECS:
        valid = ", ".join(sorted(_MODEL_ENV_SPECS))
        raise ValueError(f"Unknown model kind {kind!r}. Expected one of: {valid}")

    env_keys, rel_default = _MODEL_ENV_SPECS[key]
    for ek in env_keys:
        raw = os.environ.get(ek, "").strip()
        if raw:
            return _resolve_rel_or_abs(raw)
    return (resolve_repo_root() / rel_default).resolve()


def resolve_h3_nvfp4_path(explicit: str | Path | None = None) -> Path:
    """Resolve universal single-file H3 NVFP4-RHT16 checkpoint (`H3_NVFP4_PATH`, top priority).

    Priority:
      1. `explicit` argument (`.safetensors` file or dir containing `rh_h3_infinite_exp4c_g080_nvfp4.safetensors`)
      2. `H3_NVFP4_PATH` environment variable
      3. `<repo>/models/rh_h3_infinite_exp4c_g080_nvfp4.safetensors`
    """
    if explicit is not None and str(explicit).strip():
        return _resolve_single_fp4_candidate(explicit, DEFAULT_H3_NVFP4_FILENAME)
    raw = os.environ.get("H3_NVFP4_PATH", "").strip()
    if raw:
        return _resolve_single_fp4_candidate(raw, DEFAULT_H3_NVFP4_FILENAME)
    return (resolve_repo_root() / "models" / DEFAULT_H3_NVFP4_FILENAME).resolve()


def resolve_realita_nvfp4_path(explicit: str | Path | None = None) -> Path:
    """Resolve universal single-file SenseNova-Realita NVFP4-RHT16 checkpoint (`REALITA_NVFP4_PATH`, top priority).

    Priority:
      1. `explicit` argument (`.safetensors` file or dir containing `sensenova_realita_v1_nvfp4.safetensors`)
      2. `REALITA_NVFP4_PATH` environment variable
      3. `<repo>/models/sensenova_realita_v1_nvfp4.safetensors` (if present)
      4. `<REALITA_NVFP4_DIR>/sensenova_realita_v1_nvfp4.safetensors` (if present inside legacy dir)
      5. Default `<repo>/models/sensenova_realita_v1_nvfp4.safetensors`
    """
    if explicit is not None and str(explicit).strip():
        return _resolve_single_fp4_candidate(explicit, DEFAULT_REALITA_NVFP4_FILENAME)
    raw = os.environ.get("REALITA_NVFP4_PATH", "").strip()
    if raw:
        return _resolve_single_fp4_candidate(raw, DEFAULT_REALITA_NVFP4_FILENAME)
    default_file = (resolve_repo_root() / "models" / DEFAULT_REALITA_NVFP4_FILENAME).resolve()
    if default_file.is_file():
        return default_file
    legacy_raw = os.environ.get("REALITA_NVFP4_DIR", "").strip()
    if legacy_raw:
        cand = _resolve_single_fp4_candidate(legacy_raw, DEFAULT_REALITA_NVFP4_FILENAME)
        if cand.is_file():
            return cand
    return default_file


def resolve_realita_qwen_nvfp4_dir(explicit: str | Path | None = None) -> Path | None:
    """Resolve optional pre-quantized Realita Qwen3-VL NVFP4 PP4/TP4 directory (`REALITA_QWEN_NVFP4_DIR`).

    Returns `Path` when explicitly configured or auto-discovered inside an existing `REALITA_NVFP4_DIR`;
    otherwise returns `None` so callers cleanly fall back to `H3_MODEL_DIR/text_encoder`.
    """
    if explicit is not None and str(explicit).strip():
        return _resolve_rel_or_abs(explicit)
    raw = os.environ.get("REALITA_QWEN_NVFP4_DIR", "").strip()
    if raw:
        return _resolve_rel_or_abs(raw)
    legacy_raw = os.environ.get("REALITA_NVFP4_DIR", "").strip()
    if legacy_raw:
        lp = _resolve_rel_or_abs(legacy_raw)
        for sub in ("qwen3vl_50l_nvfp4_pp4", "qwen3vl_50l_nvfp4_tp4"):
            cand = lp / sub
            if cand.is_dir():
                return cand
    return None


def resolve_model_root() -> Path:
    """Resolve MiniMax-H3 shared base weights directory (`H3_MODEL_DIR`: VAE + Qwen3-VL)."""
    return resolve_model_path("h3")


def resolve_adapter_dir() -> Path:
    """Resolve optional/export-only H3 release LoRA checkpoint directory (`H3_LORA_PATH`, legacy fallback)."""
    return resolve_model_path("h3_lora")


def resolve_upscaler_path() -> Path:
    """Resolve LBH-2D spatial upscaler checkpoint (`H3_UPSCALER_PATH`)."""
    return resolve_model_path("h3_upscaler")


def resolve_realita_model_dir() -> Path:
    """Resolve optional/export-only SenseNova-Realita BF16 directory (`REALITA_MODEL_DIR`, legacy fallback)."""
    return resolve_model_path("realita")


def resolve_realita_nvfp4_dir() -> Path:
    """Resolve legacy 6-file TP4 SenseNova-Realita NVFP4 directory (`REALITA_NVFP4_DIR`, legacy fallback)."""
    return resolve_model_path("realita_nvfp4")


def resolve_deco_attention_dir() -> Path:
    """Resolve vendored Apache-2.0 NVIDIA `deco_attention` CuTe-DSL directory."""
    env = os.environ.get("DECO_ATTENTION_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (resolve_repo_root() / "third_party" / "deco_attention").resolve()


def resolve_assets_root() -> Path:
    """Resolve host assets root (`H3_ASSETS_ROOT` -> `<repo>/examples/assets`)."""
    env = os.environ.get("H3_ASSETS_ROOT", "").strip()
    if env:
        return _resolve_rel_or_abs(env)
    ex = resolve_repo_root() / "examples" / "assets"
    return ex if ex.exists() else (resolve_repo_root() / "assets")


def resolve_output_dir() -> Path:
    """Resolve default runtime output directory (`H3_OUTPUT_DIR` -> `<repo>/outputs`)."""
    for key in ("H3_OUTPUT_DIR", "H3_OUTPUTS_ROOT"):
        env = os.environ.get(key, "").strip()
        if env:
            return _resolve_rel_or_abs(env)
    return (resolve_repo_root() / "outputs").resolve()


def resolve_cache_dir() -> Path:
    """Resolve persistent JIT / prefix cache directory."""
    for key in ("H3_CACHE_DIR", "REALITA_CACHE_DIR"):
        env = os.environ.get(key, "").strip()
        if env:
            base = Path(env).expanduser().resolve()
            base.mkdir(parents=True, exist_ok=True)
            return base
    base = (Path.home() / ".cache" / "rh_h3_infinite").resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def configure_persistent_jit_cache() -> dict[str, str]:
    """Pin `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `CUDA_CACHE_PATH` for zero recompile."""
    root = resolve_cache_dir()
    dirs = {
        "TORCHINDUCTOR_CACHE_DIR": root / "inductor",
        "TRITON_CACHE_DIR": root / "triton",
        "CUDA_CACHE_PATH": root / "cuda_nv",
    }
    applied: dict[str, str] = {}
    for key, d in dirs.items():
        if not os.environ.get(key):
            d.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(d)
        applied[key] = os.environ[key]
    return applied


def ensure_runtime_paths() -> None:
    """Register self-contained repo roots (`repo`, `kernels`, `third_party`) on `sys.path`."""
    root = resolve_repo_root()
    deco_parent = resolve_deco_attention_dir().parent
    h3_core_dit = root / "rh_infinite" / "h3_infinite" / "core" / "dit"
    for p in (root, root / "kernels", deco_parent, root / "third_party", h3_core_dit):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)


__all__ = [
    "CONFIGS_DIR",
    "DEFAULT_H3_NVFP4_FILENAME",
    "DEFAULT_REALITA_NVFP4_FILENAME",
    "KERNELS_DIR",
    "REPO_ROOT",
    "SKILLS_DIR",
    "THIRD_PARTY_DIR",
    "configure_persistent_jit_cache",
    "ensure_runtime_paths",
    "resolve_adapter_dir",
    "resolve_assets_root",
    "resolve_cache_dir",
    "resolve_deco_attention_dir",
    "resolve_h3_nvfp4_path",
    "resolve_kernel_build_dir",
    "resolve_kernel_lib",
    "resolve_model_path",
    "resolve_model_root",
    "resolve_output_dir",
    "resolve_realita_model_dir",
    "resolve_realita_nvfp4_dir",
    "resolve_realita_nvfp4_path",
    "resolve_realita_qwen_nvfp4_dir",
    "resolve_upscaler_path",
]
