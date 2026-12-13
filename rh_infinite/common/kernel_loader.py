"""Unified Kernel, Model Path, DeCo-Attention, and Persistent JIT Cache Resolver (`rh_infinite/common/kernel_loader.py`).

Eliminates all hardcoded machine paths and external `sys.path` hacks across both engines
(`RH-H3 Infinite` and `SenseNova-Realita SM120`).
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

_MODEL_ENV_SPECS: dict[str, tuple[tuple[str, ...], str]] = {
    "h3": (("H3_MODEL_DIR", "H3_MODEL_ROOT"), "models/MiniMax-H3"),
    "h3_model": (("H3_MODEL_DIR", "H3_MODEL_ROOT"), "models/MiniMax-H3"),
    "h3_lora": (("H3_LORA_PATH", "H3_ADAPTER_DIR"), "checkpoints/release_v1"),
    "adapter": (("H3_LORA_PATH", "H3_ADAPTER_DIR"), "checkpoints/release_v1"),
    "h3_int8c": (("H3_INT8C_DIR", "H3_DIT_BASE_PATH"), "models/MiniMax-H3-INT8c"),
    "dit_base": (("H3_INT8C_DIR", "H3_DIT_BASE_PATH"), "models/MiniMax-H3-INT8c"),
    "h3_upscaler": (("H3_UPSCALER_PATH",), "models/lbh_upscaler_2d.safetensors"),
    "upscaler": (("H3_UPSCALER_PATH",), "models/lbh_upscaler_2d.safetensors"),
    "realita": (("REALITA_MODEL_DIR",), "models/SenseNova-Realita"),
    "realita_model": (("REALITA_MODEL_DIR",), "models/SenseNova-Realita"),
    "realita_nvfp4": (("REALITA_NVFP4_DIR",), "models/SenseNova-Realita-NVFP4"),
}


def resolve_kernel_lib(filename: str, env_var: str | None = None) -> Path:
    """Resolve a compiled SM120 CUDA/C++ shared library via `kernels._lib_resolver`."""
    return resolve_kernel_so(filename, env_var=env_var)


def resolve_model_path(kind: str = "h3", *, env_var: str | None = None) -> Path:
    """Resolve model weights or checkpoint path by logical kind or explicit `env_var`.

    Supported kinds:
      - `h3` / `h3_model` (`H3_MODEL_DIR`)
      - `h3_lora` / `adapter` (`H3_LORA_PATH`)
      - `h3_int8c` / `dit_base` (`H3_INT8C_DIR`)
      - `h3_upscaler` / `upscaler` (`H3_UPSCALER_PATH`)
      - `realita` / `realita_model` (`REALITA_MODEL_DIR`)
      - `realita_nvfp4` (`REALITA_NVFP4_DIR`)
    """
    if env_var:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()

    key = kind.strip().lower()
    if key not in _MODEL_ENV_SPECS:
        valid = ", ".join(sorted(_MODEL_ENV_SPECS))
        raise ValueError(f"Unknown model kind {kind!r}. Expected one of: {valid}")

    env_keys, rel_default = _MODEL_ENV_SPECS[key]
    for ek in env_keys:
        raw = os.environ.get(ek, "").strip()
        if raw:
            p = Path(raw).expanduser()
            return p.resolve() if p.is_absolute() else (resolve_repo_root() / p).resolve()
    return (resolve_repo_root() / rel_default).resolve()


def resolve_model_root() -> Path:
    """Resolve MiniMax-H3 base weights directory (`H3_MODEL_DIR`)."""
    return resolve_model_path("h3")


def resolve_adapter_dir() -> Path:
    """Resolve H3 release LoRA checkpoint path/directory (`H3_LORA_PATH`)."""
    return resolve_model_path("h3_lora")


def resolve_upscaler_path() -> Path:
    """Resolve LBH-2D spatial upscaler checkpoint (`H3_UPSCALER_PATH`)."""
    return resolve_model_path("h3_upscaler")


def resolve_realita_model_dir() -> Path:
    """Resolve SenseNova-Realita V1.0 weights directory (`REALITA_MODEL_DIR`)."""
    return resolve_model_path("realita")


def resolve_realita_nvfp4_dir() -> Path:
    """Resolve quantized SenseNova-Realita SM120 NVFP4 weights directory (`REALITA_NVFP4_DIR`)."""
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
        p = Path(env).expanduser()
        return p.resolve() if p.is_absolute() else (resolve_repo_root() / p).resolve()
    ex = resolve_repo_root() / "examples" / "assets"
    return ex if ex.exists() else (resolve_repo_root() / "assets")


def resolve_output_dir() -> Path:
    """Resolve default runtime output directory (`H3_OUTPUT_DIR` -> `<repo>/outputs`)."""
    for key in ("H3_OUTPUT_DIR", "H3_OUTPUTS_ROOT"):
        env = os.environ.get(key, "").strip()
        if env:
            p = Path(env).expanduser()
            return p.resolve() if p.is_absolute() else (resolve_repo_root() / p).resolve()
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
    "resolve_kernel_build_dir",
    "resolve_kernel_lib",
    "resolve_model_path",
    "resolve_model_root",
    "resolve_output_dir",
    "resolve_realita_model_dir",
    "resolve_realita_nvfp4_dir",
    "resolve_upscaler_path",
]
