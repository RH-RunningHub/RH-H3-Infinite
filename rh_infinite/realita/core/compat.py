"""In-memory compatibility shims, optional dependency guards, and path resolvers for SenseNova-Realita SM120."""
from __future__ import annotations

import importlib
import importlib.machinery
import math
import os
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def _resolve_repo_root() -> Path:
    try:
        from rh_infinite.common.env_loader import resolve_repo_root

        return resolve_repo_root()
    except Exception:
        pass
    for env_key in ("RH_REPO_ROOT", "H3_REPO_ROOT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return cur.parents[3]


def resolve_realita_model_dir() -> Path:
    """Resolve SenseNova-Realita BF16 base weights directory via `REALITA_MODEL_DIR`."""
    try:
        from rh_infinite.common.kernel_loader import resolve_realita_model_dir as _common_dir

        return _common_dir()
    except Exception:
        pass
    raw = os.environ.get("REALITA_MODEL_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (_resolve_repo_root() / "models" / "SenseNova-Realita").resolve()


DEFAULT_REALITA_NVFP4_FILENAME: str = "sensenova_realita_v1_nvfp4.safetensors"


def resolve_realita_nvfp4_path(explicit: str | Path | None = None) -> Path:
    """Resolve universal single-file SenseNova-Realita NVFP4-RHT16 checkpoint (`REALITA_NVFP4_PATH`, top priority)."""
    try:
        from rh_infinite.common.kernel_loader import resolve_realita_nvfp4_path as _common_fp4

        return _common_fp4(explicit)
    except Exception:
        pass
    if explicit is not None and str(explicit).strip():
        p = Path(explicit).expanduser().resolve()
        if p.is_dir() and (p / DEFAULT_REALITA_NVFP4_FILENAME).is_file():
            return (p / DEFAULT_REALITA_NVFP4_FILENAME).resolve()
        return p
    raw = os.environ.get("REALITA_NVFP4_PATH", "").strip()
    if raw:
        p = Path(raw).expanduser()
        p = p.resolve() if p.is_absolute() else (_resolve_repo_root() / p).resolve()
        if p.is_dir() and (p / DEFAULT_REALITA_NVFP4_FILENAME).is_file():
            return (p / DEFAULT_REALITA_NVFP4_FILENAME).resolve()
        return p
    default_file = (_resolve_repo_root() / "models" / DEFAULT_REALITA_NVFP4_FILENAME).resolve()
    if default_file.is_file():
        return default_file
    legacy_dir = resolve_realita_nvfp4_dir()
    if (legacy_dir / DEFAULT_REALITA_NVFP4_FILENAME).is_file():
        return (legacy_dir / DEFAULT_REALITA_NVFP4_FILENAME).resolve()
    return default_file


def resolve_realita_qwen_nvfp4_dir(explicit: str | Path | None = None) -> Path | None:
    """Resolve optional pre-quantized Realita Qwen3-VL NVFP4/FP8 directory (`REALITA_QWEN_NVFP4_DIR`)."""
    try:
        from rh_infinite.common.kernel_loader import resolve_realita_qwen_nvfp4_dir as _common_qwen

        res = _common_qwen(explicit)
        if res is not None:
            return res
    except Exception:
        pass
    if explicit is not None and str(explicit).strip():
        p = Path(explicit).expanduser()
        return p.resolve() if p.is_absolute() else (_resolve_repo_root() / p).resolve()
    raw = os.environ.get("REALITA_QWEN_NVFP4_DIR", "").strip()
    if raw:
        p = Path(raw).expanduser()
        return p.resolve() if p.is_absolute() else (_resolve_repo_root() / p).resolve()
    legacy_raw = os.environ.get("REALITA_NVFP4_DIR", "").strip()
    if legacy_raw:
        lp = Path(legacy_raw).expanduser()
        lp = lp.resolve() if lp.is_absolute() else (_resolve_repo_root() / lp).resolve()
        for sub in ("qwen3vl_50l_nvfp4_pp4", "qwen3vl_50l_nvfp4_tp4", "qwen3vl_50l_fp8"):
            cand = lp / sub
            if cand.is_dir():
                return cand
    return None


def resolve_realita_nvfp4_dir() -> Path:
    """Resolve legacy pre-quantized SM120 NVFP4-RHT16 checkpoint directory via `REALITA_NVFP4_DIR`."""
    try:
        from rh_infinite.common.kernel_loader import resolve_realita_nvfp4_dir as _common_nvfp4

        return _common_nvfp4()
    except Exception:
        pass
    raw = os.environ.get("REALITA_NVFP4_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (_resolve_repo_root() / "models" / "SenseNova-Realita-NVFP4").resolve()


def resolve_h3_model_dir() -> Path:
    """Resolve MiniMax-H3 base weights directory (shared VAE / Qwen3-VL tokenizer & processor)."""
    try:
        from rh_infinite.common.kernel_loader import resolve_model_root

        return resolve_model_root()
    except Exception:
        pass
    for env_key in ("H3_MODEL_DIR", "H3_MODEL_ROOT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    return (_resolve_repo_root() / "models" / "MiniMax-H3").resolve()


def resolve_realita_cache_dir() -> Path:
    """Resolve persistent cache directory for Realita AdaLN tables & JIT caches."""
    raw = os.environ.get("REALITA_CACHE_DIR", "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        from rh_infinite.common.kernel_loader import resolve_cache_dir

        base = resolve_cache_dir() / "realita"
        base.mkdir(parents=True, exist_ok=True)
        return base
    except Exception:
        pass
    base = Path.home() / ".cache" / "rh_h3_infinite" / "realita"
    base.mkdir(parents=True, exist_ok=True)
    return base


def resolve_realita_transformer_dir(prefer_nvfp4: bool = True) -> Path:
    """Resolve active Realita transformer source (prefers single-file `REALITA_NVFP4_PATH`, then legacy dir, then BF16)."""
    if prefer_nvfp4:
        fp4_file = resolve_realita_nvfp4_path()
        if fp4_file.is_file():
            return fp4_file
        nvfp4_dir = resolve_realita_nvfp4_dir()
        single_in_dir = nvfp4_dir / DEFAULT_REALITA_NVFP4_FILENAME
        if single_in_dir.is_file():
            return single_in_dir
        if (nvfp4_dir / "nvfp4_manifest.json").is_file() or (nvfp4_dir / "config.json").is_file():
            return nvfp4_dir
    model_dir = resolve_realita_model_dir()
    tr_sub = model_dir / "transformer_realita"
    if tr_sub.is_dir():
        return tr_sub
    if (model_dir / "config.json").is_file():
        return model_dir
    if prefer_nvfp4 and os.environ.get("REALITA_NVFP4_PATH", "").strip():
        return resolve_realita_nvfp4_path()
    return model_dir


def resolve_deco_dir() -> Path:
    """Resolve vendored `third_party/deco_attention` via `rh_infinite.common.kernel_loader`."""
    try:
        from rh_infinite.common.kernel_loader import resolve_deco_attention_dir

        return resolve_deco_attention_dir()
    except Exception:
        pass
    raw = os.environ.get("DECO_ATTENTION_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (_resolve_repo_root() / "third_party" / "deco_attention").resolve()


def require_sensenova_realita(submodule: str | None = None) -> Any:
    """Cleanly import optional upstream Apache-2.0 `sensenova_realita` package.

    Users can install it via `pip install -e ".[realita]"` or point `REALITA_PACKAGE_DIR`
    to a local checkout of SenseNova-Realita.
    """
    pkg_dir = os.environ.get("REALITA_PACKAGE_DIR", "").strip()
    if pkg_dir:
        p = str(Path(pkg_dir).expanduser().resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    target = f"sensenova_realita.{submodule}" if submodule else "sensenova_realita"
    try:
        return importlib.import_module(target)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency 'sensenova_realita' (required for '{target}') is not installed.\n"
            'Install SenseNova-Realita support with:\n  pip install -e ".[realita]"\n'
            "Or set REALITA_PACKAGE_DIR to your local SenseNova-Realita checkout."
        ) from exc


def install_torchaudio_shim() -> None:
    """Provide an in-memory `torchaudio.functional.resample` shim backed by SciPy when torchaudio is absent."""
    if "torchaudio" in sys.modules:
        return
    try:
        import torchaudio  # noqa: F401

        return
    except ImportError:
        pass
    import numpy as np
    import torch
    from scipy.signal import resample_poly

    def resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
        if orig_freq == new_freq:
            return waveform
        g = math.gcd(int(orig_freq), int(new_freq))
        up, down = int(new_freq) // g, int(orig_freq) // g
        arr = waveform.detach().cpu().float().numpy()
        out = resample_poly(arr, up, down, axis=-1)
        return torch.from_numpy(np.ascontiguousarray(out)).to(device=waveform.device, dtype=waveform.dtype)

    ta = types.ModuleType("torchaudio")
    ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
    taf = types.ModuleType("torchaudio.functional")
    taf.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)
    taf.resample = resample  # type: ignore[attr-defined]
    ta.functional = taf  # type: ignore[attr-defined]
    sys.modules["torchaudio"] = ta
    sys.modules["torchaudio.functional"] = taf


def install_sdpa_shim() -> None:
    """Bind PyTorch SDPA as a fallback for upstream `sensenova_realita.models.transformer.FA3`."""
    import torch.nn.functional as F

    tr_mod = require_sensenova_realita("models.transformer")

    class _SDPAShim:
        @staticmethod
        def flash_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return out.transpose(1, 2).contiguous()

    tr_mod.FA3 = _SDPAShim()
    tr_mod._FA3_IMPORT_ERROR = None
