"""Zero-dependency shared library resolver for Blackwell SM120 kernels (`kernels/_lib_resolver.py`).

Strictly isolated from `rh_infinite` so `kernels/` remains an acyclic leaf package.
Resolution precedence:
  1. Explicit `env_var` (file path or directory containing `lib_name`)
  2. `RH_KERNEL_BUILD_DIR` or `H3_KERNEL_BUILD_DIR` environment variable
  3. `<repo_root>/build/<lib_name>` (located via upward `pyproject.toml` search)
  4. `<cwd>/build/<lib_name>`
  5. Developer override inside `kernels/<subdir>/<lib_name>`
"""

from __future__ import annotations

import os
from pathlib import Path

_KERNEL_SUBDIRS = ("nvfp4_linear", "qwen_tp", "h3_native", "realita_sm120", "cpu_deflicker")


def resolve_repo_root(start: Path | None = None) -> Path:
    """Locate repository root via `RH_REPO_ROOT`/`H3_REPO_ROOT` or upward `pyproject.toml` search."""
    for key in ("RH_REPO_ROOT", "H3_REPO_ROOT"):
        env = os.environ.get(key, "").strip()
        if env:
            return Path(env).expanduser().resolve()

    cur = (Path(start).resolve() if start is not None else Path(__file__).resolve().parent)
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / "pyproject.toml").is_file():
            return cand
    return Path(__file__).resolve().parent.parent


def resolve_kernel_build_dir() -> Path:
    """Resolve the compiled kernel output directory (`<repo_root>/build` by default)."""
    for key in ("RH_KERNEL_BUILD_DIR", "H3_KERNEL_BUILD_DIR"):
        env = os.environ.get(key, "").strip()
        if env:
            return Path(env).expanduser().resolve()
    return resolve_repo_root() / "build"


def resolve_kernel_so(lib_name: str, env_var: str | None = None) -> Path:
    """Resolve a compiled CUDA/C++ `.so` shared library without importing `rh_infinite`."""
    if env_var:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            p = Path(raw).expanduser().resolve()
            if p.is_file():
                return p
            cand = p / lib_name
            if cand.is_file():
                return cand

    repo_root = resolve_repo_root()
    build_dir = resolve_kernel_build_dir()
    candidates = [
        build_dir / lib_name,
        repo_root / "build" / lib_name,
        Path.cwd() / "build" / lib_name,
    ]
    kernels_dir = Path(__file__).resolve().parent
    for sub in _KERNEL_SUBDIRS:
        candidates.append(kernels_dir / sub / lib_name)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Missing compiled SM120 kernel library '{lib_name}' in '{build_dir}'.\n"
        f"Build all SM120 kernels once with:\n"
        f"  bash {repo_root / 'kernels' / 'build.sh'} --all"
    )
