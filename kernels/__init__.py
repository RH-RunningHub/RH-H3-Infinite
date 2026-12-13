"""Self-contained Blackwell SM120 CUDA, CuTe-DSL, and Triton Kernels for RH-H3-Infinite.

Acyclic leaf package: ZERO imports from `rh_infinite`.
Use `kernels._lib_resolver.resolve_kernel_so(lib_name)` to locate compiled `.so` binaries in `./build/`.
"""

from ._lib_resolver import resolve_kernel_build_dir, resolve_kernel_so, resolve_repo_root

__all__ = [
    "resolve_kernel_build_dir",
    "resolve_kernel_so",
    "resolve_repo_root",
]
