"""Opt-in v6 native GEMM + attention selector (`h3_dit_optimized.py`)."""

from __future__ import annotations

import ctypes

from rh_infinite.common.kernel_loader import resolve_kernel_lib

from .h3_attention_optimized import configure_attention


def configure_v6(runner):
    if not runner.row_projection:
        raise ValueError("v6 validated only with row projection")
    specs = [
        ("libh3_gemm_64_128_64.so", "h3_gemm_bf16"),
        ("libh3_attention_preg128.so", "h3_attention_v2_partial"),
    ]
    runner.v6_libraries = []
    for filename, name in specs:
        lib = ctypes.CDLL(str(resolve_kernel_lib(filename)))
        fn = getattr(lib, name)
        fn.argtypes = runner.native.functions[name].argtypes
        fn.restype = ctypes.c_int
        runner.native.functions[name] = fn
        runner.v6_libraries.append(lib)
    runner.cyclic_peers = True
    configure_attention(runner)
    return runner
