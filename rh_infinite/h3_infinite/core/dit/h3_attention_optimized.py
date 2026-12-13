"""Native dense-attention kernel variant selector (`h3_attention_optimized.py`)."""

from __future__ import annotations

import ctypes
import os

from rh_infinite.common.kernel_loader import resolve_kernel_lib

VARIANTS = ("preg128", "768_rescale", "768_packed", "768_barrier", "768_fused", "768_q160", "768_q192")


def configure_attention(runner, variant: str | None = None):
    variant = variant or os.environ.get("H3_ATTENTION_VARIANT", "preg128")
    if variant not in VARIANTS:
        raise ValueError("Unknown native attention variant: " + variant)
    if not hasattr(runner, "attention_libraries"):
        runner.attention_libraries = {}
    if variant not in runner.attention_libraries:
        lib = ctypes.CDLL(str(resolve_kernel_lib(f"libh3_attention_{variant}.so")))
        fn = lib.h3_attention_v2_partial
        fn.argtypes = runner.native.functions["h3_attention_v2_partial"].argtypes
        fn.restype = ctypes.c_int
        runner.attention_libraries[variant] = (lib, fn)
    runner.native.functions["h3_attention_v2_partial"] = runner.attention_libraries[variant][1]
    runner.attention_variant = variant
    return runner
