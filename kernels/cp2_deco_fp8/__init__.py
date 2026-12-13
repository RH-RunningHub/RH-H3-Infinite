"""CP2 Ring-Attention & Block-Sparse extension for NVIDIA DeCo-Attention sm120/fp8pv:
  - Decoupled global basis U^T + independent local V-pass + synced 6-float gmax Q/K encode
  - Dense (`attn_asym`) and Block-Sparse (`attn_asym_sparse`) kernels with dynamic (Sq, Skv, H, B, max_k)
  - Fused Triton LSE merge writing directly into ResidentDiT packed_attention [Sq, H, 128]
"""
from __future__ import annotations

import logging
import sys
import types

from kernels._lib_resolver import resolve_repo_root


def ensure_deco_importable():
    """Import vendored Apache-2.0 `third_party/deco_attention` (or installed `deco_attention`)."""
    repo_root = resolve_repo_root()
    third_party = str(repo_root / "third_party")
    if third_party not in sys.path:
        sys.path.insert(0, third_party)
    if "tensorrt_llm" not in sys.modules:
        m_root = types.ModuleType("tensorrt_llm")
        m_log = types.ModuleType("tensorrt_llm.logger")
        m_log.logger = logging.getLogger("deco_attention")
        sys.modules["tensorrt_llm"] = m_root
        sys.modules["tensorrt_llm.logger"] = m_log
    import deco_attention

    return deco_attention
