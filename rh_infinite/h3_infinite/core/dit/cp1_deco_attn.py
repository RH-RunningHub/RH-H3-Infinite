"""4-GPU TP4xCP1 (cp_size=1) Single-Pass Blackwell DeCo-FP8 Attention hook (`cp1_deco_attn.py`).

Zero cross-CP ring communication: each GPU in the 4-GPU PCIe-switch TP4 group holds the full
sequence `m = S` for its 14 local attention heads (`56 / 4 = 14`) and writes directly into
`r["packed_attention"]` (`[m, 1792]` = `[1, m, 14, 128]` NHD layout).
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import torch

from rh_infinite.common.kernel_loader import resolve_deco_attention_dir


def import_deco_attention():
    """Import vendored Apache-2.0 `third_party/deco_attention` via `resolve_deco_attention_dir()`."""
    deco_parent = str(resolve_deco_attention_dir().parent)
    if deco_parent not in sys.path:
        sys.path.insert(0, deco_parent)
    if "tensorrt_llm" not in sys.modules:
        m_root = types.ModuleType("tensorrt_llm")
        m_log = types.ModuleType("tensorrt_llm.logger")
        m_log.logger = logging.getLogger("deco_attention")
        sys.modules["tensorrt_llm"] = m_root
        sys.modules["tensorrt_llm.logger"] = m_log
    import deco_attention

    return deco_attention


class CP1DeCoAttention:
    """Drop-in 4-GPU TP4xCP1 (`cp_size=1`) DeCo-FP8 attention hook for `DistributedBlock`."""

    def __init__(
        self,
        block: Any,
        token_tags: torch.Tensor,
        *,
        use_cuda_graphs: bool = True,
    ) -> None:
        assert len(block.ranks) == 4 and block.row_projection, "CP1DeCoAttention requires 4-GPU TP4xCP1 row_projection"
        from kernels.cp2_deco_fp8.pack_triton import hnd_to_nhd_qkv

        self._hnd_to_nhd_qkv = hnd_to_nhd_qkv
        self.deco = import_deco_attention()
        block.synchronize()
        self.block = block
        self.original = block.attention_stage
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.active = True

        self.S = int(block.tokens)
        self.m = int(block.ranks[0]["m"])
        self.H = int(block.ranks[0]["q"].shape[0])
        assert self.m == self.S and self.H == 14

        self.bufs: list[dict[str, Any]] = []
        tags_cpu = token_tags[: self.m].detach().cpu().to(torch.int32).contiguous()
        for d in range(4):
            r = block.ranks[d]
            with torch.cuda.device(d):
                ws_sz = self.deco.workspace_size(batch=1, seq_len=self.m, heads=self.H, device=d, pv="fp8")
                b: dict[str, Any] = {
                    "q_nhd": torch.empty((1, self.m, self.H, 128), dtype=torch.bfloat16, device=d),
                    "k_nhd": torch.empty((1, self.m, self.H, 128), dtype=torch.bfloat16, device=d),
                    "v_nhd": torch.empty((1, self.m, self.H, 128), dtype=torch.bfloat16, device=d),
                    "ws": torch.empty(ws_sz, dtype=torch.uint8, device=d),
                    "rows": self.deco.sample_rows(self.m, device=d, token_tags=tags_cpu.to(device=d)),
                    "o_view": r["packed_attention"].view(1, self.m, self.H, 128),
                    "graph": None,
                }
                b["q_nhd"].zero_()
                b["k_nhd"].zero_()
                b["v_nhd"].zero_()
                # Sequential warmup per GPU before optional graph capture
                with torch.cuda.stream(r["compute"]):
                    self._exec_rank(r, b)
                torch.cuda.synchronize(d)

                if self.use_cuda_graphs:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=r["compute"]):
                        self._exec_rank(r, b)
                    torch.cuda.synchronize(d)
                    b["graph"] = g
                self.bufs.append(b)

        block.attention_stage = self.run

    def _exec_rank(self, r: dict[str, Any], b: dict[str, Any]) -> None:
        self._hnd_to_nhd_qkv(r["q"], r["k"], r["v"], b["q_nhd"], b["k_nhd"], b["v_nhd"])
        ops = self.deco.prepare(b["q_nhd"], b["k_nhd"], b["v_nhd"], b["ws"], pv="fp8", rows=b["rows"])
        self.deco.attention(ops, b["o_view"])

    def run(self) -> None:
        if not self.active:
            return self.original()
        for d, r in enumerate(self.block.ranks):
            b = self.bufs[d]
            with torch.cuda.device(d):
                cs = r["compute"]
                with torch.cuda.stream(cs):
                    if b["graph"] is not None:
                        b["graph"].replay()
                    else:
                        self._exec_rank(r, b)
                r["proj_ready"].record(cs)

    def close(self) -> None:
        self.block.synchronize()
        self.block.attention_stage = self.original
        self.bufs.clear()


__all__ = ["CP1DeCoAttention", "import_deco_attention"]
