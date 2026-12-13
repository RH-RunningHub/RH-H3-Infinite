"""Quantized TP gather + shared LoRA A + native INT8 GEMM runtime (`h3_chain_runtime.py`)."""

from __future__ import annotations

import ctypes
import os
import types

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib

from .h3_native_lora_int8c import Kernels
from .h3_workflow_hot import HotStack, HotWorkflowResident
from .h3_workflow_lora import WorkflowInt8CAdapter
from .resident_dit import SIGNATURES


class ChainGemm:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(str(resolve_kernel_lib("libh3_chain_gemm.so")))
        self.fn = self.lib.h3_chain_gemm
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]

    def __call__(self, q, w, xs, ws, out, stream) -> None:
        status = self.fn(
            q.data_ptr(),
            w.data_ptr(),
            xs.data_ptr(),
            ws.data_ptr(),
            out.data_ptr(),
            q.shape[0],
            w.shape[0],
            q.shape[1],
            out.stride(0),
            int(out.dtype == torch.float32),
            stream,
        )
        if status:
            raise RuntimeError(f"Chain GEMM CUDA {status}")


class ChainResident(HotWorkflowResident):
    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.optimized = False
        self.chain_backend = "native"
        self.chain = ChainGemm()
        self.quant = Kernels()
        self.input_work = {}

    def _op(self, block, original, r, name, *args) -> None:
        kind = SIGNATURES.get((args[4], args[5], int(args[6]) if len(args) > 6 else 0)) if name == "gemm_bf16" else None
        if not self.optimized or kind is None:
            return super()._op(block, original, r, name, *args)
        x, out = args[0], args[2]
        d = r["device"]
        stream = r["compute"].cuda_stream
        with torch.cuda.device(d), torch.cuda.stream(r["compute"]):
            if x is r["full_norm"]:
                q, xs = r["full_q"], r["full_qs"]
            else:
                m, k = x.shape
                tag = (d, m, k)
                if tag not in self.input_work:
                    self.input_work[tag] = (
                        torch.empty(m, k, device=d, dtype=torch.int8),
                        torch.empty(m, device=d, dtype=torch.float32),
                    )
                q, xs = self.input_work[tag]
                self.quant.rotate(x, q, xs, stream)
            r["_input_quant"] = (q, xs)
            w = self.store["q", block.current_layer, d, kind]
            ws = self.store["s", block.current_layer, d, kind]
            if self.chain_backend == "native":
                self.chain(q, w, xs, ws, out, stream)
            elif self.chain_backend == "reference_int_mm":
                from .h3_int8_convrot_c import get_ext

                get_ext().dequant(torch._int_mm(q, w.t()), xs, ws, out)
            else:
                raise ValueError(self.chain_backend)


class ChainStack(HotStack):
    def end_request(self) -> None:
        if self.block is not None and hasattr(self.block, "int8_pipeline"):
            self.block.int8_pipeline.close()
        super().end_request()

    def _build(self, *args) -> None:
        super()._build(*args)
        block = self.block
        legacy = block.gather
        dit = self.dit
        for r in block.ranks:
            d = r["device"]
            m = r["m"]
            rows = r["rows"]
            with torch.cuda.device(d):
                r["full_q"] = r["full_norm"].view(torch.int8).reshape(-1)[: m * 5376].view(m, 5376)
                r["full_qs"] = torch.empty(m, device=d, dtype=torch.float32)
                r["local_q"] = torch.empty(rows, 5376, device=d, dtype=torch.int8)
                r["local_qs"] = torch.empty(rows, device=d, dtype=torch.float32)
                r["norm_q_ready"] = torch.cuda.Event()

        def gather(this, producer, done):
            if not dit.optimized:
                return legacy(producer, done)
            for r in this.ranks:
                with torch.cuda.device(r["device"]):
                    dit.quant.rotate(r["local_norm"], r["local_q"], r["local_qs"], r["compute"].cuda_stream)
                    r["norm_q_ready"].record(r["compute"])
            for d, r in enumerate(this.ranks):
                with torch.cuda.device(d):
                    for peer in this.peers(d):
                        src = this.ranks[peer]
                        r["copy"].wait_event(src["norm_q_ready"])
                        lo, hi = src["offset"], src["offset"] + src["rows"]
                        this.native.copy(r["full_q"][lo:hi], src["local_q"], r["copy"])
                        this.native.copy(r["full_qs"][lo:hi], src["local_qs"], r["copy"])
                    r[done].record(r["copy"])
                    r["compute"].wait_event(r[done])

        block.gather = types.MethodType(gather, block)
        tile_rows = int(os.environ.get("H3_INT8_PIPELINE_ROWS", "0"))
        if tile_rows:
            from .h3_int8_pipeline import Int8Pipeline

            Int8Pipeline(block, dit, dit.chain_adapter, tile_rows)


class ChainAdapter(WorkflowInt8CAdapter):
    def __init__(self, *a, shared_a=None, **kw) -> None:
        super().__init__(*a, **kw)
        self.shared_a = shared_a if shared_a is not None else {}
        self.fused_parts = {}
        self.sharing_checks = 0

    def factors(self, key: str, device: int, rows=None):
        tag = (key, int(device), None if rows is None else tuple(rows))
        if tag not in self.devices:
            (a, sa, k), (b, sb, rank) = self.prepared[key]
            canonical = key
            if ".attn.to_" in key and key.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v"):
                canonical = key.rsplit(".", 1)[0] + ".qkv_A"
            atag = (canonical, int(device))
            if atag in self.shared_a:
                old_a, old_s, ga, gs = self.shared_a[atag]
                assert torch.equal(a, old_a) and torch.equal(sa, old_s), (self.name, key, "A differs")
                self.sharing_checks += 1
            else:
                ga, gs = a.to(device), sa.to(device)
                self.shared_a[atag] = (a, sa, ga, gs)
            if rows is not None:
                ids = torch.tensor(rows, dtype=torch.long)
                b = b[ids]
                sb = sb[ids]
            self.devices[tag] = (ga, gs, b.contiguous().to(device), sb.contiguous().to(device), self.alpha / self.rank, k)
        return self.devices[tag]

    def mount_native(self, dit) -> None:
        super().mount_native(dit)
        dit.chain_adapter = self
        for tag, parts in self.native_parts.items():
            if tag[-1] != "wqkv":
                self.fused_parts[tag] = parts
                continue
            fs = [f for key, f in parts]
            a, sa = fs[0][:2]
            assert all(f[0].data_ptr() == a.data_ptr() and f[1].data_ptr() == sa.data_ptr() and f[4:] == fs[0][4:] for f in fs)
            with torch.cuda.device(tag[1]):
                f = (a, sa, torch.cat([f[2] for f in fs]), torch.cat([f[3] for f in fs]), *fs[0][4:])
            self.fused_parts[tag] = [("|".join(key for key, _ in parts), f)]
        n_gpus = int(getattr(dit, "n_gpus", 8))
        for d in range(n_gpus):
            torch.cuda.synchronize(d)

    def op(self, block, original, r, name, *args) -> None:
        if not self.dit.optimized:
            return super().op(block, original, r, name, *args)
        self.original_op(block, original, r, name, *args)
        if not self.strength or name != "gemm_bf16":
            return
        kind = SIGNATURES.get((args[4], args[5], int(args[6]) if len(args) > 6 else 0))
        if kind is None:
            return
        with torch.cuda.device(r["device"]), torch.cuda.stream(r["compute"]):
            x, out = args[0], args[2]
            q, xs = r["_input_quant"]
            work, stream = self.workspace(x)
            for key, f in self.fused_parts[block.current_layer, r["device"], kind]:
                a, sa, b, sb, scale, k = f
                assert q.shape == (x.shape[0], a.shape[1]) and k == x.shape[1]
                m = x.shape[0]
                z = work["z"][:m]
                zq = work["zq"][:m]
                zs = work["zs"][:m]
                self.kernels.multiply(q, a, xs, sa, z, stream)
                self.kernels.rotate(z, zq, zs, stream)
                self.kernels.multiply(zq, b, zs, sb, out, stream, 0, scale * self.strength, True)
                self.calls += 1
                self.target_calls.update(key.split("|"))

    def report(self) -> dict:
        r = super().report()
        r.update(shared_a_checks=self.sharing_checks, qkv_a_shared=True, base_input_reused_when_optimized=True)
        return r
