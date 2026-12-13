"""Native CUDA W8A8 ConvRot256 LoRA kernels & adapter (`h3_native_lora_int8c.py`)."""

from __future__ import annotations

import ctypes

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib

from .h3_int8_convrot import regular_hadamard_cpu
from .h3_mounted_lora import Adapter
from .resident_dit import SIGNATURES


class Kernels:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(str(resolve_kernel_lib("libh3_lora_int8c.so")))
        p, i = ctypes.c_void_p, ctypes.c_int
        self.rot = self.lib.h3_lora_rot_quant
        self.rot.restype = i
        self.rot.argtypes = [p, p, p, i, i, i, i, p]
        self.gemm = self.lib.h3_lora_gemm
        self.gemm.restype = i
        self.gemm.argtypes = [p, p, p, p, p, i, i, i, i, i, ctypes.c_float, i, i, p]

    def rotate(self, x, q, s, stream) -> None:
        m, k = x.shape
        err = self.rot(x.data_ptr(), q.data_ptr(), s.data_ptr(), m, k, q.shape[1], x.stride(0), stream)
        if err:
            raise RuntimeError(f"Native INT8c rotation failed: CUDA {err}")

    def multiply(self, x, w, xs, ws, out, stream, offset=0, alpha=1.0, add=False) -> None:
        err = self.gemm(
            x.data_ptr(),
            w.data_ptr(),
            xs.data_ptr(),
            ws.data_ptr(),
            out.data_ptr(),
            x.shape[0],
            w.shape[0],
            w.shape[1],
            out.stride(0),
            offset,
            alpha,
            int(add),
            int(out.dtype == torch.float32),
            stream,
        )
        if err:
            raise RuntimeError(f"Native INT8c GEMM failed: CUDA {err}")


class NativeInt8CAdapter(Adapter):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.kernels = Kernels()
        self.prepared = {}
        self.workspaces = {}
        self.weight_errors = []
        h = regular_hadamard_cpu(256)
        for key, (a, b) in self.pairs.items():
            assert a.shape[0] == b.shape[1] == 128
            self.prepared[key] = (self.quantize(a, h), self.quantize(b, h))
        self.pairs.clear()
        self.rank = 128

    def quantize(self, w: torch.Tensor, h: torch.Tensor):
        n, k = w.shape
        pad = (k + 255) // 256 * 256
        if pad != k:
            w = torch.nn.functional.pad(w, (0, pad - k))
        rotated = (w.reshape(-1, 256) @ h.T).reshape(n, pad)
        scale = rotated.abs().amax(1) / 127.0
        q = (rotated / scale[:, None].clamp_min(1e-12)).round().clamp(-127, 127).to(torch.int8)
        self.weight_errors.append(float((q.float() * scale[:, None] - rotated).norm() / rotated.norm().clamp_min(1e-30)))
        return q.contiguous(), scale.contiguous(), k

    def factors(self, key: str, device: int, rows=None):
        tag = (key, int(device), None if rows is None else tuple(rows))
        if tag not in self.devices:
            (a, sa, k), (b, sb, r) = self.prepared[key]
            if rows is not None:
                ids = torch.tensor(rows, dtype=torch.long)
                b = b[ids]
                sb = sb[ids]
            self.devices[tag] = (
                a.to(device),
                sa.to(device),
                b.contiguous().to(device),
                sb.contiguous().to(device),
                self.alpha / self.rank,
                k,
            )
        return self.devices[tag]

    def workspace(self, x: torch.Tensor):
        m, k = x.shape
        stream = torch.cuda.current_stream(x.device)
        tag = (x.device.index, stream.cuda_stream)
        old = self.workspaces.get(tag)
        if old is None or old["m"] < m or old["k"] < k:
            mm = max(m, old["m"] if old else 0)
            kk = max((k + 255) // 256 * 256, old["k"] if old else 0)
            self.workspaces[tag] = dict(
                m=mm,
                k=kk,
                xq=torch.empty(mm, kk, device=x.device, dtype=torch.int8),
                xs=torch.empty(mm, device=x.device, dtype=torch.float32),
                z=torch.empty(mm, 128, device=x.device, dtype=torch.bfloat16),
                zq=torch.empty(mm, 256, device=x.device, dtype=torch.int8),
                zs=torch.empty(mm, device=x.device, dtype=torch.float32),
            )
        return self.workspaces[tag], stream.cuda_stream

    def apply(self, key: str, x: torch.Tensor, out: torch.Tensor, f, offset: int = 0) -> None:
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and out.is_contiguous()
        x = x.view(-1, x.shape[-1])
        out = out.view(-1, out.shape[-1])
        m, k = x.shape
        a, sa, b, sb, scale, expected = f
        assert k == expected
        work, stream = self.workspace(x)
        q = work["xq"].view(-1)[: m * a.shape[1]].view(m, a.shape[1])
        xs = work["xs"][:m]
        z = work["z"][:m]
        zq = work["zq"][:m]
        zs = work["zs"][:m]
        self.kernels.rotate(x, q, xs, stream)
        self.kernels.multiply(q, a, xs, sa, z, stream)
        self.kernels.rotate(z, zq, zs, stream)
        self.kernels.multiply(zq, b, zs, sb, out, stream, offset, scale * self.strength, True)
        self.calls += 1
        self.target_calls.add(key)

    def hook(self, key: str, factors):
        def apply(module, args, out):
            if self.strength:
                with torch.cuda.device(out.device):
                    self.apply(key, args[0], out, factors)
            return out

        return apply

    def mount_native(self, dit) -> None:
        pairs = self.pairs
        self.pairs = {k: None for k in self.prepared}
        try:
            super().mount_native(dit)
        finally:
            self.pairs = pairs
        n_gpus = int(getattr(dit, "n_gpus", 8))
        for d in range(n_gpus):
            torch.cuda.synchronize(d)

    def op(self, block, original, r, name, *args) -> None:
        self.original_op(block, original, r, name, *args)
        if not self.strength or name != "gemm_bf16":
            return
        kind = SIGNATURES.get((args[4], args[5], int(args[6]) if len(args) > 6 else 0))
        if kind is None:
            return
        with torch.cuda.device(r["device"]), torch.cuda.stream(r["compute"]):
            offset = 0
            for key, f in self.native_parts[block.current_layer, r["device"], kind]:
                self.apply(key, args[0], args[2], f, offset)
                offset += f[2].shape[0]

    def report(self) -> dict:
        return dict(
            name=self.name,
            sha256=self.sha,
            metadata=self.metadata,
            targets=312,
            used_targets=len(self.target_calls),
            calls=self.calls,
            effective_scales=[self.alpha / self.rank],
            strength=self.strength,
            weight_relative_l2=dict(
                min=min(self.weight_errors),
                max=max(self.weight_errors),
                mean=sum(self.weight_errors) / len(self.weight_errors),
            ),
            weight_bytes=sum(
                v[0].numel() + v[1].numel() * 4 + v[2].numel() + v[3].numel() * 4 for v in self.devices.values()
            ),
            workspaces=len(self.workspaces),
        )

    def close(self) -> None:
        super().close()
        self.workspaces.clear()
        self.prepared.clear()
