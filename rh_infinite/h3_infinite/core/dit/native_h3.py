"""Native CUDA operator & P2P bindings (`native_h3.py`). All `.so` loads route through `resolve_kernel_lib`."""

from __future__ import annotations

import ctypes

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib


class Native:
    def __init__(self, *, n_gpus: int | None = None) -> None:
        self.reference_gemm = False
        self.reference_library = None
        self.reference_function = None
        self.reference_fused = False
        self.reference_bf16_output = False
        if n_gpus is None:
            cnt = torch.cuda.device_count() if torch.cuda.is_available() else 8
            self.n_gpus = 4 if cnt == 4 else min(8, max(1, cnt))
        else:
            self.n_gpus = int(n_gpus)

        self.libraries = [
            ctypes.CDLL(str(resolve_kernel_lib(name)))
            for name in ("libh3_attention_v2h.so", "libh3_gemm_bk32.so", "libh3_fused_ops.so", "libh3_attention.so")
        ]
        specs = {
            "h3_gemm_bf16": ("pppiiii", 1),
            "h3_silu_cast": ("ppi", 2),
            "h3_bias_cast": ("pppii", 2),
            "h3_norm_mod": ("pppppiiif", 2),
            "h3_qkv_pack": ("ppppppppiif", 2),
            "h3_unpack_heads": ("ppii", 2),
            "h3_swiglu": ("ppii", 2),
            "h3_reduce_residual4": ("ppppppiiii", 2),
            "h3_channel_gather4": ("ppii", 2),
            "h3_local_residual": ("pppppiii", 2),
            "h3_attention_v2_partial": ("pppppiiif", 0),
            "h3_attention_v2_merge": ("pppppii", 0),
        }
        types = {"p": ctypes.c_void_p, "i": ctypes.c_int, "f": ctypes.c_float}
        self.functions = {}
        for name, (spec, library) in specs.items():
            fn = getattr(self.libraries[library], name)
            fn.argtypes = [types[t] for t in spec] + [ctypes.c_void_p]
            fn.restype = ctypes.c_int
            self.functions[name] = fn
        self.peer = self.libraries[3].h3_copy_peer_async
        self.peer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
        self.peer.restype = ctypes.c_int
        for d in range(self.n_gpus):
            with torch.cuda.device(d):
                for peer in range(self.n_gpus):
                    if peer != d:
                        self.check(self.libraries[3].h3_enable_peer(peer))

    @staticmethod
    def check(status: int) -> None:
        if status:
            raise RuntimeError(f"CUDA status {status}")

    def launch(self, name: str, *args, stream) -> None:
        if name == "gemm_bf16" and self.reference_gemm and self.reference_bf16_output and args[-1] == 1:
            with torch.cuda.stream(stream):
                args[2].copy_(torch.nn.functional.linear(args[0], args[1]).float())
            return
        if self.reference_fused and name not in ("gemm_bf16", "attention_v2_partial", "attention_v2_merge"):
            self.fused_reference(name, args, stream)
            return
        values = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        function = self.functions["h3_" + name]
        if name == "gemm_bf16" and self.reference_gemm:
            if self.reference_function is None:
                self.reference_library = ctypes.CDLL(str(resolve_kernel_lib("libh3_gemm_reference.so")))
                self.reference_function = self.reference_library.test_only_gemm_reference
                self.reference_function.argtypes = function.argtypes
                self.reference_function.restype = ctypes.c_int
            function = self.reference_function
        self.check(function(*values, stream.cuda_stream))

    @staticmethod
    def fused_reference(name: str, args, stream) -> None:
        with torch.cuda.stream(stream):
            if name == "silu_cast":
                x, y, _ = args
                y.copy_(torch.nn.functional.silu(x).to(torch.bfloat16))
            elif name == "bias_cast":
                x, b, y, _, _ = args
                y.copy_((x + b.float()).to(torch.bfloat16))
            elif name == "norm_mod":
                x, w, table, indices, y, rows, hidden, kind, eps = args
                table = table.view(-1, 6, hidden)
                y.copy_(torch.nn.functional.rms_norm(x, (hidden,), w, eps) * (1 + table[indices, kind + 1]) + table[indices, kind])
            elif name == "qkv_pack":
                x, qw, kw, cos, sin, q, k, v, tokens, heads, eps = args
                x = x.view(tokens, 3, heads, 128)
                for source, target, weight in [(0, q, qw), (1, k, kw)]:
                    value = torch.nn.functional.rms_norm(x[:, source], (128,), weight, eps)
                    first = value[..., :96]
                    rotated = torch.cat([-first[..., 48:], first[..., :48]], dim=-1)
                    value = torch.cat([first * cos[:, None] + rotated * sin[:, None], value[..., 96:]], dim=-1)
                    target.copy_(value.permute(1, 0, 2))
                v.copy_(x[:, 2].permute(1, 0, 2))
            elif name == "unpack_heads":
                x, y, tokens, heads = args
                y.copy_(x.permute(1, 0, 2).reshape(tokens, heads * 128))
            elif name == "channel_gather4":
                x, y, rows, channels = args
                y.copy_(x.permute(1, 0, 2).reshape(rows, 4 * channels))
            elif name == "local_residual":
                x, residual, table, indices, y, rows, hidden, gate = args
                y.copy_(residual + table.view(-1, 6, hidden)[indices, gate] * x.to(torch.bfloat16))
            elif name == "swiglu":
                x, y, rows, channels = args
                y.copy_(x[:, :channels] * torch.nn.functional.silu(x[:, channels:]))
            elif name == "reduce_residual4":
                own, scratch, residual, table, indices, y, rows, hidden, local, gate = args
                total = own.clone()
                for source in range(4):
                    if source != local:
                        total.add_(scratch[source])
                y.copy_(residual + table.view(-1, 6, hidden)[indices, gate] * total.to(torch.bfloat16))
            else:
                raise ValueError(name)

    def copy(self, dest: torch.Tensor, source: torch.Tensor, stream) -> None:
        assert dest.is_contiguous() and source.is_contiguous() and dest.numel() == source.numel()
        assert dest.dtype == source.dtype
        self.check(
            self.peer(
                dest.data_ptr(),
                dest.device.index,
                source.data_ptr(),
                source.device.index,
                dest.numel() * dest.element_size(),
                stream.cuda_stream,
            )
        )
