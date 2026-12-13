"""Native VAE I/O & fused RoPE decoder bindings (`h3_decode_io.py`)."""

from __future__ import annotations

import ctypes

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn

from rh_infinite.common.kernel_loader import resolve_kernel_lib


class DecodeIO:
    def __init__(self, height: int = 768, width: int = 1344) -> None:
        assert (height, width) in [(768, 1344), (480, 832)]
        suffix = "_480" if height == 480 else ""
        self.lib = ctypes.CDLL(str(resolve_kernel_lib(f"libh3_decode_io{suffix}.so")))
        specs = {"normalize": "ppppiii", "normalize_float": "ppppiii", "extract": "ppiii", "rope": "ppppppi"}
        for name, spec in specs.items():
            f = getattr(self.lib, "h3_decode_" + name)
            f.argtypes = [ctypes.c_void_p if c == "p" else ctypes.c_int for c in spec] + [ctypes.c_void_p]
            f.restype = ctypes.c_int

    def call(self, name: str, *args, stream=None) -> None:
        if stream is None:
            stream = torch.cuda.current_stream()
        values = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        code = getattr(self.lib, "h3_decode_" + name)(*values, stream.cuda_stream)
        if code:
            raise RuntimeError(f"{name}: CUDA {code}")


class CachedRope(torch.nn.Module):
    def __init__(self, original) -> None:
        super().__init__()
        self.original = original
        self.values = None

    def forward(self, position_ids):
        if self.values is None:
            self.values = tuple(x.to(torch.bfloat16) for x in self.original(position_ids))
        return self.values


class FusedRopeProcessor:
    def __init__(self, io: DecodeIO) -> None:
        self.io = io

    def __call__(self, attn, hidden_states, rotary_emb=None):
        q = attn.to_q(hidden_states).unflatten(2, (32, 64))
        k = attn.to_k(hidden_states).unflatten(2, (32, 64))
        v = attn.to_v(hidden_states).unflatten(2, (32, 64))
        q = attn.norm_q(q.float()).to(q.dtype)
        k = attn.norm_k(k.float()).to(k.dtype)
        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        self.io.call("rope", q, k, rotary_emb[0], rotary_emb[1], oq, ok, q.shape[1])
        result = dispatch_attention_fn(oq, ok, v, attn_mask=None, backend=None, parallel_config=None)
        return attn.to_out[0](result.flatten(2, 3))


def fuse_decoder(decoder) -> None:
    io = DecodeIO()
    decoder.rope = CachedRope(decoder.rope)
    for block in decoder.transformer_blocks:
        block.attn.set_processor(FusedRopeProcessor(io))
