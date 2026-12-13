"""Ctypes binding for `libh3_attention.so` (`cuda_binding.py`)."""

from __future__ import annotations

import ctypes as C

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib


class Attention:
    def __init__(self) -> None:
        self.lib = C.CDLL(str(resolve_kernel_lib("libh3_attention.so")))
        pointer, integer = C.c_void_p, C.c_int
        self.lib.h3_cuda_error.argtypes = [integer]
        self.lib.h3_cuda_error.restype = C.c_char_p
        self.lib.h3_attention_init.argtypes = [pointer] * 3 + [integer] * 2 + [pointer]
        self.lib.h3_attention_update.argtypes = [pointer] * 6 + [integer] * 5 + [C.c_float, pointer]
        self.lib.h3_attention_finalize.argtypes = [pointer] * 3 + [integer] * 2 + [pointer]
        self.lib.h3_enable_peer.argtypes = [integer]
        self.lib.h3_copy_peer_async.argtypes = [pointer, integer, pointer, integer, C.c_size_t, pointer]
        self.lib.h3_attention_kernel_info.argtypes = [C.POINTER(integer), C.POINTER(integer)]

    def check(self, status: int) -> None:
        if status:
            raise RuntimeError(self.lib.h3_cuda_error(status).decode())

    @staticmethod
    def stream(stream=None):
        return (stream or torch.cuda.current_stream()).cuda_stream

    def state(self, query: torch.Tensor, stream=None):
        assert query.dtype == torch.bfloat16 and query.is_contiguous() and query.shape[-1] == 128
        heads, queries, _ = query.shape
        maximum = torch.empty((heads, queries), device=query.device, dtype=torch.float32)
        denominator = torch.empty_like(maximum)
        accumulator = torch.empty(query.shape, device=query.device, dtype=torch.float32)
        state = maximum, denominator, accumulator
        self.check(self.lib.h3_attention_init(*(x.data_ptr() for x in state), heads, queries, self.stream(stream)))
        return state

    def update(self, query, key, value, state, offset: int = 0, count=None, stream=None) -> None:
        heads, queries, _ = query.shape
        keys = key.shape[1]
        count = keys - offset if count is None else count
        self.check(
            self.lib.h3_attention_update(
                query.data_ptr(),
                key.data_ptr(),
                value.data_ptr(),
                *(x.data_ptr() for x in state),
                heads,
                queries,
                keys,
                offset,
                count,
                128**-0.5,
                self.stream(stream),
            )
        )

    def finish(self, query, state, stream=None):
        result = torch.empty_like(query)
        self.check(
            self.lib.h3_attention_finalize(
                state[1].data_ptr(),
                state[2].data_ptr(),
                result.data_ptr(),
                query.shape[0],
                query.shape[1],
                self.stream(stream),
            )
        )
        return result

    def copy_peer(self, destination, source, stream) -> None:
        self.check(
            self.lib.h3_copy_peer_async(
                destination.data_ptr(),
                destination.device.index,
                source.data_ptr(),
                source.device.index,
                source.numel() * source.element_size(),
                self.stream(stream),
            )
        )

    def kernel_info(self) -> dict[str, int]:
        registers, shared = C.c_int(), C.c_int()
        self.check(self.lib.h3_attention_kernel_info(C.byref(registers), C.byref(shared)))
        return dict(registers_per_thread=registers.value, shared_bytes_per_CTA=shared.value)
