"""Geometry-parameterized decoder I/O + post bindings (`libh3_decode_geom.so`)."""

from __future__ import annotations

import ctypes

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib

from .h3_decode_io import DecodeIO


def _ptr(x):
    return x.data_ptr() if isinstance(x, torch.Tensor) else x


class GeomIO(DecodeIO):
    """normalize/normalize_float/rope are size-generic in `libh3_decode_io.so`; only `extract` is geometry-bound."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__(768, 1344)
        self.lib_geom = ctypes.CDLL(str(resolve_kernel_lib("libh3_decode_geom.so")))
        p, i = ctypes.c_void_p, ctypes.c_int
        self.lib_geom.h3_decode_extract.argtypes = [p, p, i, i, i, i, i, p]
        self.lib_geom.h3_decode_extract.restype = i
        self.LH, self.LW = height // 16, width // 16

    def call(self, name: str, *args, stream=None) -> None:
        if name != "extract":
            return super().call(name, *args, stream=stream)
        if stream is None:
            stream = torch.cuda.current_stream()
        x, y, t, h, w = args
        code = self.lib_geom.h3_decode_extract(_ptr(x), _ptr(y), t, h, w, self.LH, self.LW, stream.cuda_stream)
        if code:
            raise RuntimeError(f"extract: CUDA {code}")


class GeomPost:
    def __init__(self, height: int, width: int, ys, xs) -> None:
        self.height, self.width = height, width
        self.ys, self.xs = list(ys), list(xs)
        self.tiles = len(self.ys) * len(self.xs)
        self.lib = ctypes.CDLL(str(resolve_kernel_lib("libh3_decode_geom.so")))
        p, i = ctypes.c_void_p, ctypes.c_int
        self.lib.h3_decode_stitch.argtypes = [p, p, i, i, i, i, p, p, p]
        self.lib.h3_decode_temporal_rgb8.argtypes = [p, p, p, p, i, i, i, i, p]
        self.lib.h3_decode_stitch.restype = self.lib.h3_decode_temporal_rgb8.restype = i
        self._origins = {}

    def _origin(self, device: int):
        if device not in self._origins:
            with torch.cuda.device(device):
                self._origins[device] = (
                    torch.tensor(self.ys, dtype=torch.int32, device=device),
                    torch.tensor(self.xs, dtype=torch.int32, device=device),
                )
        return self._origins[device]

    def stitch(self, tiles: torch.Tensor, out: torch.Tensor, stream) -> None:
        assert tiles.shape == (self.tiles, 3, 28, 256, 256) and tiles.dtype == torch.bfloat16 and tiles.is_contiguous()
        assert out.shape == (3, 28, self.height, self.width) and out.dtype == torch.bfloat16 and out.is_contiguous()
        assert tiles.device == out.device == stream.device
        ys, xs = self._origin(tiles.device.index)
        status = self.lib.h3_decode_stitch(
            tiles.data_ptr(),
            out.data_ptr(),
            self.height,
            self.width,
            len(self.ys),
            len(self.xs),
            ys.data_ptr(),
            xs.data_ptr(),
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"Decoder stitch CUDA error {status}")

    def temporal_rgb8(self, clip, tail, out, invalid, first, last, stream) -> None:
        assert clip.shape == (3, 28, self.height, self.width) and clip.dtype == torch.bfloat16 and clip.is_contiguous()
        assert out.shape == (22 if last else 17, self.height, self.width, 3) and out.dtype == torch.uint8
        assert invalid.numel() == 1 and invalid.dtype == torch.int32 and invalid.device == clip.device
        assert clip.device == out.device == stream.device
        if not first:
            assert tail.shape == (3, 5, self.height, self.width) and tail.dtype == torch.bfloat16 and tail.device == clip.device
        status = self.lib.h3_decode_temporal_rgb8(
            clip.data_ptr(),
            tail.data_ptr() if tail is not None else 0,
            out.data_ptr(),
            invalid.data_ptr(),
            int(first),
            int(last),
            self.height,
            self.width,
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"Decoder temporal RGB CUDA error {status}")
