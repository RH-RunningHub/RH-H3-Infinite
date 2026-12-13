"""Native fixed-geometry decoder postprocessing bindings (`h3_decode_post.py`)."""

from __future__ import annotations

import ctypes

import torch

from rh_infinite.common.kernel_loader import resolve_kernel_lib


class DecodePost:
    def __init__(self, height: int = 768, width: int = 1344) -> None:
        assert (height, width) in [(768, 1344), (480, 832)]
        self.height = height
        self.width = width
        self.tiles = 12 if height == 480 else 28
        suffix = "_480" if height == 480 else ""
        self.lib = ctypes.CDLL(str(resolve_kernel_lib(f"libh3_decode_post{suffix}.so")))
        p = ctypes.c_void_p
        i = ctypes.c_int
        self.lib.h3_decode_stitch.argtypes = [p, p, p]
        self.lib.h3_decode_temporal_rgb.argtypes = [p, p, p, i, i, p]
        self.lib.h3_decode_temporal_rgb8.argtypes = [p, p, p, p, i, i, p]
        self.lib.h3_decode_temporal_rgb8.restype = i
        self.lib.h3_decode_stitch.restype = self.lib.h3_decode_temporal_rgb.restype = i

    def stitch(self, tiles: torch.Tensor, out: torch.Tensor, stream) -> None:
        assert tiles.shape == (self.tiles, 3, 28, 256, 256) and tiles.dtype == torch.bfloat16 and tiles.is_contiguous()
        assert out.shape == (3, 28, self.height, self.width) and out.dtype == torch.bfloat16 and out.is_contiguous()
        assert tiles.device == out.device == stream.device
        status = self.lib.h3_decode_stitch(tiles.data_ptr(), out.data_ptr(), stream.cuda_stream)
        if status:
            raise RuntimeError(f"Decoder stitch CUDA error {status}")

    def temporal_rgb(self, clip, tail, out, first, last, stream) -> None:
        assert clip.shape == (3, 28, self.height, self.width) and clip.dtype == torch.bfloat16 and clip.is_contiguous()
        assert out.shape == (3, 22 if last else 17, self.height, self.width) and out.dtype == torch.float32 and out.is_contiguous()
        assert clip.device == out.device == stream.device
        if not first:
            assert tail.shape == (3, 5, self.height, self.width) and tail.dtype == torch.bfloat16 and tail.is_contiguous() and tail.device == clip.device
        status = self.lib.h3_decode_temporal_rgb(
            clip.data_ptr(),
            tail.data_ptr() if tail is not None else 0,
            out.data_ptr(),
            int(first),
            int(last),
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"Decoder temporal RGB CUDA error {status}")

    def temporal_rgb8(self, clip, tail, out, invalid, first, last, stream) -> None:
        assert clip.shape == (3, 28, self.height, self.width) and clip.dtype == torch.bfloat16 and clip.is_contiguous()
        assert out.shape == (22 if last else 17, self.height, self.width, 3) and out.dtype == torch.uint8 and out.is_contiguous()
        assert invalid.numel() == 1 and invalid.dtype == torch.int32 and invalid.device == clip.device
        assert clip.device == out.device == stream.device
        if not first:
            assert tail.shape == (3, 5, self.height, self.width) and tail.dtype == torch.bfloat16 and tail.is_contiguous() and tail.device == clip.device
        status = self.lib.h3_decode_temporal_rgb8(
            clip.data_ptr(),
            tail.data_ptr() if tail is not None else 0,
            out.data_ptr(),
            invalid.data_ptr(),
            int(first),
            int(last),
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"Decoder temporal RGB8 CUDA error {status}")
