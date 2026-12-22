"""Hardware Optical Flow (RTX 5090 OFA) Zero-Drift Rational Frame Rate Up-Converter (`ofa_interp.py`).

Uses `libh3_ofa_interp.so` (calling NVIDIA driver `libnvidia-opticalflow.so.1` dedicated hardware OFA
engine + SM120 CUDA occlusion-aware bidirectional warp) to smoothly interpolate 24fps H3 live windows
to 30fps (or 48fps) asynchronously inside `EgressManager` with ZERO DiT/RTF impact and strictly
bounded (<1 frame) continuous rational A/V sync across arbitrary window sizes (`51f`, `68f`, `85f`, `102f`).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np

from ..kernel_loader import resolve_kernel_lib


def plan_rational_steps(
    prev_in_idx: int,
    out_k: int,
    n_new_frames: int,
    *,
    src_fps: int = 24,
    dst_fps: int = 30,
) -> tuple[list[tuple[int, list[float], bool]], int, int]:
    """Pure-math exact rational step planner (zero cumulative A/V drift across arbitrary chunk lengths!).

    Maps output frame index `k` to exact continuous input position `u = k * (src_fps / dst_fps)`.
    Returns `(per_frame_ops, next_prev_in_idx, next_out_k)` where each op is
    `(local_frame_idx, list_of_interp_alphas_in_0_1, emit_exact_cur_frame)`.
    """
    g = math.gcd(int(src_fps), int(dst_fps))
    num_s = int(src_fps) // g  # 4 for 24->30
    den_s = int(dst_fps) // g  # 5 for 24->30
    ops: list[tuple[int, list[float], bool]] = []

    p_idx = int(prev_in_idx)
    ok = int(out_k)

    for local_i in range(int(n_new_frames)):
        cur_idx = p_idx + 1
        if p_idx < 0:
            # First frame of stream (cur_idx == 0): emit exact frame 0
            ops.append((local_i, [], True))
            p_idx = 0
            ok = 1
            continue

        alphas: list[float] = []
        emit_exact = False
        lo = den_s * p_idx
        hi = den_s * cur_idx
        while True:
            pos = num_s * ok
            if pos > hi:
                break
            if pos == hi:
                emit_exact = True
                ok += 1
                break
            alphas.append((pos - lo) / float(den_s))
            ok += 1
        ops.append((local_i, alphas, emit_exact))
        p_idx = cur_idx

    return ops, p_idx, ok


class HardwareOFAInterpolator:
    """Stateful RTX 5090 Hardware OFA arbitrary-`t` 24fps -> 30fps/48fps streaming interpolator."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        src_fps: int = 24,
        dst_fps: int = 30,
        gpu_index: int = 2,
        pref_grid: int = 2,
        perf_level: int = 1,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.src_fps = int(src_fps)
        self.dst_fps = int(dst_fps)
        self.gpu_index = int(gpu_index)
        self.pref_grid = int(pref_grid)
        self.perf_level = int(perf_level)

        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self._prev_in_idx: int = -1
        self._out_k: int = 0
        self._prev_frame: np.ndarray | None = None
        self._prev_uploaded: bool = False
        self._need_hint_reset: bool = True
        self._scene_cut: bool = False
        self._active_grid: int = 0
        self._init_native()

    def _init_native(self) -> None:
        if self.dst_fps <= self.src_fps:
            return
        so_path = resolve_kernel_lib("libh3_ofa_interp.so")
        if not so_path.is_file():
            raise FileNotFoundError(f"libh3_ofa_interp.so not found at {so_path}")
        lib = ctypes.CDLL(str(so_path))
        lib.h3_ofa_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.h3_ofa_create.restype = ctypes.c_void_p
        lib.h3_ofa_get_grid.argtypes = [ctypes.c_void_p]
        lib.h3_ofa_get_grid.restype = ctypes.c_int
        lib.h3_ofa_interp_pair.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
        ]
        lib.h3_ofa_interp_pair.restype = ctypes.c_int
        lib.h3_ofa_destroy.argtypes = [ctypes.c_void_p]

        handle = lib.h3_ofa_create(self.gpu_index, self.width, self.height, self.pref_grid, self.perf_level)
        if not handle:
            raise RuntimeError(f"h3_ofa_create failed on GPU:{self.gpu_index} ({self.width}x{self.height})")
        self._lib = lib
        self._handle = int(handle)
        self._active_grid = int(lib.h3_ofa_get_grid(self._handle))

    @property
    def active(self) -> bool:
        return self._handle is not None and self._lib is not None

    @property
    def grid_size(self) -> int:
        return self._active_grid

    def reset(self) -> None:
        self._prev_in_idx = -1
        self._out_k = 0
        self._prev_frame = None
        self._prev_uploaded = False
        self._need_hint_reset = True
        self._scene_cut = False

    def mark_cut(self) -> None:
        """Mark a scene/host cut without resetting rational A/V timeline (prevents cross-host morph & drift)."""
        self._scene_cut = True
        self._need_hint_reset = True

    def close(self) -> None:
        if self._handle is not None and self._lib is not None:
            try:
                self._lib.h3_ofa_destroy(ctypes.c_void_p(self._handle))
            except Exception:
                pass
        self._handle = None
        self._lib = None
        self.reset()

    def process_chunk(self, rgb_u8: Any, *, reset: bool = False) -> np.ndarray:
        """Interpolate a chunk `(N, H, W, 3)` uint8 from `src_fps` to `dst_fps` continuously across seams."""
        arr = np.asarray(rgb_u8, dtype=np.uint8)
        if not self.active or arr.ndim != 4 or len(arr) == 0:
            return arr
        if reset and self._prev_frame is not None:
            self.mark_cut()

        ops, next_prev, next_ok = plan_rational_steps(
            self._prev_in_idx,
            self._out_k,
            len(arr),
            src_fps=self.src_fps,
            dst_fps=self.dst_fps,
        )

        out_list: list[np.ndarray] = []
        lib = self._lib
        assert lib is not None and self._handle is not None
        h_ptr = ctypes.c_void_p(self._handle)

        for local_i, alphas, emit_exact in ops:
            cur_f = np.ascontiguousarray(arr[local_i])
            if self._prev_frame is None:
                # Stream start: cache frame 0 on GPU (slot1 -> cur_slot) and emit exact frame 0
                rc = lib.h3_ofa_interp_pair(h_ptr, 0, cur_f.ctypes.data, 1, 1, 0, None, 0)
                if rc != 0:
                    raise RuntimeError(f"h3_ofa_interp_pair init failed rc={rc}")
                self._prev_frame = cur_f
                self._prev_uploaded = True
                self._need_hint_reset = True
                self._scene_cut = False
                if emit_exact:
                    out_list.append(cur_f)
                continue

            if self._scene_cut:
                # Hard scene/host cut: do NOT morph previous host into new host; upload new frame and hold cleanly
                rc = lib.h3_ofa_interp_pair(h_ptr, 0, cur_f.ctypes.data, 1, 1, 0, None, 0)
                if rc != 0:
                    raise RuntimeError(f"h3_ofa_interp_pair cut failed rc={rc}")
                for _ in alphas:
                    out_list.append(cur_f)
                if emit_exact:
                    out_list.append(cur_f)
                self._prev_frame = cur_f
                self._prev_uploaded = True
                self._need_hint_reset = True
                self._scene_cut = False
                continue

            n_a = len(alphas)
            if n_a > 0:
                c_alphas = (ctypes.c_float * n_a)(*[float(a) for a in alphas])
                out_batch = np.empty((n_a, self.height, self.width, 3), dtype=np.uint8)
                rc = lib.h3_ofa_interp_pair(
                    h_ptr,
                    self._prev_frame.ctypes.data,
                    cur_f.ctypes.data,
                    1 if self._prev_uploaded else 0,
                    1 if self._need_hint_reset else 0,
                    n_a,
                    c_alphas,
                    out_batch.ctypes.data,
                )
                if rc != 0:
                    raise RuntimeError(f"h3_ofa_interp_pair failed rc={rc}")
                self._need_hint_reset = False
                for k in range(n_a):
                    out_list.append(out_batch[k])
            else:
                rc = lib.h3_ofa_interp_pair(
                    h_ptr,
                    self._prev_frame.ctypes.data,
                    cur_f.ctypes.data,
                    1 if self._prev_uploaded else 0,
                    0,
                    0,
                    None,
                    0,
                )
                if rc != 0:
                    raise RuntimeError(f"h3_ofa_interp_pair advance failed rc={rc}")

            self._prev_frame = cur_f
            self._prev_uploaded = True
            if emit_exact:
                out_list.append(cur_f)

        self._prev_in_idx = next_prev
        self._out_k = next_ok
        if not out_list:
            return np.empty((0, self.height, self.width, 3), dtype=np.uint8)
        return np.stack(out_list, axis=0)
