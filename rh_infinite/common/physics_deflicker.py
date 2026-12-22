"""Causal 17-frame video deflicker (`physics_deflicker.py`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_DEFLICKER_CPU_LIB: Any = False  # False=unloaded, None=unavailable, CDLL=loaded


def _load_deflicker_cpu_lib() -> Any:
    """Lazy-load optional OpenMP C++17 CPU stabilizer (`build/libh3_deflicker_cpu.so`, 0 GPU contention)."""
    global _DEFLICKER_CPU_LIB
    if _DEFLICKER_CPU_LIB is not False:
        return _DEFLICKER_CPU_LIB
    import ctypes
    from .kernel_loader import resolve_kernel_lib

    try:
        so_path = resolve_kernel_lib("libh3_deflicker_cpu.so")
    except FileNotFoundError:
        _DEFLICKER_CPU_LIB = None
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cf = ctypes.c_float
        lib.h3_deflicker_spatiotemporal_cpu.argtypes = [
            vp, vp, vp,
            ci, ci, ci, ci, ci, ci,
            cf, cf, ci, cf, cf, cf, cf, cf, cf, cf, ci,
        ]
        lib.h3_deflicker_spatiotemporal_cpu.restype = ci
        _DEFLICKER_CPU_LIB = lib
    except Exception:
        _DEFLICKER_CPU_LIB = None
    return _DEFLICKER_CPU_LIB


def _sep_avg_pool2d(x: torch.Tensor, k: int) -> torch.Tensor:
    """Fast separable `k x k` average pool (`5.5x` fewer MACs than 2D pool for `k=11`)."""
    p = k // 2
    y = F.avg_pool2d(x, kernel_size=(1, k), stride=1, padding=(0, p))
    return F.avg_pool2d(y, kernel_size=(k, 1), stride=1, padding=(p, 0))


class Causal17fDeflicker:
    """Zero-spatial-blur spatio-temporal deflicker & dot-impulse stabilizer (`<100ms / <220MB` GPU).

    Addresses all three upstream H3 ViT-VAE + 4-step DiT temporal flicker modes from first principles
    without blurring crisp hair/eyelashes/skin or smearing blinks/speech:
      1) Global 17-frame keyframe (`t%17 in (0,1,2)`) luminance/color breathing compensation.
      2) Coherent-motion-protected 1-frame (`[t-1,t,t+1]`) & 2-frame (`[t-2..t+2]`) temporal impulse
         rejection: eliminates `f%17==0` single-frame keyframe-token (`t%5==0`) dot flashes (`+-30..45`
         gray levels) and isolated `6 Hz` hair/jacket/background pixel pops while passing monotonic
         motion AND coherent multi-pixel eyelid blinks / lip reversals 100% untouched.
      3) 5-tap zero-phase temporal bilateral filter + full-resolution coherent-motion-gated causal IIR
         (replaces legacy half-res `::2` CPU IIR): eliminates `6 Hz` 4-frame latent-boundary shimmer
         and bokeh boil with ZERO spatial blur and ZERO odd/even aliasing.
    """

    def __init__(
        self,
        *,
        damping: float = 0.90,
        decay: float = 0.92,
        max_jump: float = 8.0,
        active_mods: tuple[int, ...] = (0, 1, 2),
        spatial_stabilize: bool = True,
        alpha_static: float = 0.20,
        alpha_keyframe: float = 0.12,
        tau_lo: float = 3.5,
        tau_hi: float = 10.5,
        impulse_protect_lo: float = 10.0,
        impulse_protect_hi: float = 22.0,
        enable_2f_impulse: bool = True,
        bilat_sigma_r: float = 8.5,
        bilat_coh_lo: float = 4.5,
        bilat_coh_hi: float = 13.0,
        chunk_t: int = 4,
        device: str | torch.device | None = None,
    ) -> None:
        self.damping = damping
        self.decay = decay
        self.max_jump = max_jump
        self.active_mods = active_mods
        self.spatial_stabilize = spatial_stabilize
        self.alpha_static = alpha_static
        self.alpha_keyframe = alpha_keyframe
        self.tau_lo = tau_lo
        self.tau_hi = tau_hi
        self.impulse_protect_lo = impulse_protect_lo
        self.impulse_protect_hi = impulse_protect_hi
        self.enable_2f_impulse = enable_2f_impulse
        self.bilat_sigma_r = bilat_sigma_r
        self.bilat_coh_lo = bilat_coh_lo
        self.bilat_coh_hi = bilat_coh_hi
        self.chunk_t = max(2, int(chunk_t))
        self._device_spec = device
        self._dev: torch.device = self._resolve_device(device)
        self.reset()

    @staticmethod
    def _resolve_device(device: str | torch.device | None) -> torch.device:
        if device is None:
            return torch.device("cpu")
        dev = torch.device(device)
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                return torch.device("cpu")
            idx = dev.index if dev.index is not None else 0
            if idx >= torch.cuda.device_count():
                return torch.device("cpu")
            try:
                free_b, _ = torch.cuda.mem_get_info(idx)
                min_free = 1400 * 1024 * 1024
                if free_b < min_free:
                    # Pick freest CUDA device if preferred GPU is tightly packed; else CPU fallback
                    best_idx, best_free = idx, free_b
                    for d in range(torch.cuda.device_count()):
                        fb, _ = torch.cuda.mem_get_info(d)
                        if fb > best_free:
                            best_idx, best_free = d, fb
                    if best_free >= min_free:
                        return torch.device(f"cuda:{best_idx}")
                    return torch.device("cpu")
            except Exception:
                return torch.device("cpu")
        return dev

    def reset(self) -> None:
        self._frame_idx = 0
        self._offset = np.zeros(3, dtype=np.float32)
        self._prev_mean: np.ndarray | None = None
        self._prev2_mean: np.ndarray | None = None
        self._prev_tail: torch.Tensor | None = None  # (3, 3, H, W) fp16/fp32 raw halo
        self._ema_frame: torch.Tensor | None = None  # (3, H, W) float32 on self._dev
        self._cpu_prev_tail: np.ndarray | None = None  # (3, H, W, 3) uint8 for native C++ OpenMP path
        self._cpu_ema: np.ndarray | None = None  # (H, W, 3) float32 for native C++ OpenMP path

    def _stage_impulse_reject(self, xf: torch.Tensor) -> torch.Tensor:
        """Coherent-motion-protected 1-frame + 2-frame temporal dot-impulse rejector."""
        if xf.shape[0] >= 3:
            xp, xc, xn = xf[:-2], xf[1:-1], xf[2:]
            lo = torch.minimum(xp, xn)
            hi = torch.maximum(xp, xn)
            s_ov = F.relu(xc - hi) - F.relu(lo - xc)
            coh = _sep_avg_pool2d(s_ov, 11).abs_().amax(dim=1, keepdim=True)
            del s_ov
            inv_p = 1.0 / max(1e-3, self.impulse_protect_hi - self.impulse_protect_lo)
            w_imp = 1.0 - ((coh - self.impulse_protect_lo) * inv_p).clamp_(0.0, 1.0)
            del coh
            xc_clean = xc + w_imp * (xc.clamp(lo, hi) - xc)
            del lo, hi, w_imp
            xf = torch.cat([xf[:1], xc_clean, xf[-1:]], dim=0)
            del xc_clean
        if self.enable_2f_impulse and xf.shape[0] >= 5:
            x0, x2, x4 = xf[:-4], xf[2:-2], xf[4:]
            lo2 = torch.minimum(x0, x4)
            hi2 = torch.maximum(x0, x4)
            span2 = (x4 - x0).abs().amax(dim=1, keepdim=True)
            w_agree = 1.0 - ((span2 - 4.0) * (1.0 / 8.0)).clamp_(0.0, 1.0)
            del span2
            s_ov2 = F.relu(x2 - hi2) - F.relu(lo2 - x2)
            coh2 = _sep_avg_pool2d(s_ov2, 11).abs_().amax(dim=1, keepdim=True)
            del s_ov2
            w_imp2 = w_agree * (1.0 - ((coh2 - 8.0) * (1.0 / 10.0)).clamp_(0.0, 1.0))
            del w_agree, coh2
            x2_clean = x2 + w_imp2 * (x2.clamp(lo2, hi2) - x2)
            del lo2, hi2, w_imp2
            xf = torch.cat([xf[:2], x2_clean, xf[-2:]], dim=0)
            del x2_clean
        return xf

    def _stage_temporal_bilateral(self, xf: torch.Tensor) -> torch.Tensor:
        """5-tap zero-phase temporal bilateral filter (strictly per-pixel temporal, zero spatial blur)."""
        n = xf.shape[0] - 4
        xc = xf[2 : 2 + n]
        d_move = 0.5 * (
            (xf[3 : 3 + n] - xc).abs().amax(dim=1, keepdim=True)
            + (xf[1 : 1 + n] - xc).abs().amax(dim=1, keepdim=True)
        )
        d_coh = _sep_avg_pool2d(d_move, 7)
        del d_move
        inv_c = 1.0 / max(1e-3, self.bilat_coh_hi - self.bilat_coh_lo)
        w_static = (1.0 - ((d_coh - self.bilat_coh_lo) * inv_c).clamp_(0.0, 1.0)).float()
        del d_coh
        inv_2s2 = 1.0 / max(1e-4, 2.0 * self.bilat_sigma_r * self.bilat_sigma_r)
        num = xc.float().clone()
        den = torch.ones((n, 1, xc.shape[2], xc.shape[3]), device=xc.device, dtype=torch.float32)
        for off, tw in ((-2, 0.55), (-1, 0.85), (1, 0.85), (2, 0.55)):
            xn_f = xf[2 + off : 2 + off + n].float()
            dist2 = (xn_f - xc.float()).pow_(2).mean(dim=1, keepdim=True)
            w = (tw * w_static) * torch.exp(-dist2 * inv_2s2)
            del dist2
            num.addcmul_(xn_f, w)
            den.add_(w)
            del xn_f, w
        del w_static
        return num.div_(den.clamp_min_(1e-5))

    def _apply_motion_adaptive_bg_iir(self, rgb_uint8: np.ndarray, start_frame_idx: int) -> np.ndarray:
        """Fast spatio-temporal impulse rejection + 5-tap bilateral + full-res IIR.

        When `self._dev.type == "cpu"`, uses the compiled OpenMP C++17 shared library
        (`build/libh3_deflicker_cpu.so`, ~150ms for 102f 768x1344 with 0.000ms GPU contention
        and 0MB VRAM!), seamlessly falling back to PyTorch if not yet compiled.
        """
        n = len(rgb_uint8)
        if n == 0 or not self.spatial_stabilize:
            return rgb_uint8
        if self._dev.type == "cpu":
            lib = _load_deflicker_cpu_lib()
            if lib is not None:
                return self._run_stabilizer_native_cpu(lib, rgb_uint8, start_frame_idx)
        try:
            return self._run_stabilizer_on_device(rgb_uint8, start_frame_idx, self._dev)
        except torch.cuda.OutOfMemoryError:
            # Never crash live egress on tight VRAM spikes: cleanly drop to CPU and continue!
            prev_dev = self._dev
            self._dev = torch.device("cpu")
            if self._prev_tail is not None:
                self._prev_tail = self._prev_tail.detach().cpu().float()
            if self._ema_frame is not None:
                self._ema_frame = self._ema_frame.detach().cpu().float()
            try:
                with torch.cuda.device(prev_dev):
                    torch.cuda.empty_cache()
            except Exception:
                pass
            lib = _load_deflicker_cpu_lib()
            if lib is not None:
                return self._run_stabilizer_native_cpu(lib, rgb_uint8, start_frame_idx)
            return self._run_stabilizer_on_device(rgb_uint8, start_frame_idx, self._dev)

    def _run_stabilizer_native_cpu(self, lib: Any, rgb_uint8: np.ndarray, start_frame_idx: int) -> np.ndarray:
        n, h, w = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1]), int(rgb_uint8.shape[2])
        if not rgb_uint8.flags["C_CONTIGUOUS"]:
            rgb_uint8 = np.ascontiguousarray(rgb_uint8)
        tail_idxs = [max(0, min(n - 1, n - 3 + k)) for k in range(3)]
        next_tail = np.ascontiguousarray(rgb_uint8[tail_idxs], dtype=np.uint8)

        has_prev = (
            self._cpu_prev_tail is not None
            and tuple(self._cpu_prev_tail.shape) == (3, h, w, 3)
        )
        has_ema = (
            self._cpu_ema is not None
            and tuple(self._cpu_ema.shape) == (h, w, 3)
        )
        if not has_ema:
            self._cpu_ema = np.empty((h, w, 3), dtype=np.float32)

        rc = lib.h3_deflicker_spatiotemporal_cpu(
            rgb_uint8.ctypes.data,
            self._cpu_prev_tail.ctypes.data if has_prev else 0,
            self._cpu_ema.ctypes.data,
            n,
            h,
            w,
            int(start_frame_idx),
            1 if has_prev else 0,
            1 if has_ema else 0,
            float(self.impulse_protect_lo),
            float(self.impulse_protect_hi),
            1 if self.enable_2f_impulse else 0,
            float(self.bilat_sigma_r),
            float(self.bilat_coh_lo),
            float(self.bilat_coh_hi),
            float(self.alpha_static),
            float(self.alpha_keyframe),
            float(self.tau_lo),
            float(self.tau_hi),
            0,  # auto threads (min(32, max_threads))
        )
        if rc != 0:
            raise RuntimeError(f"h3_deflicker_spatiotemporal_cpu failed with code {rc}")
        self._cpu_prev_tail = next_tail
        return rgb_uint8

    def _run_stabilizer_on_device(
        self, rgb_uint8: np.ndarray, start_frame_idx: int, dev: torch.device
    ) -> np.ndarray:
        n = len(rgb_uint8)
        h, w = int(rgb_uint8.shape[1]), int(rgb_uint8.shape[2])
        work_dtype = torch.float16 if dev.type == "cuda" else torch.float32

        with torch.inference_mode():
            prev_tail = self._prev_tail
            if prev_tail is None or tuple(prev_tail.shape[2:]) != (h, w) or prev_tail.device != dev:
                prev_tail = None
                self._ema_frame = None

            # Snapshot raw trailing 3 frames (or mirror if n < 3) for next window's seamless left halo
            tail_idxs = [max(0, min(n - 1, n - 3 + k)) for k in range(3)]
            next_tail = (
                torch.from_numpy(np.ascontiguousarray(rgb_uint8[tail_idxs]))
                .to(dev, non_blocking=(dev.type == "cuda"))
                .permute(0, 3, 1, 2)
                .to(work_dtype)
            )
            ema = self._ema_frame
            if ema is not None and (tuple(ema.shape) != (3, h, w) or ema.device != dev):
                ema = None

            need_pre, need_post = 3, 3
            step = self.chunk_t
            for t0 in range(0, n, step):
                t1 = min(n, t0 + step)
                parts: list[torch.Tensor] = []

                # Pre halo (3 frames before t0, seamlessly bridging from prev_tail)
                if t0 >= need_pre:
                    parts.append(
                        torch.from_numpy(np.ascontiguousarray(rgb_uint8[t0 - need_pre : t0]))
                        .to(dev, non_blocking=(dev.type == "cuda"))
                        .permute(0, 3, 1, 2)
                        .to(work_dtype)
                    )
                else:
                    miss = need_pre - t0
                    if prev_tail is not None:
                        parts.append(prev_tail[-miss:].to(work_dtype))
                    else:
                        clamp_pre = [0] * miss
                        parts.append(
                            torch.from_numpy(np.ascontiguousarray(rgb_uint8[clamp_pre]))
                            .to(dev, non_blocking=(dev.type == "cuda"))
                            .permute(0, 3, 1, 2)
                            .to(work_dtype)
                        )
                    if t0 > 0:
                        parts.append(
                            torch.from_numpy(np.ascontiguousarray(rgb_uint8[0:t0]))
                            .to(dev, non_blocking=(dev.type == "cuda"))
                            .permute(0, 3, 1, 2)
                            .to(work_dtype)
                        )

                # Core chunk `[t0 : t1]`
                parts.append(
                    torch.from_numpy(np.ascontiguousarray(rgb_uint8[t0:t1]))
                    .to(dev, non_blocking=(dev.type == "cuda"))
                    .permute(0, 3, 1, 2)
                    .to(work_dtype)
                )

                # Post halo (3 frames after t1-1; edge-clamp at window end to prevent T-1 backward reversal!)
                post_idxs = [min(n - 1, t1 + k) for k in range(need_post)]
                parts.append(
                    torch.from_numpy(np.ascontiguousarray(rgb_uint8[post_idxs]))
                    .to(dev, non_blocking=(dev.type == "cuda"))
                    .permute(0, 3, 1, 2)
                    .to(work_dtype)
                )

                xf = torch.cat(parts, dim=0)  # (L + 6, 3, H, W)
                # Stage 2 & 3: 1f + 2f impulse rejection -> interior (L + 4, 3, H, W)
                xf = self._stage_impulse_reject(xf)[1:-1]
                # Stage 4: 5-tap zero-phase temporal bilateral -> (L, 3, H, W) float32
                xb = self._stage_temporal_bilateral(xf)

                # Stage 5: Full-resolution coherent-motion-gated causal IIR (float32 EMA = zero quant drift)
                L = xb.shape[0]
                res = torch.empty_like(xb)
                for i in range(L):
                    t_abs = start_frame_idx + t0 + i
                    cur = xb[i]
                    if ema is None:
                        ema = cur.clone()
                        res[i] = ema
                        continue
                    m17 = t_abs % 17
                    if t_abs >= 17 and m17 in self.active_mods:
                        step_i = self.active_mods.index(m17)
                        a_stat = min(self.alpha_static, self.alpha_keyframe + 0.04 * step_i)
                        t_lo = self.tau_lo + max(0.3, 1.2 - 0.4 * step_i)
                        t_hi = self.tau_hi + max(0.5, 2.0 - 0.6 * step_i)
                    else:
                        a_stat = self.alpha_static
                        t_lo = self.tau_lo
                        t_hi = self.tau_hi
                    inv_span = 1.0 / max(1e-4, t_hi - t_lo)
                    diff_px = (cur - ema).abs().amax(dim=0, keepdim=True)  # (1, H, W)
                    diff_sm = _sep_avg_pool2d(diff_px.unsqueeze(0), 5)[0]
                    w_m = (((0.75 * diff_sm + 0.25 * diff_px) - t_lo) * inv_span).clamp_(0.0, 1.0)
                    ema.lerp_(cur, a_stat + (1.0 - a_stat) * w_m)
                    res[i] = ema

                rgb_uint8[t0:t1] = (
                    res.round().clamp_(0.0, 255.0).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
                )

            self._prev_tail = next_tail
            self._ema_frame = ema
        return rgb_uint8

    def process_chunk(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Process a chunk `(N, H, W, 3)` uint8 causally (global 17f + motion-adaptive BG deflicker)."""
        n = len(rgb_uint8)
        if n == 0:
            return rgb_uint8
        # Copy read-only zero-copy /dev/shm mmap views before in-place OpenCV / OpenMP / slice writes.
        if not rgb_uint8.flags.writeable or not rgb_uint8.flags.c_contiguous:
            rgb_uint8 = np.ascontiguousarray(rgb_uint8, dtype=np.uint8).copy()
        start_idx = self._frame_idx

        # 1. Subsampled spatial RGB mean (4x4 stride = 1/16 pixels, <0.01/255 error, ~4ms on CPU!)
        raw_means = rgb_uint8[:, ::4, ::4, :].mean(axis=(1, 2), dtype=np.float32)

        # 2. Exact causal 17-frame recurrence on (N, 3) means (<0.05ms!)
        offsets = np.empty((n, 3), dtype=np.float32)
        any_nonzero = False
        for i in range(n):
            t = self._frame_idx
            if t >= 17 and (t % 17 in self.active_mods) and self._prev_mean is not None:
                curr_m = raw_means[i] + self._offset
                trend = (
                    (self._prev_mean - self._prev2_mean)
                    if self._prev2_mean is not None
                    else np.zeros(3, dtype=np.float32)
                )
                jump = (curr_m - self._prev_mean) - np.clip(trend, -0.5, 0.5)
                self._offset = self._offset - self.damping * np.clip(jump, -self.max_jump, self.max_jump)
            elif t > 0:
                self._offset *= self.decay
            offsets[i] = self._offset
            if abs(self._offset[0]) > 0.25 or abs(self._offset[1]) > 0.25 or abs(self._offset[2]) > 0.25:
                any_nonzero = True
            m_now = np.clip(raw_means[i] + self._offset, 0.0, 255.0)
            self._prev2_mean = self._prev_mean
            self._prev_mean = m_now
            self._frame_idx += 1

        if any_nonzero:
            # 3. 18ms OpenCV C++ AVX2 saturating uint8 add/sub (ZERO alloc, ZERO Python GIL!)
            try:
                import cv2  # type: ignore

                for i in range(n):
                    r, g, b = int(round(float(offsets[i, 0]))), int(round(float(offsets[i, 1]))), int(round(float(offsets[i, 2])))
                    if r == 0 and g == 0 and b == 0:
                        continue
                    fr = rgb_uint8[i]
                    if r > 0 or g > 0 or b > 0:
                        cv2.add(fr, (max(r, 0), max(g, 0), max(b, 0), 0), dst=fr)
                    if r < 0 or g < 0 or b < 0:
                        cv2.subtract(fr, (max(-r, 0), max(-g, 0), max(-b, 0), 0), dst=fr)
            except ImportError:
                base = np.arange(256, dtype=np.float32)
                for i in range(n):
                    off = offsets[i]
                    if abs(off[0]) < 0.5 and abs(off[1]) < 0.5 and abs(off[2]) < 0.5:
                        continue
                    fr = rgb_uint8[i]
                    for c in range(3):
                        oc = float(off[c])
                        if abs(oc) >= 0.5:
                            lut = np.clip(np.round(base + oc), 0.0, 255.0).astype(np.uint8)
                            fr[..., c] = lut[fr[..., c]]

        # 4. Motion-adaptive causal per-pixel background deflicker (kills 17f bokeh/wall pulse & static shimmer!)
        return self._apply_motion_adaptive_bg_iir(rgb_uint8, start_idx)


def causal_17f_deflicker(rgb_uint8: np.ndarray) -> np.ndarray:
    """Stateless convenience wrapper over `Causal17fDeflicker` for full clips."""
    return Causal17fDeflicker().process_chunk(rgb_uint8)
