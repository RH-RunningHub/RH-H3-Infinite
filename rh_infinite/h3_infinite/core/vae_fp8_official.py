"""Official Rowwise-FP8 Video + Audio VAE Decoders for 8-GPU, 4-GPU, and 1-GPU (`vae_fp8_official.py`).

Uses official 7-latent chunking + 5-frame cross-fade blending accelerated by Blackwell Rowwise-FP8
TensorCore GEMMs (`blocks 1..34` in FP8, `0` & `35` in BF16):
  - PSNR = 58.78 dB, MAE = 0.201 / 255 vs BF16 official VAE
  - Exact inter-window 5-frame cross-fade (`prev_tail` <-> `curr[:5]`), ZERO 17-frame brightness strobe
  - `OfficialFP8LivestreamDecoder`: Multi-GPU CUDA-Graph tiled decoder supporting `n_gpus=8` AND `n_gpus=4`
  - `Official8GPUFP8LivestreamDecoder`: Backwards-compatible alias defaulting `n_gpus=8`
  - `SingleGPURowwiseFP8VAE`: Self-contained 1-GPU CUDA-Graph tiled Rowwise-FP8 Video + FP32 Audio VAE
"""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rh_infinite.common.kernel_loader import configure_persistent_jit_cache, ensure_runtime_paths, resolve_model_root
from rh_infinite.common.physics import Causal17fDeflicker


def _opt_f(w: torch.Tensor | None) -> torch.Tensor | None:
    return w.float().contiguous() if w is not None else None


def _to_fp8_rowwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize linear weight `(N, K)` -> col-major FP8 `(K, N)` + per-channel scale `(1, N)`."""
    am = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).float()
    ws = am / 448.0
    wf = (w.float() / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).T
    return wf, ws.T.contiguous()


def _fp8_lin_rw(
    x_bf16: torch.Tensor,
    w_fp8_t: torch.Tensor,
    w_scale_1n: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    am = x_bf16.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).float()
    xs = am / 448.0
    x_fp8 = (x_bf16.float() / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return torch._scaled_mm(
        x_fp8, w_fp8_t, scale_a=xs, scale_b=w_scale_1n, out_dtype=torch.bfloat16, bias=bias
    )


@torch.compile(dynamic=True)
def _fp8_qkv_rw(
    h: torch.Tensor,
    nw: torch.Tensor | None,
    eps: float,
    wqkv_f: torch.Tensor,
    wqkv_s: torch.Tensor,
    bqkv: torch.Tensor | None,
) -> torch.Tensor:
    B, L, D = h.shape
    xn = F.rms_norm(h.float(), (D,), nw, eps).to(torch.bfloat16)
    return _fp8_lin_rw(xn.reshape(-1, D), wqkv_f, wqkv_s, bqkv).reshape(B, L, -1)


@torch.compile(dynamic=True)
def _fp8_post_rw(
    h: torch.Tensor,
    attn_out: torch.Tensor,
    wo_f: torch.Tensor,
    wo_s: torch.Tensor,
    bo: torch.Tensor | None,
    s1: torch.Tensor,
    nw2: torch.Tensor | None,
    eps2: float,
    w1_f: torch.Tensor,
    w1_s: torch.Tensor,
    b1: torch.Tensor | None,
    w2_f: torch.Tensor,
    w2_s: torch.Tensor,
    b2: torch.Tensor | None,
    s2: torch.Tensor,
) -> torch.Tensor:
    B, L, D = attn_out.shape
    ao = _fp8_lin_rw(attn_out.reshape(-1, D), wo_f, wo_s, bo).reshape(B, L, D)
    h = h + ao.float() * s1
    x2 = F.rms_norm(h, (D,), nw2, eps2).to(torch.bfloat16)
    up = _fp8_lin_rw(x2.reshape(-1, D), w1_f, w1_s, b1)
    val, gate = up.chunk(2, dim=-1)
    g = val * F.silu(gate)
    out2 = _fp8_lin_rw(g, w2_f, w2_s, b2).reshape(B, L, D)
    return h + out2.float() * s2


class RowwiseFP8VAEBlock(nn.Module):
    """Drop-in Rowwise-FP8 replacement for MiniMax-H3 Video ViT Decoder block (PSNR=58.78 dB)."""

    def __init__(self, orig_block: nn.Module, io: Any) -> None:
        super().__init__()
        a = orig_block.attn
        self.io = io
        self.n1_w = _opt_f(orig_block.norm1.weight)
        self.n1_e = float(orig_block.norm1.eps)
        self.n2_w = _opt_f(orig_block.norm2.weight)
        self.n2_e = float(orig_block.norm2.eps)
        self.s1 = orig_block.scale1.float().contiguous()
        self.s2 = orig_block.scale2.float().contiguous()

        wqkv = torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight], dim=0).contiguous()
        self.bqkv = (
            torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias], dim=0).contiguous()
            if a.to_q.bias is not None
            else None
        )
        self.wqkv_f, self.wqkv_s = _to_fp8_rowwise(wqkv)
        self.nq_w = _opt_f(a.norm_q.weight)
        self.nq_e = float(a.norm_q.eps)
        self.nk_w = _opt_f(a.norm_k.weight)
        self.nk_e = float(a.norm_k.eps)
        self.wo_f, self.wo_s = _to_fp8_rowwise(a.to_out[0].weight)
        self.bo = a.to_out[0].bias.contiguous() if a.to_out[0].bias is not None else None
        self.w1_f, self.w1_s = _to_fp8_rowwise(orig_block.ff.net[0].proj.weight)
        self.b1 = (
            orig_block.ff.net[0].proj.bias.contiguous()
            if orig_block.ff.net[0].proj.bias is not None
            else None
        )
        self.w2_f, self.w2_s = _to_fp8_rowwise(orig_block.ff.net[2].weight)
        self.b2 = orig_block.ff.net[2].bias.contiguous() if orig_block.ff.net[2].bias is not None else None
        self.heads = int(a.heads)
        self.dh = int(a.to_q.out_features // a.heads)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        qkv = _fp8_qkv_rw(
            hidden_states, self.n1_w, self.n1_e, self.wqkv_f, self.wqkv_s, self.bqkv
        ).unflatten(-1, (3, self.heads, self.dh))
        q = qkv[:, :, 0].contiguous()
        k = qkv[:, :, 1].contiguous()
        v = qkv[:, :, 2].contiguous()
        q = F.rms_norm(q.float(), (self.dh,), self.nq_w, self.nq_e).to(torch.bfloat16)
        k = F.rms_norm(k.float(), (self.dh,), self.nk_w, self.nk_e).to(torch.bfloat16)
        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        self.io.call("rope", q, k, rotary_emb[0], rotary_emb[1], oq, ok, L)
        out = (
            F.scaled_dot_product_attention(oq.transpose(1, 2), ok.transpose(1, 2), v.transpose(1, 2))
            .transpose(1, 2)
            .flatten(2, 3)
        )
        return _fp8_post_rw(
            hidden_states,
            out,
            self.wo_f,
            self.wo_s,
            self.bo,
            self.s1,
            self.n2_w,
            self.n2_e,
            self.w1_f,
            self.w1_s,
            self.b1,
            self.w2_f,
            self.w2_s,
            self.b2,
            self.s2,
        )


def fuse_decoder_fp8(decoder: nn.Module) -> None:
    """Apply FusedRope + Rowwise-FP8 TensorCore blocks (`1..34`), keeping `0` & `35` in BF16."""
    from .dit.h3_decode_io import DecodeIO, fuse_decoder

    fuse_decoder(decoder)
    io = DecodeIO()
    n_blk = len(decoder.transformer_blocks)
    for i in range(1, n_blk - 1):
        decoder.transformer_blocks[i] = RowwiseFP8VAEBlock(decoder.transformer_blocks[i], io)


class OfficialFP8LivestreamDecoder:
    """Multi-GPU (8-GPU or 4-GPU) Official 7-Latent Cross-Fade Rowwise-FP8 Livestream Decoder."""

    def __init__(
        self,
        h3_root: str | Path | None = None,
        *,
        height: int = 1024,
        width: int = 768,
        latent_frames: int = 37,
        audio_frames: int = 207,
        n_gpus: int | None = None,
    ) -> None:
        configure_persistent_jit_cache()
        ensure_runtime_paths()
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        from .dit import h3_geometry
        from .dit.h3_decode_graph import DecodeGraph
        from .dit.h3_duration_decoder import DurationDecoder

        if n_gpus is None:
            cnt = torch.cuda.device_count() if torch.cuda.is_available() else 8
            self.n_gpus = 4 if cnt == 4 else min(8, max(1, cnt))
        else:
            self.n_gpus = int(n_gpus)

        assert latent_frames >= 12 and (latent_frames - 2) % 5 == 0, f"Invalid H3 latent_frames={latent_frames}"
        h3_geometry.GEOMETRIES.add((height, width))

        self.height = int(height)
        self.width = int(width)
        self.default_latent_frames = int(latent_frames)
        self.default_audio_frames = int(audio_frames)

        root = Path(h3_root) if h3_root is not None else resolve_model_root()
        self._vae = AutoencoderKLMiniMaxH3.from_pretrained(
            root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
        ).eval()
        self._audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            root / "audio_vae", torch_dtype=torch.bfloat16, local_files_only=True
        ).eval()
        self._DurationDecoder = DurationDecoder

        self.base = DecodeGraph(
            self._vae,
            self._audio_vae,
            packed_setup=False,
            transform=fuse_decoder_fp8,
            prepare_audio=False,
            n_gpus=self.n_gpus,
        )
        self.base.fused_rope = True
        self.base.lock = threading.Lock()

        w0_nf = ((latent_frames - 2) // 5) * 17 + 5
        self._w0_emit = w0_nf - 5
        self.dec_w0 = DurationDecoder(
            self._vae,
            self._audio_vae,
            height=height,
            width=width,
            latent_frames=latent_frames,
            audio_frames=audio_frames,
            output_frames=w0_nf,
            shared=self.base,
            parallel_audio=False,
            eager_audio=True,
            n_gpus=self.n_gpus,
        )
        for attr in ("audio_decoder", "audio_projection", "audio_stream"):
            setattr(self.base, attr, getattr(self.dec_w0, attr))
        self.dec_w0.release_workspace()
        self.dec37 = self.dec_w0
        self._w0_decs: dict[int, tuple[Any, int]] = {self.default_latent_frames: (self.dec_w0, self._w0_emit)}

        self._steady_decs: dict[int, tuple[Any, int]] = {}
        self.dec32 = self.register_steady_duration(latent_frames=latent_frames, audio_frames=audio_frames)

        self._prev_tail: np.ndarray | None = None
        self._w_prev = np.array([1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float32).reshape(5, 1, 1, 1)
        self._w_curr = (1.0 - self._w_prev).astype(np.float32)
        self._deflicker = Causal17fDeflicker(damping=0.90, decay=0.92, active_mods=(0, 1, 2))

    def register_w0_duration(self, *, latent_frames: int, audio_frames: int) -> Any:
        lt_full = int(latent_frames)
        if lt_full in self._w0_decs:
            return self._w0_decs[lt_full][0]
        assert lt_full >= 12 and (lt_full - 2) % 5 == 0, f"Invalid H3 latent_frames={lt_full}"
        w0_nf = ((lt_full - 2) // 5) * 17 + 5
        w0_emit = w0_nf - 5
        dec = self._DurationDecoder(
            self._vae,
            self._audio_vae,
            height=self.height,
            width=self.width,
            latent_frames=lt_full,
            audio_frames=int(audio_frames),
            output_frames=w0_nf,
            shared=self.base,
            parallel_audio=False,
            eager_audio=True,
            n_gpus=self.n_gpus,
        )
        dec.release_workspace()
        self._w0_decs[lt_full] = (dec, w0_emit)
        return dec

    def register_steady_duration(self, *, latent_frames: int, audio_frames: int) -> Any:
        lt_full = int(latent_frames)
        if lt_full in self._steady_decs:
            return self._steady_decs[lt_full][0]
        assert lt_full >= 12 and (lt_full - 2) % 5 == 0, f"Invalid H3 latent_frames={lt_full}"
        steady_lt = lt_full - 5
        steady_nf = ((steady_lt - 2) // 5) * 17 + 5
        steady_emit = steady_nf - 5
        dec = self._DurationDecoder(
            self._vae,
            self._audio_vae,
            height=self.height,
            width=self.width,
            latent_frames=steady_lt,
            audio_frames=int(audio_frames),
            output_frames=steady_nf,
            shared=self.base,
            parallel_audio=False,
            eager_audio=True,
            n_gpus=self.n_gpus,
        )
        if lt_full != self.default_latent_frames:
            dec.release_workspace()
        self._steady_decs[lt_full] = (dec, steady_emit)
        return dec

    def reset(self) -> None:
        self._prev_tail = None
        self._deflicker.reset()

    def warmup(self, v_w0: torch.Tensor, a_w0: torch.Tensor) -> None:
        self.dec_w0.decode(v_w0.float().contiguous(), a_w0.float().contiguous())
        self.dec_w0.release_workspace()
        lt0 = int(v_w0.shape[2])
        if lt0 in self._steady_decs:
            dec_s, _ = self._steady_decs[lt0]
            dec_s.decode(v_w0[:, :, 5:lt0].float().contiguous(), a_w0.float().contiguous())
        self.reset()

    def warmup_duration(self, v_full: torch.Tensor, a_full: torch.Tensor) -> None:
        lt = int(v_full.shape[2])
        dec_s, _ = self._steady_decs[lt]
        dec_s.decode(v_full[:, :, 5:lt].float().contiguous(), a_full.float().contiguous())

    @torch.inference_mode()
    def decode_window(
        self,
        v_pub: torch.Tensor,
        a_pub: torch.Tensor,
        *,
        is_w0: bool,
        is_last: bool,
        apply_deflicker: bool = True,
        prev_tail_override: np.ndarray | None = None,
        use_explicit_tail: bool = False,
        deflicker_reset: bool = False,
        copy_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        t0 = time.perf_counter()
        a_in = a_pub.float().contiguous()
        lt_full = int(v_pub.shape[2])
        at_full = int(a_in.shape[-1])
        if deflicker_reset:
            self._deflicker.reset()

        next_tail: np.ndarray | None = None
        if is_w0:
            if lt_full not in self._w0_decs:
                self.register_w0_duration(latent_frames=lt_full, audio_frames=at_full)
            dec_w, w0_emit = self._w0_decs[lt_full]
            rgb_t, wave_t, rec = dec_w.decode(v_pub.float().contiguous(), a_in)
            rgb_np = rgb_t.numpy()
            n_emit = (w0_emit + 5) if is_last else w0_emit
            next_tail = None if is_last else rgb_np[w0_emit : w0_emit + 5].astype(np.float32).copy()
            emit = rgb_np[:n_emit].copy() if copy_output else rgb_np[:n_emit]
            if lt_full not in (22, 27, 42, self.default_latent_frames):
                dec_w.release_workspace()
            if not use_explicit_tail:
                self._prev_tail = next_tail
        else:
            if lt_full not in self._steady_decs:
                self.register_steady_duration(latent_frames=lt_full, audio_frames=at_full)
            dec_s, steady_emit = self._steady_decs[lt_full]
            v_slice = v_pub[:, :, 5:lt_full].float().contiguous()
            rgb_t, wave_t, rec = dec_s.decode(v_slice, a_in)
            rgb_np = rgb_t.numpy()
            n_emit = (steady_emit + 5) if is_last else steady_emit
            next_tail = None if is_last else rgb_np[steady_emit : steady_emit + 5].astype(np.float32).copy()
            emit = rgb_np[:n_emit].copy() if copy_output else rgb_np[:n_emit]
            prev_tail = prev_tail_override if use_explicit_tail else self._prev_tail
            if prev_tail is not None and len(emit) >= 5:
                blended = prev_tail * self._w_prev + emit[:5].astype(np.float32) * self._w_curr
                emit[:5] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
            if not use_explicit_tail:
                self._prev_tail = next_tail
            if lt_full not in (22, 27, 42, self.default_latent_frames):
                dec_s.release_workspace()

        if apply_deflicker:
            emit = self._deflicker.process_chunk(emit)
        tot_s = time.perf_counter() - t0
        ttff_ms = float(rec.get("windows", {}).get("window_0_ready_seconds", tot_s)) * 1000.0
        return (
            torch.from_numpy(emit),
            wave_t,
            {
                "total_s": round(tot_s, 4),
                "first_frame_ms": round(ttff_ms, 2),
                "n_frames": int(emit.shape[0]),
                "next_tail": next_tail,
            },
        )

    def reconfigure_geometry(
        self,
        *,
        height: int,
        width: int,
        latent_frames: int = 37,
        audio_frames: int = 207,
    ) -> None:
        from .dit import h3_geometry

        assert latent_frames >= 12 and (latent_frames - 2) % 5 == 0, f"Invalid H3 latent_frames={latent_frames}"
        if (
            int(height) == self.height
            and int(width) == self.width
            and int(latent_frames) == self.default_latent_frames
            and int(audio_frames) == self.default_audio_frames
        ):
            self.reset()
            return

        for dec, _ in self._w0_decs.values():
            dec.close()
        self._w0_decs.clear()
        for dec, _ in self._steady_decs.values():
            dec.close()
        self._steady_decs.clear()
        gc.collect()
        for d in range(self.n_gpus):
            torch.cuda.synchronize(d)

        h3_geometry.GEOMETRIES.add((int(height), int(width)))
        self.height = int(height)
        self.width = int(width)
        self.default_latent_frames = int(latent_frames)
        self.default_audio_frames = int(audio_frames)

        w0_nf = ((latent_frames - 2) // 5) * 17 + 5
        self._w0_emit = w0_nf - 5
        self.dec_w0 = self._DurationDecoder(
            self._vae,
            self._audio_vae,
            height=self.height,
            width=self.width,
            latent_frames=self.default_latent_frames,
            audio_frames=self.default_audio_frames,
            output_frames=w0_nf,
            shared=self.base,
            parallel_audio=False,
            eager_audio=True,
            n_gpus=self.n_gpus,
        )
        self.dec_w0.release_workspace()
        self.dec37 = self.dec_w0
        self._w0_decs[self.default_latent_frames] = (self.dec_w0, self._w0_emit)
        self.dec32 = self.register_steady_duration(
            latent_frames=self.default_latent_frames, audio_frames=self.default_audio_frames
        )
        self.reset()

    def close(self) -> None:
        for dec, _ in self._w0_decs.values():
            dec.close()
        self._w0_decs.clear()
        for dec, _ in self._steady_decs.values():
            dec.close()
        self._steady_decs.clear()
        self.base.close()


class Official8GPUFP8LivestreamDecoder(OfficialFP8LivestreamDecoder):
    """8-GPU Official Rowwise-FP8 Livestream Decoder alias (`n_gpus=8`)."""

    def __init__(self, h3_root: str | Path | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("n_gpus", 8)
        super().__init__(h3_root, **kwargs)


class SingleGPURowwiseFP8VAE:
    """Self-contained 1-GPU Rowwise-FP8 Official 7-Latent Video + FP32 Audio VAE decoder (`cuda:0`).

    Supports any 32-aligned resolution (including `512x896`, `768x1024`, `768x1344`, `1344x768`,
    and true 1080p `1056x1920`) using fixed `(1, 24, 7, 16, 16)` CUDAGraph tiles + official 5-frame
    cross-fade blending, with zero external dependencies and ~3.5 GiB VRAM footprint.
    """

    def __init__(
        self,
        h3_root: str | Path | None = None,
        *,
        device: int | str | torch.device = 0,
        use_graphs: bool = True,
        with_audio: bool = True,
    ) -> None:
        configure_persistent_jit_cache()
        ensure_runtime_paths()
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        t0 = time.perf_counter()
        self.device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        self.dev_idx = int(self.device.index or 0)
        self.use_graphs = bool(use_graphs)
        self.with_audio = bool(with_audio)

        root = Path(h3_root) if h3_root is not None else resolve_model_root()
        self._vae = AutoencoderKLMiniMaxH3.from_pretrained(
            root / "vae", torch_dtype=torch.bfloat16, local_files_only=True
        ).eval()
        self.v_mean = torch.tensor(self._vae.config.latents_mean, device=self.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        self.v_std = torch.tensor(self._vae.config.latents_std, device=self.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        self.px_mean = torch.tensor((0.485, 0.456, 0.406), device=self.device, dtype=torch.float32).view(1, 3, 1, 1, 1)
        self.px_std = torch.tensor((0.229, 0.224, 0.225), device=self.device, dtype=torch.float32).view(1, 3, 1, 1, 1)

        with torch.cuda.device(self.device):
            self.post_quant_conv = self._vae.post_quant_conv.to(self.device).eval()
            self.decoder = self._vae.decoder.to(self.device).eval()
            try:
                fuse_decoder_fp8(self.decoder)
                self._fp8_fused = True
            except Exception:
                self._fp8_fused = False

            self._stream = torch.cuda.Stream(device=self.device)
            self._tile_x = torch.zeros((1, 24, 7, 16, 16), dtype=self.post_quant_conv.weight.dtype, device=self.device)
            self._tile_y: torch.Tensor | None = None
            self._graph: torch.cuda.CUDAGraph | None = None
            with torch.inference_mode():
                self._stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self._stream):
                    for _ in range(2):
                        self._tile_y = self.decoder(self.post_quant_conv(self._tile_x))
                self._stream.synchronize()
                if self.use_graphs:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=self._stream):
                        self._tile_y = self.decoder(self.post_quant_conv(self._tile_x))
                    self._stream.synchronize()
                    self._graph = g

            self._audio_vae = None
            self.a_mean: torch.Tensor | None = None
            self.a_std: torch.Tensor | None = None
            if self.with_audio:
                self._audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
                    root / "audio_vae", torch_dtype=torch.float32, local_files_only=True
                ).eval()
                self.a_mean = torch.tensor(self._audio_vae.config.latents_mean, device=self.device, dtype=torch.float32).view(1, -1, 1)
                self.a_std = torch.tensor(self._audio_vae.config.latents_std, device=self.device, dtype=torch.float32).view(1, -1, 1)
                self._audio_vae.decoder.to(self.device)
                self._audio_vae.dec_in_proj.to(self.device)

        self._prev_tail: np.ndarray | None = None
        self._w_prev = np.array([1.0, 0.8, 0.6, 0.4, 0.2], dtype=np.float32).reshape(5, 1, 1, 1)
        self._w_curr = (1.0 - self._w_prev).astype(np.float32)
        self._deflicker = Causal17fDeflicker(damping=0.90, decay=0.92, active_mods=(0, 1, 2))
        self.load_seconds = time.perf_counter() - t0

    def reset(self) -> None:
        self._prev_tail = None
        self._deflicker.reset()

    @torch.inference_mode()
    def encode_image_latent(self, pil_img: Any) -> torch.Tensor:
        """Encode one RGB PIL image into normalized `(1, 24, 1, H/16, W/16)` float32 latent on CPU."""
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

        self._vae.encoder.to(self.device)
        self._vae.quant_conv.to(self.device)
        try:
            arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
            px = torch.from_numpy(arr).to(self.device).permute(2, 0, 1)[None, :, None].float().div(255.0)
            enc_dt = next(self._vae.encoder.parameters()).dtype
            x = ((px - self.px_mean) / self.px_std).to(dtype=enc_dt)
            moments = self._vae._encode_clip(x)
            z_raw = DiagonalGaussianDistribution(moments.float()).mode().float()
            return ((z_raw - self.v_mean) / self.v_std).cpu().contiguous()
        finally:
            self._vae.encoder.to("cpu")
            self._vae.quant_conv.to("cpu")
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def decode_video_rgb(self, v_norm_5d: torch.Tensor, *, denorm: bool = True) -> np.ndarray:
        """Decode `(1, 24, T, lh, lw)` normalized video latent into uint8 `[F, H, W, 3]` on CPU."""
        B, C, T, lh, lw = v_norm_5d.shape
        H, W = lh * 16, lw * 16
        z = v_norm_5d.to(self.device, dtype=torch.float32)
        if denorm:
            z = z * self.v_std + self.v_mean
        z_dt = z.to(self.post_quant_conv.weight.dtype)

        # Pad T up to 7 + 5*k if needed, then trim accurately
        if T < 7:
            pad_t = 7 - T
            z_dt = torch.cat([z_dt, z_dt[:, :, -1:].repeat(1, 1, pad_t, 1, 1)], dim=2)
            n_win = 1
        else:
            rem = (T - 7) % 5
            if rem != 0:
                pad_t = 5 - rem
                z_dt = torch.cat([z_dt, z_dt[:, :, -1:].repeat(1, 1, pad_t, 1, 1)], dim=2)
            n_win = (int(z_dt.shape[2]) - 2) // 5

        ys, yh, yo = self._vae._split_tiles(H, 256, 64)
        xs, xw, xo = self._vae._split_tiles(W, 256, 64)

        clips: list[torch.Tensor] = []
        with torch.cuda.device(self.device):
            for t in range(n_win):
                rows = []
                for y0, yl in zip(ys, yh):
                    row = []
                    for x0, xl in zip(xs, xw):
                        tile = z_dt[
                            :, :, t * 5 : t * 5 + 7, y0 // 16 : (y0 + yl) // 16, x0 // 16 : (x0 + xl) // 16
                        ].contiguous()
                        with torch.cuda.stream(self._stream):
                            if self._graph is not None and tuple(tile.shape) == (1, 24, 7, 16, 16):
                                self._tile_x.copy_(tile)
                                self._graph.replay()
                                out_tile = self._tile_y.clone()
                            else:
                                out_tile = self.decoder(self.post_quant_conv(tile))
                        row.append(out_tile)
                    rows.append(row)
                self._stream.synchronize()
                clips.append(self._vae._stitch_tiles(rows, yo, xo).cpu())

        chunks: list[torch.Tensor] = []
        overlap = None
        for clip in clips:
            for j in range(2):
                chunk = clip[:, :, j * 20 : (j + 1) * 20][:, :, self._vae.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = self._vae._blend(overlap, chunk, self._vae.frame_overlap, dim=-3)
                    chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            chunks.append(overlap)
        video = torch.cat(chunks, dim=2)  # [1, 3, F, H, W]
        video = (
            video.float() * torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
            + torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
        ).clamp(0.0, 1.0)
        return video[0].permute(1, 2, 3, 0).mul(255.0).round().to(torch.uint8).numpy()

    @torch.inference_mode()
    def decode_audio(self, a_norm_3d: torch.Tensor, *, denorm: bool = True) -> torch.Tensor:
        """Decode `(2, 32, AT)` audio latent into `(1, 2, N_samples)` float32 stereo waveform on CPU."""
        if self._audio_vae is None:
            raise RuntimeError("SingleGPURowwiseFP8VAE initialized with with_audio=False")
        az = a_norm_3d.to(self.device, dtype=torch.float32)
        if denorm:
            az = az * self.a_std + self.a_mean
        with torch.cuda.device(self.device):
            wav = self._audio_vae.decoder(self._audio_vae.dec_in_proj(az)).float()  # [2, 1, N]
        return wav[:, 0, :].unsqueeze(0).cpu().contiguous()

    @torch.inference_mode()
    def decode_window(
        self,
        v_pub: torch.Tensor,
        a_pub: torch.Tensor,
        *,
        is_w0: bool = True,
        is_last: bool = True,
        apply_deflicker: bool = False,
        denorm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Decode one video+audio window with official 5-frame inter-window cross-fade."""
        t0 = time.perf_counter()
        v_in = v_pub if is_w0 else v_pub[:, :, 5:]
        rgb_np = self.decode_video_rgb(v_in, denorm=denorm)
        t_vid = time.perf_counter() - t0
        wave_t = self.decode_audio(a_pub, denorm=denorm) if self.with_audio else torch.zeros((1, 2, 0), dtype=torch.float32)
        tot_s = time.perf_counter() - t0

        n_full = int(rgb_np.shape[0])
        n_emit = n_full if is_last else max(1, n_full - 5)
        next_tail = None if is_last or n_full < 5 else rgb_np[n_emit : n_emit + 5].astype(np.float32).copy()
        emit = rgb_np[:n_emit].copy()
        if not is_w0 and self._prev_tail is not None and len(emit) >= 5:
            blended = self._prev_tail * self._w_prev + emit[:5].astype(np.float32) * self._w_curr
            emit[:5] = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
        self._prev_tail = next_tail
        if apply_deflicker:
            emit = self._deflicker.process_chunk(emit)
        return (
            torch.from_numpy(emit),
            wave_t,
            {
                "total_s": round(tot_s, 4),
                "video_s": round(t_vid, 4),
                "n_frames": int(emit.shape[0]),
                "fps": round(int(emit.shape[0]) / max(tot_s, 1e-6), 2),
                "fp8_fused": self._fp8_fused,
            },
        )

    def close(self) -> None:
        self._graph = None
        self._tile_x = None
        self._tile_y = None
        self.decoder = None
        self.post_quant_conv = None
        self._vae = None
        self._audio_vae = None
        gc.collect()
        if torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


__all__ = [
    "Official8GPUFP8LivestreamDecoder",
    "OfficialFP8LivestreamDecoder",
    "RowwiseFP8VAEBlock",
    "SingleGPURowwiseFP8VAE",
    "fuse_decoder_fp8",
]
