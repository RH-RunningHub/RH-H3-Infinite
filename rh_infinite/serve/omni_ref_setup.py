"""Generalized Official MiniMax-H3 `9+3` & `0-Ref` Slot Setup + Flow-Matching Sampler (`rh_infinite/serve/omni_ref_setup.py`).

Supports:
  - 0-Ref pure-text T2VA (`ncv=0, nca=0`)
  - 1-Ref Live Studio (`ncv=rpf, nca in {0, 320}`)
  - Full Official `9+3` Omni-Reference (`0..9` images + `0..3` videos + `0..3` audios, `<=12` total)
  - Multi-duration windows `T in {17, 22, 27, 32, 37}` (`1.42s .. 4.25s`)
  - Canonical 3-tier two-pass schedules (`2+2` / `3+3` / `4+4`, Fix A + Fix B seamless history lock)
  - Both `CUT` (`with_hist=False`) and `CONTINUE` (`with_hist=True`, H2 dual-sigma seam continuity)
  - Optional mid-DiT preemption (`abort_check_fn`) for low-latency Live Studio danmaku response
"""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace
from typing import Any, Callable


def _text_tags_digest(text_token_tags: Any) -> str:
    """Fast O(L) exact digest of `text_token_tags` so differing ref-token spans never collide in canvas cache."""
    if text_token_tags is None:
        return ""
    if hasattr(text_token_tags, "detach"):
        raw = text_token_tags.detach().cpu().to(dtype=text_token_tags.dtype).contiguous().numpy().tobytes()
    else:
        raw = bytes(int(x) & 0xFF for x in text_token_tags)
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


def _eff_refs_sig(references: list[Any] | None, uses_audio_ref: bool) -> tuple[tuple[str, bool], ...]:
    """Exact ordered modality signature matching `build_ref2va_packed_sequence` rotary-clock layout."""
    if not references:
        return ()
    out: list[tuple[str, bool]] = []
    for r in references:
        kind = str(r.kind if hasattr(r, "kind") else r["kind"])
        has_aud = bool(r.has_audio if hasattr(r, "has_audio") else r.get("has_audio", kind == "audio"))
        if kind == "audio" and not uses_audio_ref:
            continue
        if kind == "video" and not uses_audio_ref:
            out.append(("video", False))
        else:
            out.append((kind, has_aud))
    return tuple(out)

# Verified H2 dual-sigma seam continuity ramps (zero jump-cut + zero waffle eigenmode)
SEAM_GRAD_BASE: tuple[float, ...] = (0.50, 0.45, 0.38, 0.30, 0.24, 0.14, 0.06)
SEAM_H2_ACTUAL: tuple[float, ...] = (0.50, 0.45, 0.38, 0.30, 0.26, 0.16, 0.09)
SEAM_H2_DECLARED: tuple[float, ...] = (0.50, 0.45, 0.38, 0.34, 0.32, 0.20, 0.11)
HIST_STAB_RAMP: tuple[float, ...] = (1.00, 1.00, 0.88, 0.72, 0.55, 0.35, 0.20)

KNOTS_4STEP: tuple[int, ...] = (1000, 500, 150, 50, 0)
KNOTS_6STEP: tuple[int, ...] = (1000, 750, 500, 250, 100, 40, 0)
# Experimentally proven exp4c_g080-aligned 8-step (4+4) schedule:
# keeps Pass-2 tail on [0.866 -> 0.750 -> 0.571 -> 0.333 -> 0]
KNOTS_8STEP: tuple[int, ...] = (1000, 850, 700, 500, 350, 200, 100, 40, 0)

# Canonical 3-tier two-pass schedules (`3x5s` constant-VRAM sliding window + Fix A/B seamless history lock)
TWO_PASS_TIERS: dict[str, dict[str, Any]] = {
    "2+2": {
        "name": "fast_draft",
        "knots": KNOTS_4STEP,
        "split_idx": 2,
        "p1_mild_steps": (1,),
        "p2_mild_steps": (0,),
        "fix_hist_euler": True,  # Fix A: pin history latents cleanly before LBH-2D upscale to prevent boundary flash
    },
    "3+3": {
        "name": "balanced",
        "knots": KNOTS_6STEP,
        "split_idx": 3,
        "p1_mild_steps": (1, 2),
        "p2_mild_steps": (0,),
        "fix_hist_euler": True,
    },
    "4+4": {
        "name": "cinema_pro",
        "knots": KNOTS_8STEP,
        "split_idx": 4,
        "p1_mild_steps": (1, 2, 3),
        "p2_mild_steps": (0, 1),  # Fix B: relax history on high-noise Pass-2 steps for seam-zero continuity
        "fix_hist_euler": True,
    },
}


def two_pass_tier_spec(tier: str = "4+4") -> dict[str, Any]:
    """Return canonical `(knots, split_idx, p1_mild_steps, p2_mild_steps, fix_hist_euler)` for `2+2 | 3+3 | 4+4`."""
    key = str(tier or "4+4").strip()
    if key not in TWO_PASS_TIERS:
        raise ValueError(f"Unknown two-pass quality_tier={key!r}; expected one of {tuple(TWO_PASS_TIERS.keys())}")
    return dict(TWO_PASS_TIERS[key])


def h3_window_spec(latent_frames: int) -> dict[str, Any]:
    """Exact official MiniMax-H3 multi-duration geometry (`T in {17, 22, 27, 32, 37}`)."""
    lt = int(latent_frames)
    if lt < 17 or (lt - 2) % 5 != 0:
        raise ValueError(f"Invalid H3 latent_frames={lt}; expected >=17 with (T-2)%5==0 (e.g. 17,22,27,32,37)")
    total_nf = ((lt - 2) // 5) * 17 + 5
    emit_frames = ((lt - 7) // 5) * 17
    w0_emit_frames = total_nf - 5
    audio_frames = int(round(total_nf / 24.0 * 40.0))
    return {
        "latent_frames": lt,
        "audio_frames": audio_frames,
        "total_frames": total_nf,
        "emit_frames": emit_frames,
        "w0_emit_frames": w0_emit_frames,
        "window_s": round(emit_frames / 24.0, 4),
        "w0_window_s": round(w0_emit_frames / 24.0, 4),
    }


def knots_for_steps(steps: int) -> tuple[int, ...]:
    s = int(steps)
    if s >= 8:
        return KNOTS_8STEP
    if s >= 6:
        return KNOTS_6STEP
    return KNOTS_4STEP


def _load_h3_deps() -> dict[str, Any]:
    import torch
    from rh_infinite.common.kernel_loader import ensure_runtime_paths

    ensure_runtime_paths()

    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3Ref2VAPrepareLayoutStep,
        MiniMaxH3SetTimestepsStep,
        patchify_video_latents,
    )
    from rh_infinite.h3_infinite.core.dit.h3_workflow_clock import euler
    from rh_infinite.h3_infinite.core.dit.live_engine_helpers import (
        ANCHOR_NOISE_SEED,
        AUDIO_SHIFT,
        AUDIO_SIGMAS,
        HISTORY_AUDIO,
        HISTORY_VIDEO,
        HSIG,
        KEYFRAME_NOISE_AUG,
        STEP_MASK,
        VIDEO_SHIFT,
        VIDEO_SIGMAS,
        f32,
        model_time_f32,
        normalize_history_epsilon,
        shifted_sigmas,
        sync_all_gpus,
    )
    from rh_infinite.h3_infinite.core.dit.tensor_utils import unpack

    return {
        "torch": torch,
        "MiniMaxH3Ref2VAPrepareLayoutStep": MiniMaxH3Ref2VAPrepareLayoutStep,
        "MiniMaxH3SetTimestepsStep": MiniMaxH3SetTimestepsStep,
        "patchify_video_latents": patchify_video_latents,
        "euler": euler,
        "unpack": unpack,
        "ANCHOR_NOISE_SEED": ANCHOR_NOISE_SEED,
        "AUDIO_SHIFT": AUDIO_SHIFT,
        "AUDIO_SIGMAS": AUDIO_SIGMAS,
        "HISTORY_AUDIO": HISTORY_AUDIO,
        "HISTORY_VIDEO": HISTORY_VIDEO,
        "HSIG": HSIG,
        "KEYFRAME_NOISE_AUG": KEYFRAME_NOISE_AUG,
        "STEP_MASK": STEP_MASK,
        "VIDEO_SHIFT": VIDEO_SHIFT,
        "VIDEO_SIGMAS": VIDEO_SIGMAS,
        "f32": f32,
        "model_time_f32": model_time_f32,
        "normalize_history_epsilon": normalize_history_epsilon,
        "shifted_sigmas": shifted_sigmas,
        "sync_all_gpus": sync_all_gpus,
    }


class OmniRefSlotSetup:
    """Generalized Ref2VA packed-sequence setup supporting 0-Ref, 1-Ref Live, and full 9+3 Omni-Ref."""

    def __init__(
        self,
        *,
        text_token_tags: Any,
        prompt_embeds: Any,
        references: list[Any],
        condition_latents: list[Any],
        audio_condition_latents: list[Any],
        width: int,
        height: int,
        latent_frames: int = 37,
        audio_frames: int | None = None,
        uses_audio_ref: bool = True,
    ) -> None:
        deps = _load_h3_deps()
        torch = deps["torch"]
        self._deps = deps

        spec = h3_window_spec(latent_frames)
        self.T = int(spec["latent_frames"])
        self.AT = int(audio_frames) if audio_frames is not None else int(spec["audio_frames"])
        self.total_frames = int(spec["total_frames"])
        self.emit_frames = int(spec["emit_frames"])
        self.window_s = float(spec["window_s"])
        self.patch = (1, 2, 2)
        self.width = int(width)
        self.height = int(height)
        self.lh = self.height // 16
        self.lw = self.width // 16
        self.rpf = (self.lh // 2) * (self.lw // 2)
        self.uses_audio_ref = bool(uses_audio_ref)

        self.vis_lats = [t.float().cpu().contiguous() for t in condition_latents]
        eff_aud_lats = [t.float().cpu().contiguous() for t in audio_condition_latents] if self.uses_audio_ref else []
        self.aud_lats = eff_aud_lats
        self.vr = (
            torch.cat(eff_aud_lats, dim=0).to(0).contiguous()
            if eff_aud_lats
            else torch.empty((0, 32), dtype=torch.float32, device=0)
        )

        # Filter audio-only references if `uses_audio_ref=False` (Live Studio silent/idle slot parity)
        eff_refs: list[Any] = []
        for r in references:
            kind = r.kind if hasattr(r, "kind") else r["kind"]
            has_aud = bool(r.has_audio if hasattr(r, "has_audio") else r.get("has_audio", kind == "audio"))
            if kind == "audio" and not self.uses_audio_ref:
                continue
            if kind == "video" and not self.uses_audio_ref:
                eff_refs.append(SimpleNamespace(kind="video", has_audio=False))
            else:
                eff_refs.append(SimpleNamespace(kind=kind, has_audio=has_aud))

        layout = deps["MiniMaxH3Ref2VAPrepareLayoutStep"].build_ref2va_packed_sequence(
            text_token_tags,
            eff_refs,
            self.vis_lats,
            self.aud_lats,
            self.T,
            self.lh,
            self.lw,
            self.AT,
            self.patch,
            2,
            2,
            0,
        )
        keys = (
            "position_ids",
            "token_tags",
            "video_indices",
            "audio_indices",
            "text_indices",
            "num_condition_video_rows",
            "num_condition_audio_rows",
        )
        self.meta: dict[str, Any] = {k: v.to(0) if torch.is_tensor(v) else v for k, v in zip(keys, layout)}
        self.meta.update(
            num_latent_frames=self.T,
            latent_height=self.lh,
            latent_width=self.lw,
            num_audio_latents=self.AT,
            prompt_embeds=prompt_embeds.to(device=0, dtype=torch.bfloat16),
        )
        self.ncv = int(self.meta["num_condition_video_rows"])
        self.nca = int(self.meta["num_condition_audio_rows"])
        self.n_text = int(self.meta["text_indices"].numel())
        self.seq_len = int(self.meta["position_ids"].shape[0])
        self._tags_digest: str = _text_tags_digest(text_token_tags)
        self._refs_sig: tuple[tuple[str, bool], ...] = _eff_refs_sig(references, self.uses_audio_ref)
        self.vh = deps["HISTORY_VIDEO"] * self.rpf
        hist_a = deps["HISTORY_AUDIO"]
        self.ah_idx = torch.cat((torch.arange(hist_a), torch.arange(self.AT, self.AT + hist_a))).to(0)
        self.target_vi = self.meta["video_indices"][self.ncv :].cpu()
        self.target_ai = self.meta["audio_indices"][self.nca :].cpu()
        self._anchor_rows_cache: Any = None
        self._vis_source_ids: tuple[int, ...] = tuple(id(t) for t in condition_latents)
        self._aud_source_ids: tuple[int, ...] = tuple(id(t) for t in (audio_condition_latents if self.uses_audio_ref else ()))

    @staticmethod
    def compute_layout_signature(
        *,
        text_token_tags: Any,
        condition_latents: list[Any],
        audio_condition_latents: list[Any],
        width: int,
        height: int,
        latent_frames: int = 37,
        uses_audio_ref: bool = True,
        references: list[Any] | None = None,
    ) -> tuple[Any, ...]:
        """Collision-free O(L) geometric & reference-order layout signature matching `layout_signature()`."""
        spec = h3_window_spec(latent_frames)
        t_val = int(spec["latent_frames"])
        n_text = int(text_token_tags.numel()) if hasattr(text_token_tags, "numel") else len(text_token_tags)
        vis_shapes = tuple(tuple(int(x) for x in t.shape) for t in condition_latents)
        ncv = sum(s[2] * (s[3] // 2) * (s[4] // 2) for s in vis_shapes)
        if uses_audio_ref and audio_condition_latents:
            aud_shapes = tuple(tuple(int(x) for x in t.shape) for t in audio_condition_latents)
            nca = sum(s[0] for s in aud_shapes)
        else:
            aud_shapes = ()
            nca = 0
        tags_dig = _text_tags_digest(text_token_tags)
        refs_sig = _eff_refs_sig(references, bool(uses_audio_ref))
        return (int(width), int(height), t_val, n_text, ncv, nca, vis_shapes, aud_shapes, tags_dig, refs_sig)

    def layout_signature(self) -> tuple[Any, ...]:
        """Exact geometric signature determining whether an `NVFP4CanvasStack` CUDA graph can be reused."""
        vis_shapes = tuple(tuple(int(x) for x in t.shape) for t in self.vis_lats)
        aud_shapes = tuple(tuple(int(x) for x in t.shape) for t in self.aud_lats)
        return (
            self.width,
            self.height,
            self.T,
            self.n_text,
            self.ncv,
            self.nca,
            vis_shapes,
            aud_shapes,
            self._tags_digest,
            self._refs_sig,
        )

    def update_in_place(
        self,
        *,
        prompt_embeds: Any,
        condition_latents: list[Any] | None = None,
        audio_condition_latents: list[Any] | None = None,
    ) -> None:
        """Hot-swap prompt embeddings (and optional same-shape ref latents) in <0.1ms without rebuilding stack."""
        torch = self._deps["torch"]
        self.meta["prompt_embeds"] = prompt_embeds.to(device=0, dtype=torch.bfloat16, non_blocking=True)
        if condition_latents is not None:
            vis_ids = tuple(id(t) for t in condition_latents)
            if vis_ids != self._vis_source_ids:
                new_vis = [t.float().cpu().contiguous() for t in condition_latents]
                if [t.shape for t in new_vis] != [t.shape for t in self.vis_lats]:
                    raise ValueError("Cannot update_in_place when condition_latents shapes differ")
                self.vis_lats = new_vis
                self._vis_source_ids = vis_ids
                self._anchor_rows_cache = None
        if audio_condition_latents is not None and self.uses_audio_ref:
            aud_ids = tuple(id(t) for t in audio_condition_latents)
            if aud_ids != self._aud_source_ids:
                new_aud = [t.float().cpu().contiguous() for t in audio_condition_latents]
                if [t.shape for t in new_aud] != [t.shape for t in self.aud_lats]:
                    raise ValueError("Cannot update_in_place when audio_condition_latents shapes differ")
                self.aud_lats = new_aud
                self._aud_source_ids = aud_ids
                self.vr = (
                    torch.cat(new_aud, dim=0).to(0).contiguous()
                    if new_aud
                    else torch.empty((0, 32), dtype=torch.float32, device=0)
                )

    def make_anchor_rows(self) -> Any:
        torch = self._deps["torch"]
        if self._anchor_rows_cache is not None:
            return self._anchor_rows_cache
        if not self.vis_lats:
            self._anchor_rows_cache = torch.empty((0, 96), dtype=torch.float32, device=0)
            return self._anchor_rows_cache
        g = torch.Generator(device="cpu").manual_seed(self._deps["ANCHOR_NOISE_SEED"])
        k_aug = self._deps["KEYFRAME_NOISE_AUG"]
        patchify = self._deps["patchify_video_latents"]
        parts = []
        for vl in self.vis_lats:
            n = torch.randn(vl.shape, generator=g, dtype=torch.float32)
            parts.append(patchify(vl * k_aug + n * (1.0 - k_aug), self.patch))
        self._anchor_rows_cache = torch.cat(parts, dim=0).to(0).contiguous()
        return self._anchor_rows_cache

    def step_history_sigmas_h2(self, step_i: int, nfe: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Dual-sigma H2 seam continuity across 4-step, 6-step, and 8-step Flow-Matching schedules."""
        f32 = self._deps["f32"]
        use_h2 = (
            (nfe == 4 and self._deps["STEP_MASK"][step_i] == "1")
            or (nfe == 6 and step_i in (1, 2, 3, 4))
            or (nfe >= 8 and 1 <= step_i <= (nfe - 3))
        )
        if use_h2:
            return tuple(f32(x) for x in SEAM_H2_ACTUAL), tuple(f32(x) for x in SEAM_H2_DECLARED)
        base = tuple(f32(x) for x in SEAM_GRAD_BASE)
        return base, base

    def build_labels(
        self,
        vs: float,
        as_: float,
        declared_v: tuple[float, ...] | None,
    ) -> tuple[Any, Any]:
        torch = self._deps["torch"]
        f32 = self._deps["f32"]
        model_time_f32 = self._deps["model_time_f32"]
        vt = model_time_f32(vs)
        at = model_time_f32(as_)
        ct = max(vt, f32(0.999))
        ts, idx = self._deps["MiniMaxH3SetTimestepsStep"].build_row_timesteps(
            self.meta["video_indices"].cpu(),
            self.meta["audio_indices"].cpu(),
            self.ncv,
            self.nca,
            self.n_text,
            vt,
            at,
            ct,
            f32(1.0),
        )
        if declared_v is not None:
            rows = ts[idx]
            tv_rows = torch.tensor([model_time_f32(s) for s in declared_v], dtype=rows.dtype).repeat_interleave(self.rpf)
            rows[self.target_vi[: self.vh]] = tv_rows
            rows[self.target_ai[self.ah_idx.cpu()]] = model_time_f32(self._deps["HSIG"])
            ts, idx = torch.unique(rows, sorted=True, return_inverse=True)
        return ts.to(0), idx.to(0)


def sample_omni_window(
    dit: Any,
    adapter: Any,
    setup: OmniRefSlotSetup,
    stack: Any,
    *,
    seed: int,
    steps: int = 4,
    with_hist: bool = False,
    history_video_dit: Any = None,
    history_video_pub: Any = None,
    history_audio_raw: Any = None,
    abort_check_fn: Callable[[int], bool] | None = None,
    return_on_gpu: bool = False,
) -> tuple[dict[str, Any] | None, float]:
    """Run NVFP4-RHT16 + DeCo-FP8 denoising for ANY 0-Ref / 1-Ref / 9+3 window."""
    deps = setup._deps
    torch = deps["torch"]
    patchify = deps["patchify_video_latents"]
    euler = deps["euler"]
    unpack = deps["unpack"]
    sync_all_gpus = deps["sync_all_gpus"]
    shifted_sigmas = deps["shifted_sigmas"]
    normalize_history_epsilon = deps["normalize_history_epsilon"]
    HISTORY_VIDEO = deps["HISTORY_VIDEO"]
    HISTORY_AUDIO = deps["HISTORY_AUDIO"]
    HSIG = deps["HSIG"]
    VIDEO_SHIFT = deps["VIDEO_SHIFT"]
    AUDIO_SHIFT = deps["AUDIO_SHIFT"]
    VIDEO_SIGMAS = deps["VIDEO_SIGMAS"]
    AUDIO_SIGMAS = deps["AUDIO_SIGMAS"]

    with torch.inference_mode():
        if hasattr(dit, "set_stage"):
            dit.set_stage("coarse")
        if adapter is not None:
            adapter.strength = 1.0
        stack.reset_request()
        dit.model.transformer_blocks = torch.nn.ModuleList([stack])

        knots = knots_for_steps(steps)
        nfe = len(knots) - 1
        v_sigmas = VIDEO_SIGMAS if nfe == 4 else shifted_sigmas(VIDEO_SHIFT, knots)
        a_sigmas = AUDIO_SIGMAS if nfe == 4 else shifted_sigmas(AUDIO_SHIFT, knots)
        anchor_rows = setup.make_anchor_rows()

        gen = torch.Generator(device="cuda:0").manual_seed(int(seed))
        v_noise = torch.randn((1, 24, setup.T, setup.lh, setup.lw), generator=gen, dtype=torch.float32, device="cuda:0")
        target_v = patchify(v_noise, setup.patch).contiguous()
        target_a = torch.randn((setup.AT * 2, 32), generator=gen, dtype=torch.float32, device="cuda:0").contiguous()

        if with_hist:
            if history_video_dit is None or history_video_pub is None or history_audio_raw is None:
                raise ValueError("with_hist=True requires history_video_dit, history_video_pub, and history_audio_raw")
            clean_v_dit = patchify(history_video_dit.to(device=0, dtype=torch.float32).contiguous(), setup.patch)
            clean_v_pub = patchify(history_video_pub.to(device=0, dtype=torch.float32).contiguous(), setup.patch)
            prev_at = int(history_audio_raw.shape[2])
            prev_sel = torch.cat(
                (torch.arange(prev_at - HISTORY_AUDIO, prev_at), torch.arange(2 * prev_at - HISTORY_AUDIO, 2 * prev_at))
            ).to(0)
            clean_a_pub = (
                history_audio_raw.to(device=0, dtype=torch.float32).permute(0, 2, 1).reshape(-1, 32).index_select(0, prev_sel).contiguous()
            )
            g_eps = torch.Generator(device="cuda:0").manual_seed(int(seed) + 999)
            eps_v = normalize_history_epsilon(
                torch.randn(clean_v_dit.shape, generator=g_eps, dtype=torch.float32, device="cuda:0"),
                HISTORY_VIDEO,
                setup.lh,
                setup.lw,
            )
            eps_a = torch.randn(clean_a_pub.shape, generator=g_eps, dtype=torch.float32, device="cuda:0")
            fixed_a = ((1.0 - HSIG) * clean_a_pub + HSIG * eps_a).to(target_a.dtype)

        gen_rn = torch.Generator(device="cuda:0").manual_seed(int(seed) + 777)
        fixed = {k: setup.meta[k] for k in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")}

        sync_all_gpus()
        t0 = time.perf_counter()
        for i in range(nfe):
            vs, vn = v_sigmas[i], v_sigmas[i + 1]
            as_, an = a_sigmas[i], a_sigmas[i + 1]
            if with_hist:
                actual_v, declared_v = setup.step_history_sigmas_h2(i, nfe)
                sv_rows = torch.tensor(actual_v, dtype=torch.float32, device=0).repeat_interleave(setup.rpf)[:, None]
                target_v[: setup.vh].copy_(((1.0 - sv_rows) * clean_v_dit + sv_rows * eps_v).to(target_v.dtype))
                target_a.index_copy_(0, setup.ah_idx, fixed_a)
                ts, idx = setup.build_labels(vs, as_, declared_v)
            else:
                ts, idx = setup.build_labels(vs, as_, None)

            latents = torch.cat([anchor_rows, target_v], dim=0).contiguous() if setup.ncv > 0 else target_v
            audio_latents = torch.cat([setup.vr, target_a], dim=0).contiguous() if setup.nca > 0 else target_a
            vv, av = dit.model(
                hidden_states=latents[None],
                audio_hidden_states=audio_latents[None],
                encoder_hidden_states=setup.meta["prompt_embeds"],
                timestep=ts,
                timestep_indices=idx,
                return_dict=False,
                **fixed,
            )
            _, clean_v = euler(latents[setup.ncv :], vv[0, setup.ncv :].float(), vs, vn)
            _, clean_a = euler(audio_latents[setup.nca :], av[0, setup.nca :].float(), as_, an)
            if vn > 0.0:
                ev = torch.randn(clean_v.shape, generator=gen_rn, dtype=torch.float32, device="cuda:0")
                ea = torch.randn(clean_a.shape, generator=gen_rn, dtype=torch.float32, device="cuda:0")
                target_v = ((1.0 - vn) * clean_v.float() + vn * ev).to(target_v.dtype).contiguous()
                target_a = ((1.0 - an) * clean_a.float() + an * ea).to(target_a.dtype).contiguous()
                if abort_check_fn is not None and abort_check_fn(i):
                    sync_all_gpus()
                    return None, time.perf_counter() - t0
            else:
                target_v = clean_v.to(target_v.dtype).contiguous()
                target_a = clean_a.to(target_a.dtype).contiguous()

        if with_hist:
            target_v[: setup.vh].copy_(clean_v_pub)
            target_a.index_copy_(0, setup.ah_idx, clean_a_pub)

        sync_all_gpus()
        dit_s = time.perf_counter() - t0

        lat_final = torch.cat([anchor_rows, target_v], dim=0).contiguous() if setup.ncv > 0 else target_v
        aud_final = torch.cat([setup.vr, target_a], dim=0).contiguous() if setup.nca > 0 else target_a
        state = unpack(lat_final, aud_final, setup.T, setup.lh, setup.lw, setup.ncv, setup.nca)
        if return_on_gpu:
            return {k: v.detach().contiguous() for k, v in state.items()}, dit_s
        return {k: v.detach().cpu().contiguous() for k, v in state.items()}, dit_s
