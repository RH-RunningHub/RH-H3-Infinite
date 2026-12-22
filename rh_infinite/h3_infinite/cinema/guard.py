"""Closed-Loop Quality Guard & Multimodal VLM Continuity Observer (`guard.py`).

Three-layer verification for every generated Cinema window:
  - L0 Physics Gate (<30ms, zero API key required): black/frozen frame check, sharpness score,
    audio RMS & clipping, and dialogue presence check.
  - L1 Best-of-2 Candidate Ranker: compares candidates on sharpness, temporal naturalness, and VLM score.
  - L2 Multimodal VLM Observer (optional, cleanly disabled by `--no-vlm-guard`): compares keyframes
    against `AssetRegistry` anchors and writes observed end-frame continuity state into `WorldState`.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .anchor_harvester import select_best_keyframe_index
from .director import CinemaLLMClient
from .schema import AssetRegistry, WindowPlan, WorldState


@dataclass
class GuardResult:
    passed: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    vlm_observation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 2),
            "reasons": self.reasons,
            "metrics": self.metrics,
            "vlm_observation": self.vlm_observation,
        }


VLM_OBSERVER_SYSTEM = """You are a strict Film Continuity & Visual QC Supervisor.
You are shown the generated keyframe(s) of a cinema shot (and optionally reference anchor image(s) before it).
Evaluate:
1. `quality_score` (0-100): sharpness, coherent anatomy/faces, natural framing, absence of severe glitches/artifacts.
2. `identity_score` (0-100): consistency with any provided reference anchor images (100 if no anchor provided).
3. `pass` (boolean): true unless there is severe visual corruption, wrong subject identity (<55), or completely broken framing.
4. `observed_end_state`: 1 concise English sentence describing exact final character poses, gaze direction, held props, and lighting to feed into the NEXT shot's continuity.
5. `defect_reason`: empty string if passed, else brief concrete reason.

Output ONLY valid JSON:
{
  "quality_score": 88,
  "identity_score": 90,
  "pass": true,
  "observed_end_state": "...",
  "lighting_notes": "...",
  "defect_reason": ""
}"""


def evaluate_l0_physics(
    *,
    win: WindowPlan,
    rgb: np.ndarray,
    wav: np.ndarray,
    sr: int = 32000,
    audio_cut_frames: int = 0,
    fps: int = 24,
) -> GuardResult:
    """Fast (<30ms) deterministic L0 physics gate."""
    reasons: list[str] = []
    if rgb is None or len(rgb) < 4:
        return GuardResult(passed=False, score=0.0, reasons=["empty_video"])

    mean_luma = float(rgb[:, ::4, ::4, :].mean())
    diffs = np.abs(rgb[1::4].astype(np.float32) - rgb[:-1:4].astype(np.float32)).mean(axis=(1, 2, 3))
    motion_l1 = float(diffs.mean()) if len(diffs) else 0.0
    best_i, sharp = select_best_keyframe_index(rgb)

    w = wav.astype(np.float32)
    if w.ndim == 3:
        w = w[0]
    if audio_cut_frames > 0:
        cut_n = int(round(audio_cut_frames * sr / float(fps)))
        if w.ndim == 2 and w.shape[1] > cut_n:
            w = w[:, cut_n:]
        elif w.ndim == 1 and w.shape[0] > cut_n:
            w = w[cut_n:]
    mono = 0.5 * (w[0] + w[1]) if (w.ndim == 2 and w.shape[0] == 2) else w.reshape(-1)
    rms = float(np.sqrt(np.mean(mono**2) + 1e-12))
    rms_db = 20.0 * float(np.log10(rms))
    peak = float(np.max(np.abs(mono)) + 1e-12)

    score = 75.0
    if mean_luma < 8.0 or mean_luma > 247.0:
        reasons.append(f"extreme_exposure:{mean_luma:.1f}")
        score -= 40.0
    if motion_l1 < 0.15:
        reasons.append(f"frozen_video:{motion_l1:.3f}")
        score -= 35.0
    elif motion_l1 > 32.0:
        reasons.append(f"chaotic_flicker:{motion_l1:.2f}")
        score -= 25.0
    if sharp < 8.0:
        reasons.append(f"extreme_blur:{sharp:.1f}")
        score -= 25.0
    else:
        score += min(15.0, sharp / 30.0)

    if win.audio_mode in ("on_screen_speech", "off_screen_voiceover") and win.dialogue_turns:
        if rms_db < -42.0:
            reasons.append(f"missing_dialogue_audio:{rms_db:.1f}dBFS")
            score -= 25.0
    if peak > 0.999 and rms_db > -6.0:
        reasons.append(f"audio_clipping:{rms_db:.1f}dBFS")
        score -= 15.0

    passed = len(reasons) == 0
    return GuardResult(
        passed=passed,
        score=max(0.0, min(100.0, score)),
        reasons=reasons,
        metrics={
            "mean_luma": round(mean_luma, 1),
            "motion_l1": round(motion_l1, 3),
            "sharpness": round(sharp, 2),
            "best_frame_idx": best_i,
            "audio_rms_dbfs": round(rms_db, 2),
            "audio_peak": round(peak, 4),
        },
    )


class CinemaQualityGuard:
    """Combined L0 Physics + optional L2 Multimodal VLM Continuity Guard."""

    def __init__(self, llm: CinemaLLMClient | None = None, *, enable_vlm: bool = True) -> None:
        self.llm = llm
        self.enable_vlm = bool(enable_vlm and llm is not None)

    def inspect_window(
        self,
        *,
        win: WindowPlan,
        rgb: np.ndarray,
        wav: np.ndarray,
        registry: AssetRegistry,
        world_state: WorldState,
        sr: int = 32000,
        audio_cut_frames: int = 0,
        mutate_world_state: bool = True,
    ) -> GuardResult:
        l0 = evaluate_l0_physics(win=win, rgb=rgb, wav=wav, sr=sr, audio_cut_frames=audio_cut_frames)
        if not l0.passed or not self.enable_vlm or self.llm is None:
            return l0

        try:
            best_i = int(l0.metrics.get("best_frame_idx", len(rgb) // 2))
            anchor_paths: list[Path] = []
            for vb in win.refs.visuals[:2]:
                rec = registry.get(vb.asset_id)
                if rec and rec.is_ready():
                    anchor_paths.append(Path(rec.path))

            with tempfile.TemporaryDirectory(prefix="h3_vlm_") as td:
                kf_p = Path(td) / "keyframe.jpg"
                end_p = Path(td) / "endframe.jpg"
                # Aspect-preserving downscale (never squash 9:16 portrait frames into 672x384!)
                kf_im = Image.fromarray(rgb[best_i])
                kf_im.thumbnail((672, 672), Image.Resampling.LANCZOS)
                kf_im.save(kf_p, quality=85)
                end_im = Image.fromarray(rgb[-1])
                end_im.thumbnail((672, 672), Image.Resampling.LANCZOS)
                end_im.save(end_p, quality=85)

                img_list: list[str | Path] = []
                desc_imgs: list[str] = []
                for idx, ap in enumerate(anchor_paths, start=1):
                    img_list.append(ap)
                    desc_imgs.append(f"Image {len(img_list)}: Reference anchor #{idx}")
                img_list.append(kf_p)
                desc_imgs.append(f"Image {len(img_list)}: Generated shot main keyframe")
                img_list.append(end_p)
                desc_imgs.append(f"Image {len(img_list)}: Generated shot final frame")

                u_prompt = f"Shot intent: {win.visual_beat}\nImages provided:\n" + "\n".join(desc_imgs)
                obs, dt = self.llm.vision_json(VLM_OBSERVER_SYSTEM, u_prompt, img_list, timeout_s=15.0)
                q_s = float(obs.get("quality_score", 80.0))
                id_s = float(obs.get("identity_score", 85.0))
                vlm_pass = bool(obs.get("pass", True)) and q_s >= 55.0 and id_s >= 50.0
                combined_score = 0.35 * l0.score + 0.35 * q_s + 0.30 * id_s
                l0.vlm_observation = dict(obs)
                l0.metrics["vlm_s"] = round(dt, 2)
                l0.metrics["vlm_quality"] = round(q_s, 1)
                l0.metrics["vlm_identity"] = round(id_s, 1)
                l0.score = round(combined_score, 2)
                if not vlm_pass:
                    l0.passed = False
                    l0.reasons.append(f"vlm_reject:{obs.get('defect_reason', 'low_quality')}")
                elif mutate_world_state:
                    if obs.get("observed_end_state"):
                        world_state.last_visual_summary = str(obs["observed_end_state"])
                    if obs.get("lighting_notes"):
                        world_state.lighting_notes = str(obs["lighting_notes"])
        except Exception as exc:
            l0.metrics["vlm_skipped"] = str(exc)[:120]

        return l0
