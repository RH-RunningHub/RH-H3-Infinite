"""Zero-External-Dependency Visual & Vocal Anchor Harvester (`anchor_harvester.py`).

Extracts sharpest visual keyframes (`assets_harvested/<asset_id>.png`) — including intra-window
`[Shot 2]` close-up harvesting for Cross-`CUT` 2-Ref closed-loop `<Picture 2>` identity lock —
and cleanest 1.5–4.0s VAD speech anchors (`assets_harvested/<voice_asset_id>.wav`) into `AssetRegistry`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image

from .schema import AssetRegistry, WindowPlan


def _laplacian_sharpness(rgb_frame: np.ndarray) -> float:
    """Fast pure-NumPy 4-neighbor Laplacian variance focus metric (higher = sharper)."""
    gray = (
        0.299 * rgb_frame[..., 0].astype(np.float32)
        + 0.587 * rgb_frame[..., 1].astype(np.float32)
        + 0.114 * rgb_frame[..., 2].astype(np.float32)
    )
    g = gray[::2, ::2]
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.var(lap))


def select_best_keyframe_index(rgb: np.ndarray, *, skip_edge_ratio: float = 0.12) -> tuple[int, float]:
    """Select the sharpest, well-exposed frame avoiding motion-blur edges."""
    n = len(rgb)
    if n <= 2:
        return 0, _laplacian_sharpness(rgb[0]) if n > 0 else 0.0
    lo = max(1, int(n * skip_edge_ratio))
    hi = min(n - 1, int(n * (1.0 - skip_edge_ratio)))
    if hi <= lo:
        lo, hi = 0, n
    step = max(1, (hi - lo) // 12)
    best_i = lo
    best_score = -1.0
    for i in range(lo, hi, step):
        fr = rgb[i]
        sharp = _laplacian_sharpness(fr)
        mean_luma = float(fr.mean())
        exp_mult = 1.0 if 20.0 <= mean_luma <= 235.0 else 0.5
        score = sharp * exp_mult
        if score > best_score:
            best_score = score
            best_i = i
    return best_i, round(best_score, 2)


def extract_clean_voice_anchor_wav(
    wav: np.ndarray,
    *,
    sr: int = 32000,
    min_sec: float = 1.5,
    max_sec: float = 4.0,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Extract cleanest contiguous speech segment `(2, N)` via short-time RMS energy VAD."""
    w = wav.astype(np.float32)
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 1:
        w = np.stack([w, w], axis=0)
    elif w.ndim == 2 and w.shape[0] != 2 and w.shape[1] == 2:
        w = w.T

    n_samp = w.shape[1]
    if n_samp < int(min_sec * sr):
        return None, {"ok": False, "reason": "wav_too_short"}

    mono = 0.5 * (w[0] + w[1])
    hop = max(1, int(0.025 * sr))
    n_frames = n_samp // hop
    if n_frames < 8:
        return None, {"ok": False, "reason": "too_few_frames"}

    rms_env = np.sqrt(np.mean(mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms_env, 95))
    if peak_rms < 0.012:
        return None, {"ok": False, "reason": "too_quiet", "peak_rms": round(peak_rms, 5)}

    thresh = max(0.008, peak_rms * 0.22)
    active = np.where(rms_env >= thresh)[0]
    if len(active) == 0:
        return None, {"ok": False, "reason": "no_active_speech"}

    start_s = max(0, (int(active[0]) - 4) * hop)
    end_s = min(n_samp, (int(active[-1]) + 6) * hop)
    max_n = int(max_sec * sr)
    min_n = int(min_sec * sr)
    if (end_s - start_s) > max_n:
        win_f = max_n // hop
        csum = np.concatenate([[0.0], np.cumsum(rms_env)])
        best_f = int(np.argmax(csum[win_f:] - csum[:-win_f]))
        start_s = best_f * hop
        end_s = min(n_samp, start_s + max_n)
    elif (end_s - start_s) < min_n:
        mid = (start_s + end_s) // 2
        start_s = max(0, mid - min_n // 2)
        end_s = min(n_samp, start_s + min_n)
        start_s = max(0, end_s - min_n)

    seg = w[:, start_s:end_s].copy()
    fade = min(int(0.01 * sr), seg.shape[1] // 8)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        seg[:, :fade] *= ramp[None, :]
        seg[:, -fade:] *= ramp[::-1][None, :]

    seg_rms = float(np.sqrt(np.mean(seg**2) + 1e-12))
    return seg, {
        "ok": True,
        "duration_s": round(seg.shape[1] / sr, 3),
        "rms_dbfs": round(20.0 * float(np.log10(seg_rms)), 2),
        "start_s": round(start_s / sr, 3),
    }


class AnchorHarvester:
    """Extracts & locks visual keyframes and VAD voice anchors into `AssetRegistry` after debut shots."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = Path(project_dir)
        self.harvest_dir = self.project_dir / "assets_harvested"
        self.harvest_dir.mkdir(parents=True, exist_ok=True)

    def harvest_after_window(
        self,
        *,
        win: WindowPlan,
        rgb: np.ndarray,
        wav: np.ndarray,
        registry: AssetRegistry,
        sr: int = 32000,
        fps: int = 24,
        audio_cut_frames: int = 0,
        refresh_non_locked: bool = False,
    ) -> dict[str, Any]:
        """Harvest `pending_bootstrap` visual & vocal assets (and optionally refresh auto-harvested `<Picture 2>`)."""
        harvested: dict[str, Any] = {"visuals": {}, "audios": {}, "best_frame_idx": 0}
        if len(rgb) == 0:
            return harvested

        eff_wav = wav
        if audio_cut_frames > 0:
            cut_n = int(round(audio_cut_frames * sr / float(fps)))
            w_tmp = np.asarray(wav, dtype=np.float32)
            if w_tmp.ndim == 3:
                w_tmp = w_tmp[0]
            if w_tmp.ndim == 2 and w_tmp.shape[0] == 2 and w_tmp.shape[1] > cut_n + sr // 2:
                eff_wav = w_tmp[:, cut_n:]
            elif w_tmp.ndim == 2 and w_tmp.shape[1] == 2 and w_tmp.shape[0] > cut_n + sr // 2:
                eff_wav = w_tmp[cut_n:, :]

        best_i, sharp = select_best_keyframe_index(rgb)
        has_shot2 = bool(win.sub_shots) or ("[Shot 2]" in (win.visual_beat or ""))
        shot2_i, shot2_sharp = best_i, sharp
        if has_shot2 and len(rgb) >= 24:
            half_idx = int(len(rgb) * 0.56)
            rel_i, shot2_sharp = select_best_keyframe_index(rgb[half_idx:], skip_edge_ratio=0.08)
            shot2_i = half_idx + rel_i
        harvested["best_frame_idx"] = best_i
        harvested["shot2_frame_idx"] = shot2_i
        harvested["sharpness"] = sharp

        shots_dir = self.project_dir / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = shots_dir / f"w{win.window_id:03d}_thumb.png"
        shot2_path = shots_dir / f"w{win.window_id:03d}_shot2.png"
        end_path = shots_dir / f"w{win.window_id:03d}_end.png"
        Image.fromarray(rgb[best_i]).save(thumb_path)
        if shot2_i == best_i:
            import shutil

            shutil.copy2(thumb_path, shot2_path)
        else:
            Image.fromarray(rgb[shot2_i]).save(shot2_path)
        Image.fromarray(rgb[-1]).save(end_path)
        win.thumbnail_png = str(thumb_path)

        cand_vis_ids = list(
            dict.fromkeys([vb.asset_id for vb in win.refs.visuals] + list(win.bootstrap_harvest_assets))
        )
        vb_text = win.visual_beat or ""
        s2_pos = vb_text.find("[Shot 2]")
        for aid in cand_vis_ids:
            rec = registry.get(aid)
            if rec is None or rec.kind != "image":
                continue
            if rec.status == "user_locked":
                continue
            if rec.is_ready() and not (refresh_non_locked and has_shot2 and rec.category == "character"):
                continue
            use_s2 = has_shot2 and (
                rec.category == "character"
                or (s2_pos >= 0 and rec.name and rec.name.lower() in vb_text[s2_pos:].lower())
            )
            pick_i = shot2_i if use_s2 else best_i
            pick_sharp = shot2_sharp if use_s2 else sharp
            out_png = self.harvest_dir / f"{aid}.png"
            import shutil

            shutil.copy2(shot2_path if use_s2 else thumb_path, out_png)
            registry.mark_ready(aid, out_png, window_id=win.window_id, locked=False)
            harvested["visuals"][aid] = {"path": str(out_png), "frame_idx": pick_i, "sharpness": pick_sharp}

        spoken_turns = [t for t in win.dialogue_turns if t.line.strip()]
        unique_speakers = list({t.speaker_asset_id for t in spoken_turns if t.speaker_asset_id})
        if len(unique_speakers) == 1:
            ch_rec = registry.get(unique_speakers[0])
            vaid = ch_rec.linked_voice_asset_id if ch_rec else ""
            v_rec = registry.get(vaid) if vaid else None
            if v_rec is not None and not v_rec.is_ready():
                seg, vad_info = extract_clean_voice_anchor_wav(eff_wav, sr=sr)
                if seg is not None:
                    out_wav = self.harvest_dir / f"{vaid}.wav"
                    sf.write(str(out_wav), np.clip(seg.T, -1.0, 1.0), sr)
                    registry.mark_ready(vaid, out_wav, window_id=win.window_id, locked=False)
                    harvested["audios"][vaid] = {"path": str(out_wav), **vad_info}

        return harvested
