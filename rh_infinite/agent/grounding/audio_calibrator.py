"""Audio reference validator & acoustic speaking-rate calibrator (`VocalProfile`)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

from ..schema.host import VocalProfile


def inspect_voice_ref_wav(wav_path: str | Path) -> dict[str, Any]:
    """Validate WAV reference file for duration, RMS energy, peak headroom, and active speech ratio."""
    p = Path(wav_path)
    if not p.exists():
        return {"exists": False, "path": str(p)}
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    dur_s = nf / max(1, sr)
    if sw != 2:
        return {"exists": True, "path": str(p), "sr": sr, "channels": ch, "dur_s": round(dur_s, 2), "sampwidth": sw}
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    peak = max((abs(v) for v in samples), default=0) / 32768.0
    rms = math.sqrt(sum(v * v for v in samples) / max(1, len(samples))) / 32768.0
    # Compute 50ms frame active-speech ratio (threshold -36 dBFS)
    step = max(1, int(sr * 0.05) * ch)
    active = 0
    total = 0
    for i in range(0, len(samples), step):
        seg = samples[i : i + step]
        if not seg:
            continue
        total += 1
        r = math.sqrt(sum(v * v for v in seg) / len(seg)) / 32768.0
        if r > 0.016:
            active += 1
    return {
        "exists": True,
        "path": str(p),
        "sr": sr,
        "channels": ch,
        "dur_s": round(dur_s, 2),
        "rms_dbfs": round(20.0 * math.log10(max(1e-6, rms)), 1),
        "peak_dbfs": round(20.0 * math.log10(max(1e-6, peak)), 1),
        "active_speech_ratio": round(active / max(1, total), 2),
        "clipped": peak >= 0.995,
    }


def calibrate_vocal_profile(
    profile: VocalProfile,
    *,
    measured_s_per_char: float | None = None,
) -> VocalProfile:
    """Return a calibrated `VocalProfile` with safe per-window char caps derived from speaking rate."""
    spc = float(measured_s_per_char) if measured_s_per_char is not None else profile.speech_s_per_char
    spc = max(0.145, min(0.230, spc))
    # Ensure non-cutoff window fits in <= 3.55s (leaving >= 0.40s onset+tail breathing room for crisp lip closure!)
    safe_finish = int(max(15, min(22, math.floor((3.55 - profile.speech_overhead_s) / spc))))
    # Ensure <cutoff> window reaches 4.25s edge cleanly (<= 3.90s active speech + 0.30s onset)
    safe_cutoff = int(max(safe_finish, min(24, math.floor((3.90 - profile.speech_overhead_s) / spc))))
    return VocalProfile(
        ref_audio_path=profile.ref_audio_path,
        timbre_en=profile.timbre_en,
        speech_s_per_char=round(spc, 4),
        speech_overhead_s=profile.speech_overhead_s,
        safe_max_chars_finish=safe_finish,
        safe_max_chars_cutoff=safe_cutoff,
        ambient_bed_db=profile.ambient_bed_db,
        ambient_floor_db=profile.ambient_floor_db,
    )
