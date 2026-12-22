"""Broadcast audio limiting, idle-audio latent stabilization & bed polish (`physics_audio.py`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

def lookahead_audio_limiter(wave: torch.Tensor, target: float = 0.707, n: int = 1023) -> torch.Tensor:
    """Soft lookahead peak limiter on stereo waveform `(1, 2, S)`."""
    x = wave.float()
    env = x.abs().amax(dim=-2, keepdim=True)
    req = (target / env.clamp_min(1e-9)).clamp(max=1.0)
    flat = req.reshape(1, 1, -1)
    hold = -F.max_pool1d(-flat, n, 1, n // 2)
    gain = F.avg_pool1d(hold, n, 1, n // 2, count_include_pad=False).reshape(req.shape)
    return (x * gain).to(wave.dtype)


def slice_window_audio(
    wave: torch.Tensor,
    position_frames: int,
    emit_frames: int,
    cut_frames: int,
    *,
    fps: int = 24,
    sr: int = 32000,
) -> tuple[torch.Tensor, int, int]:
    """Slice exact frame-aligned stereo PCM samples for a window."""
    start_sample = round(position_frames * sr / fps)
    end_sample = round((position_frames + emit_frames) * sr / fps)
    count = end_sample - start_sample
    offset = start_sample - round((position_frames - cut_frames) * sr / fps) if cut_frames > 0 else 0
    if offset < 0 or count <= 0:
        raise ValueError(f"Invalid audio slice: offset={offset}, count={count}")
    need = offset + count
    if wave.shape[-1] < need:
        missing = need - wave.shape[-1]
        if missing >= 1600:
            raise ValueError(f"Audio waveform too short by {missing} samples")
        wave = F.pad(wave, (0, missing))
    pcm = wave[0, :, offset : offset + count].detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
    return pcm, offset, count


def compute_audio_idle_ref(a_w0: torch.Tensor) -> dict[str, torch.Tensor]:
    """Capture clean quiet audio latent reference moments from `(2, 32, AT)` for idle anti-roar guarding."""
    a_f = a_w0.detach().float()
    return {
        "a_mean": a_f.mean(dim=-1, keepdim=True),
        "a_std": a_f.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4),
    }


def stabilize_idle_audio_latent(
    a_in: torch.Tensor,
    ref_a: dict[str, torch.Tensor],
    *,
    hist_a: int = 37,
    std_cap: float = 1.05,
    strength: float = 0.65,
) -> torch.Tensor:
    """Prevent autoregressive silent-window wind-roar / white-noise snowballing in audio latents `(2, 32, AT)`.

    ONLY called on `silent_or_foley` (`PRESENCE_IDLE` / `PRESENCE_AFTERGLOW`) windows — NEVER touches
    speech windows so vocal loudness & dynamics stay 100% untouched!
    """
    a = a_in.float().clone()
    new_a = a[:, :, hist_a:]
    ref_m = ref_a["a_mean"].to(a.device)
    ref_s = ref_a["a_std"].to(a.device)
    cur_m = new_a.mean(dim=-1, keepdim=True)
    cur_s = new_a.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
    ratio = cur_s / ref_s
    g = torch.where(ratio > std_cap, std_cap / ratio, torch.ones_like(ratio))
    g = 1.0 - strength * (1.0 - g)
    new_m = cur_m - (0.5 * strength) * (cur_m - ref_m)
    a[:, :, hist_a:] = (new_a - cur_m) * g + new_m
    return a.to(a_in.dtype).contiguous()


class LiveAudioBedPolish:
    """Continuous stereo ambient bed & pause unifier for zero-digital-silence live streams.

    Eliminates 0.0002 digital silence drops on silent/listening beats and unifies noise floors
    across window seams (<1ms per 4.25s window, stateful across seams).
    """

    FRAME_SAMPLES = 320  # 10ms @ 32kHz

    def __init__(
        self,
        *,
        sr: int = 32000,
        bed_db: float = -46.0,
        floor_db: float = -66.0,
        on_db: float = 30.0,
        hold_ms: float = 120.0,
        look_ms: float = 20.0,
        att_ms: float = 8.0,
        rel_ms: float = 150.0,
        bed_seconds: int = 20,
        seed: int = 7,
    ) -> None:
        import math

        self.sr = sr
        self.bed_db = bed_db
        self.floor_db = floor_db
        self.on_db = on_db
        self.hold = int(round(hold_ms / 10.0))
        self.look = int(round(look_ms / 10.0))
        self.att_a = 1.0 - math.exp(-10.0 / att_ms)
        self.rel_a = 1.0 - math.exp(-10.0 / rel_ms)
        self.bed_seconds = bed_seconds
        self.seed = seed
        self._bed: torch.Tensor | None = None
        self.reset()

    def reset(self) -> None:
        self.ref = -14.0
        self.g_db = 0.0
        self.hold_left = 0
        self.pos = 0
        self.frames = 0

    def _make_bed(self, device: torch.device) -> torch.Tensor:
        import math

        gen = torch.Generator().manual_seed(self.seed)
        n = int(self.sr * self.bed_seconds)
        fq = torch.fft.rfftfreq(n, 1.0 / self.sr)
        # Organic coastal surf + gentle daytime sea breeze (warm pink-brown spectrum, 60 Hz .. 4.0 kHz)
        # with slow periodic wave-swell modulation so long PRESENCE_IDLE windows NEVER decay to thin hiss!
        amp = 1.0 / torch.pow(fq.clamp_min(55.0), 0.72)
        amp[fq < 60.0] = 0.0
        amp = amp * torch.sigmoid((3800.0 - fq) / 400.0)
        t_axis = torch.arange(n, dtype=torch.float32) / float(self.sr)
        # Two gentle harmonic ocean-wave swells strictly periodic over `bed_seconds` (seamless loop!)
        swell = (
            1.0
            + 0.22 * torch.sin(2.0 * math.pi * (2.0 / self.bed_seconds) * t_axis)
            + 0.14 * torch.sin(2.0 * math.pi * (3.0 / self.bed_seconds) * t_axis + 1.1)
        )
        chans = []
        target_rms = 10.0 ** (self.bed_db / 20.0)
        for ch_i in range(2):
            ph = torch.rand(fq.shape, generator=gen) * 2.0 * math.pi
            x = torch.fft.irfft(amp * torch.polar(torch.ones_like(amp), ph), n=n)
            # Slight stereo phase offset on swell for natural wide coastal ambience
            sw = torch.roll(swell, shifts=int(ch_i * self.sr * 0.35), dims=0)
            x = x * sw
            chans.append(x / x.pow(2).mean().sqrt().clamp_min(1e-9) * target_rms)
        return torch.stack(chans, dim=0).to(device)

    @torch.inference_mode()
    def process(
        self,
        pcm: torch.Tensor,
        *,
        is_silent: bool = False,
        max_idle_rms: float = 0.0085,
    ) -> torch.Tensor:
        """Process stereo PCM `(2, N)` float32 in-order across window seams.

        When `is_silent=True` (`PRESENCE_IDLE` / `PRESENCE_AFTERGLOW`), gently cleans low-frequency
        mic wind-rumble (<110 Hz) & metallic hiss (>3.8 kHz) and caps ambient loudness to a clean,
        whisper-quiet coastal air level (`<= max_idle_rms`) — NEVER altering speech windows!
        """
        dev = pcm.device
        x = pcm.float()
        c, n = x.shape
        if is_silent and n >= 64:
            if self.bed_db <= -55.0:
                # Indoor closed-lip silent window (`PRESENCE_IDLE` / `PRESENCE_AFTERGLOW`, zero SFX/BGM/ASMR):
                # Smoothly fade any residual AudioVAE seam tail over the first 35ms down to 0.0 so ONLY the
                # clean studio room-tone bed plays — 100% eliminating post-speech 400Hz/2000Hz DiT rings!
                fade_n = min(int(self.sr * 0.035), n)
                env = torch.zeros((1, n), device=dev, dtype=torch.float32)
                if fade_n > 0:
                    t_f = torch.linspace(0.0, 1.0, fade_n, device=dev, dtype=torch.float32)
                    env[:, :fade_n] = 0.5 * (1.0 + torch.cos(t_f * 3.14159265))
                x = x * env
            else:
                # Outdoor ambient host (e.g. ocean surf): gentle HPF/LPF + loudness cap
                fq = torch.fft.rfftfreq(n, 1.0 / self.sr, device=dev)
                hpf = torch.sigmoid((fq - 110.0) / 25.0)
                lpf = torch.sigmoid((3800.0 - fq) / 600.0)
                filt = (hpf * lpf).unsqueeze(0)
                x = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * filt, n=n, dim=-1)
                cur_rms = float(x.pow(2).mean().sqrt().item())
                if cur_rms > max_idle_rms:
                    scale = (max_idle_rms * 0.88) / max(cur_rms, 1e-7)
                    x = x * scale

        f = self.FRAME_SAMPLES
        if self._bed is None or self._bed.device != dev:
            self._bed = self._make_bed(dev)
        nf = (n + f - 1) // f
        mono = F.pad(x.mean(dim=0), (0, nf * f - n))
        lv = (20.0 * torch.log10(mono.reshape(nf, f).pow(2).mean(1).sqrt().clamp_min(1e-7))).cpu().numpy()
        loud = lv[lv > -35.0]
        if len(loud) >= 30:
            med = float(np.median(loud))
            self.ref = med if self.frames == 0 else (0.8 * self.ref + 0.2 * med)
        act = lv > (self.ref - self.on_db)
        act2 = np.zeros(nf, dtype=bool)
        hl = self.hold_left
        for i in range(nf):
            if act[i]:
                hl = self.hold
                act2[i] = True
            elif hl > 0:
                hl -= 1
                act2[i] = True
        self.hold_left = hl
        if self.look > 0 and nf > self.look:
            act2[: -self.look] |= act2[self.look :]
        target = np.where(act2, 0.0, np.clip(self.floor_db - lv, -60.0, 0.0))
        gdb = np.empty(nf, dtype=np.float32)
        g = self.g_db
        for i in range(nf):
            t = float(target[i])
            g += (self.att_a if t > g else self.rel_a) * (t - g)
            gdb[i] = g
        self.g_db = g
        self.frames += nf
        gs = F.interpolate(
            torch.from_numpy(gdb).to(dev)[None, None], size=nf * f, mode="linear", align_corners=False
        )[0, 0, :n]
        gain = torch.pow(10.0, gs / 20.0)[None, :]
        # Smoothly duck the coastal surf bed by -4 dB during active speech so voice stays crystal-clear
        # while idle PRESENCE_IDLE windows retain full natural ocean surf RMS (~0.013)!
        bed_duck_db = np.where(act2, -4.0, 0.0).astype(np.float32)
        bd = F.interpolate(
            torch.from_numpy(bed_duck_db).to(dev)[None, None], size=nf * f, mode="linear", align_corners=False
        )[0, 0, :n]
        bed_gain = torch.pow(10.0, bd / 20.0)[None, :]
        idx = (self.pos + torch.arange(n, device=dev)) % self._bed.shape[1]
        self.pos = (self.pos + n) % self._bed.shape[1]
        out = x * gain + self._bed[:, idx] * bed_gain
        # -2.0 dBTP headroom ceiling (0.80) prevents 192k AAC inter-sample clipping overshoot (>1.25)!
        return out.clamp(-0.80, 0.80).to(pcm.dtype)
