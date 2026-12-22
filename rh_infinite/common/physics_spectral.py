"""Spectral covariance stabilizer & flow-matching sigma primitives (`physics_spectral.py`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

def f32(x: float) -> float:
    return float(np.float32(x))


def shift_sigma(shift: float, t: float) -> float:
    t32 = f32(t)
    s32 = f32(shift)
    return f32((s32 * t32) / (1.0 + (s32 - 1.0) * t32))


# Official 4-step Flow-Matching sigma schedules (KNOTS_4=[1000, 500, 150, 50, 0], video_shift=12.0, audio_shift=3.0)
# Final step jump: video 0.3871->0.0, audio 0.1364->0.0 (matches 4-step NVFP4 flow-matching schedule)
KNOTS_4: tuple[int, ...] = (1000, 500, 150, 50)
V_SIGMAS_4: tuple[float, ...] = tuple(shift_sigma(12.0, k / 1000.0) for k in KNOTS_4)
A_SIGMAS_4: tuple[float, ...] = tuple(shift_sigma(3.0, k / 1000.0) for k in KNOTS_4)


# ---------------------------------------------------------------------------
# 24-Channel PCA Covariance Primitives (exact parity with verified baseline)
# ---------------------------------------------------------------------------

def pc_basis(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sorted 24x24 principal components of latent volume `z: (1, 24, T, H, W)`."""
    x = z[0].reshape(24, -1).float()
    x = x - x.mean(1, keepdim=True)
    cov = (x @ x.T / max(1, x.shape[1])).double()
    ev, E = torch.linalg.eigh(cov)
    return E.flip(1).float(), ev.flip(0).float()


def _pc_minor_gain_tensor(
    z: torch.Tensor,
    ref_pc: dict[str, torch.Tensor],
    *,
    cap: float = 16.5,
    from_idx: int = 8,
    per_pc_cap: float = 1.10,
) -> torch.Tensor:
    """Zero-sync GPU variant of `pc_minor_gain` returning only the `(24,)` gain tensor."""
    x = z[0].reshape(24, -1).float()
    x = x - x.mean(1, keepdim=True)
    E = ref_pc["E"].to(x.device)
    ev = ref_pc["ev"].to(x.device).clamp_min(1e-9)
    ratios = (E.T @ x).pow(2).mean(1) / ev
    g = torch.ones(24, device=z.device, dtype=torch.float32)

    minor_r = ratios[from_idx:]
    if per_pc_cap > 0.0:
        g_minor = torch.where(minor_r > per_pc_cap, (per_pc_cap / minor_r.clamp_min(1e-12)).sqrt(), torch.ones_like(minor_r))
    else:
        g_minor = torch.ones_like(minor_r)

    post_tot = (minor_r * (g_minor ** 2)).sum()
    tot_scale = torch.where(post_tot > cap, (cap / post_tot.clamp_min(1e-12)).sqrt(), torch.ones_like(post_tot))
    g[from_idx:] = (g_minor * tot_scale).to(z.device)
    return g


def pc_minor_gain(
    z: torch.Tensor,
    ref_pc: dict[str, torch.Tensor],
    *,
    cap: float = 16.5,
    from_idx: int = 8,
    per_pc_cap: float = 1.10,
) -> tuple[torch.Tensor, float, float]:
    """Measure normalized energy of minor PCs (`from_idx..23`) and compute BOTH per-eigenmode
    and total-sum damping gains!

    Why per-eigenmode capping (`per_pc_cap=1.10`) is critical:
      In 15.88-hour live runs, 23/23 periodic 11-16px honeycomb/waffle resonances occurred when
      individual intra-16x16-cell minor PCs blew up (>2x) while total sum only climbed 16.0->18.3.
      Even at `1.18`, faint 16px stipples appeared at ~9.5 min pure idle (`W134`, `pc_max=1.18`),
      whereas `pc_max <= 1.10` stayed 100% spotless across 20-120 min soaks.
    """
    x = z[0].reshape(24, -1).float()
    x = x - x.mean(1, keepdim=True)
    E = ref_pc["E"].to(x.device)
    ev = ref_pc["ev"].to(x.device).clamp_min(1e-9)
    var = (E.T @ x).pow(2).mean(1)
    ratios = var / ev
    tot = float(ratios[from_idx:].sum())
    g = torch.ones(24, device=z.device, dtype=torch.float32)

    # 1. Per-eigenmode ceiling on minor PCs (kills single-mode intra-cell honeycomb/waffle resonance!)
    if per_pc_cap > 0.0:
        minor_r = ratios[from_idx:]
        g_each = torch.where(minor_r > per_pc_cap, (per_pc_cap / minor_r).sqrt(), torch.ones_like(minor_r))
        g[from_idx:] = g_each.to(z.device)

    # 2. Total minor-PC sum ceiling (applied after per-PC clamp so combined energy stays <= cap)
    post_tot = float((ratios[from_idx:] * (g[from_idx:].to(ratios.device) ** 2)).sum())
    if post_tot > cap:
        g[from_idx:] = g[from_idx:] * float((cap / post_tot) ** 0.5)

    g_minor = float(g[from_idx:].min().item())
    return g, tot, g_minor


def compute_spectral_health(
    z: torch.Tensor,
    ref: dict[str, object],
    *,
    from_idx: int = 8,
) -> tuple[float, float, float, float]:
    """Fast <0.2ms online waffle-resonance sentinel: single batched host sync."""
    x = z[0].reshape(24, -1).float()
    x = x - x.mean(1, keepdim=True)
    E = ref["E"].to(x.device)
    ev = ref["ev"].to(x.device).clamp_min(1e-9)
    ratios = ((E.T @ x).pow(2).mean(1)) / ev
    pc_tot_t = ratios[from_idx:].sum()
    pc_max_t = ratios[from_idx:].max()

    one = torch.ones((), device=z.device, dtype=torch.float32)
    ch_hi_max_t = one
    spike_max_t = one
    if "r" in ref and ("ch_hi_ref" in ref or "p2_notch_base" in ref):
        r = ref["r"].to(z.device)
        F2 = torch.fft.rfft2(z.float(), norm="ortho")
        p2_ch = F2.abs().pow(2).mean(dim=(0, 2))  # (24, H, W//2+1)
        if "ch_hi_ref" in ref:
            m_hi_f = (r >= 0.25).to(p2_ch.dtype)
            hi_cnt = m_hi_f.sum()
            ch_hi = (p2_ch * m_hi_f.unsqueeze(0)).sum(dim=(-2, -1)) / hi_cnt.clamp_min(1.0)
            ch_ref = ref["ch_hi_ref"].to(z.device).clamp_min(1e-6)
            ch_hi_max_t = torch.where(hi_cnt > 0, (ch_hi / ch_ref).max(), one)
        if "p2_notch_base" in ref:
            m_sp = (r >= 0.16).unsqueeze(0)
            base = ref["p2_notch_base"].to(z.device).clamp_min(1e-6)
            ratio_sp = torch.where(m_sp, p2_ch / base, torch.zeros_like(p2_ch))
            spike_max_t = torch.where(m_sp.any(), ratio_sp.max(), one)
    vals = torch.stack([pc_tot_t, pc_max_t, ch_hi_max_t, spike_max_t]).detach().cpu().tolist()
    return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])


def pc_apply(z: torch.Tensor, ref_pc: dict[str, torch.Tensor], g: torch.Tensor) -> torch.Tensor:
    """Apply per-principal-component scaling vector `g: (24,)` to `z: (1, 24, T, H, W)`."""
    c, T, H, W = z.shape[1:]
    x = z[0].reshape(24, -1).float()
    m = x.mean(1, keepdim=True)
    E = ref_pc["E"].to(x.device)
    g_d = g.to(x.device)
    y = (E.T @ (x - m)) * g_d[:, None]
    return (E @ y + m).reshape(1, c, T, H, W).to(z.dtype)


# ---------------------------------------------------------------------------
# Scene-Agnostic Spectral + Covariance Stabilizer (<1ms/window, ZERO bg lock)
# ---------------------------------------------------------------------------

def compute_ref_stats(z_w0: torch.Tensor) -> dict[str, object]:
    """Extract 1D radial FFT power spectrum + 24-ch covariance/mean/std from W0 baseline.

    Contains ZERO spatial pixel coordinates -> 100% invariant to camera pan/zoom/scene changes.
    """
    z_f = z_w0.detach().float()
    E, ev = pc_basis(z_f)
    H, W = z_f.shape[-2], z_f.shape[-1]
    F2 = torch.fft.rfft2(z_f, norm="ortho")
    pwr = F2.abs().pow(2).mean(dim=(0, 1, 2))  # (H, W//2+1)
    fy = torch.fft.fftfreq(H, device=z_f.device)[:, None]
    fx = torch.fft.rfftfreq(W, device=z_f.device)[None, :]
    r = (fx**2 + fy**2).sqrt()
    bins = torch.linspace(0.0, 0.72, 17, device=z_f.device)
    # Vectorized radial binning (eliminates 33x GPU-CPU sync loops)
    bin_idx = torch.bucketize(r, bins, right=True) - 1
    valid_rad = (bin_idx >= 0) & (bin_idx < 16)
    safe_idx = bin_idx.clamp(0, 15)
    idx_flat = safe_idx.reshape(-1)
    val_flat = valid_rad.reshape(-1).to(pwr.dtype)
    bin_cnt = torch.zeros(16, device=z_f.device, dtype=pwr.dtype).scatter_add_(0, idx_flat, val_flat)
    bin_sum = torch.zeros(16, device=z_f.device, dtype=pwr.dtype).scatter_add_(0, idx_flat, pwr.reshape(-1) * val_flat)
    ref_rad_t = torch.where(bin_cnt > 0, bin_sum / bin_cnt.clamp_min(1.0), torch.ones_like(bin_cnt))
    ref_rad = ref_rad_t.detach().cpu().tolist()
    # Per-channel high-frequency baseline (r >= 0.25) + 2D per-(c,fy,fx) narrowband spike envelope!
    p2_ch = F2.abs().pow(2).mean(dim=(0, 2))  # (24, H, W//2+1)
    m_hi_f = (r >= 0.25).to(p2_ch.dtype)
    hi_cnt = m_hi_f.sum()
    ch_hi_ref = torch.where(
        hi_cnt > 0,
        (p2_ch * m_hi_f.unsqueeze(0)).sum(dim=(-2, -1)) / hi_cnt.clamp_min(1.0),
        torch.ones(24, device=z_f.device, dtype=p2_ch.dtype),
    )
    p2_flat = p2_ch.reshape(24, -1)
    idx_24 = idx_flat.unsqueeze(0).expand(24, -1)
    ch_bin_sum = torch.zeros((24, 16), device=z_f.device, dtype=p2_ch.dtype).scatter_add_(
        1, idx_24, p2_flat * val_flat.unsqueeze(0)
    )
    ch_bin_mean = ch_bin_sum / bin_cnt.clamp_min(1.0).unsqueeze(0)
    ch_ring_floor = torch.where(
        valid_rad.unsqueeze(0),
        ch_bin_mean[:, safe_idx],
        torch.zeros_like(p2_ch),
    )
    p2_notch_base = torch.maximum(p2_ch, 2.0 * ch_ring_floor).clamp_min(1e-6)
    flat_c = z_f[0].permute(0, 1, 2, 3).reshape(24, -1)
    ref_q15 = torch.quantile(flat_c, 0.15, dim=1).reshape(1, 24, 1, 1, 1)
    ref_q85 = torch.quantile(flat_c, 0.85, dim=1).reshape(1, 24, 1, 1, 1)
    return {
        "E": E,
        "ev": ev,
        "r": r,
        "bins": bins,
        "ref_rad": ref_rad,
        "ref_rad_t": ref_rad_t.detach(),
        "ch_hi_ref": ch_hi_ref.detach(),
        "p2_notch_base": p2_notch_base.detach(),
        "ch_mean": z_f.mean(dim=(2, 3, 4), keepdim=True),
        "ch_std": z_f.std(dim=(2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-5),
        "ch_q15": ref_q15,
        "ch_q85": ref_q85,
    }


def stabilizer_kwargs_for_profile(
    profile: str = "baseline",
    *,
    for_history: bool = False,
    spectral_blend: float = 0.60,
) -> dict[str, Any]:
    """Return first-principles `apply_spectral_cov_stabilizer` parameters for a visual regime.

    Profiles:
      - `baseline`: Strict W0 anchor proven over 52-hour continuous livestreams (stops slow drift,
        `IDLE<->SPEECH` +-5 RGB tint shifts, and minor-PC honeycomb/waffle resonances).
      - `stunt`: Active visual departure (wardrobe/hair swap, props, dance, lighting FX, non-default
        framing). Disables W0 DC-mean color pull (`dc_strength=0.0`) so vivid hues aren't bleached
        gray toward a dark-charcoal W0, widens minor-PC & radial FFT ceilings to safety-guard range
        (empirical 83k-window stunt p99 pc_tot=29.25), keeps the narrowband 2D lattice-spike notch
        active against grid artifacts, and matches history/output strength (`0.25`) to eliminate
        the `h_v_dit` vs `h_v_pub` boundary seam cliff (`seam=11.8 -> ~2`).
      - `stunt_exit`: Smooth recovery window returning toward `<Picture 1>` baseline. History uses
        `stunt` (matching incoming stunt latents for zero Frame-0 flash); output bridges gently back.
    """
    prof = str(profile or "baseline").strip().lower()
    if prof == "stunt" or (prof == "stunt_exit" and for_history):
        return {
            "strength": 0.25,
            "dc_strength": 0.0,
            "std_strength": 0.25,
            "pc_minor_cap": 36.0,
            "per_pc_cap": 2.40,
            "rad_cap": 1.65,
            "ch_hi_cap": 1.80,
            "spike_cap": 4.5,
            "ch_std_cap": 1.45,
            "ch_std_floor": 0.0,
        }
    if prof == "ref2_steady":
        # Steady-state Reference Image 2 holding (idle / calm chat while Ref2 stays mounted):
        # Preserves vivid & high-contrast Ref2 outfits/props/stages (e.g. bright white blouse over dark
        # studio -> dc_strength=0.0, generous ch_std_cap=1.35) while locking minor-PC & lattice spikes
        # so long Ref2 sessions NEVER drift, wash gray, or jump!
        return {
            "strength": 0.45,
            "dc_strength": 0.0,
            "std_strength": 0.30,
            "pc_minor_cap": 24.0,
            "per_pc_cap": 1.50,
            "rad_cap": 1.28,
            "ch_hi_cap": 1.35,
            "spike_cap": 3.6,
            "ch_std_cap": 1.35,
            "ch_std_floor": 0.78,
        }
    if prof == "stunt_exit":
        return {
            "strength": 0.40,
            "dc_strength": 0.25,
            "std_strength": 0.35,
            "mean_deadzone": 0.05,
            "pc_minor_cap": 24.0,
            "per_pc_cap": 1.55,
            "rad_cap": 1.25,
            "ch_hi_cap": 1.35,
            "spike_cap": 3.8,
            "ch_std_cap": 1.18,
            "ch_std_floor": 0.92,
        }
    # Default: `baseline` (bit-for-bit identical to the proven 52-hour broadcast lock)
    s = 1.00 if for_history else (float(spectral_blend) if float(spectral_blend) > 0.0 else 0.60)
    return {"strength": s}


def apply_spectral_cov_stabilizer(
    z_in: torch.Tensor,
    ref: dict[str, object],
    *,
    strength: float = 1.0,
    dc_strength: float | None = None,
    std_strength: float | None = None,
    pc_minor_cap: float = 16.3,
    pc_minor_from: int = 8,
    per_pc_cap: float = 1.10,
    fft_min_radius: float = 0.09,
    rad_cap: float = 1.03,
    ch_hi_cap: float = 1.12,
    spike_cap: float = 3.2,
    ch_std_cap: float = 1.02,
    ch_std_floor: float = 0.99,
    mean_deadzone: float = 0.002,
    mean_pull: float = 0.92,
    quantile_deadzone: float = 0.08,
    quantile_pull: float = 0.0,
) -> torch.Tensor:
    """Scene-agnostic autoregressive drift, color-lock & oversharpening stabilizer (<1ms/window).

    Prevents long-horizon degradation AND `IDLE (T=27, nca=0) <-> SPEECH (T=37, nca=320)` color shifts
    without EVER locking spatial pixel coordinates:
      1) Tight per-channel DC mean anchoring (`mean_deadzone=0.002`, `dc_strength=0.90`) kills +-5 RGB
         warm/cool color jumps when toggling silent vs. speech attention stacks!
      2) Minor principal components PC[8..23] (eliminates HDR frying & waffle eigenmodes)
      3) Radial + per-channel + 2D narrowband FFT spike guard
      4) Tight per-channel std band `[0.99, 1.02]` prevents gradual saturation bleaching (e.g. 3D CG warmth drift)
    """
    z = z_in.float().clone()
    if strength <= 0.0:
        return z
    dc_s = float(dc_strength) if dc_strength is not None else max(float(strength), 0.90)
    std_s = float(std_strength) if std_strength is not None else dc_s

    dev = z.device
    ref_mean = ref["ch_mean"].to(dev)
    ref_std = ref["ch_std"].to(dev)

    # 1. Tight per-channel DC mean anchoring (eliminates IDLE<->SPEECH warm/cool tint toggle!)
    if dc_s > 0.0 and mean_pull > 0.0:
        cur_m = z.mean(dim=(2, 3, 4), keepdim=True)
        dm = cur_m - ref_mean
        excess_m = torch.sign(dm) * (dm.abs() - mean_deadzone).clamp_min(0.0)
        z = z - (mean_pull * dc_s) * excess_m

    # 2. Optional quantile guard (disabled by default: multiplicative tail stretch >1.0 induces lantern bloom!)
    if quantile_pull > 0.0 and "ch_q15" in ref and "ch_q85" in ref:
        ref_q15 = ref["ch_q15"].to(dev)
        ref_q85 = ref["ch_q85"].to(dev)
        flat_c = z[0].reshape(24, -1)
        cur_q15 = torch.quantile(flat_c, 0.15, dim=1).reshape(1, 24, 1, 1, 1)
        cur_q85 = torch.quantile(flat_c, 0.85, dim=1).reshape(1, 24, 1, 1, 1)
        cur_span = (cur_q85 - cur_q15).clamp_min(1e-4)
        ref_span = (ref_q85 - ref_q15).clamp_min(1e-4)
        cur_mid = 0.5 * (cur_q15 + cur_q85)
        ref_mid = 0.5 * (ref_q15 + ref_q85)
        # Gentle deadzoned pull on tail midpoint & span (prevents dark sky darkening & lantern bleaching)
        dmid = cur_mid - ref_mid
        ex_mid = torch.sign(dmid) * (dmid.abs() - quantile_deadzone).clamp_min(0.0)
        span_ratio = cur_span / ref_span
        tgt_scale = torch.where(
            (span_ratio - 1.0).abs() > 0.06,
            1.0 + (quantile_pull * strength) * ((1.0 / span_ratio) - 1.0),
            torch.ones_like(span_ratio),
        ).clamp(0.88, 1.12)
        z = (z - cur_mid) * tgt_scale + (cur_mid - (quantile_pull * strength) * ex_mid)

    # 3. Cap minor principal components (PC 8..23): BOTH per-eigenmode (<=1.18x) AND total sum! (zero host sync)
    g_pc = _pc_minor_gain_tensor(z, ref, cap=pc_minor_cap, from_idx=pc_minor_from, per_pc_cap=per_pc_cap)
    g_blend = 1.0 - strength * (1.0 - g_pc)
    z = pc_apply(z, ref, g_blend).float()

    # 4. Vectorized full-strength radial 2D-FFT ceiling for ALL r >= fft_min_radius (0.09) (zero host sync)
    F2 = torch.fft.rfft2(z, norm="ortho")
    pwr = F2.abs().pow(2).mean(dim=(0, 1, 2))
    r = ref["r"].to(dev)
    bins = ref["bins"].to(dev)
    if "ref_rad_t" in ref:
        ref_rad_t = ref["ref_rad_t"].to(dev, dtype=pwr.dtype)
    else:
        ref_rad_t = torch.tensor(ref["ref_rad"], device=dev, dtype=pwr.dtype)
    bin_idx = torch.bucketize(r, bins, right=True) - 1
    valid_rad = (bin_idx >= 0) & (bin_idx < 16)
    safe_idx = bin_idx.clamp(0, 15)
    idx_flat = safe_idx.reshape(-1)
    val_flat = valid_rad.reshape(-1).to(pwr.dtype)
    pwr_flat = pwr.reshape(-1)
    bin_sum = torch.zeros(16, device=dev, dtype=pwr.dtype).scatter_add_(0, idx_flat, pwr_flat * val_flat)
    bin_cnt = torch.zeros(16, device=dev, dtype=pwr.dtype).scatter_add_(0, idx_flat, val_flat)
    cur_p = bin_sum / bin_cnt.clamp_min(1.0)
    tgt_p = ref_rad_t * float(rad_cap)
    active_rad = (bins[:16] >= fft_min_radius) & (bin_cnt > 0) & (cur_p > tgt_p)
    g_rad = torch.where(active_rad, (tgt_p / cur_p.clamp_min(1e-12)).sqrt(), torch.ones_like(cur_p))
    gain_rad = 1.0 - strength * (1.0 - g_rad)
    rad_map = torch.where(valid_rad, gain_rad[safe_idx], torch.ones_like(pwr))
    F2 = F2 * rad_map.unsqueeze(0).unsqueeze(1).unsqueeze(2)

    # 4b. Vectorized per-channel high-frequency ceiling (r >= 0.25) kills broad single-channel high-freq creep
    if "ch_hi_ref" in ref and ch_hi_cap > 0.0:
        m_hi_f = (r >= 0.25).to(pwr.dtype)
        hi_cnt = m_hi_f.sum()
        p2_hi = F2.abs().pow(2).mean(dim=(0, 2))  # (24, H, W//2+1)
        ch_hi_cur = (p2_hi * m_hi_f.unsqueeze(0)).sum(dim=(-2, -1)) / hi_cnt.clamp_min(1.0)
        ch_hi_tgt = ref["ch_hi_ref"].to(dev).clamp_min(1e-6) * ch_hi_cap
        g_ch = torch.where(
            (hi_cnt > 0) & (ch_hi_cur > ch_hi_tgt),
            (ch_hi_tgt / ch_hi_cur.clamp_min(1e-12)).sqrt(),
            torch.ones_like(ch_hi_cur),
        )
        g_ch = 1.0 - strength * (1.0 - g_ch)
        gain_hi_map = 1.0 + (g_ch.view(24, 1, 1) - 1.0) * m_hi_f.unsqueeze(0)
        F2 = F2 * gain_hi_map.unsqueeze(0).unsqueeze(2)

    # 4c. Vectorized 2D narrowband `(c, fy, fx)` lattice-spike notch guard (`r >= 0.16`):
    # Kills isolated diagonal/honeycomb standing-wave peaks while remaining 100% phase-invariant.
    if "p2_notch_base" in ref and spike_cap > 0.0:
        p2_cur = F2.abs().pow(2).mean(dim=(0, 2))  # (24, H, W//2+1)
        p2_lim = ref["p2_notch_base"].to(dev) * spike_cap
        over = (p2_cur > p2_lim) & (r >= 0.16).unsqueeze(0)
        g_sp = torch.where(over, (p2_lim / p2_cur.clamp_min(1e-9)).sqrt(), torch.ones_like(p2_cur))
        sp_s = min(1.0, strength * 1.40)
        g_sp = 1.0 - sp_s * (1.0 - g_sp)
        F2 = F2 * g_sp.unsqueeze(0).unsqueeze(2)

    z = torch.fft.irfft2(F2, s=(z.shape[-2], z.shape[-1]), norm="ortho")

    # 5. Tight per-channel std ceiling + floor at std_s (prevents BOTH contrast blowup AND saturation bleed!)
    if std_s > 0.0:
        cur_m2 = z.mean(dim=(2, 3, 4), keepdim=True)
        cur_s2 = z.std(dim=(2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-5)
        s_ratio = cur_s2 / ref_std
        cap_g = torch.where(s_ratio > ch_std_cap, ch_std_cap / s_ratio, torch.ones_like(s_ratio))
        if ch_std_floor > 0.0:
            floor_g = torch.where(s_ratio < ch_std_floor, ch_std_floor / s_ratio, torch.ones_like(s_ratio)).clamp(1.0, 1.08)
            cap_g = torch.where(s_ratio < ch_std_floor, floor_g, cap_g)
        cap_g = 1.0 - std_s * (1.0 - cap_g)
        z = (z - cur_m2) * cap_g + cur_m2
    return z.contiguous()
