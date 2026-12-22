"""Differentiable spectral, motion, and stereo-audio training losses (`physics_losses.py`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .physics_spectral import pc_basis

def differentiable_spectral_cov_loss(
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
    *,
    r_min: float = 0.09,
    pc_from: int = 8,
    w_spec: float = 1.0,
    w_pc: float = 0.5,
    w_ch: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable physics loss matching 2D-FFT mid+hi spectrum, minor PCs, and channel moments.

    Inputs:
      z_pred, z_gt: `(1, 24, T, H, W)` float32 latent volumes (newly generated frames `[7:]`).
    Returns `(total_loss, scalar_breakdown)` with full autograd support into `z_pred`.
    """
    zp = z_pred.float()
    zg = z_gt.detach().float()
    H, W = zp.shape[-2], zp.shape[-1]
    dev = zp.device

    # 1. 2D-FFT radial log-power loss on ALL mid + high bands (r >= 0.09)
    Fp = torch.fft.rfft2(zp, norm="ortho").abs().pow(2).mean(dim=(0, 1, 2))  # (H, W//2+1)
    Fg = torch.fft.rfft2(zg, norm="ortho").abs().pow(2).mean(dim=(0, 1, 2))
    fy = torch.fft.fftfreq(H, device=dev)[:, None]
    fx = torch.fft.rfftfreq(W, device=dev)[None, :]
    r = (fx**2 + fy**2).sqrt()
    bins = torch.linspace(0.0, 0.72, 17, device=dev)
    spec_terms = []
    for bi in range(16):
        if float(bins[bi]) < r_min:
            continue
        m = (r >= bins[bi]) & (r < bins[bi + 1])
        if m.any():
            lp = torch.log(Fp[m].mean().clamp_min(1e-6))
            lg = torch.log(Fg[m].mean().clamp_min(1e-6))
            # Asymmetric penalty: penalize oversharpening (lp > lg) 1.5x harder than slight softening
            diff = lp - lg
            asym = torch.where(diff > 0, 1.5 * diff, diff)
            spec_terms.append(asym.pow(2))
    loss_spec = torch.stack(spec_terms).mean() if spec_terms else zp.new_zeros(())

    # 2. Minor-PC energy conservation (projected onto GT's frozen PCA eigenbasis E_gt)
    with torch.no_grad():
        E_gt, ev_gt = pc_basis(zg)
        E_gt = E_gt.to(dev)
        ev_gt = ev_gt.to(dev).clamp_min(1e-6)
    xp = zp[0].reshape(24, -1)
    xp = xp - xp.mean(1, keepdim=True)
    var_p = (E_gt.T @ xp).pow(2).mean(1)
    ratio_minor = (var_p / ev_gt)[pc_from:]  # ideal = 1.0 per minor PC
    # Penalize deviation from 1.0, weighting blowup (>1.0) 2.0x harder
    d_pc = ratio_minor - 1.0
    loss_pc = torch.where(d_pc > 0, 2.0 * d_pc, d_pc).pow(2).mean()

    # 3. Per-channel mean & std invariance (kills c21/c22 DC drift & single-channel contrast blowup)
    mp = zp.mean(dim=(2, 3, 4))
    mg = zg.mean(dim=(2, 3, 4))
    sp = zp.std(dim=(2, 3, 4), unbiased=False).clamp_min(1e-5)
    sg = zg.std(dim=(2, 3, 4), unbiased=False).clamp_min(1e-5)
    loss_ch = (mp - mg).pow(2).mean() + (torch.log(sp) - torch.log(sg)).pow(2).mean()

    total = w_spec * loss_spec + w_pc * loss_pc + w_ch * loss_ch
    return total, {
        "l_spec": float(loss_spec.detach().item()),
        "l_pc": float(loss_pc.detach().item()),
        "l_ch": float(loss_ch.detach().item()),
    }


def differentiable_motion_conservation_loss(
    z_pred: torch.Tensor,
    z_gt: torch.Tensor,
) -> torch.Tensor:
    """Asymmetric temporal velocity conservation loss preventing stiff/frozen motion.

    Inputs: `z_pred, z_gt: (1, 24, T, H, W)` float32 newly generated video latents.
    ONLY penalizes when predicted inter-frame motion energy drops below GT (`vel_pred < vel_gt`),
    so it protects fluid dance/body motion without injecting artificial jitter!
    """
    zp = z_pred.float()
    zg = z_gt.detach().float()
    if zp.shape[2] < 2:
        return zp.new_zeros(())
    vel_p = (zp[:, :, 1:] - zp[:, :, :-1]).pow(2).mean(dim=(1, 3, 4)).clamp_min(1e-8).sqrt()
    vel_g = (zg[:, :, 1:] - zg[:, :, :-1]).pow(2).mean(dim=(1, 3, 4)).clamp_min(1e-8).sqrt()
    deficit = (torch.log(vel_g) - torch.log(vel_p)).clamp_min(0.0)
    return deficit.pow(2).mean()


def differentiable_audio_stereo_loss(
    a_pred_tok: torch.Tensor,
    a_gt_tok: torch.Tensor,
    at: int,
    *,
    hist_a: int = 37,
    w_corr: float = 1.0,
    w_rms: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable stereo L/R phase-coherence & RMS conservation loss on audio latents.

    Inputs: `a_pred_tok, a_gt_tok: (2*AT, 32)` audio tokens (stereo channels stacked).
    Prevents:
      1) Stereo L/R decorrelation (`StCr` drop -> metallic/comb-filter "电音" buzz!)
      2) Audio RMS/std shrinkage (muffled/thin voice & BGM!)
    """
    ap = a_pred_tok.float().reshape(2, at, 32)[:, hist_a:, :]  # (2, AT_gen, 32)
    ag = a_gt_tok.detach().float().reshape(2, at, 32)[:, hist_a:, :]

    # 1. Per-feature stereo L-R cosine/correlation preservation (asymmetric: 2x penalty on decorrelation!)
    p0, p1 = ap[0] - ap[0].mean(dim=0, keepdim=True), ap[1] - ap[1].mean(dim=0, keepdim=True)
    g0, g1 = ag[0] - ag[0].mean(dim=0, keepdim=True), ag[1] - ag[1].mean(dim=0, keepdim=True)
    corr_p = (p0 * p1).mean(dim=0) / (p0.pow(2).mean(dim=0).sqrt() * p1.pow(2).mean(dim=0).sqrt()).clamp_min(1e-5)
    corr_g = (g0 * g1).mean(dim=0) / (g0.pow(2).mean(dim=0).sqrt() * g1.pow(2).mean(dim=0).sqrt()).clamp_min(1e-5)
    d_corr = corr_g - corr_p
    loss_corr = torch.where(d_corr > 0, 2.0 * d_corr, 0.5 * d_corr).pow(2).mean()

    # 2. Per-channel audio latent RMS/std conservation (asymmetric: 2x penalty on shrinkage!)
    sd_p = ap.std(dim=1, unbiased=False).clamp_min(1e-5)
    sd_g = ag.std(dim=1, unbiased=False).clamp_min(1e-5)
    d_rms = torch.log(sd_g) - torch.log(sd_p)
    loss_rms = torch.where(d_rms > 0, 2.0 * d_rms, d_rms).pow(2).mean()

    total = w_corr * loss_corr + w_rms * loss_rms
    return total, {
        "l_aud_corr": float(loss_corr.detach().item()),
        "l_aud_rms": float(loss_rms.detach().item()),
    }
