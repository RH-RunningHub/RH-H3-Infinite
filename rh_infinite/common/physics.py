"""Shared Signal-Processing & Physics Primitives facade (`rh_infinite/common/physics.py`).

Split cleanly into cohesive submodules (`physics_spectral`, `physics_losses`,
`physics_deflicker`, `physics_audio`, `physics_pack`) while preserving 100% of
public exports for `h3_infinite`, `realita`, and `serve`.
"""

from __future__ import annotations

from .physics_audio import (
    LiveAudioBedPolish,
    compute_audio_idle_ref,
    lookahead_audio_limiter,
    slice_window_audio,
    stabilize_idle_audio_latent,
)
from .physics_deflicker import (
    Causal17fDeflicker,
    _load_deflicker_cpu_lib,
    _sep_avg_pool2d,
    causal_17f_deflicker,
)
from .physics_losses import (
    differentiable_audio_stereo_loss,
    differentiable_motion_conservation_loss,
    differentiable_spectral_cov_loss,
)
from .physics_pack import pack_video_tokens, unpack_audio_tokens, unpack_video_tokens
from .physics_spectral import (
    A_SIGMAS_4,
    KNOTS_4,
    V_SIGMAS_4,
    _pc_minor_gain_tensor,
    apply_spectral_cov_stabilizer,
    compute_ref_stats,
    compute_spectral_health,
    f32,
    pc_apply,
    pc_basis,
    pc_minor_gain,
    shift_sigma,
    stabilizer_kwargs_for_profile,
)

__all__ = [
    "A_SIGMAS_4",
    "Causal17fDeflicker",
    "KNOTS_4",
    "LiveAudioBedPolish",
    "V_SIGMAS_4",
    "_load_deflicker_cpu_lib",
    "_pc_minor_gain_tensor",
    "_sep_avg_pool2d",
    "apply_spectral_cov_stabilizer",
    "causal_17f_deflicker",
    "compute_audio_idle_ref",
    "compute_ref_stats",
    "compute_spectral_health",
    "differentiable_audio_stereo_loss",
    "differentiable_motion_conservation_loss",
    "differentiable_spectral_cov_loss",
    "f32",
    "lookahead_audio_limiter",
    "pack_video_tokens",
    "pc_apply",
    "pc_basis",
    "pc_minor_gain",
    "shift_sigma",
    "slice_window_audio",
    "stabilize_idle_audio_latent",
    "stabilizer_kwargs_for_profile",
    "unpack_audio_tokens",
    "unpack_video_tokens",
]
