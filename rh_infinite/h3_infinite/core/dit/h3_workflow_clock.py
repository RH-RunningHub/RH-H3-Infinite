"""Flow-matching sigma <-> Diffusers H3 velocity conventions in float32 (`h3_workflow_clock.py`)."""

from __future__ import annotations

import torch


def model_time(sigma: float) -> float:
    return float(1.0 - torch.tensor(sigma, dtype=torch.float32))


def euler(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float,
    sigma_next: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.tensor(model_time(sigma), dtype=sample.dtype, device=sample.device)
    clean = sample + (1.0 - t) * velocity
    ratio = torch.tensor(sigma_next, dtype=torch.float32, device=sample.device) / torch.tensor(
        sigma, dtype=torch.float32, device=sample.device
    )
    state = ratio * sample.float() + (1.0 - ratio) * clean.float()
    return state.to(sample.dtype), clean
