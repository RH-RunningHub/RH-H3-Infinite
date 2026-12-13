"""Text frontend placement for co-resident native DiT and decoder weights (`h3_resident_layout.py`)."""

from __future__ import annotations

import torch


class ResidentTextFrontend(torch.nn.Module):
    def __init__(self, projection, refiner, device: int) -> None:
        super().__init__()
        self.projection = projection.to(device)
        self.refiner = refiner.to(device)
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        owner = x.device
        x = x.to(self.device)
        return self.refiner(self.projection(x)).to(owner)


def place_text_frontend(model, device: int = 7) -> None:
    if torch.cuda.is_available():
        device = min(int(device), max(0, torch.cuda.device_count() - 1))
    model.context_embedder = ResidentTextFrontend(model.context_embedder, model.token_refiner, device)
    model.token_refiner = torch.nn.Identity()
