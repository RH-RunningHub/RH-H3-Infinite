"""Token pack/unpack helpers (`physics_pack.py`)."""

from __future__ import annotations

import torch

def pack_video_tokens(z: torch.Tensor) -> torch.Tensor:
    """Pack `(1, 24, T, lh, lw)` video latent volume -> `(T*(lh/2)*(lw/2), 96)`."""
    _, c, t, lh, lw = z.shape
    return (
        z.reshape(1, c, t, lh // 2, 2, lw // 2, 2)
        .permute(0, 2, 3, 5, 1, 4, 6)
        .reshape(t * (lh // 2) * (lw // 2), c * 4)
        .contiguous()
    )


def unpack_video_tokens(tok: torch.Tensor, t: int, lh: int, lw: int) -> torch.Tensor:
    """Unpack `(T*(lh/2)*(lw/2), 96)` tokens -> `(1, 24, T, lh, lw)`."""
    return (
        tok.reshape(1, t, lh // 2, lw // 2, 24, 2, 2)
        .permute(0, 4, 1, 2, 5, 3, 6)
        .reshape(1, 24, t, lh, lw)
        .contiguous()
    )


def unpack_audio_tokens(x0_a: torch.Tensor, at: int) -> torch.Tensor:
    """Unpack `(2*AT, 32)` audio tokens -> `(2, 32, AT)` stereo audio latent."""
    return x0_a.reshape(2, at, 32).permute(0, 2, 1).contiguous()
