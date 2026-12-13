"""Core H3 packed-latent unpacking and modular pipeline subset helpers (`tensor_utils.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from rh_infinite.common.kernel_loader import resolve_model_path


def unpack(
    rows: torch.Tensor,
    audio: torch.Tensor,
    T: int,
    H: int,
    W: int,
    ncv: int,
    nca: int,
) -> dict[str, torch.Tensor]:
    """Unpack Ref2VA target video rows `[ncv + T*(H/2)*(W/2), 96]` and audio rows `[nca + 2*AT, 32]`."""
    v = (
        rows[ncv:]
        .reshape(1, T, H // 2, W // 2, 24, 1, 2, 2)
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .reshape(1, 24, T, H, W)
        .contiguous()
    )
    a = audio[nca:].reshape(2, -1, 32).permute(0, 2, 1).contiguous()
    return {"video": v, "audio": a}


def subset(
    workflow: str,
    keep: Callable[[str], bool],
    *,
    model_dir: str | Path | None = None,
) -> Any:
    """Build a filtered diffusers `SequentialPipelineBlocks` subset for MiniMax-H3 presentation/encoding."""
    from diffusers import ModularPipeline
    from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks

    model_root = Path(model_dir) if model_dir is not None else resolve_model_path("h3")
    blocks = ModularPipeline.from_pretrained(model_root, workflow=workflow, local_files_only=True).blocks
    return SequentialPipelineBlocks.from_blocks_dict(
        {k: v for k, v in blocks.sub_blocks.items() if keep(k)}
    ).init_pipeline(str(model_root))


__all__ = ["subset", "unpack"]
