"""CPU unit tests for Pure-PyTorch LBH-2D Latent Upscaler & Seam-Zero Two-Pass Schedules.

Runs cleanly on BOTH bare CPU CI (no `torch` installed) and full PyTorch CPU environments.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rh_infinite.serve.omni_ref_setup import TWO_PASS_TIERS, h3_window_spec, two_pass_tier_spec

LBH_SRC = (
    Path(__file__).resolve().parent.parent
    / "rh_infinite"
    / "h3_infinite"
    / "single_gpu"
    / "lbh_upscaler_2d.py"
)


def _extract_literal_list(src_path: Path, name: str) -> list[float]:
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return list(ast.literal_eval(node.value))
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return list(ast.literal_eval(node.value))
    raise AssertionError(f"Constant {name} not found in {src_path}")


def test_lbh_upscaler_has_zero_comfyui_dependencies() -> None:
    tree = ast.parse(LBH_SRC.read_text(encoding="utf-8"), filename=str(LBH_SRC))
    imported: set[str] = set()
    defined_classes: set[str] = set()
    defined_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.ClassDef):
            defined_classes.add(node.name)
        elif isinstance(node, ast.FunctionDef):
            defined_funcs.add(node.name)
    assert "folder_paths" not in imported
    assert "comfy" not in imported
    assert {"VideoLatentResizer", "LatentResizer", "FourierScaleEmbedding2D", "PSUpsampleBank"}.issubset(defined_classes)
    assert {"load_lbh_2d", "upscale_latent_2d", "make_norm_tensors"}.issubset(defined_funcs)


def test_double_normalization_contract_exact_math() -> None:
    mean = _extract_literal_list(LBH_SRC, "LATENTS_MEAN")
    std = _extract_literal_list(LBH_SRC, "LATENTS_STD")
    assert len(mean) == 24
    assert len(std) == 24
    assert all(s > 0.0 for s in std)

    # Pure-NumPy verification of affine double-normalization contract (runs even without torch)
    rng = np.random.default_rng(0)
    z_np = rng.standard_normal((1, 24, 5, 8, 12)).astype(np.float32)
    mu_np = np.asarray(mean, dtype=np.float32).reshape(1, 24, 1, 1, 1)
    sd_np = np.asarray(std, dtype=np.float32).reshape(1, 24, 1, 1, 1)
    z_in_np = (z_np - mu_np) / sd_np
    z_rt_np = z_in_np * sd_np + mu_np
    assert np.allclose(z_rt_np, z_np, atol=1e-5)

    if importlib.util.find_spec("torch") is None:
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from rh_infinite.h3_infinite.single_gpu.lbh_upscaler_2d import make_norm_tensors, upscale_latent_2d

    mu, sigma = make_norm_tensors("cpu", torch.float32)
    assert tuple(mu.shape) == (1, 24, 1, 1, 1)
    assert tuple(sigma.shape) == (1, 24, 1, 1, 1)

    recorded: dict[str, torch.Tensor] = {}

    class _IdentitySpatialStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.resizer = nn.Module()
            self.resizer.tier_dim = 0

        def forward(
            self,
            x: torch.Tensor,
            *,
            scale: float | None = None,
            target_hw: tuple[int, int] | None = None,
            enable_chunking: bool = False,
            chunk_frames: int | None = None,
            tier: int | None = None,
        ) -> torch.Tensor:
            del scale, enable_chunking, chunk_frames, tier
            recorded["z_in"] = x.detach().clone()
            b, c, t, _, _ = x.shape
            h_out, w_out = target_hw
            flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, x.shape[3], x.shape[4])
            up = F.interpolate(flat, size=(h_out, w_out), mode="bilinear", align_corners=False)
            return up.reshape(b, t, c, h_out, w_out).permute(0, 2, 1, 3, 4).contiguous()

    torch.manual_seed(0)
    z_norm = torch.randn(1, 24, 5, 8, 12, dtype=torch.float32)
    stub = _IdentitySpatialStub()

    out = upscale_latent_2d(stub, z_norm, target_hw=(12, 18), double_norm=True)
    assert tuple(out.shape) == (1, 24, 5, 12, 18) and out.dtype == torch.float32
    assert torch.allclose(recorded["z_in"], (z_norm - mu) / sigma, atol=1e-5)

    flat_z = z_norm.permute(0, 2, 1, 3, 4).reshape(5, 24, 8, 12)
    expected_out = F.interpolate(flat_z, size=(12, 18), mode="bilinear", align_corners=False)
    expected_out = expected_out.reshape(1, 5, 24, 12, 18).permute(0, 2, 1, 3, 4)
    assert torch.allclose(out, expected_out, atol=1e-5)

    same = upscale_latent_2d(stub, z_norm, target_hw=(8, 12), double_norm=True)
    assert torch.allclose(same, z_norm)


def test_video_latent_resizer_cpu_forward_chunking_and_arch_detect() -> None:
    if importlib.util.find_spec("torch") is None:
        # Bare CI verifies module syntax cleanly without requiring 2 GB torch wheel
        compile(LBH_SRC.read_text(encoding="utf-8"), str(LBH_SRC), "exec")
        return

    import torch

    from rh_infinite.h3_infinite.single_gpu.lbh_upscaler_2d import (
        VideoLatentResizer,
        _detect_arch,
        upscale_latent_2d,
    )

    torch.manual_seed(7)
    model = VideoLatentResizer(
        in_channels=24,
        in_blocks=1,
        out_blocks=1,
        channels=32,
        dropout=0.0,
        temporal_every=1,
        use_multiscale_temporal=False,
        temporal_kernel=3,
        use_dual_scale=True,
        use_coord=True,
        use_se=True,
        use_large_kernel=False,
        use_post_refine=True,
        embed_dim=32,
        dual_embed_freq=8,
        tier_dim=0,
        learned_upsample_ks=[2],
    ).eval()

    cfg = _detect_arch(model.state_dict())
    assert cfg["in_channels"] == 24 and cfg["channels"] == 32
    assert cfg["use_coord"] is True and cfg["use_se"] is True and cfg["learned_upsample_ks"] == [2]

    z = torch.randn(1, 24, 6, 8, 10, dtype=torch.float32)
    y_full = upscale_latent_2d(model, z, target_hw=(12, 15), double_norm=True, enable_chunking=False)
    y_chunk = upscale_latent_2d(model, z, target_hw=(12, 15), double_norm=True, enable_chunking=True, chunk_frames=4)
    assert tuple(y_full.shape) == (1, 24, 6, 12, 15)
    assert tuple(y_chunk.shape) == (1, 24, 6, 12, 15)
    assert torch.isfinite(y_full).all() and torch.isfinite(y_chunk).all()


def test_two_pass_seam_zero_tiers_and_window_specs() -> None:
    assert set(TWO_PASS_TIERS.keys()) == {"2+2", "3+3", "4+4"}
    t22 = two_pass_tier_spec("2+2")
    t33 = two_pass_tier_spec("3+3")
    t44 = two_pass_tier_spec("4+4")
    assert t22["split_idx"] == 2 and t22["fix_hist_euler"] is True
    assert t33["split_idx"] == 3 and t33["fix_hist_euler"] is True
    assert t44["split_idx"] == 4 and t44["fix_hist_euler"] is True and t44["p2_mild_steps"] == (0, 1)

    with pytest.raises(ValueError, match="quality_tier"):
        two_pass_tier_spec("5+5")

    spec37 = h3_window_spec(37)
    assert spec37["total_frames"] == 124
    assert spec37["emit_frames"] == 102
    assert spec37["w0_emit_frames"] == 119
    assert spec37["window_s"] == pytest.approx(4.25, abs=1e-3)
    with pytest.raises(ValueError):
        h3_window_spec(20)
