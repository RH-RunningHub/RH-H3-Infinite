"""CPU unit tests for SenseNova-Realita SM120 imports, mesh topology, adaptive budget & configs.

Runs cleanly on BOTH bare CPU CI (no `torch`/`safetensors`) and full PyTorch CPU environments.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import rh_infinite.realita as realita_pkg
from rh_infinite.realita.core.compat import require_sensenova_realita
from rh_infinite.realita.live.driver import RealitaLiveConfig, normalize_task_mode
from rh_infinite.realita.live.mobility_planner import (
    ActionScenePlanner,
    ActionTier,
    SceneTier,
    VocalTier,
    parse_action_tier,
)
from rh_infinite.realita.single_gpu.runner import RealitaSingleGPUConfig, _build_default_global_prompt

_HAS_TORCH_AND_ST = (
    importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None
)


def test_realita_lazy_exports_import_cleanly_on_cpu() -> None:
    bare_syms = (
        "RealitaLiveConfig",
        "RealitaLiveDriver",
        "RealitaSingleGPUConfig",
        "RealitaSingleGPURunner",
        "ActionScenePlanner",
    )
    for sym in bare_syms:
        assert hasattr(realita_pkg, sym), f"Missing lazy export {sym}"
        assert getattr(realita_pkg, sym) is not None

    if _HAS_TORCH_AND_ST:
        for sym in ("UnifiedRealitaSM120Engine", "UnifiedSM120KVCache", "RealitaParallelVAE", "LiveAVDecoder"):
            assert getattr(realita_pkg, sym) is not None

    with pytest.raises(AttributeError):
        _ = getattr(realita_pkg, "NonExistentSymbolXYZ")


def test_realita_configs_prompt_builder_and_mobility_planner(tmp_path: Path) -> None:
    assert normalize_task_mode("ref2va") == "Ref2VA"
    assert normalize_task_mode("RefA2V") == "RefA2V"
    assert normalize_task_mode("refa2va") == "RefA2VA"
    with pytest.raises(ValueError, match="Unsupported task_mode"):
        normalize_task_mode("bogus_mode")

    live_cfg = RealitaLiveConfig(gpus=4, host="chloe_neon_en_female", task_mode="RefA2VA")
    assert live_cfg.gpus == 4 and live_cfg.step_mode == "b4_4fwd"

    sg_cfg = RealitaSingleGPUConfig(
        duration_s=15.0,
        width=768,
        height=1344,
        task_mode="RefA2VA",
        prompt="Hello viewers",
        out_path=tmp_path / "out.mp4",
    )
    assert sg_cfg.width == 768 and sg_cfg.height == 1344 and sg_cfg.attn_backend == "deco_compact"

    gp = _build_default_global_prompt("Warm greeting on a rainy street.", 2, True, 768, 1344)
    assert "<Picture 1>" in gp and "<Picture 2>" in gp and "<Audio 1>" in gp and "<Subject 1>" in gp

    assert parse_action_tier("A2") == ActionTier.A2
    assert parse_action_tier("expressive") == ActionTier.A2
    assert SceneTier.S1 < SceneTier.S2 and VocalTier.V0 < VocalTier.V1
    assert ActionScenePlanner is not None

    if importlib.util.find_spec("sensenova_realita") is None:
        with pytest.raises((ImportError, RuntimeError), match="realita"):
            require_sensenova_realita()


def test_realita_mesh_and_adaptive_ref_geoms() -> None:
    if not _HAS_TORCH_AND_ST:
        # Bare CI verifies all realita modules compile cleanly without requiring 2 GB torch wheel
        realita_root = Path(realita_pkg.__file__).resolve().parent
        py_files = sorted(realita_root.rglob("*.py"))
        assert len(py_files) >= 18
        for p in py_files:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        return

    from rh_infinite.realita.core.adaln_cache import B4_AUDIO_SIGMAS, B4_VIDEO_SIGMAS
    from rh_infinite.realita.core.unified_engine import build_adaptive_ref_geoms, resolve_mesh

    # 4 denoising steps = 5 sigma endpoints terminating cleanly at 0.0
    assert len(B4_VIDEO_SIGMAS) == 5 and B4_VIDEO_SIGMAS[0] == 1.0 and B4_VIDEO_SIGMAS[-1] == 0.0
    assert len(B4_AUDIO_SIGMAS) == 5 and B4_AUDIO_SIGMAS[0] == 1.0 and B4_AUDIO_SIGMAS[-1] == 0.0

    assert resolve_mesh((0,)) == (1, 1, ((0,),))
    assert resolve_mesh((0, 1)) == (2, 1, ((0, 1),))
    assert resolve_mesh((0, 1, 2, 3)) == (4, 1, ((0, 1, 2, 3),))
    # Default 8-GPU mesh is Switch-matched TP4xCP2
    assert resolve_mesh((0, 1, 2, 3, 4, 5, 6, 7)) == (4, 2, ((0, 1, 2, 3), (4, 5, 6, 7)))
    # Explicit TP8xCP1 override
    assert resolve_mesh((0, 1, 2, 3, 4, 5, 6, 7), tp_size=8, cp_size=1) == (8, 1, ((0, 1, 2, 3, 4, 5, 6, 7),))
    with pytest.raises(ValueError, match="Unsupported GPU count"):
        resolve_mesh((0, 1, 2))

    # Single ref keeps exact canvas; multi-ref applies adaptive budgeter unless disabled
    assert build_adaptive_ref_geoms(1, 768, 1344) == [(768, 1344)]
    assert build_adaptive_ref_geoms(1, 1344, 768) == [(1344, 768)]
    assert build_adaptive_ref_geoms(4, 768, 1344) == [(512, 768), (384, 512), (384, 512), (384, 512)]
    assert build_adaptive_ref_geoms(3, 1344, 768) == [(768, 512), (512, 384), (512, 384)]
    assert build_adaptive_ref_geoms(3, 768, 1344, budgeted=False) == [(768, 1344)] * 3
