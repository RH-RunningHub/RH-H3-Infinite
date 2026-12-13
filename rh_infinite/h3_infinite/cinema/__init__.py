"""RH-H3 Infinite MasterDirector v4.1 Cinema Engine (`rh_infinite/h3_infinite/cinema`).

Supports BOTH:
  - `--backend 1gpu --tier 2+2|3+3|4+4`: Direct single-GPU Seam-Zero Two-Pass execution via
    `H3TwoPassEngine` (zero server needed, `< 24 GiB` peak VRAM, works offline with `--storyboard` + `--no-vlm-guard`).
  - `--backend serve`: Thin `0.5s` client of the persistent multi-GPU `rh-infinite serve` daemon
    with cooperative lease preemption, O(1) Handle-branching single-shot reroll, and `/dev/shm` IPC.

Preserves 100% of MasterDirector v4.1 capabilities:
  - Single-pass atomic `MasterDirector` (`<= 30s`) + 2-tier longform (`> 30s`) planning
  - Official MiniMax-H3 `9+3` (`ref-en.txt`) & `0-Ref` (`base-en.txt`) 6-section compiler
  - `< 5ms` deterministic Reference, Outfit-Override, 3D Facing, Dual-Color Attribution & Style Firewall
  - Cross-`CUT` 2-Ref closed-loop `AnchorHarvester` (Laplacian keyframe + Shot-2 close-up + VAD voice)
  - L0 Physics + optional L2 VLM Continuity Guard + `< 0.8s` nonlinear J/L-Cut mastering
"""

from __future__ import annotations

from typing import Any

from .compiler import CompiledWindow, compile_window_prompt_and_refs, validate_window_firewall
from .schema import (
    AssetRecord,
    AssetRegistry,
    AudioRefBinding,
    DialogueTurn,
    ProjectSpec,
    SceneOutline,
    StoryboardPlan,
    VideoRefBinding,
    VisualRefBinding,
    WindowPlan,
    WindowRefManifest,
    WorldState,
)

__all__ = [
    "AnchorHarvester",
    "AssetRecord",
    "AssetRegistry",
    "AudioRefBinding",
    "CinemaDirector",
    "CinemaLLMClient",
    "CinemaQualityGuard",
    "CinemaRunner",
    "CompiledWindow",
    "DialogueTurn",
    "GuardResult",
    "ProjectSpec",
    "SceneOutline",
    "StoryboardPlan",
    "VideoRefBinding",
    "VisualRefBinding",
    "WindowPlan",
    "WindowRefManifest",
    "WorldState",
    "assemble_film",
    "compile_window_prompt_and_refs",
    "save_shot_artifacts",
    "validate_window_firewall",
]


def __getattr__(name: str) -> Any:
    if name == "AnchorHarvester":
        from .anchor_harvester import AnchorHarvester

        return AnchorHarvester
    if name in ("CinemaDirector", "CinemaLLMClient"):
        from . import director

        return getattr(director, name)
    if name in ("CinemaQualityGuard", "GuardResult"):
        from . import guard

        return getattr(guard, name)
    if name in ("assemble_film", "save_shot_artifacts"):
        from . import mastering

        return getattr(mastering, name)
    if name == "CinemaRunner":
        from .runner import CinemaRunner

        return CinemaRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
