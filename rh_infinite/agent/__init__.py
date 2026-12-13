"""Shared Bilingual Live Host & Director Agent Package (`rh_infinite.agent`).

Powers BOTH engines (`RH-H3 Infinite` and `SenseNova-Realita SM120`) with:
  - 3-Lane asynchronous `LiveHostRuntime` / `LiveEvolutionBrain`
  - `RealitaLiveDirector` / `RealitaPromptCompiler` (tiered mobility + singing envelope)
  - Graceful `HostPackage` grounding (`assets_installed` detection + download hints)
  - Official MiniMax-H3 skill pack (`OfficialSkillPack`)
  - Sanitized OpenAI-compatible `H3LLMClient` + `LLMGateway`
"""

from .compiler import H3PromptCompiler, VisualPostureTracker, genderize_en, sanitize_spoken_zh, sanitize_visual_intent
from .grounding import (
    ASSETS_INSTALL_HINT,
    HOST_ALIASES,
    check_host_assets,
    list_hosts,
    list_hosts_metadata,
    load_host_package,
    resolve_host_asset,
    verify_prefix_parity,
)
from .live_evolution import LiveEvolutionBrain, compile_physical_h3_prompt, set_active_scene
from .llm_client import H3LLMClient, LLMCallResult, LLMConfig, extract_json_object
from .official_skill import OfficialSkillPack, load_official_h3_skills
from .runtime import LLMGateway, LiveHostRuntime
from .schema import HostPackage


def __getattr__(name: str):
    if name in ("RealitaLiveDirector", "RealitaPromptCompiler", "RealitaSegment"):
        from . import realita_agent

        return getattr(realita_agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ASSETS_INSTALL_HINT",
    "H3LLMClient",
    "H3PromptCompiler",
    "HOST_ALIASES",
    "HostPackage",
    "LLMCallResult",
    "LLMConfig",
    "LLMGateway",
    "LiveEvolutionBrain",
    "LiveHostRuntime",
    "OfficialSkillPack",
    "RealitaLiveDirector",
    "RealitaPromptCompiler",
    "RealitaSegment",
    "VisualPostureTracker",
    "check_host_assets",
    "compile_physical_h3_prompt",
    "extract_json_object",
    "genderize_en",
    "list_hosts",
    "list_hosts_metadata",
    "load_host_package",
    "load_official_h3_skills",
    "resolve_host_asset",
    "sanitize_spoken_zh",
    "sanitize_visual_intent",
    "set_active_scene",
    "verify_prefix_parity",
]
