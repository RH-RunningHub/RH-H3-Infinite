"""Prompts & Guardrails Public Exports (`rh_infinite/agent/prompts/__init__.py`)."""

from .guard import (
    PHANTOM_IDLE_EN_RE,
    PHANTOM_IDLE_ZH_RE,
    SPOKEN_ENG_LEAK_RE,
    compose_subject_clause,
    guard_spoken_egress,
    inspect_bundle_ingress,
    is_independent_subject_clause,
    sanitize_camera_en,
    sanitize_sfx_en,
    sanitize_spoken_text,
    sanitize_visual_intent,
)
from .templates import (
    IDLE_ARCHETYPES_EN,
    IDLE_ARCHETYPES_ZH,
    build_continuation_cue,
    build_idle_talk_cue,
    build_living_idle_arc_cue,
    build_onset_cue,
    build_system_prompt,
    local_time_context,
)

__all__ = [
    "IDLE_ARCHETYPES_EN",
    "IDLE_ARCHETYPES_ZH",
    "PHANTOM_IDLE_EN_RE",
    "PHANTOM_IDLE_ZH_RE",
    "SPOKEN_ENG_LEAK_RE",
    "build_continuation_cue",
    "build_idle_talk_cue",
    "build_living_idle_arc_cue",
    "build_onset_cue",
    "build_system_prompt",
    "compose_subject_clause",
    "guard_spoken_egress",
    "inspect_bundle_ingress",
    "is_independent_subject_clause",
    "local_time_context",
    "sanitize_camera_en",
    "sanitize_sfx_en",
    "sanitize_spoken_text",
    "sanitize_visual_intent",
]
