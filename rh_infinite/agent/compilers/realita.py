"""Thin Unified SenseNova-Realita Engine Compiler (`rh_infinite/agent/compilers/realita.py`).

Unified compiler adapter sharing the same runtime and brain as H3:
  - ZERO circular imports (`realita` -> `agent` strictly one-way!).
  - Uses the EXACT same `LiveAgentRuntime` + `WindowBrain` + `GovernancePolicy` + `TransactionalMemoryStore`
    as H3, compiling `WindowBeat` DIRECTLY into Realita's `global_text` & `<=128`-token `motion_text`
    (ZERO wasted H3 compilation, ZERO discarded WindowBrain visuals!).
  - Fixes v5 multi-window lip closure (`close_lips_after = not beat.has_more_in_turn`)!
  - Preserves Realita's `RealitaSegment` contract (`is_silent`, `kind`, `n_chunks`, `motion_text`,
    `spoken_line`, `action_id`, `action_tier`, `scene_tier`, `vocal_tier`, `song_title`, `meta`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..perception.nlu import count_speech_units
from ..prompts.guard import compose_subject_clause, sanitize_spoken_text, sanitize_visual_intent
from ..schema.governance import GovernancePolicy
from ..schema.host import HostPackage
from ..schema.window import (
    FRAMING_LABELS,
    LiveControlParams,
    PhysicalSceneState,
    TurnPosition,
    VisualExprState,
    WindowBeat,
)
from .base import CompiledPrompt, env_motion_clause, genderize_en


@dataclass
class RealitaSegment:
    """Engine segment consumed by `rh_infinite/realita/live/driver.py`."""

    is_silent: bool
    kind: str                          # "speech" | "idle" | "action" | "sing"
    n_chunks: int
    motion_text: str
    spoken_line: str = ""
    action_id: str = ""
    action_tier: str = "A1"
    scene_tier: str = "S1"
    vocal_tier: str = "V1"
    song_title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def compile_realita_global_text(host: HostPackage, *, width: int = 0, height: int = 0) -> str:
    """Compile SenseNova-Realita's persistent 6-section `GLOBAL` identity anchor from `HostPackage v2`."""
    p = host.persona
    v = host.visual
    w = width or v.width
    h = height or v.height
    orient = "vertical portrait" if h > w else ("square" if h == w else "widescreen landscape")
    fr_label = FRAMING_LABELS.get(v.framing, "Medium close-up")
    style_pfx = (v.style_prefix_en or "Live-action").strip().rstrip(",.")
    lang_name = "English" if p.language == "en" else "Mandarin Chinese"
    subj = v.subject_en.strip().rstrip(".")
    env = v.environment_en.strip().rstrip(".")
    light = env_motion_clause(host)
    timbre = (host.vocal.timbre_en or "warm, crisp, and natural").strip().rstrip(".")

    return (
        f"Style: {style_pfx}, {orient} ({w}x{h}), {fr_label.lower()}.\n"
        f"Subject: {subj}.\n"
        f"Environment: {env}.\n"
        f"Lighting: {light}\n"
        f"Voice: Native {lang_name} speaker ({p.gender}), {timbre}.\n"
        f"Continuity: Preserve exact face identity, hair, outfit, and background geometry across chunks."
    )


class RealitaPromptCompiler:
    """Thin `EngineCompiler` translating structured `WindowBeat` -> Realita `<=128`-token `motion_text`."""

    engine_name: str = "realita"

    def __init__(
        self,
        host: HostPackage,
        *,
        chunk_dur_s: float = 0.708,
        action_tier: str = "A1",
        scene_tier: str = "S1",
        vocal_tier: str = "V1",
    ) -> None:
        self.host = host
        self.chunk_dur_s = max(0.35, float(chunk_dur_s))
        self.action_tier = action_tier
        self.scene_tier = scene_tier
        self.vocal_tier = vocal_tier
        self.controls: LiveControlParams = LiveControlParams()

    def reload_host(self, host: HostPackage) -> None:
        self.host = host

    def set_controls(self, controls: LiveControlParams) -> None:
        self.controls = controls.copy()

    def set_tiers(
        self,
        *,
        action_tier: str | None = None,
        scene_tier: str | None = None,
        vocal_tier: str | None = None,
    ) -> None:
        if action_tier:
            self.action_tier = action_tier
        if scene_tier:
            self.scene_tier = scene_tier
        if vocal_tier:
            self.vocal_tier = vocal_tier

    def estimate_chunks(self, beat: WindowBeat) -> int:
        if not beat.is_speech:
            return max(3, int(round(beat.window_dur_s / self.chunk_dur_s)))
        is_en = self.host.persona.language == "en"
        units = count_speech_units(beat.say, is_en=is_en)
        dur = max(self.chunk_dur_s * 2, self.host.vocal.speech_overhead_s + units * self.host.vocal.speech_s_per_unit + 0.35)
        return max(2, min(8, int(math.ceil(dur / self.chunk_dur_s))))

    def compile(
        self,
        beat: WindowBeat,
        *,
        scene_state: PhysicalSceneState,
        voice_tone_en: str,
        governance: GovernancePolicy,
        window_id: int,
    ) -> CompiledPrompt:
        h = self.host
        gender = h.persona.gender
        subj_lo = "he" if gender == "male" else "she"
        poss = "his" if gender == "male" else "her"
        def_fr = h.visual.framing

        say_clean = sanitize_spoken_text(beat.say)
        is_speech = bool(say_clean)

        start_ss = beat.start_scene_state.copy() if beat.start_scene_state is not None else scene_state.copy()
        end_ss = beat.end_scene_state.copy() if beat.end_scene_state is not None else start_ss.copy()
        if governance.motion.camera_mode == "static_only":
            end_ss.framing = def_fr

        clean_act = sanitize_visual_intent(
            beat.action_en,
            envelope=h.visual.motion_envelope,
            is_silent=(not is_speech),
            max_words=28,
        )
        if not clean_act:
            clean_act = (
                "speaks expressively with crisp eye contact"
                if is_speech
                else "breathes calmly with lips closed and steady gaze"
            )
        clean_act = genderize_en(clean_act, gender)
        act_clause = compose_subject_clause(subj_lo, clean_act)
        act_clause = act_clause[0].upper() + act_clause[1:]

        n_chunks = self.estimate_chunks(beat)

        if is_speech:
            close_lips = beat.turn_position in (TurnPosition.SOLO, TurnPosition.END)
            tail = (
                f"Finishes cleanly with {poss} lips closing naturally."
                if close_lips
                else "Keeps an open, engaged expression flowing into the next phrase."
            )
            anchor = (
                f"Starting {start_ss.to_anchor_en(def_fr, gender=gender)}, "
                if start_ss.is_non_default(def_fr)
                else ""
            )
            _, _, _, emo_tone_en = self.controls.emotion_visual_cues_en(gender, style=h.visual.style)
            tone = (emo_tone_en or voice_tone_en or h.vocal.timbre_en or "warm and natural").strip().rstrip(".")
            motion_text = f"{anchor}{act_clause} while speaking in a {tone} voice: {say_clean} {tail}"
            prompt_state = "FLOW_CONTINUE" if beat.turn_position in (TurnPosition.MIDDLE, TurnPosition.END) else "SPEECH_ONSET"
            end_ss.prev_was_speech = True
            return CompiledPrompt(
                prompt=motion_text,
                body_en=f"[{prompt_state}] {clean_act}",
                camera_en="",
                sfx_en="",
                prompt_state=prompt_state,
                route_tag="speech",
                has_sfx=False,
                uses_audio_ref=True,
                audio_mode="on_screen_speech",
                end_scene_state=end_ss,
                engine_extra={
                    "kind": "speech",
                    "n_chunks": n_chunks,
                    "action_tier": self.action_tier,
                    "scene_tier": self.scene_tier,
                    "vocal_tier": self.vocal_tier,
                    "close_lips_after": close_lips,
                },
            )

        # Silent living presence / stunt exit
        if start_ss.is_non_default(def_fr) and not end_ss.is_non_default(def_fr):
            anchor = start_ss.to_anchor_en(def_fr, gender=gender)
            motion_text = f"Starting {anchor}, {subj_lo} returns smoothly to a relaxed front-facing portrait with lips softly closed."
            prompt_state = "STUNT_EXIT"
        else:
            prompt_state = "PRESENCE_AFTERGLOW" if beat.expr_state == VisualExprState.AFTERGLOW.value else "PRESENCE_IDLE"
            motion_text = f"Silent portrait presence with lips softly closed: {act_clause}, steady natural breathing."

        end_ss.prev_was_speech = False
        return CompiledPrompt(
            prompt=motion_text,
            body_en=f"[{prompt_state}] {clean_act}",
            camera_en="",
            sfx_en="",
            prompt_state=prompt_state,
            route_tag="silent",
            has_sfx=False,
            uses_audio_ref=False,
            audio_mode="silent_or_foley",
            end_scene_state=end_ss,
            engine_extra={
                "kind": "idle",
                "n_chunks": n_chunks,
                "action_tier": self.action_tier,
                "scene_tier": self.scene_tier,
                "vocal_tier": self.vocal_tier,
                "close_lips_after": True,
            },
        )
