"""Thin facade over the modular `rh_infinite.agent` v3 livestream host architecture.

Preserves `LiveEvolutionBrain`, `compile_physical_h3_prompt`, and `set_active_scene` while
delegating all logic cleanly to `rh_infinite.agent.{grounding, perception, memory, cognition, timeline, compiler, runtime}`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .compiler.h3_compiler import H3PromptCompiler
from .grounding.loader import load_host_package
from .runtime.orchestrator import LiveHostRuntime
from .schema.events import EngineFeedbackEvent
from .schema.host import HostPackage
from .schema.plan import BroadcastState, PackedWindow
from .timeline.prosody import count_speech_chars

_ACTIVE_HOST: HostPackage | None = None


def _get_active_host() -> HostPackage:
    global _ACTIVE_HOST
    if _ACTIVE_HOST is None:
        _ACTIVE_HOST = load_host_package("beach")
    return _ACTIVE_HOST


def set_active_scene(scene: str) -> HostPackage:
    """Select active `HostPackage` by host_id or alias ('beach' | 'chloe' | YAML path)."""
    global _ACTIVE_HOST
    _ACTIVE_HOST = load_host_package(scene)
    return _ACTIVE_HOST


def compile_physical_h3_prompt(
    visual_cue: str,
    spoken_zh: str,
    *,
    is_silent: bool = False,
    lead_s: float = 0.30,
    tail_s: float = 0.65,
    continues: bool = False,
    resumes: bool = False,
    host: HostPackage | None = None,
) -> str:
    """Compile a pure UI-free MiniMax-H3 Ref2VA prompt via `H3PromptCompiler`."""
    pkg = host or _get_active_host()
    compiler = H3PromptCompiler(pkg)
    say = "" if is_silent else spoken_zh.strip()
    win = PackedWindow(
        audio_mode="on_screen_speech" if say else "silent_or_foley",
        say=say,
        chars=count_speech_chars(say),
        pred_speech_s=0.0,
        lead_s=lead_s,
        tail_s=tail_s,
        resumes=resumes,
        continues=continues,
        crosses_turns=False,
        broadcast_state=BroadcastState.SOLO_TALK.value if say else BroadcastState.VIBE_QUIET.value,
        mood="calm_warm",
        voice_tone_en="warm, relaxed, and conversational",
        visual_intent_en=visual_cue,
        lead_why="",
        tail_why="",
        thought="",
        topic="",
    )
    prompt, _ = compiler.compile(win)
    return prompt


class LiveEvolutionBrain:
    """Wrapper around `LiveHostRuntime` returning engine plan dicts for both H3 and Realita."""

    def __init__(
        self,
        relay_url: str | None = None,
        inbox_path: Path | None = None,
        fallback_deck: list[dict[str, Any]] | None = None,
        *,
        scene: str | Path | HostPackage = "beach",
        mode: str = "passive",
        trace_path: Path | None = None,
        audience_persist_path: Path | None = None,
        start_workers: bool = True,
        window_s: float = 4.25,
        idle_window_s: float | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        del fallback_deck
        pkg = scene if isinstance(scene, HostPackage) else set_active_scene(str(scene))
        self.runtime = LiveHostRuntime(
            pkg,
            mode=mode,
            relay_url=relay_url,
            api_key=api_key,
            model=model,
            inbox_path=inbox_path,
            trace_path=trace_path,
            audience_persist_path=audience_persist_path,
            start_workers=start_workers,
            window_s=window_s,
            idle_window_s=idle_window_s,
        )
        self.host = self.runtime.host

    def next_plan(self, *, max_wait_s: float | None = None) -> dict[str, Any]:
        return self.runtime.next_plan(max_wait_s=max_wait_s).to_engine_dict()

    def has_urgent_event(self) -> bool:
        return self.runtime.has_urgent_event()

    def has_ready_audience_speech(self) -> bool:
        return self.runtime.has_ready_audience_speech()

    def cancel_last_presence_window(self) -> bool:
        return self.runtime.cancel_last_presence_window()

    def report_feedback(
        self,
        *,
        window_id: int,
        aired_text: str,
        audio_rms: float,
        seam_score: float,
        rtf: float,
        actual_tail_s: float = 0.0,
    ) -> None:
        self.runtime.report_feedback(
            EngineFeedbackEvent(
                window_id=window_id,
                aired_text=aired_text,
                audio_rms=audio_rms,
                seam_score=seam_score,
                rtf=rtf,
                actual_tail_s=actual_tail_s,
            )
        )

    def reload_host(self, new_host: HostPackage, *, reset_timeline: bool = False) -> None:
        """Hot-reload HostPackage persona/prompts/UI metadata in <50ms without engine restart."""
        self.runtime.reload_host(new_host, reset_timeline=reset_timeline)
        self.host = self.runtime.host

    def close(self) -> None:
        self.runtime.close()
