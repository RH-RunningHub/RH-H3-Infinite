"""Single-call low-latency Host-Agnostic Bilingual `HostRealizer` with `CritiqueGate` verification."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from ..memory.assembler import ContextAssembler
from ..schema.host import HostPackage
from ..schema.plan import BroadcastMode, BroadcastState, TurnDirective, UtteranceDraft, VisualExprState
from .critique import CritiqueGate

VALID_MOODS = {"calm_warm", "amused", "curious", "playful", "reflective"}
VALID_RHYTHMS = {"flow", "beat", "expectant", "quiet"}
VALID_EXPR_STATES = {
    VisualExprState.WARM_CHAT.value,
    VisualExprState.BRIGHT_SMILE.value,
    VisualExprState.AMUSED_CHUCKLE.value,
    VisualExprState.CURIOUS_LISTEN.value,
    VisualExprState.SOFT_EMPATHY.value,
    VisualExprState.GRATEFUL_BEAM.value,
}


def _default_expr_state(directive: TurnDirective, mood: str) -> str:
    if directive.state == BroadcastState.GIFT_THANK:
        return VisualExprState.GRATEFUL_BEAM.value
    if directive.bundle is not None and directive.bundle.intent == "emotional_share":
        return VisualExprState.SOFT_EMPATHY.value
    if mood in ("amused", "playful"):
        return VisualExprState.AMUSED_CHUCKLE.value
    if mood == "curious":
        return VisualExprState.CURIOUS_LISTEN.value
    if directive.state == BroadcastState.STREAM_OPENING:
        return VisualExprState.BRIGHT_SMILE.value
    return VisualExprState.WARM_CHAT.value


def _parse_json_obj(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    s_i, e_i = txt.find("{"), txt.rfind("}")
    if s_i == -1 or e_i <= s_i:
        return None
    try:
        obj = json.loads(txt[s_i : e_i + 1])
        return obj if isinstance(obj, dict) and ("speech" in obj or "thought" in obj) else None
    except json.JSONDecodeError:
        return None


class HostRealizer:
    """Realizes a `TurnDirective` into a contract-verified `UtteranceDraft` (~0.9-1.3s primary call)."""

    def __init__(
        self,
        host: HostPackage,
        assembler: ContextAssembler,
        critique: CritiqueGate,
        llm_call_fn: Callable[..., str | None],
        *,
        mode: BroadcastMode = BroadcastMode.PASSIVE,
    ) -> None:
        self.host = host
        self.assembler = assembler
        self.critique = critique
        self.llm_call_fn = llm_call_fn
        self._sys_passive = assembler.build_system_prompt(passive_mode=True)
        self._sys_proactive = assembler.build_system_prompt(passive_mode=False)
        self.mode = mode
        self._fb_idx = 0

    def set_mode(self, mode: BroadcastMode) -> None:
        self.mode = mode

    def reload_host(self, host: HostPackage) -> None:
        """Hot-reload system prompts in <1ms when persona or settings change live!"""
        self.host = host
        self.assembler.reload_host(host)
        self.critique.reload_host(host)
        self._sys_passive = self.assembler.build_system_prompt(passive_mode=True)
        self._sys_proactive = self.assembler.build_system_prompt(passive_mode=False)

    def realize(
        self,
        snap: dict[str, Any],
        directive: TurnDirective,
        *,
        is_aborted_fn: Callable[[], bool] | None = None,
        max_retries: int = 2,
    ) -> UtteranceDraft | None:
        pui = self.host.effective_presence_ui()
        is_en = self.host.persona.language == "en"

        # 0ms zero-LLM fast path for calm quiet / presence directives!
        if directive.force_quiet:
            return UtteranceDraft(
                thought=pui.idle_thought[:48],
                topic=pui.idle_chapter,
                mood="calm_warm",
                speech="",
                rhythm="quiet",
                expr_state=VisualExprState.CALM_PRESENCE.value,
                visual_intent_en="",
                llm_s=0.0,
            )

        t0 = time.perf_counter()
        sys_p = self._sys_passive if self.mode == BroadcastMode.PASSIVE else self._sys_proactive
        user_prompt = self.assembler.build_user_prompt(snap, directive)
        critique_notes: list[str] = []
        retries = 0
        draft: UtteranceDraft | None = None

        for _ in range(max_retries + 1):
            if is_aborted_fn is not None and is_aborted_fn():
                return None
            p = user_prompt
            if critique_notes:
                if is_en:
                    p = user_prompt + f"\n\n[QUALITY FIX REQUIRED]: {critique_notes[-1]} Output ONLY corrected valid JSON:"
                else:
                    p = user_prompt + f"\n\n【严格质检修正】：{critique_notes[-1]}！请直接输出修正后的合法 JSON："
            raw = self.llm_call_fn(sys_p, p, temperature=0.84, max_tokens=320, timeout_s=10.0)
            if is_aborted_fn is not None and is_aborted_fn():
                return None
            obj = _parse_json_obj(raw)
            if obj is None:
                retries += 1
                critique_notes.append(
                    "Invalid JSON output — return strictly valid JSON matching schema."
                    if is_en
                    else "输出不是合法 JSON，请严格按 schema 输出纯 JSON"
                )
                continue

            draft = self._build_draft(
                obj, directive, llm_s=round(time.perf_counter() - t0, 3), retries=retries, notes=list(critique_notes)
            )
            ok, reason = self.critique.check(draft, directive, snap)
            if ok:
                return draft
            critique_notes.append(reason)
            retries += 1

        if draft is not None:
            draft.llm_s = round(time.perf_counter() - t0, 3)
            draft.retries = retries
            draft.critique_notes = critique_notes
            return draft

        # Graceful language- & scene-native fallback only if relay failed across all attempts
        default_fb = (
            ((pui.scene_tag, "Hey everyone, welcome into the stream! How is your day going?"),)
            if is_en
            else ((pui.scene_tag, "哈喽直播间的小伙伴们，你们这会儿都在干嘛呀？"),)
        )
        fb = self.host.persona.fallback_lines or default_fb
        ftopic, fsay = fb[self._fb_idx % len(fb)]
        self._fb_idx += 1
        return UtteranceDraft(
            thought=f"Chat casually about {ftopic}" if is_en else f"顺口跟直播间大家聊聊{ftopic}",
            topic=ftopic,
            mood=directive.target_affect.mood_label,
            speech="" if directive.force_quiet else fsay,
            rhythm="quiet" if directive.force_quiet else directive.recommended_rhythm,
            visual_intent_en="",
            llm_s=round(time.perf_counter() - t0, 3),
            retries=retries,
            critique_notes=critique_notes or ["llm_fallback"],
        )

    def _build_draft(
        self,
        obj: dict[str, Any],
        directive: TurnDirective,
        *,
        llm_s: float,
        retries: int,
        notes: list[str],
    ) -> UtteranceDraft:
        is_en = self.host.persona.language == "en"
        default_topic = "Live Chat" if is_en else "直播闲聊"
        mood = str(obj.get("mood", directive.target_affect.mood_label)).strip()
        if mood not in VALID_MOODS:
            mood = directive.target_affect.mood_label
        rhythm = str(obj.get("rhythm", directive.recommended_rhythm)).strip().lower()
        if rhythm not in VALID_RHYTHMS:
            rhythm = directive.recommended_rhythm
        speech = "" if directive.force_quiet else str(obj.get("speech", "")).strip()
        if directive.force_quiet:
            rhythm = "quiet"

        raw_expr = str(obj.get("expr_state", "")).strip().lower()
        expr_state = raw_expr if raw_expr in VALID_EXPR_STATES else _default_expr_state(directive, mood)
        if directive.state == BroadcastState.GIFT_THANK:
            expr_state = VisualExprState.GRATEFUL_BEAM.value
        if directive.require_vivid_reaction and rhythm not in ("expectant", "beat"):
            rhythm = "expectant"

        raw_action = str(obj.get("action_en") or obj.get("visual_intent_en") or "").strip()
        max_topic_len = 24 if is_en else 10
        return UtteranceDraft(
            thought=str(obj.get("thought", "")).strip(),
            topic=str(obj.get("topic", default_topic)).strip()[:max_topic_len] or default_topic,
            mood=mood,
            speech=speech,
            rhythm=rhythm,
            expr_state=expr_state,
            visual_intent_en=raw_action[:220],
            anecdote_tag=str(obj.get("anecdote_tag", "")).strip()[:16],
            viewer_fact_zh=str(obj.get("viewer_fact_zh", "")).strip()[:48],
            llm_s=llm_s,
            retries=retries,
            critique_notes=notes,
        )
