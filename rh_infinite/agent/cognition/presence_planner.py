"""First-Principles Embodied Multi-Window Silent Presence Planner (`presence_planner.py`).

Replaces rigid modulo-N idle pose loops in PASSIVE mode with an asynchronous, zero-hardcoding
visual storyboard planner:
  - Runs strictly in the background (~1 lightweight LLM call every 12–17s = 3–4 windows),
    producing ZERO render-thread wait!
  - Grounds every silent behavioral arc strictly in the active `HostPackage` (persona, visible
    world, forbidden world, motion envelope), recent conversational memory (`L1/L2`), silence
    duration (`room_silent_s`), and continuous physical `EmbodimentState` (`posture_en` continuity).
  - Enforces cross-window physical continuity (`beat[k].start_posture_en == beat[k-1].end_posture_en`)
    so the host naturally holds postures, relaxes out of posed smiles, notices surroundings, and
    checks in with the audience organically instead of resetting to upright every 4.25s.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from ..compiler.firewall import sanitize_visual_intent
from ..schema.host import HostPackage
from ..schema.memory import CommittedRecord
from ..schema.plan import AffectState, EmbodimentState, PresenceBeat, VisualExprState


def _parse_arc_json(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    s_i, e_i = txt.find("{"), txt.rfind("}")
    if s_i == -1 or e_i <= s_i:
        return None
    try:
        obj = json.loads(txt[s_i : e_i + 1])
        if isinstance(obj, dict) and isinstance(obj.get("beats"), list) and obj["beats"]:
            return obj
    except json.JSONDecodeError:
        return None
    return None


def _clean_posture_en(raw: str, fallback: str) -> str:
    s = re.sub(r"[\u4e00-\u9fff]+", "", (raw or "").strip().replace('"', "'"))
    s = re.sub(
        r"\b(phone|screen|camera\s*lens|camera|lens|chat|comments?|danmaku|viewers?|live\s*stream(ing)?)\b",
        "forward",
        s,
        flags=re.I,
    )
    s = re.sub(r"\s{2,}", " ", s).strip(" .,;")
    words = s.split()
    if len(words) < 2:
        return fallback
    if len(words) > 16:
        s = " ".join(words[:16]).rstrip(" .,;")
    return s


class PresenceArcPlanner:
    """Host-agnostic, zero-hardcoding LLM planner for continuous multi-window silent presence arcs."""

    def __init__(self, host: HostPackage, llm_call_fn: Callable[..., str | None]) -> None:
        self.host = host
        self.llm_call_fn = llm_call_fn
        self._sys_prompt = self._build_system_prompt()

    def reload_host(self, host: HostPackage) -> None:
        self.host = host
        self._sys_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        p = self.host.persona
        v = self.host.visual
        me = v.motion_envelope
        pui = self.host.effective_presence_ui()
        is_en = p.language == "en"
        pron = "he/his" if p.gender == "male" else "she/her"
        traits = "; ".join(p.traits_zh[:4]) if p.traits_zh else p.role_summary_zh
        visible = ", ".join(v.visible_world_zh) if v.visible_world_zh else v.environment_en
        forbid = ", ".join(v.forbidden_world_zh) if v.forbidden_world_zh else "off-screen props"
        motion_policy = me.style_guidance or (
            "Natural, candid, unposed upper-body, gaze, hand, and facial presence matching the persona and setting."
        )
        thought_lang = (
            "natural concise English (<=9 words)"
            if is_en
            else "简短自然的中文内心状态(<=14字，如'看会儿远处海浪发发呆'、'低眼扫一眼公屏等消息')"
        )
        hand_rule = (
            "Hands may move naturally (e.g. tucking hair, resting chin, adjusting collar, casual wave) without inventing off-screen props."
            if me.allow_hand_near_face
            else "Keep hands away from face/mouth; focus on natural posture, shoulder shifts, head angle, and gaze."
        )

        return f"""You direct continuous, authentic SILENT ON-CAMERA PRESENCE for "{p.name}" ({p.role_summary_zh}) when nobody in chat is speaking.
Setting: {v.environment_en} (visible: {visible}).
Persona traits: {traits}.
Motion policy from host config: {motion_policy}
Forbidden off-screen items: {forbid}.
Pronouns for English visual fields: {pron}.

FIRST-PRINCIPLES RULES FOR REAL HUMAN PRESENCE (NOT an NPC pose loop!):
1. Think in a **coherent 3-beat continuous mini-episode** (~12–13 seconds total, 3 adjacent slices of ~4.25s each) — NOT 3 unrelated random poses!
2. **Continuous embodiment**: Beat 1 starts directly from `current_posture_en`. Beat k+1 MUST continue seamlessly from Beat k's `end_posture_en`. Do NOT snap back upright or force a posed smile at the end of every beat — real people hold an angled posture across 2 beats, let their smile relax into genuine unposed neutral, notice light/surroundings, check down quietly, daydream, shift weight, or share a tiny candid micro-reaction!
3. **100% SILENT & CLOSED LIPS**: Zero talking, mouthing words, singing, humming, audible laughing/sighing, or wind/breeze/gust words.
4. **1.0x Event-Time Conservation**: Each beat's `action_en` must describe **2–3 concrete, ordinary, visibly observable physical transitions** filling ~4.25s at natural 1x human speed (20–36 English words). Never use slow-motion adverbs (`slowly`, `gently swaying`, `imperceptibly`, `remains still`) and never cram theatrical stunts.
5. **Pure Photography Track**: In English fields (`action_en`, `summary_en`, `end_posture_en`), NEVER mention phone, screen, camera, lens, livestream, chat, danmaku, viewers, overlays, or off-screen props. Use natural spatial cues like "glances slightly downward", "looks off to the right", "brings gaze back forward". {hand_rule}
6. **Zero Repetition**: Never repeat recent themes or recent actions listed in the user prompt. Let energy evolve organically with `silent_seconds` (just finished talking -> lingering afterglow; 15–60s quiet -> relaxed scene immersion; >60s -> unposed lounging, wandering gaze, occasional playful check-in).

Output ONLY compact valid JSON (no markdown fences):
{{
  "arc_theme": "3-6 word English episode theme",
  "beats": [
    {{
      "thought": "{thought_lang}",
      "action_en": "20-36 word English description of 2-3 natural 1x closed-lip transitions starting from prior posture",
      "summary_en": "6-12 word concise English summary of this beat",
      "end_posture_en": "5-12 word English ending head/shoulder posture & gaze for next beat continuity",
      "mood": "calm_warm|amused|curious|playful|reflective",
      "expr_state": "calm_presence|afterglow"
    }}
  ]
}}"""

    def _build_user_prompt(
        self,
        *,
        snap: dict[str, Any],
        embodiment: EmbodimentState,
        affect: AffectState,
        afterglow: bool,
        num_beats: int,
        window_s: float,
    ) -> str:
        room = snap["room"]
        silent_s = int(room.danmaku_silent_s)
        committed: list[CommittedRecord] = snap.get("committed_log") or []

        recent_ctx: list[str] = []
        for rec in committed[-4:]:
            if rec.speaker == "host" and rec.text:
                recent_ctx.append(f"Host just said: {rec.text[:60]}")
            elif rec.speaker in ("viewer", "gift") and rec.text:
                recent_ctx.append(f"Viewer ({rec.nickname}): {rec.text[:50]}")

        ctx_block = "\n- ".join(recent_ctx) if recent_ctx else "Quiet opening / relaxed on-camera presence."
        avoid_themes = ", ".join(embodiment.recent_themes[-6:]) if embodiment.recent_themes else "none"
        avoid_actions = "\n- ".join(embodiment.recent_actions[-6:]) if embodiment.recent_actions else "none"

        if afterglow:
            phase_hint = (
                "JUST FINISHED SPEAKING (afterglow phase): Beat 1 must naturally close lips from the lingering "
                "mood of the last conversation, relax shoulders, and check down quietly; Beats 2-3 transition "
                "smoothly into unposed scene presence."
            )
        elif silent_s < 25:
            phase_hint = "Short silence (<25s): attentive, relaxed, lightly checking downward or enjoying the moment."
        elif silent_s < 75:
            phase_hint = (
                "Medium silence (25-75s): let the posed smile ease naturally into candid unposed comfort, "
                "immerse in the visible surroundings, hold a comfortable head/shoulder angle across beats."
            )
        else:
            phase_hint = (
                "Extended calm silence (>75s): genuine unposed human presence — natural daydreaming, subtle "
                "amusement, adjusting posture/hair, looking around the real scene, occasional warm check-in forward."
            )

        return (
            f"Plan EXACTLY {num_beats} continuous silent beats ({window_s:.2f}s each).\n"
            f"Current physical end posture (Beat 1 MUST continue from here): {embodiment.posture_en}\n"
            f"Current mood/affect: {affect.mood_label} (valence={affect.valence:.2f}, arousal={affect.arousal:.2f}, playfulness={affect.playfulness:.2f})\n"
            f"Time since last audience message: {silent_s}s\n"
            f"Phase guidance: {phase_hint}\n\n"
            f"Recent conversation context:\n- {ctx_block}\n\n"
            f"Avoid repeating recent arc themes: {avoid_themes}\n"
            f"Avoid repeating recent actions:\n- {avoid_actions}\n\n"
            "Output ONLY compact valid JSON with continuous beats:"
        )

    def plan_arc(
        self,
        *,
        snap: dict[str, Any],
        embodiment: EmbodimentState,
        affect: AffectState,
        epoch: int,
        afterglow: bool = False,
        num_beats: int = 3,
        window_s: float = 4.25,
        is_aborted_fn: Callable[[], bool] | None = None,
    ) -> list[PresenceBeat]:
        """Generate a continuous 2–4 window silent presence storyboard asynchronously."""
        if is_aborted_fn is not None and is_aborted_fn():
            return []

        t0 = time.perf_counter()
        n = max(2, min(4, int(num_beats)))
        user_p = self._build_user_prompt(
            snap=snap,
            embodiment=embodiment,
            affect=affect,
            afterglow=afterglow,
            num_beats=n,
            window_s=window_s,
        )
        raw = self.llm_call_fn(self._sys_prompt, user_p, temperature=0.90, max_tokens=420, timeout_s=9.0)
        if is_aborted_fn is not None and is_aborted_fn():
            return []

        obj = _parse_arc_json(raw)
        if obj is None:
            return []

        llm_s = round(time.perf_counter() - t0, 3)
        pui = self.host.effective_presence_ui()
        arc_theme = str(obj.get("arc_theme") or "").strip()[:48]
        env = self.host.visual.motion_envelope
        cur_posture = embodiment.posture_en or "facing forward upright with relaxed shoulders"

        out: list[PresenceBeat] = []
        raw_beats = obj.get("beats") or []
        for idx, item in enumerate(raw_beats[:n]):
            if not isinstance(item, dict):
                continue
            raw_act = str(item.get("action_en") or "").strip()
            clean_act = sanitize_visual_intent(raw_act, envelope=env, is_silent=True, max_words=52)
            # Reject fallback boilerplate if LLM returned unusable / non-English / empty text
            if not clean_act or clean_act.startswith("relaxes with lips gently closed"):
                continue

            raw_sum = str(item.get("summary_en") or "").strip()
            clean_sum = sanitize_visual_intent(raw_sum, envelope=env, is_silent=True, max_words=18)
            if not clean_sum or clean_sum.startswith("relaxes with lips gently closed"):
                clean_sum = " ".join(clean_act.split()[:12]).rstrip(" .,;")

            end_p = _clean_posture_en(str(item.get("end_posture_en") or ""), fallback=cur_posture)
            thought = str(item.get("thought") or "").strip()[:36] or pui.idle_thought
            mood = str(item.get("mood") or affect.mood_label).strip().lower()
            if mood not in ("calm_warm", "amused", "curious", "playful", "reflective"):
                mood = affect.mood_label
            raw_expr = str(item.get("expr_state") or "").strip().lower()
            expr = (
                VisualExprState.AFTERGLOW.value
                if (afterglow and idx == 0) or raw_expr == VisualExprState.AFTERGLOW.value
                else VisualExprState.CALM_PRESENCE.value
            )

            out.append(
                PresenceBeat(
                    action_en=clean_act,
                    summary_en=clean_sum,
                    start_posture_en=cur_posture,
                    end_posture_en=end_p,
                    thought=thought,
                    arc_theme=arc_theme,
                    expr_state=expr,
                    mood=mood,
                    epoch=epoch,
                    llm_s=llm_s if idx == 0 else 0.0,
                )
            )
            cur_posture = end_p

        return out
