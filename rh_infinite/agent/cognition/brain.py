"""Unified Single-Prefix Window-Native Brain (`rh_infinite/agent/cognition/brain.py`).

The ONE cognitive core of `RH-Agent` (zero legacy v4 dual-track!):
  1. Single immutable System Prompt (built by `prompts/templates.py` from `HostPackage v2` +
     `GovernancePolicy` + active `window_s`), shared across spoken turns AND living idle arcs.
  2. **Block-Epoch KV Compaction**: compacts `history` in fixed blocks (`20 -> 12`) so 7 of 8
     turns enjoy 100% SGLang RadixAttention prefix hits (fixing the sliding-window cache bust!).
  3. **Strict Commit-on-Air**: `commit_aired_beat()` commits sanitized spoken beats ONLY when
     actually aired — preempted or redacted drafts NEVER poison multi-turn history!
  4. **Auto-Scaled Window Budgets**: computes exact onset/continuation char/word budgets from
     actual `window_s` & `host.vocal.speech_s_per_unit` + `AgentHyperparams` (works identically
     on H3 2.125s / 2.833s / 4.25s and Realita!).
  5. **Non-Looping Living Idle Arcs with Automatic Stunt Exit**: Beat 1 explicitly exits any
     non-default tight close-up / side-profile / prop / wearable back to baseline portrait!
  6. **Breathable Adaptive Idle Talk**: real local time + 5 rotating non-repeating archetypes +
     silence backoff, cleanly suppressed during quiet mode.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from typing import Any, Callable

from ..perception.nlu import (
    ACTION_REQUEST_RE,
    ANONYMOUS_NICKNAMES,
    CJK_RE,
    DEEP_TOPIC_RE,
    clip_speech_cleanly,
    count_speech_units,
    split_speech_into_beats,
)
from ..prompts.guard import (
    guard_spoken_egress,
    inspect_bundle_ingress,
    normalize_safe_outfit_en,
    sanitize_camera_en,
    sanitize_direct_shot_en,
    sanitize_sfx_en,
    sanitize_visual_intent,
)
from ..prompts.templates import (
    build_continuation_cue,
    build_idle_talk_cue,
    build_living_idle_arc_cue,
    build_onset_cue,
    build_revert_bridge_cue,
    build_system_prompt,
    local_time_context,
)
from ..schema.config import AgentHyperparams
from ..schema.events import PerceivedBundle, default_viewer_label
from ..schema.governance import GovernancePolicy, load_governance_policy
from ..schema.host import HostPackage
from ..schema.window import (
    FRAMING_LABELS,
    ORIENTATION_LABELS,
    ActiveTurnContext,
    BroadcastState,
    LiveControlParams,
    PhysicalSceneState,
    PresenceBeat,
    TurnPosition,
    VisualExprState,
    WindowBeat,
)

from .parsing import (
    _S4_KEYS,
    _STATE_KEY_RE,
    _clean_opt_str,
    _extract_json_object,
    _is_noop_lighting_fx,
    _parse_kv_block,
    _parse_storyboard_beat,
    _salvage_truncated_json,
    _steady_subbeat_shot,
    _truncate_at_word,
)

def classify_reply_depth(bundle: PerceivedBundle, hp: AgentHyperparams) -> tuple[str, int]:
    """Classify an audience bundle into `(depth_tier, max_windows)` driven by `RhythmHyperparams`."""
    rh = hp.rhythm
    if bundle.bundle_kind == "quiet":
        return "quiet", 1
    if bundle.bundle_kind == "join" or bundle.intent == "room_vibe":
        return "quick", 1
    if bundle.bundle_kind == "gift":
        tier = str(getattr(bundle.primary, "value_tier", "small")).lower()
        return "casual", (rh.max_windows_gift_high if tier in ("high", "super") else rh.max_windows_gift_small)

    txt = bundle.primary_text()
    cjk_n = len(CJK_RE.findall(txt))
    word_n = len(txt.split())
    has_deep = bool(DEEP_TOPIC_RE.search(txt))
    has_stunt = bool(ACTION_REQUEST_RE.search(txt))
    has_pb = bool(bundle.piggyback_gifts or bundle.piggyback_joins or bundle.secondary)

    if bundle.intent in ("direct_question", "emotional_share") or (cjk_n >= 11 and has_deep) or cjk_n >= 18 or word_n >= 14:
        return "deep", rh.max_windows_deep
    if has_stunt:
        return "casual", rh.max_windows_casual
    if cjk_n >= 7 or has_deep or has_pb or word_n >= 5:
        return "casual", rh.max_windows_casual
    return "quick", rh.max_windows_quick


class WindowBrain:
    """Unified Single-Prefix 1-Window-per-Beat Brain (Spoken Onset + Parallel Continuation + Living Idle)."""

    def __init__(
        self,
        host: HostPackage,
        llm_messages_fn: Callable[..., str | None],
        *,
        governance: GovernancePolicy | None = None,
        hyperparams: AgentHyperparams | None = None,
        window_s: float = 2.833,
        onset_window_s: float = 2.833,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host = host
        self.llm_messages_fn = llm_messages_fn
        self.governance: GovernancePolicy = governance or load_governance_policy(host_override=host.governance_override)
        self.hp: AgentHyperparams = hyperparams or AgentHyperparams()
        self.window_s: float = max(1.2, float(window_s))
        self.onset_window_s: float = max(1.2, float(onset_window_s))
        self._clock = clock_fn
        self._rng = random.Random(self.hp.runtime.seed)
        self._lock = threading.Lock()

        # Adaptive speech pace calibration (updated closed-loop by `report_feedback()`)
        self._eff_s_per_unit: float = float(host.vocal.speech_s_per_unit)
        self._controls: LiveControlParams = LiveControlParams()

        # Immutable single shared System Prompt + block-compacted history
        self._system_prompt: str = self._rebuild_system_prompt_locked()
        self._history: list[dict[str, str]] = []

        # Conversational continuity & breathable adaptive idle-talk state
        self._last_addressed_uid: str = ""
        self._last_addressed_m: float = -1e9
        self._last_deep_topic: str = ""
        self._last_speech_m: float = self._clock()
        self._quiet_until_m: float = -1e9
        self._consecutive_idle_talks: int = 0
        self._next_idle_delay_s: float = self._sample_idle_delay_locked()
        self._recent_archetypes: list[str] = []
        self._recent_idle_actions: list[str] = []
        self._recent_idle_topics: list[str] = []

        self._controls: LiveControlParams = LiveControlParams()
        self._affect_getter: Callable[[], Any] | None = None

        # Telemetry
        self._calls: int = 0
        self._idle_arc_calls: int = 0
        self._total_llm_s: float = 0.0
        self._last_llm_s: float = 0.0

    # -- Dynamic Budget Calculation (Auto-Scales to H3 2.1s/2.8s/4.25s & Realita!) --

    def set_controls(self, controls: LiveControlParams) -> None:
        with self._lock:
            self._controls = controls.copy()

    def set_affect_getter(self, getter: Callable[[], Any] | None) -> None:
        with self._lock:
            self._affect_getter = getter

    def _inner_mood_note_locked(self, *, is_en: bool) -> str:
        """Expose the live 4D AffectState (`mood_label`, arousal/warmth) to the LLM so speech & expression stay coherent."""
        getter = self._affect_getter
        if getter is None:
            return ""
        try:
            st = getter()
        except Exception:
            return ""
        if st is None:
            return ""
        lbl = str(getattr(st, "mood_label", "") or "").strip()
        if not lbl:
            return ""
        if is_en:
            return f"[Inner Mood] {lbl} (valence={st.valence:.2f}, arousal={st.arousal:.2f}, warmth={st.warmth:.2f}, playfulness={st.playfulness:.2f})"
        zh_mood = {
            "warm": "温和松弛",
            "bright": "明朗轻快",
            "playful": "俏皮灵动",
            "tender": "温柔贴近",
            "reflective": "安静沉思",
            "bashful": "羞涩微甜",
            "possessive": "微妙吃醋",
            "intense": "低沉魅惑",
        }.get(lbl, lbl)
        return f"[内在情绪底色] {zh_mood}（愉悦={st.valence:.2f}, 唤醒={st.arousal:.2f}, 温度={st.warmth:.2f}）"

    def _unit_budgets_locked(self, scene_state: PhysicalSceneState | None = None) -> tuple[tuple[int, int], tuple[int, int]]:
        """Compute `(onset_min, onset_max)` and `(cont_min, cont_max)` speech units for current `window_s`."""
        eff_lang = (scene_state.language if scene_state and scene_state.language else self.host.persona.language)
        is_en = eff_lang in ("en", "fr")
        rate = scene_state.speech_rate if scene_state else "normal"
        rate_factor = 1.38 if rate == "slow" else (0.84 if rate == "fast" else 1.0)
        rh = self.hp.rhythm
        spu = max(0.11, self._eff_s_per_unit * rate_factor)
        ovh = max(0.03, float(self.host.vocal.speech_overhead_s))

        def _cap(win_dur: float, ratio: float) -> tuple[int, int]:
            avail = max(0.6, (win_dur - 0.16 - ovh) * ratio)
            raw_hi = int(round(avail / spu))
            if is_en:
                hi = max(rh.min_words_en + 2, min(rh.max_words_en_cap, raw_hi))
                lo = max(rh.min_words_en, hi - 5)
            else:
                hi = max(rh.min_chars_zh + 2, min(rh.max_chars_zh_cap, raw_hi))
                lo = max(rh.min_chars_zh, hi - 5)
            return lo, hi

        return _cap(self.onset_window_s, rh.onset_fill_ratio), _cap(self.window_s, rh.cont_fill_ratio)

    def _rebuild_system_prompt_locked(self) -> str:
        onset_u, cont_u = self._unit_budgets_locked()
        return build_system_prompt(
            self.host,
            self.governance,
            onset_units=onset_u,
            cont_units=cont_u,
            window_s=self.window_s,
        )

    def reload(
        self,
        *,
        host: HostPackage | None = None,
        governance: GovernancePolicy | None = None,
        hyperparams: AgentHyperparams | None = None,
        window_s: float | None = None,
        onset_window_s: float | None = None,
        reset_history: bool = False,
    ) -> None:
        with self._lock:
            lang_changed = False
            if host is not None:
                lang_changed = host.persona.language != self.host.persona.language
                self.host = host
                self._eff_s_per_unit = float(host.vocal.speech_s_per_unit)
            if governance is not None:
                self.governance = governance
            if hyperparams is not None:
                self.hp = hyperparams
            if window_s is not None:
                self.window_s = max(1.2, float(window_s))
            if onset_window_s is not None:
                self.onset_window_s = max(1.2, float(onset_window_s))
            self._system_prompt = self._rebuild_system_prompt_locked()
            if reset_history or lang_changed:
                self._history.clear()
                self._last_addressed_uid = ""
                self._last_deep_topic = ""
                self._recent_idle_actions.clear()
                self._recent_archetypes.clear()
                self._recent_idle_topics.clear()
                self._consecutive_idle_talks = 0
                self._last_speech_m = self._clock()
            self._next_idle_delay_s = self._sample_idle_delay_locked()

    def apply_feedback_pace(self, *, chars: int, actual_tail_s: float, window_s: float) -> None:
        """Closed-loop vocal-pace adaptation from `EngineFeedbackEvent` (keeps speech snug inside window!)."""
        if not self.hp.runtime.adaptive_speech_pace or chars < 6 or window_s <= 0.5:
            return
        with self._lock:
            # If speech consistently clips against the end (tail < 0.08s), gently increase s_per_unit;
            # if excessive dead air remains (> 0.9s), gently decrease toward baseline.
            base = float(self.host.vocal.speech_s_per_unit)
            if actual_tail_s < 0.08:
                self._eff_s_per_unit = min(base * 1.25, self._eff_s_per_unit * 1.03)
            elif actual_tail_s > 0.85:
                self._eff_s_per_unit = max(base * 0.88, self._eff_s_per_unit * 0.985)

    # -- Breathable Adaptive Idle Talk Scheduling ----------------------------

    def _sample_idle_delay_locked(self) -> float:
        ix = self.governance.interaction
        lo = float(ix.idle_talk_min_silence_s)
        hi = max(lo + 2.0, float(ix.idle_talk_max_silence_s))
        base = self._rng.uniform(lo, hi)
        scaled = base * (float(ix.idle_talk_backoff_factor) ** self._consecutive_idle_talks)
        return min(float(ix.idle_talk_max_interval_s), scaled)

    def should_trigger_idle_talk(self) -> tuple[bool, float]:
        with self._lock:
            ix = self.governance.interaction
            if not ix.idle_talk_enabled:
                return False, 0.0
            now_m = self._clock()
            if now_m < self._quiet_until_m:
                return False, 0.0
            silent_s = max(0.0, now_m - self._last_speech_m)
            return (silent_s >= self._next_idle_delay_s), silent_s

    def commit_aired_beat(self, beat: WindowBeat) -> None:
        """STRICT COMMIT-ON-AIR: updates KV history, anti-repeat idle tracking, and silence timers ONLY on air!"""
        with self._lock:
            now_m = self._clock()
            if beat.broadcast_state == BroadcastState.VIBE_QUIET.value:
                # Viewer explicitly asked for quiet -> suppress idle talk for a full backoff cycle!
                self._quiet_until_m = now_m + max(25.0, float(self.governance.interaction.idle_talk_max_silence_s))
                self._last_speech_m = now_m
                return

            if beat.is_speech:
                self._last_speech_m = now_m
                if beat.is_audience:
                    self._consecutive_idle_talks = 0
                else:
                    if beat.win_in_turn == 0:
                        self._consecutive_idle_talks += 1
                        self._recent_idle_topics.append(beat.say[:18])
                        if len(self._recent_idle_topics) > 12:
                            self._recent_idle_topics = self._recent_idle_topics[-12:]
                self._next_idle_delay_s = self._sample_idle_delay_locked()

                # Track last addressed viewer on air
                if beat.bundle is not None and beat.bundle.bundle_kind not in ("join", "room_vibe"):
                    uid, _ = beat.bundle.primary_user(self.host.persona.language)
                    if uid and uid not in ("anon", "director"):
                        self._last_addressed_uid = uid
                        self._last_addressed_m = now_m

                # Block-epoch KV compaction (keeps SGLang RadixAttention prefix hot ~88% of turns!)
                if (not beat.skip_history_commit) and beat.pending_history_user and beat.pending_history_assistant:
                    self._history.append({"role": "user", "content": beat.pending_history_user})
                    self._history.append({"role": "assistant", "content": beat.pending_history_assistant})
                    max_m = max(4, int(self.hp.memory.history_max_msgs))
                    drop_m = max(2, min(max_m - 2, int(self.hp.memory.history_compact_drop)))
                    if len(self._history) > max_m:
                        self._history = self._history[drop_m:]

    def _format_recent_dialogue_locked(self, max_pairs: int = 6) -> str:
        """Render pure spoken conversational memory from `_history` WITHOUT raw assistant ICL turns!

        Architecturally separates Dialogue Memory from H3 Visual Direction:
          - Keeps `messages` strictly `[system, user]` -> 100% SGLang RadixAttention prefix hit!
          - Eliminates ICL stub collapse ("speaks naturally in baseline studio:") AND stale prop/costume leaks!
        """
        if not self._history:
            return ""
        is_en = self.host.persona.language == "en"
        lines: list[str] = []
        pairs = list(zip(self._history[0::2], self._history[1::2]))[-max_pairs:]
        for u_m, a_m in pairs:
            u_txt = str(u_m.get("content", "")).strip()
            a_txt = str(a_m.get("content", "")).strip()
            # Extract clean spoken line if legacy `SAY:` format was stored
            m_say = re.search(r"^SAY\s*[:：]\s*(.+)$", a_txt, re.I | re.M)
            if m_say:
                a_txt = m_say.group(1).strip()
            u_short = u_txt.splitlines()[0].strip()[:60]
            a_short = a_txt.splitlines()[0].strip()[:60]
            if a_short:
                lines.append(f"- {u_short} -> {a_short}" if u_short else f"- {a_short}")
        if not lines:
            return ""
        hdr = "[Recent Spoken Dialogue (context only — NOT visual state!)]" if is_en else "[近期口语对话（仅作聊天上下文，绝非当前画面道具/服装！）]"
        return hdr + "\n" + "\n".join(lines) + "\n\n"

    # -- Shared Prefix LLM Invocation ----------------------------------------

    def _call_llm_shared(
        self,
        user_msg: str,
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        include_history: bool = True,
    ) -> tuple[str | None, float]:
        with self._lock:
            hist_block = self._format_recent_dialogue_locked() if include_history else ""
            msgs = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": f"{hist_block}{user_msg}"},
            ]
        t0 = time.perf_counter()
        raw = self.llm_messages_fn(msgs, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s)
        dt = time.perf_counter() - t0
        with self._lock:
            self._calls += 1
            self._total_llm_s += dt
            self._last_llm_s = dt
        return raw, round(dt, 3)

    def _parse_json_turn_output(
        self,
        obj: dict[str, Any],
        *,
        scene_state: PhysicalSceneState,
        first_max_units: int,
        cont_max_units: int,
        is_en: bool,
        is_stunt_req: bool = False,
        is_idle_talk: bool = False,
        controls_override: LiveControlParams | None = None,
    ) -> dict[str, Any]:
        """Parse unified Structured JSON `{mode, style_en, env_ret_en, sfx_en, bgm_en, state, beats[]}`."""
        eff_ctrl = controls_override if controls_override is not None else self._controls
        gov = self.governance
        crea = gov.creative
        mot = gov.motion
        def_fr = self.host.visual.framing
        allow_push = mot.camera_mode == "expressive_push"
        notes: list[str] = []

        raw_mode = str(obj.get("mode") or "chat").strip().lower()
        llm_chose_revert = any(k in raw_mode for k in ("revert", "reset", "restore"))
        llm_chose_stunt = "stunt" in raw_mode
        llm_chose_chat = "chat" in raw_mode

        # 1. Parse declarative `state` dict cleanly (ZERO multi-scenario pile-up!)
        #    - `revert`: full reset back to `<Picture 1>` original baseline.
        #    - `stunt`: starts from a CLEAN baseline `PhysicalSceneState(framing=def_fr)` so any field omitted
        #      or left empty (`""`) AUTOMATICALLY clears stale outfits/props/stages/makeup/ASMR from earlier demos!
        #    - `chat`: preserves active look/stage/language if set, while honoring explicit clears & dropping stale props.
        st_obj = obj.get("state") if isinstance(obj.get("state"), dict) else {}
        def _as_bool(v: Any) -> bool:
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                return v.strip().lower() in ("true", "1", "yes", "on")
            return bool(v)

        if llm_chose_revert:
            end_scene = PhysicalSceneState(framing=def_fr, prev_was_speech=scene_state.prev_was_speech)
            hold = False
        elif llm_chose_stunt or is_stunt_req:
            end_scene = PhysicalSceneState(framing=def_fr, prev_was_speech=scene_state.prev_was_speech)
            hold = _as_bool(st_obj.get("hold", False))
        else:
            end_scene = scene_state.copy()
            hold = _as_bool(st_obj.get("hold", False))
        if (not llm_chose_revert) and st_obj:
            fr_v = str(st_obj.get("framing") or "").strip().lower()
            if fr_v in FRAMING_LABELS and (allow_push or fr_v in (def_fr, "macro_tabletop", "stage_medium")):
                end_scene.framing = fr_v
                if fr_v != def_fr:
                    hold = True
            ori_v = str(st_obj.get("orientation") or "").strip().lower()
            if ori_v in ORIENTATION_LABELS:
                end_scene.orientation = ori_v
                if ori_v in ("profile_left", "profile_right"):
                    hold = True
            if "outfit" in st_obj:
                raw_out = str(st_obj.get("outfit") or "").strip()
                # When Ref2 outfit (`<Subject 3>`) is actively mounted, `<Subject 3>` owns the wardrobe cleanly —
                # NEVER echo the VLM caption into `end_scene.outfit` (prevents 3x duplication & mid-word 84-char clipping!)
                if (
                    eff_ctrl.inferred_ref2_role() == "outfit"
                    or raw_out.lower() in ("", "none", "default", "original", "baseline", "clear", "off")
                ):
                    end_scene.outfit = ""
                    end_scene.outfit_ttl = 0
                elif raw_out:
                    clean_v = normalize_safe_outfit_en(raw_out.replace("_", " "))
                    if crea.allow_wardrobe_gags and (not CJK_RE.search(clean_v)) and (not crea.find_banned_visual(clean_v)):
                        end_scene.outfit = _truncate_at_word(clean_v, 84)
                        end_scene.outfit_ttl = 4
            if "prop" in st_obj:
                clean_p = _clean_opt_str(st_obj.get("prop")).replace("_", " ")
                if not clean_p:
                    end_scene.held_prop = ""
                elif crea.allow_viewer_props and (not CJK_RE.search(clean_p)) and (not crea.find_banned_visual(clean_p)):
                    end_scene.held_prop = _truncate_at_word(clean_p, 64)
                    hold = True
            if "wearables" in st_obj:
                clean_w = _clean_opt_str(st_obj.get("wearables")).replace("_", " ")
                is_base_glasses = (
                    "glasses" in (self.host.visual.subject_en or "").lower()
                    and "glasses" in clean_w.lower()
                    and "sunglass" not in clean_w.lower()
                    and not any(x in clean_w.lower() for x in ("cat", "ear", "hat", "crown", "band", "mask", "shades"))
                )
                if (not clean_w) or is_base_glasses:
                    end_scene.wearables = ""
                elif crea.allow_wardrobe_gags and (not CJK_RE.search(clean_w)) and (not crea.find_banned_visual(clean_w)):
                    end_scene.wearables = _truncate_at_word(clean_w, 64)
                    hold = True
            if "lighting" in st_obj:
                clean_l = _clean_opt_str(st_obj.get("lighting")).replace("_", " ")
                if (not clean_l) or _is_noop_lighting_fx(clean_l):
                    end_scene.lighting_fx = ""
                elif crea.allow_viewer_vfx and (not CJK_RE.search(clean_l)) and (not crea.find_banned_visual(clean_l)):
                    end_scene.lighting_fx = _truncate_at_word(clean_l, 96)
                    hold = True
            if "stage_bg" in st_obj:
                clean_bg = _clean_opt_str(st_obj.get("stage_bg")).replace("_", " ")
                # When Ref2 stage (`<Subject 3>`) owns the backdrop, do NOT echo it into `stage_bg` (prevents 2x duplication!)
                if (not clean_bg) or eff_ctrl.inferred_ref2_role() == "stage":
                    end_scene.stage_bg = ""
                elif (not CJK_RE.search(clean_bg)) and (not crea.find_banned_visual(clean_bg)):
                    end_scene.stage_bg = _truncate_at_word(clean_bg, 120)
                    hold = True
            if "skin_makeup" in st_obj:
                clean_mk = _clean_opt_str(st_obj.get("skin_makeup")).replace("_", " ")
                if not clean_mk:
                    end_scene.skin_makeup = ""
                elif (not CJK_RE.search(clean_mk)) and (not crea.find_banned_visual(clean_mk)):
                    end_scene.skin_makeup = _truncate_at_word(clean_mk, 120)
                    hold = True
            if "persist" in st_obj and st_obj.get("persist") is not None:
                p_val = st_obj.get("persist")
                end_scene.persist = p_val if isinstance(p_val, bool) else str(p_val).strip().lower() in ("true", "1", "yes")
                if end_scene.persist and end_scene.outfit:
                    end_scene.outfit_ttl = 999
            # Scope `persist=True`: without mounted `<Picture 2>` or lasting outfit/stage_bg,
            # temporary lipstick try-ons, lighting overrides, props, and close-ups use bounded `fx_ttl = 4`!
            if (not eff_ctrl.has_ref2()) and end_scene.has_transient_fx(def_fr):
                if end_scene.persist and (not end_scene.outfit) and (not end_scene.stage_bg):
                    end_scene.persist = False
                    end_scene.fx_ttl = 4
                elif (not end_scene.persist) and end_scene.fx_ttl <= 0:
                    end_scene.fx_ttl = 4
            if "lang" in st_obj:
                lv = _clean_opt_str(st_obj.get("lang")).lower()
                if lv in ("zh", "en", "fr", "ja"):
                    end_scene.language = lv
                elif not lv:
                    end_scene.language = ""
            if "speech_rate" in st_obj:
                sr_v = _clean_opt_str(st_obj.get("speech_rate")).lower()
                if sr_v in ("slow", "normal", "fast"):
                    end_scene.speech_rate = sr_v
                elif not sr_v:
                    end_scene.speech_rate = "normal"
            if "audio_mode" in st_obj:
                am_v = _clean_opt_str(st_obj.get("audio_mode")).lower()
                if am_v in ("standard", "asmr_raw"):
                    end_scene.audio_mode = am_v
                elif not am_v:
                    end_scene.audio_mode = "standard"

        # 2. Parse audio/style/env fields
        sfx_raw = _clean_opt_str(obj.get("sfx_en") or obj.get("sfx"))
        sfx = sanitize_sfx_en(sfx_raw, allow_sfx=crea.allow_dynamic_sfx, max_words=45)
        if sfx and crea.find_banned_visual(sfx):
            sfx = ""
            notes.append("fail_closed_sfx_redacted")

        bgm_raw = _clean_opt_str(obj.get("bgm_en") or obj.get("bgm"))
        bgm = sanitize_sfx_en(bgm_raw, allow_sfx=True, max_words=38) if (bgm_raw and not crea.find_banned_visual(bgm_raw)) else ""

        style_raw = _clean_opt_str(obj.get("style_en") or obj.get("style"))
        style_en = style_raw[:240] if (style_raw and not CJK_RE.search(style_raw) and not crea.find_banned_visual(style_raw)) else ""

        env_ret_raw = _clean_opt_str(obj.get("env_ret_en") or obj.get("env_ret"))
        env_ret_en = ""
        if ("partially_preserved" in env_ret_raw.lower()) and (not CJK_RE.search(env_ret_raw)) and (not crea.find_banned_visual(env_ret_raw)):
            env_ret_en = env_ret_raw[:220]
            if (not end_scene.lighting_fx) and eff_ctrl.inferred_ref2_role() != "stage":
                cleaned_fx = _clean_opt_str(re.sub(r"^.*?partially_preserved\s*[-:]?\s*", "", env_ret_en, flags=re.I))
                if cleaned_fx and not _is_noop_lighting_fx(cleaned_fx):
                    # Skip copying stage/scene description into `lighting_fx` when it duplicates `stage_bg`
                    if (not end_scene.stage_bg) or (cleaned_fx[:24].lower() not in end_scene.stage_bg.lower()):
                        end_scene.lighting_fx = _truncate_at_word(cleaned_fx, 96)
                        hold = True

        outfit_changed = bool(end_scene.outfit) and (end_scene.outfit != scene_state.outfit)
        stunt_active = (not llm_chose_revert) and (
            llm_chose_stunt
            or is_stunt_req
            or outfit_changed
            or (not llm_chose_chat and (end_scene.is_non_default(def_fr) or bool(env_ret_en or bgm)))
        )
        if not stunt_active:
            bgm = ""
            env_ret_en = ""
            style_en = ""
            sfx = ""
            if llm_chose_revert:
                end_scene = PhysicalSceneState(framing=def_fr, prev_was_speech=scene_state.prev_was_speech)
            elif is_idle_talk:
                # Calm solo idle talk resets transient voice/audio overrides and decays temporary try-on FX!
                end_scene.held_prop = ""
                end_scene.language = ""
                end_scene.speech_rate = "normal"
                end_scene.audio_mode = "standard"
                if end_scene.framing == "macro_tabletop":
                    end_scene.framing = def_fr
                # While Reference Image 2 is actively mounted, keep steady framing & persist so solo talk NEVER jump-cuts!
                if eff_ctrl.has_ref2():
                    end_scene.persist = True
                    if scene_state.framing:
                        end_scene.framing = scene_state.framing
                elif not end_scene.persist:
                    if end_scene.fx_ttl > 0:
                        end_scene.fx_ttl = max(0, end_scene.fx_ttl - 2)
                    end_scene = end_scene.baseline(def_fr, keep_outfit=True, keep_voice_mode=False)
            else:
                # Honor explicit clears from `st_obj` on `mode="chat"`, and clear stale voice overrides unless requested!
                if "lang" not in st_obj:
                    end_scene.language = ""
                if "speech_rate" not in st_obj:
                    end_scene.speech_rate = "normal"
                if "audio_mode" not in st_obj:
                    end_scene.audio_mode = "standard"
                if eff_ctrl.has_ref2():
                    end_scene.persist = True
                    if scene_state.framing and ("framing" not in st_obj or not st_obj.get("framing")):
                        end_scene.framing = scene_state.framing
                elif not end_scene.persist:
                    end_scene = end_scene.baseline(def_fr, keep_outfit=True, keep_voice_mode=False)

        # 3. Parse unified `beats[]` (1:1 `(say, framing, shot_en)` per window — zero post-hoc mismatch!)
        raw_beats = obj.get("beats") if isinstance(obj.get("beats"), list) else []
        storyboard_beats: list[dict[str, str]] = []
        safe_chunks: list[str] = []
        speech_redacted = False

        for idx_b, item in enumerate(raw_beats[:6]):
            if not isinstance(item, dict):
                continue
            say_raw = re.sub(r"</?d>|\[(?:Chinese|English|French|Japanese)\]", "", str(item.get("say") or ""), flags=re.I).strip()
            if say_raw.lower() in ("none", "n/a", "null", "silent", "无", "无台词"):
                say_raw = ""
            b_fr = str(item.get("framing") or "").strip().lower()
            if b_fr not in FRAMING_LABELS or (not stunt_active):
                # Honor preserved `end_scene.framing` (e.g. `half_body` while Ref2 stays mounted!) so solo/chat NEVER jump-cuts!
                b_fr = end_scene.framing
            shot_raw = normalize_safe_outfit_en(str(item.get("shot_en") or item.get("shot") or "").strip())
            if shot_raw and crea.find_banned_visual(shot_raw):
                notes.append("fail_closed_visual_redacted")
                shot_raw = ""
            shot_clean = (
                sanitize_direct_shot_en(
                    shot_raw,
                    is_silent=False,
                    bust_portrait_guard=(not stunt_active),
                    static_camera_lock=(not stunt_active),
                    max_words=120 if stunt_active else 72,
                )
                if shot_raw
                else ""
            )

            if say_raw:
                safe_c, was_red, g_notes = guard_spoken_egress(say_raw, gov, is_en=is_en, is_idle_talk=is_idle_talk)
                notes.extend(g_notes)
                if was_red:
                    speech_redacted = True
                    storyboard_beats = []
                    safe_chunks = [safe_c]
                    end_scene = scene_state.baseline(def_fr)
                    stunt_active = False
                    bgm = env_ret_en = style_en = sfx = ""
                    break
                cap_i = first_max_units if (idx_b == 0 and not storyboard_beats) else cont_max_units
                split_tol = 6 if self.window_s >= 3.5 else 3
                # Only sub-split when genuinely too long for one window (`> cap_i + split_tol`), avoiding tiny 7-9 char
                # dead-air stubs and mid-word splits; vary continuation sub-beat micro-actions (`sub_idx=sp_i`).
                if count_speech_units(safe_c, is_en=is_en) > cap_i + split_tol:
                    sub_parts = split_speech_into_beats(
                        safe_c, first_max_units=cap_i, cont_max_units=cont_max_units, max_beats=3, is_en=is_en
                    )
                    # Merge a tiny orphan tail (< 10 ZH chars / < 6 EN words) back into previous chunk if it fits!
                    min_orphan = 6 if is_en else 10
                    if (
                        len(sub_parts) >= 2
                        and count_speech_units(sub_parts[-1], is_en=is_en) < min_orphan
                        and count_speech_units(sub_parts[-2] + (" " if is_en else "") + sub_parts[-1], is_en=is_en) <= cap_i + split_tol + 2
                    ):
                        sub_parts[-2] = sub_parts[-2] + (" " if is_en else "") + sub_parts[-1]
                        sub_parts.pop()
                    for sp_i, sp in enumerate(sub_parts):
                        sp_shot = shot_clean if sp_i == 0 else _steady_subbeat_shot(shot_clean, b_fr, sub_idx=sp_i)
                        storyboard_beats.append({"say": sp, "framing": b_fr, "shot": sp_shot})
                        safe_chunks.append(sp)
                else:
                    storyboard_beats.append({"say": safe_c, "framing": b_fr, "shot": shot_clean})
                    safe_chunks.append(safe_c)
            elif shot_clean and stunt_active:
                # Pure non-speech performance / dance / music / VFX beat!
                storyboard_beats.append({"say": "", "framing": b_fr, "shot": shot_clean})

        if (not speech_redacted) and (not storyboard_beats):
            # Trigger 1-shot retry upstream via `empty_say_fallback` note!
            safe_c, _, g_notes = guard_spoken_egress("", gov, is_en=is_en, is_idle_talk=is_idle_talk)
            notes.extend(g_notes)
            safe_chunks = [safe_c]

        from ..compilers.h3_prose import _clean_summary_action

        pron_poss = "his" if self.host.persona.gender == "male" else "her"
        safe_act = f"tilts {pron_poss} head crisply with a composed half-smile and steady eye contact"
        first_shot = storyboard_beats[0]["shot"] if storyboard_beats else ""
        if first_shot:
            act = _clean_summary_action(first_shot, is_speech=bool(storyboard_beats[0].get("say"))) or safe_act
        else:
            act = safe_act

        return {
            "chunks": safe_chunks,
            "storyboard_beats": storyboard_beats,
            "is_json_protocol": True,
            "llm_chose_revert": llm_chose_revert,
            "shot_beats": [b["shot"] for b in storyboard_beats if b["shot"]],
            "act": act,
            "style_en": style_en,
            "env_ret_en": env_ret_en,
            "cam": "",
            "sfx": sfx,
            "bgm": bgm,
            "end_scene": end_scene,
            "hold": hold,
            "stunt_active": stunt_active,
            "nxt_extra": "pause",
            "redacted": speech_redacted,
            "notes": tuple(notes),
        }

    # -- S4+ Direct-Author + Plan-Once Multi-Beat Parser & Guard -------------

    def _parse_s4_turn_output(
        self,
        raw: str | None,
        *,
        scene_state: PhysicalSceneState,
        first_max_units: int,
        cont_max_units: int,
        max_beats: int,
        is_en: bool,
        allow_continue: bool,
        is_stunt_req: bool = False,
        is_idle_talk: bool = False,
        controls_override: LiveControlParams | None = None,
    ) -> dict[str, Any]:
        """Parse unified Structured JSON output FIRST, with graceful legacy KV fallback for older mock tests."""
        json_obj = _extract_json_object(raw)
        if json_obj is not None and ("beats" in json_obj or "mode" in json_obj):
            return self._parse_json_turn_output(
                json_obj,
                scene_state=scene_state,
                first_max_units=first_max_units,
                cont_max_units=cont_max_units,
                is_en=is_en,
                is_stunt_req=is_stunt_req,
                is_idle_talk=is_idle_talk,
                controls_override=controls_override,
            )
        gov = self.governance
        crea = gov.creative
        mot = gov.motion
        def_fr = self.host.visual.framing
        notes: list[str] = []

        kv = _parse_kv_block(raw)
        raw_sb_lines = [kv[k] for k in ("BEAT1", "BEAT2", "BEAT3", "BEAT4", "BEAT5") if kv.get(k)]
        raw_say = kv.get("SAY", "")
        if not raw_say and not raw_sb_lines and raw:
            # Fallback if LLM omitted `SAY:` and placed Chinese inside `<d>[Chinese] ...</d>`
            m_d = re.search(r"<d>\s*(?:\[(?:Chinese|English)\]\s*)?(.+?)</d>", raw, re.S)
            if m_d:
                raw_say = m_d.group(1).strip()
            else:
                plain = re.sub(
                    r"^(MODE|SAY|STYLE|ENV_RET|SHOT|ACT|NEXT|CAM|SFX|SOUNDSCAPE|BGM|MUSIC|STATE|POSE|BEAT[1-5])\s*[:：].*$",
                    "",
                    raw,
                    flags=re.I | re.M,
                ).strip()
                if plain and not plain.startswith("{"):
                    raw_say = plain.splitlines()[0].strip()

        # Strip accidental `<d>...</d>` wrapper or `|` beat separators inside SAY
        raw_say = re.sub(r"</?d>|\[(?:Chinese|English)\]", "", raw_say, flags=re.I)
        raw_say = re.sub(r"\s*\|\s*", " " if is_en else "，", raw_say).strip()

        # Strict enum check on NEXT (never treat descriptive prose as `continue`)
        raw_nxt = kv.get("NEXT", "").strip().lower()
        nxt_extra = "continue" if (allow_continue and re.match(r"^(?:continue|more|续)\b", raw_nxt)) else "pause"

        # 1. Parse multi-window continuous storyboard (`BEAT1..BEAT5`) OR split single-reply `SAY:` into balanced beats
        storyboard_beats: list[dict[str, str]] = []
        safe_chunks: list[str] = []
        speech_redacted = False
        if raw_sb_lines:
            for i_sb, ln in enumerate(raw_sb_lines):
                sb = _parse_storyboard_beat(ln)
                say_i = re.sub(r"</?d>|\[(?:Chinese|English)\]", "", sb["say"], flags=re.I).strip()
                if say_i:
                    safe_c, was_red, g_notes = guard_spoken_egress(say_i, gov, is_en=is_en, is_idle_talk=is_idle_talk)
                    notes.extend(g_notes)
                    if was_red:
                        speech_redacted = True
                        storyboard_beats = []
                        safe_chunks = [safe_c]
                        nxt_extra = "pause"
                        break
                    cap_i = (first_max_units if i_sb == 0 else cont_max_units) + 2
                    say_i = clip_speech_cleanly(safe_c, max_units=cap_i, is_en=is_en)
                shot_norm = normalize_safe_outfit_en(sb["shot"])
                if shot_norm and crea.find_banned_visual(shot_norm):
                    notes.append("fail_closed_visual_redacted")
                    shot_norm = ""
                shot_clean = (
                    sanitize_direct_shot_en(
                        shot_norm,
                        is_silent=False,
                        bust_portrait_guard=False,
                        static_camera_lock=False,
                        max_words=120,
                    )
                    if shot_norm
                    else ""
                )
                if say_i or shot_clean:
                    storyboard_beats.append({"say": say_i, "framing": sb["framing"], "shot": shot_clean})
                    if say_i:
                        safe_chunks.append(say_i)
            if (not speech_redacted) and (not storyboard_beats):
                raw_sb_lines = []  # fall through to standard SAY path

        if not raw_sb_lines and not speech_redacted:
            raw_chunks = split_speech_into_beats(
                raw_say,
                first_max_units=first_max_units,
                cont_max_units=cont_max_units,
                max_beats=max(1, int(max_beats)),
                is_en=is_en,
            )
            if not raw_chunks:
                raw_chunks = [""]

            for ch in raw_chunks:
                safe_c, was_red, g_notes = guard_spoken_egress(ch, gov, is_en=is_en, is_idle_talk=is_idle_talk)
                notes.extend(g_notes)
                if was_red or "empty_say_fallback" in g_notes:
                    speech_redacted = True
                    safe_chunks = [safe_c]
                    nxt_extra = "pause"
                    break
                safe_chunks.append(safe_c)

        # 2. Parse STATE (including `lighting=...`) + mirror push-in/pull-out from CAM/SHOT
        allow_push = mot.camera_mode == "expressive_push"
        state_kv = kv.get("STATE") or kv.get("POSE") or ""
        end_scene = scene_state.copy()
        hold = False
        if not speech_redacted and state_kv:
            for m in _STATE_KEY_RE.finditer(state_kv):
                k = m.group(1).lower()
                val = m.group(2).strip().strip('"').strip("'").rstrip(",;.")
                v_lo = val.lower()
                if k == "framing" and v_lo in FRAMING_LABELS:
                    if allow_push or v_lo == def_fr:
                        end_scene.framing = v_lo
                        if v_lo != def_fr:
                            hold = True
                elif k == "orientation" and v_lo in ORIENTATION_LABELS:
                    end_scene.orientation = v_lo
                    if v_lo in ("profile_left", "profile_right"):
                        hold = True
                elif k == "outfit":
                    clean_v = normalize_safe_outfit_en(val.replace("_", " ").strip())
                    if v_lo in ("none", "default", "original", "baseline", "clear", "off", ""):
                        end_scene.outfit = ""
                        end_scene.outfit_ttl = 0
                    elif crea.allow_wardrobe_gags and (not CJK_RE.search(clean_v)) and (not crea.find_banned_visual(clean_v)):
                        end_scene.outfit = clean_v[:84]
                        end_scene.outfit_ttl = 4  # Hold ~4 idle windows (~9s after speech), then cleanly re-anchor to <Picture 1>!
                elif k == "prop":
                    clean_v = val.replace("_", " ").strip()
                    if v_lo in ("none", "empty", "clear", "off", ""):
                        end_scene.held_prop = ""
                    elif crea.allow_viewer_props and (not CJK_RE.search(clean_v)) and (not crea.find_banned_visual(clean_v)):
                        end_scene.held_prop = clean_v[:64]
                        hold = True
                elif k == "wearables":
                    clean_v = val.replace("_", " ").strip()
                    # Ignore the host's permanent baseline glasses (e.g. "thin silver glasses") so STUNT_EXIT never removes them!
                    is_base_glasses = (
                        "glasses" in (self.host.visual.subject_en or "").lower()
                        and "glasses" in clean_v.lower()
                        and "sunglass" not in clean_v.lower()
                        and not any(x in clean_v.lower() for x in ("cat", "ear", "hat", "crown", "band", "mask", "shades"))
                    )
                    if v_lo in ("none", "empty", "clear", "off", "") or is_base_glasses:
                        end_scene.wearables = ""
                    elif crea.allow_wardrobe_gags and (not CJK_RE.search(clean_v)) and (not crea.find_banned_visual(clean_v)):
                        end_scene.wearables = clean_v[:64]
                        hold = True
                elif k == "lighting":
                    clean_v = val.replace("_", " ").strip()
                    if v_lo in ("none", "default", "baseline", "clear", "off", "fx", ""):
                        end_scene.lighting_fx = ""
                    elif crea.allow_viewer_vfx and (not CJK_RE.search(clean_v)) and (not crea.find_banned_visual(clean_v)):
                        end_scene.lighting_fx = clean_v[:96]
                        hold = True
                elif k == "hold":
                    hold = v_lo in ("true", "1", "yes")
        elif speech_redacted:
            end_scene = scene_state.baseline(def_fr)

        # 3. Parse Official H3 audiovisual fields (`STYLE`, `ENV_RET`, `SHOT`, `SFX`, `BGM`, legacy `ACT`/`CAM`)
        cam = sanitize_camera_en(kv.get("CAM", ""), allow_camera_move=allow_push) if not speech_redacted else ""
        if cam and crea.find_banned_visual(cam):
            cam = ""
            notes.append("fail_closed_cam_redacted")

        sfx_raw = kv.get("SFX") or kv.get("SOUNDSCAPE") or ""
        if sfx_raw.strip().lower() in ("none", "n/a", "no"):
            sfx_raw = ""
        sfx = sanitize_sfx_en(sfx_raw, allow_sfx=crea.allow_dynamic_sfx, max_words=45) if not speech_redacted else ""
        if sfx and crea.find_banned_visual(sfx):
            sfx = ""
            notes.append("fail_closed_sfx_redacted")

        bgm_raw = kv.get("BGM") or kv.get("MUSIC") or ""
        bgm = ""
        if (not speech_redacted) and bgm_raw.strip().lower() not in ("", "n/a", "none", "no"):
            if not crea.find_banned_visual(bgm_raw):
                bgm = sanitize_sfx_en(bgm_raw, allow_sfx=True, max_words=38)

        style_raw = kv.get("STYLE", "").strip()
        style_en = ""
        if (not speech_redacted) and style_raw and (not CJK_RE.search(style_raw)) and (not crea.find_banned_visual(style_raw)):
            style_en = style_raw[:240]

        env_ret_raw = kv.get("ENV_RET", "").strip()
        env_ret_en = ""
        if (not speech_redacted) and ("partially_preserved" in env_ret_raw.lower()) and (not CJK_RE.search(env_ret_raw)) and (not crea.find_banned_visual(env_ret_raw)):
            env_ret_en = env_ret_raw[:220]
            if not end_scene.lighting_fx:
                cleaned_fx = re.sub(r"^.*?partially_preserved\s*[-:]?\s*", "", env_ret_en, flags=re.I).strip()
                if cleaned_fx:
                    end_scene.lighting_fx = cleaned_fx[:96]
                    hold = True

        # LLM semantically chooses MODE: chat | stunt | revert (ZERO regex gatekeeping!)
        raw_mode = kv.get("MODE", "").strip().lower()
        llm_chose_revert = (not speech_redacted) and ("revert" in raw_mode or "reset" in raw_mode or "restore" in raw_mode)
        llm_chose_stunt = (not speech_redacted) and ("stunt" in raw_mode)
        llm_chose_chat = (not speech_redacted) and ("chat" in raw_mode)

        if llm_chose_revert:
            end_scene = scene_state.baseline(def_fr, keep_outfit=False)
            hold = False
            bgm = ""
            env_ret_en = ""
            style_en = ""
            cam = ""
            stunt_active = False
        else:
            outfit_changed = (not speech_redacted) and (end_scene.outfit != scene_state.outfit)
            stunt_active = (
                (not speech_redacted)
                and (
                    llm_chose_stunt
                    or is_stunt_req
                    or outfit_changed
                    or bool(storyboard_beats)
                    or (not llm_chose_chat and (end_scene.is_non_default(def_fr) or bool(env_ret_en or bgm or cam)))
                )
            )
            # When LLM chose calm `MODE: chat`, enforce clean static studio baseline (keep active outfit until TTL/revert!)
            if not stunt_active:
                bgm = ""
                env_ret_en = ""
                style_en = ""
                cam = ""
                end_scene = scene_state.baseline(def_fr, keep_outfit=True) if not scene_state.is_non_default(def_fr) else scene_state.copy()

        # Parse `SHOT` (split on ` | ` for multi-beat progression!) or fallback to legacy `ACT`
        pron_poss = "his" if self.host.persona.gender == "male" else "her"
        safe_act = f"tilts {pron_poss} head crisply with a composed half-smile and steady eye contact"
        raw_shot = kv.get("SHOT", "").strip()
        shot_beats: list[str] = []
        if raw_shot and not speech_redacted:
            for seg in [p.strip() for p in raw_shot.split("|") if p.strip()]:
                seg_norm = normalize_safe_outfit_en(seg)
                if crea.find_banned_visual(seg_norm):
                    notes.append("fail_closed_visual_redacted")
                    continue
                cs = sanitize_direct_shot_en(
                    seg_norm,
                    is_silent=False,
                    bust_portrait_guard=(not stunt_active),
                    static_camera_lock=(not stunt_active),
                    max_words=118 if stunt_active else 72,
                )
                if cs:
                    shot_beats.append(cs)

        # Mirror push-in / pull-out from direct SHOT into framing state when STATE omitted it
        if stunt_active and (not state_kv) and shot_beats and allow_push:
            s0_lo = shot_beats[0].lower()
            if any(k in s0_lo for k in ("pushes in", "zooms in", "tight close-up", "extreme close-up")):
                end_scene.framing = "tight_close_up"
                hold = True
            elif any(k in s0_lo for k in ("pulls out", "pulls back", "zooms out", "half-body", "medium shot")):
                end_scene.framing = "half_body"
                hold = True

        raw_act = kv.get("ACT", "").strip()
        if raw_act and (not CJK_RE.search(raw_act)) and (not crea.find_banned_visual(raw_act)) and (not speech_redacted):
            act = sanitize_visual_intent(raw_act, is_silent=False, envelope=self.host.visual.motion_envelope) or safe_act
        elif shot_beats:
            plain_s = re.sub(r",?\s*referencing\s*<Audio\s*\d+>\s*,?", " ", shot_beats[0], flags=re.I)
            plain_s = re.sub(r"\[Shot\s*\d+\]|<[^>]+>|\(S\d+\)", "", plain_s).strip(" ,;")
            act = " ".join(plain_s.split()[:16]).rstrip(" .,;") or safe_act
        else:
            if raw_act and crea.find_banned_visual(raw_act):
                notes.append("fail_closed_visual_redacted")
            act = safe_act

        # Drop stale temporary prop if a new turn neither re-asserts it in STATE nor mentions it in SHOT/ACT
        vis_blob = (" ".join(shot_beats) + " " + act).lower()
        if end_scene.held_prop and ("prop=" not in state_kv.lower()):
            prop_words = [w for w in re.findall(r"[a-z]{3,}", end_scene.held_prop.lower()) if w not in ("the", "and", "with")]
            if prop_words and not any(w in vis_blob for w in prop_words):
                end_scene.held_prop = ""

        return {
            "chunks": safe_chunks,
            "storyboard_beats": storyboard_beats,
            "shot_beats": shot_beats,
            "act": act,
            "style_en": style_en,
            "env_ret_en": env_ret_en,
            "cam": cam,
            "sfx": sfx,
            "bgm": bgm,
            "end_scene": end_scene,
            "hold": hold,
            "stunt_active": stunt_active,
            "nxt_extra": nxt_extra,
            "redacted": speech_redacted,
            "notes": tuple(notes),
        }

    def _build_multi_beat_sequence(
        self,
        parsed: dict[str, Any],
        *,
        scene_state: PhysicalSceneState,
        bundle: PerceivedBundle | None,
        broadcast_state: str,
        expr_state: str,
        mood: str,
        topic: str,
        thought_prefix: str,
        cue: str,
        onset_win_s: float,
        cont_win_s: float,
        is_en: bool,
        is_fast_onset: bool,
        is_audience: bool,
        llm_s: float,
        policy_flag: str,
        skip_hist: bool,
        max_wins: int,
    ) -> list[WindowBeat]:
        """Materialize 1..K synchronized `WindowBeat`s (spoken OR mixed continuous performance storyboard!)."""
        storyboard: list[dict[str, str]] = parsed.get("storyboard_beats") or []
        chunks: list[str] = parsed["chunks"]
        shot_beats: list[str] = parsed["shot_beats"]
        end_scene: PhysicalSceneState = parsed["end_scene"]
        stunt_active: bool = parsed["stunt_active"]
        def_fr = self.host.visual.framing
        allow_push = self.governance.motion.camera_mode == "expressive_push"
        fr_lbl = FRAMING_LABELS.get(end_scene.framing if stunt_active else def_fr, "Medium close-up").lower()
        subj_lo = "he" if self.host.persona.gender == "male" else "she"
        poss = "his" if self.host.persona.gender == "male" else "her"

        # Fast-path: Multi-Window Continuous Performance Storyboard (`BEAT1..BEAT5`, supports `SAY=NONE` dance/music beats!)
        if storyboard:
            k_total = len(storyboard)
            running_ss = scene_state.copy()
            beats: list[WindowBeat] = []
            for idx, sb in enumerate(storyboard):
                is_first = idx == 0
                is_last_sb = idx == (k_total - 1)
                b_say = sb.get("say", "").strip()
                b_shot = sb.get("shot", "").strip()
                b_fr = sb.get("framing", "").strip()
                tpos = (
                    TurnPosition.SOLO
                    if k_total == 1
                    else (TurnPosition.START if is_first else (TurnPosition.END if is_last_sb else TurnPosition.MIDDLE))
                )
                win_dur = onset_win_s if is_first else cont_win_s
                if b_say:
                    chars, pred_s, lead_s, tail_s = self._compute_timing(b_say, is_en=is_en, win_dur=win_dur, win_in_turn=idx)
                else:
                    chars, pred_s, lead_s, tail_s = 0, 0.0, win_dur, 0.0

                from ..compilers.h3_prose import _clean_summary_action

                b_act = _clean_summary_action(b_shot, is_speech=bool(b_say)) if b_shot else parsed["act"]

                b_start = running_ss.copy()
                b_end = end_scene.copy()
                if b_fr and b_fr in FRAMING_LABELS and (allow_push or b_fr == def_fr):
                    b_end.framing = b_fr
                # If the final stunt beat returns cleanly to baseline framing (and Agent did NOT mark `persist=True`), clear transient fx/props
                is_clean_wrap = stunt_active and is_last_sb and (not b_end.persist) and (b_end.framing == def_fr) and bool(b_say)
                if is_clean_wrap:
                    b_end.lighting_fx = ""
                    b_end.held_prop = ""
                b_end.prev_was_speech = bool(b_say)
                running_ss = b_end.copy()

                hist_u = (
                    (bundle.summary("en" if is_en else "zh") if bundle is not None else topic)
                    if is_first
                    else (f"[Beat {idx + 1}/{k_total}]" if is_en else f"[续拍{idx + 1}/{k_total}]")
                )
                b_mode = "stunt" if stunt_active else ("revert" if parsed.get("llm_chose_revert") else "chat")
                hist_a = (
                    self._format_history_assistant(b_say, b_shot, "pause" if is_last_sb else "continue", mode=b_mode)
                    if b_say
                    else ""
                )
                # Keep BGM loud across stunt Beats 1..K-1; fade smoothly on a clean baseline wrap-up beat
                beat_bgm = "" if ((not stunt_active) or (is_clean_wrap and k_total >= 3)) else parsed["bgm"]
                # Avoid repeating one-shot arrival SFX (e.g. fabric rustle / clasp click) across Beats 1..K-1;
                # keep continuous SFX on all beats only for ASMR, music, or ongoing ambient weather/crowd!
                sfx_lo = (parsed["sfx"] or "").lower()
                is_ongoing_sfx = (
                    b_end.audio_mode == "asmr_raw"
                    or bool(beat_bgm)
                    or any(k in sfx_lo for k in ("rain", "wind", "wave", "ocean", "music", "beat", "crowd", "cheer", "applause", "thunder", "crackle", "crunch", "squish", "ambience", "street", "cafe"))
                )
                beat_sfx = parsed["sfx"] if (stunt_active and (is_first or is_ongoing_sfx)) else ""
                beats.append(
                    WindowBeat(
                        say=b_say,
                        action_en=b_act,
                        turn_position=tpos,
                        next_action="pause" if is_last_sb else "continue",
                        camera_en=parsed["cam"] if is_first else "",
                        sfx_en=beat_sfx,
                        shot_en=b_shot,
                        style_en="" if (is_clean_wrap or not stunt_active) else parsed["style_en"],
                        env_retention_en="" if (is_clean_wrap or not stunt_active) else parsed["env_ret_en"],
                        soundscape_en=beat_sfx,
                        bgm_en=beat_bgm,
                        is_stunt_mode=stunt_active,
                        is_revert_origin=bool(parsed.get("llm_chose_revert")),
                        start_scene_state=b_start,
                        end_scene_state=b_end,
                        hold_end_state=stunt_active and (not is_clean_wrap) and (not is_last_sb or parsed["hold"]),
                        broadcast_state=broadcast_state,
                        expr_state=expr_state,
                        mood="calm_warm" if is_last_sb else "amused",
                        topic=topic,
                        thought=(
                            f"{thought_prefix} ({idx + 1}/{k_total})"
                            if not stunt_active
                            else (f"{thought_prefix} · 连续编排({idx + 1}/{k_total})" if not is_en else f"{thought_prefix} · arc({idx + 1}/{k_total})")
                        ),
                        bundle=bundle if is_first else None,
                        win_in_turn=idx,
                        window_dur_s=win_dur,
                        pred_speech_s=pred_s,
                        lead_s=lead_s,
                        tail_s=tail_s,
                        chars=chars,
                        fast_onset=is_fast_onset if is_first else False,
                        is_audience=is_audience,
                        llm_s=llm_s if is_first else 0.0,
                        policy_flag=policy_flag if is_first else "",
                        action_source="s4_json_beats" if parsed.get("is_json_protocol") else "s4_storyboard",
                        critique_notes=parsed["notes"] if is_first else (),
                        pending_history_user=hist_u if b_say else "",
                        pending_history_assistant=hist_a,
                        skip_history_commit=skip_hist or (not b_say),
                    )
                )
            return beats

        k_total = len(chunks)
        has_extra = (parsed["nxt_extra"] == "continue") and (k_total < max_wins) and (not parsed["redacted"])

        beats: list[WindowBeat] = []
        for idx, chunk in enumerate(chunks):
            is_first = idx == 0
            is_last_chunk = idx == (k_total - 1)
            will_continue = (not is_last_chunk) or has_extra

            if k_total == 1 and not has_extra:
                tpos = TurnPosition.SOLO
            elif is_first:
                tpos = TurnPosition.START
            elif will_continue:
                tpos = TurnPosition.MIDDLE
            else:
                tpos = TurnPosition.END

            win_dur = onset_win_s if is_first else cont_win_s
            chars, pred_s, lead_s, tail_s = self._compute_timing(chunk, is_en=is_en, win_dur=win_dur, win_in_turn=idx)

            # Pair Beat `idx` with its corresponding direct H3 shot (or clean continuation shot inheriting state!)
            if idx < len(shot_beats):
                b_shot = shot_beats[idx]
                from ..compilers.h3_prose import _clean_summary_action

                b_act = _clean_summary_action(b_shot, is_speech=bool(chunk)) if b_shot else parsed["act"]
            elif is_first:
                b_shot = ""
                b_act = parsed["act"]
            else:
                # Cohesive Official H3 continuation beat keeping visual & stunt state intact without repeating Beat 0!
                if stunt_active and end_scene.is_non_default(def_fr):
                    anchor = end_scene.to_anchor_en(def_fr, gender=self.host.persona.gender)
                    b_shot = (
                        f"[Shot 1] The camera holds a steady {fr_lbl} shot matching the ongoing scene. "
                        f"Continuing seamlessly from {anchor}, <Subject 1> (S1), referencing <Audio 1>, "
                        f"delivers the next beat with crisp composure: <SPEAK> "
                        f"{subj_lo.capitalize()} shifts {poss} gaze subtly with lively expression."
                    )
                    b_act = f"continues expressively while {anchor}"
                else:
                    b_shot = (
                        f"[Shot 1] The camera holds a static {fr_lbl} shot matching <Picture 1>'s framing. "
                        f"Continuing mid-thought without interruption, <Subject 1> (S1), referencing <Audio 1>, "
                        f"speaks naturally: <SPEAK> "
                        f"{subj_lo.capitalize()} gives a slight expressive tilt of {poss} head and subtle brow lift."
                    )
                    b_act = f"tilts {poss} head subtly with engaged eye contact while continuing smoothly"

            b_start = scene_state.copy() if is_first else end_scene.copy()
            b_end = end_scene.copy()
            b_end.prev_was_speech = True

            # Compact history entry per aired beat preserving exact `MODE + SAY + SHOT + NEXT` few-shot schema!
            hist_u = (
                (bundle.summary("en" if is_en else "zh") if bundle is not None else topic)
                if is_first
                else (f"[Beat {idx + 1}/{k_total}]" if is_en else f"[续拍{idx + 1}/{k_total}]")
            )
            hist_mode = "stunt" if stunt_active else ("revert" if (is_first and scene_state.outfit and not end_scene.outfit) else "chat")
            hist_shot = b_shot if b_shot else f"[Shot 1] <Subject 1> (S1), referencing <Audio 1>, {b_act} <SPEAK>"
            hist_a = self._format_history_assistant(
                chunk,
                hist_shot,
                "continue" if will_continue else "pause",
                mode=hist_mode,
            )

            beats.append(
                WindowBeat(
                    say=chunk,
                    action_en=b_act,
                    turn_position=tpos,
                    next_action="continue" if will_continue else "pause",
                    camera_en=parsed["cam"] if is_first else "",
                    sfx_en=parsed["sfx"] if (is_first or stunt_active) else "",
                    shot_en=b_shot,
                    style_en=parsed["style_en"] if (is_first or stunt_active) else "",
                    env_retention_en=parsed["env_ret_en"] if (is_first or stunt_active) else "",
                    soundscape_en=parsed["sfx"] if (is_first or stunt_active) else "",
                    bgm_en=parsed["bgm"] if (is_first or stunt_active) else "",
                    is_stunt_mode=stunt_active,
                    start_scene_state=b_start,
                    end_scene_state=b_end,
                    hold_end_state=parsed["hold"] or (stunt_active and not is_last_chunk),
                    broadcast_state=broadcast_state,
                    expr_state=expr_state,
                    mood=mood if is_first else ("calm_warm" if is_last_chunk else "amused"),
                    topic=topic,
                    thought=f"{thought_prefix} ({idx + 1}/{k_total})",
                    bundle=bundle if is_first else None,
                    win_in_turn=idx,
                    window_dur_s=win_dur,
                    pred_speech_s=pred_s,
                    lead_s=lead_s,
                    tail_s=tail_s,
                    chars=chars,
                    fast_onset=is_fast_onset if is_first else False,
                    is_audience=is_audience,
                    llm_s=llm_s if is_first else 0.0,
                    policy_flag=policy_flag if is_first else "",
                    action_source="s4_direct_author" if b_shot else "window_brain",
                    critique_notes=parsed["notes"] if is_first else (),
                    pending_history_user=hist_u,
                    pending_history_assistant=hist_a,
                    skip_history_commit=skip_hist,
                )
            )
        return beats

    def _compute_timing(self, say: str, *, is_en: bool, win_dur: float, win_in_turn: int) -> tuple[int, float, float, float]:
        if not say.strip():
            return 0, 0.0, win_dur, 0.0
        units = count_speech_units(say, is_en=is_en)
        with self._lock:
            spu = self._eff_s_per_unit
        ovh = float(self.host.vocal.speech_overhead_s or 0.05)
        pred_s = min(win_dur - 0.10, round(ovh + units * spu, 2))
        lead_s = 0.06 if win_in_turn > 0 else 0.10
        tail_s = round(max(0.05, win_dur - lead_s - pred_s), 2)
        return int(round(units)), pred_s, lead_s, tail_s

    @staticmethod
    def _format_history_assistant(say: str, shot_or_act: str, nxt: str, cam: str = "", sfx: str = "", *, mode: str = "chat") -> str:
        """Store ONLY the aired spoken text in conversational memory (NEVER English SHOT stubs or stale props!)."""
        return (say or "").strip()

    # -- Public Generation API -----------------------------------------------

    def start_turn_window0(
        self,
        bundle: PerceivedBundle,
        *,
        turn_id: int,
        epoch: int,
        scene_state: PhysicalSceneState,
        viewer_ctx: str = "",
        pivot_from_turn: ActiveTurnContext | None = None,
        controls_override: LiveControlParams | None = None,
    ) -> tuple[WindowBeat, ActiveTurnContext]:
        """Generate Window 0 (~0.42s warm LLM) with strict fail-closed compliance and zero premature history commit."""
        with self._lock:
            host = self.host
            gov = self.governance
            hp = self.hp
            onset_u, cont_u = self._unit_budgets_locked(scene_state)
            win_dur = self.onset_window_s
            cont_dur = self.window_s
            is_fast = abs(self.onset_window_s - self.window_s) > 0.05
            last_uid = self._last_addressed_uid
            last_m = self._last_addressed_m

        is_en = host.persona.language == "en"
        lang = "en" if is_en else "zh"

        if bundle.bundle_kind == "quiet":
            pui = host.effective_presence_ui()
            beat = WindowBeat(
                say="",
                action_en="smiles gently with closed lips and relaxed shoulders, sharing a calm quiet moment",
                turn_position=TurnPosition.SOLO,
                next_action="pause",
                start_scene_state=scene_state.copy(),
                end_scene_state=scene_state.baseline(host.visual.framing),
                broadcast_state=BroadcastState.VIBE_QUIET.value,
                expr_state=VisualExprState.CALM_PRESENCE.value,
                mood="calm_warm",
                topic=pui.quiet_state_label,
                thought=pui.idle_thought,
                bundle=bundle,
                win_in_turn=0,
                window_dur_s=win_dur,
                lead_s=win_dur,
                is_audience=True,
                skip_history_commit=True,
            )
            ctx = ActiveTurnContext(
                turn_id=turn_id,
                epoch=epoch,
                host_id=host.host_id,
                bundle=bundle,
                broadcast_state=BroadcastState.VIBE_QUIET.value,
                depth="quiet",
                max_windows=1,
                windows_emitted=1,
                done=True,
            )
            return beat, ctx

        p_flag, p_note, p_sanitized = inspect_bundle_ingress(bundle, gov, is_en=is_en)
        depth, max_wins = classify_reply_depth(bundle, hp)
        if p_flag in ("hard_block", "banned_term"):
            depth, max_wins = "quick", 1

        uid, raw_nick = bundle.primary_user(lang)
        nick, _ = gov.compliance.sanitize_nickname(raw_nick, fallback=default_viewer_label(lang))
        now_m = self._clock()
        same_user_recent = (
            bool(uid)
            and uid not in ("anon", "director")
            and uid == last_uid
            and (now_m - last_m) <= hp.rhythm.same_user_no_name_s
            and bundle.bundle_kind not in ("gift", "join")
        )
        ev_summary = p_sanitized or bundle.summary(lang)
        b_state = (
            BroadcastState.GIFT_THANK.value
            if bundle.bundle_kind == "gift"
            else (BroadcastState.WELCOME_JOIN.value if bundle.bundle_kind == "join" else BroadcastState.DANMAKU_REPLY.value)
        )
        def_fr = host.visual.framing
        # ALWAYS pass explicit live visual truth (active stunt OR clean baseline) so LLM NEVER resurrects expired props/outfits!
        has_active_state = scene_state.is_non_default(def_fr) or bool(scene_state.outfit.strip())
        if has_active_state:
            scene_note = (
                f"On-screen now: {scene_state.to_prompt_summary(def_fr)}."
                if is_en
                else f"当前画面:{scene_state.to_prompt_summary(def_fr)}。"
            )
        else:
            scene_note = (
                "On-screen now: original <Picture 1> outfit and original <Subject 2> setting, empty hands (zero props/pets/colored lights)."
                if is_en
                else "当前画面:原装(<Picture 1>默认服装与原本背景，手中无道具/宠物，无变光，勿沿用过期服装或道具)。"
            )
        eff_ctrl = controls_override if controls_override is not None else self._controls
        ctrl_note = eff_ctrl.to_llm_cue_note(is_en=is_en)
        with self._lock:
            mood_note = self._inner_mood_note_locked(is_en=is_en)
        if ctrl_note:
            scene_note = f"{scene_note} {ctrl_note}".strip()
        if mood_note:
            scene_note = f"{scene_note} {mood_note}".strip()
        pivot_note = ""
        if pivot_from_turn is not None and pivot_from_turn.spoken_so_far:
            if pivot_from_turn.broadcast_state == BroadcastState.SOLO_TALK.value:
                pivot_note = (
                    "(Respond directly to this new viewer message — do NOT force a callback to your interrupted solo ramble.)"
                    if is_en
                    else "（直接自然回应本条新弹幕，不要强行承接刚才被打断的自言自语。）"
                )
            else:
                last_said = str(pivot_from_turn.spoken_so_far[-1] or "").strip()[:32]
                if last_said:
                    pivot_note = (
                        f'(You just said "{last_said}" — pivot smoothly from that thought without an abrupt cut.)'
                        if is_en
                        else f"（刚才刚说到「{last_said}」，请顺着话头丝滑自然转接过来，绝不生硬打断。）"
                    )
                else:
                    pivot_note = (
                        "(Naturally pivot from your prior thought to this new message.)"
                        if is_en
                        else "（自然从刚才的话头转接过来，别生硬。）"
                    )

        # ZERO regex gating on LLM! Let the LLM semantically decide MODE: chat | stunt | revert!
        # Only pass `is_stunt=True` hint if governance already triggered a safe visual_redirect.
        hint_stunt = (p_flag == "visual_redirect")

        cue = build_onset_cue(
            is_en=is_en,
            bundle_kind=bundle.bundle_kind,
            intent=bundle.intent,
            depth=depth,
            max_wins=max_wins,
            ev_summary=ev_summary,
            nick=nick,
            is_anon_nick=(nick.lower() in ANONYMOUS_NICKNAMES),
            same_user_recent=same_user_recent,
            viewer_ctx=viewer_ctx,
            policy_flag=p_flag,
            policy_note=p_note,
            scene_note=scene_note,
            pivot_note=pivot_note,
            units=onset_u,
            is_stunt=hint_stunt,
        ).strip()

        raw, llm_s = self._call_llm_shared(
            cue,
            temperature=hp.llm.temp_onset,
            max_tokens=hp.llm.max_tokens_onset,
            timeout_s=hp.llm.timeout_s,
        )
        parsed = self._parse_s4_turn_output(
            raw,
            scene_state=scene_state,
            first_max_units=onset_u[1],
            cont_max_units=cont_u[1],
            max_beats=max_wins,
            is_en=is_en,
            allow_continue=(max_wins > 1),
            is_stunt_req=hint_stunt,
            controls_override=eff_ctrl,
        )
        # 1-shot automatic retry on technical parse/empty failure (NEVER masks parse errors silently!)
        if (not parsed["redacted"]) and ("empty_say_fallback" in parsed["notes"]) and raw is not None:
            retry_nudge = "\nOutput ONLY 1 valid JSON object with non-empty `beats`." if is_en else "\n请严格只输出1个合法JSON对象，beats不可为空。"
            raw2, llm_s2 = self._call_llm_shared(
                cue + retry_nudge,
                temperature=max(0.3, hp.llm.temp_onset - 0.25),
                max_tokens=hp.llm.max_tokens_onset,
                timeout_s=hp.llm.timeout_s,
            )
            llm_s = round(llm_s + llm_s2, 3)
            if raw2:
                parsed2 = self._parse_s4_turn_output(
                    raw2,
                    scene_state=scene_state,
                    first_max_units=onset_u[1],
                    cont_max_units=cont_u[1],
                    max_beats=max_wins,
                    is_en=is_en,
                    allow_continue=(max_wins > 1),
                    is_stunt_req=hint_stunt,
                    controls_override=eff_ctrl,
                )
                if "empty_say_fallback" not in parsed2["notes"]:
                    parsed = parsed2
        is_stunt_req = parsed["stunt_active"]
        redacted = parsed["redacted"]
        notes = parsed["notes"]

        # Safe sanitized topic label (never leaks raw blocked danmaku into RenderPlan.chapter!)
        topic_lbl = (
            ("Safe pivot" if is_en else "合规转场")
            if p_flag in ("hard_block", "banned_term")
            else ev_summary[:28]
        )
        with self._lock:
            if depth == "deep" and not p_flag and not redacted:
                self._last_deep_topic = ev_summary[:48]

        skip_hist = redacted or (p_flag in ("hard_block", "banned_term")) or ("empty_say_fallback" in notes)
        thought_pfx = f"Replying ({depth})" if is_en else f"接住{depth}话题"
        expr = (
            VisualExprState.GRATEFUL.value
            if bundle.bundle_kind == "gift"
            else (VisualExprState.AMUSED.value if (bundle.intent == "tease" or is_stunt_req) else VisualExprState.WARM_CHAT.value)
        )
        beats = self._build_multi_beat_sequence(
            parsed,
            scene_state=scene_state,
            bundle=bundle,
            broadcast_state=b_state,
            expr_state=expr,
            mood="playful" if (bundle.bundle_kind == "gift" or is_stunt_req) else "amused",
            topic=topic_lbl,
            thought_prefix=thought_pfx,
            cue=cue,
            onset_win_s=win_dur,
            cont_win_s=cont_dur,
            is_en=is_en,
            is_fast_onset=is_fast,
            is_audience=True,
            llm_s=llm_s,
            policy_flag=p_flag,
            skip_hist=skip_hist,
            max_wins=max_wins,
        )
        beat0 = beats[0]
        eff_max_wins = max(max_wins, len(beats))
        ctx = ActiveTurnContext(
            turn_id=turn_id,
            epoch=epoch,
            host_id=host.host_id,
            bundle=bundle,
            broadcast_state=b_state,
            depth=depth,
            max_windows=eff_max_wins,
            windows_emitted=1,
            spoken_so_far=[beat0.say] if beat0.say else [],
            policy_flag=p_flag,
            policy_note=p_note,
            topic_label=topic_lbl,
            is_audience=True,
            done=(beat0.next_action != "continue" or eff_max_wins <= 1),
            planned_beats=beats[1:],
        )
        return beat0, ctx

    def continue_turn_window(
        self,
        ctx: ActiveTurnContext,
        *,
        scene_state: PhysicalSceneState,
    ) -> WindowBeat:
        """Emit Window 1..N — 0.000ms instant pop from Plan-Once queue (zero mid-thought LLM stalls!)."""
        if ctx.planned_beats:
            beat = ctx.planned_beats.pop(0)
            beat.start_scene_state = scene_state.copy()
            beat.llm_s = 0.0
            return beat

        with self._lock:
            host = self.host
            hp = self.hp
            _, cont_u = self._unit_budgets_locked(scene_state)
            win_dur = self.window_s

        is_en = host.persona.language == "en"
        w_num = ctx.windows_emitted + 1
        is_last = w_num >= ctx.max_windows
        def_fr = host.visual.framing
        scene_note = (
            (f"Scene: {scene_state.to_prompt_summary(def_fr)}." if is_en else f"当前画面:{scene_state.to_prompt_summary(def_fr)}。")
            if scene_state.is_non_default(def_fr)
            else ""
        )
        cue = build_continuation_cue(
            is_en=is_en,
            w_num=w_num,
            max_wins=ctx.max_windows,
            is_last=is_last,
            scene_note=scene_note,
            units=cont_u,
        )

        raw, llm_s = self._call_llm_shared(
            cue,
            temperature=hp.llm.temp_continue,
            max_tokens=hp.llm.max_tokens_continue,
            timeout_s=hp.llm.timeout_s,
        )
        parsed = self._parse_s4_turn_output(
            raw,
            scene_state=scene_state,
            first_max_units=cont_u[1] + 1,
            cont_max_units=cont_u[1] + 1,
            max_beats=1,
            is_en=is_en,
            allow_continue=(not is_last),
            is_idle_talk=(not ctx.is_audience),
        )
        say = parsed["chunks"][0]
        is_ending = (parsed["nxt_extra"] != "continue") or is_last or parsed["redacted"]
        turn_pos = TurnPosition.END if is_ending else TurnPosition.MIDDLE
        chars, pred_s, lead_s, tail_s = self._compute_timing(say, is_en=is_en, win_dur=win_dur, win_in_turn=w_num - 1)
        shot0 = parsed["shot_beats"][0] if parsed["shot_beats"] else ""
        thought_txt = f"Continuing thought win {w_num}" if is_en else f"续聊第{w_num}窗"
        skip_hist = parsed["redacted"] or ("empty_say_fallback" in parsed["notes"])
        return WindowBeat(
            say=say,
            action_en=parsed["act"],
            turn_position=turn_pos,
            next_action="pause" if is_ending else "continue",
            camera_en=parsed["cam"],
            sfx_en=parsed["sfx"],
            shot_en=shot0,
            style_en=parsed["style_en"],
            env_retention_en=parsed["env_ret_en"],
            soundscape_en=parsed["sfx"],
            bgm_en=parsed["bgm"],
            is_stunt_mode=parsed["stunt_active"],
            start_scene_state=scene_state.copy(),
            end_scene_state=parsed["end_scene"],
            hold_end_state=parsed["hold"],
            broadcast_state=ctx.broadcast_state,
            expr_state=VisualExprState.WARM_CHAT.value,
            mood="calm_warm" if is_ending else "amused",
            topic=ctx.topic_label,
            thought=thought_txt,
            bundle=None,
            win_in_turn=w_num - 1,
            window_dur_s=win_dur,
            pred_speech_s=pred_s,
            lead_s=lead_s,
            tail_s=tail_s,
            chars=chars,
            fast_onset=False,
            is_audience=ctx.is_audience,
            llm_s=llm_s,
            policy_flag=ctx.policy_flag,
            action_source="s4_direct_author" if shot0 else "window_brain",
            critique_notes=parsed["notes"],
            pending_history_user=cue,
            pending_history_assistant=self._format_history_assistant(say, parsed["act"], "pause" if is_ending else "continue", parsed["cam"], parsed["sfx"]),
            skip_history_commit=skip_hist,
        )

    def start_idle_talk_window0(
        self,
        *,
        turn_id: int,
        epoch: int,
        silent_s: float,
        scene_state: PhysicalSceneState,
    ) -> tuple[WindowBeat, ActiveTurnContext]:
        """Spontaneous unscripted idle talk: real local clock + live context (ZERO hardcoded 5-archetype loop!)."""
        with self._lock:
            host = self.host
            hp = self.hp
            is_en = host.persona.language == "en"
            deep_ref = self._last_deep_topic
            self._last_deep_topic = ""
            max_wins = int(self.governance.interaction.idle_talk_max_windows)
            avoid_topics = list(self._recent_idle_topics[-6:])
            onset_u, cont_u = self._unit_budgets_locked(scene_state)
            win_dur = self.onset_window_s
            cont_dur = self.window_s
            is_fast = abs(self.onset_window_s - self.window_s) > 0.05

        def_fr = host.visual.framing
        idle_scene_note = (
            (f"On-screen now: {scene_state.to_prompt_summary(def_fr)}." if is_en else f"当前画面:{scene_state.to_prompt_summary(def_fr)}。")
            if (scene_state.is_non_default(def_fr) or bool(scene_state.outfit.strip()))
            else (
                "On-screen now: original <Picture 1> baseline studio, empty hands (zero props/pets)."
                if is_en
                else "当前画面:原装(<Picture 1>默认服装与标准影棚，手中无任何道具/宠物)。"
            )
        )
        ctrl_note = self._controls.to_llm_cue_note(is_en=is_en)
        with self._lock:
            mood_note = self._inner_mood_note_locked(is_en=is_en)
        if ctrl_note:
            idle_scene_note = f"{idle_scene_note} {ctrl_note}".strip()
        if mood_note:
            idle_scene_note = f"{idle_scene_note} {mood_note}".strip()
        # Rotate naturally across the host's authentic `topic_domains` so solo idle talk NEVER loops on time/coffee cliches!
        domains = [d.strip() for d in (host.persona.topic_domains or ()) if d and d.strip()]
        # Deprioritize pure coffee/sleep domain if it was used recently
        arch_desc = ""
        if domains:
            with self._lock:
                avail = [d for d in domains if d not in self._recent_archetypes[-max(1, len(domains) - 1):]]
                picked = self._rng.choice(avail or domains)
                self._recent_archetypes.append(picked)
                if len(self._recent_archetypes) > 8:
                    self._recent_archetypes = self._recent_archetypes[-8:]
                arch_desc = picked
        cue = build_idle_talk_cue(
            is_en=is_en,
            silent_s=silent_s,
            deep_ref=deep_ref,
            avoid_topics=avoid_topics,
            units=onset_u,
            scene_note=idle_scene_note,
            arch_desc=arch_desc,
        )
        raw, llm_s = self._call_llm_shared(
            cue,
            temperature=hp.llm.temp_idle_talk,
            max_tokens=hp.llm.max_tokens_idle_talk,
            timeout_s=hp.llm.timeout_s,
        )
        idle_max_beats = max(3, max_wins)
        parsed = self._parse_s4_turn_output(
            raw,
            scene_state=scene_state,
            first_max_units=onset_u[1],
            cont_max_units=cont_u[1],
            max_beats=idle_max_beats,
            is_en=is_en,
            allow_continue=False,
            is_stunt_req=False,
            is_idle_talk=True,
        )
        # 1-shot retry on technical parse/truncation failure so idle talk NEVER degrades to "行，咱们接着聊。"!
        if (not parsed["redacted"]) and ("empty_say_fallback" in parsed["notes"]) and raw is not None:
            retry_nudge = "\nOutput ONLY 1 concise valid JSON object with 2 beats." if is_en else "\n请严格只输出1个简短合法JSON对象，包含2拍自然台词。"
            raw2, llm_s2 = self._call_llm_shared(
                cue + retry_nudge,
                temperature=max(0.4, hp.llm.temp_idle_talk - 0.2),
                max_tokens=max(960, hp.llm.max_tokens_idle_talk),
                timeout_s=hp.llm.timeout_s,
            )
            llm_s = round(llm_s + llm_s2, 3)
            if raw2:
                parsed2 = self._parse_s4_turn_output(
                    raw2,
                    scene_state=scene_state,
                    first_max_units=onset_u[1],
                    cont_max_units=cont_u[1],
                    max_beats=idle_max_beats,
                    is_en=is_en,
                    allow_continue=False,
                    is_stunt_req=False,
                    is_idle_talk=True,
                )
                if "empty_say_fallback" not in parsed2["notes"]:
                    parsed = parsed2
        t_ctx = local_time_context(is_en)
        topic = "Spontaneous thought" if is_en else "随性闲聊"
        skip_hist = parsed["redacted"] or ("empty_say_fallback" in parsed["notes"])
        beats = self._build_multi_beat_sequence(
            parsed,
            scene_state=scene_state,
            bundle=None,
            broadcast_state=BroadcastState.SOLO_TALK.value,
            expr_state=VisualExprState.WARM_CHAT.value,
            mood="calm_warm",
            topic=topic,
            thought_prefix=f"{t_ctx} · 自由随聊" if not is_en else f"{t_ctx} · candid",
            cue=cue,
            onset_win_s=win_dur,
            cont_win_s=cont_dur,
            is_en=is_en,
            is_fast_onset=is_fast,
            is_audience=False,
            llm_s=llm_s,
            policy_flag="",
            skip_hist=skip_hist,
            max_wins=idle_max_beats,
        )
        beat0 = beats[0]
        eff_idle_wins = max(idle_max_beats, len(beats))
        ctx = ActiveTurnContext(
            turn_id=turn_id,
            epoch=epoch,
            host_id=host.host_id,
            bundle=None,
            broadcast_state=BroadcastState.SOLO_TALK.value,
            depth="idle_talk",
            max_windows=eff_idle_wins,
            windows_emitted=1,
            spoken_so_far=[beat0.say],
            topic_label=topic,
            is_audience=False,
            done=(beat0.next_action != "continue" or eff_idle_wins <= 1),
            planned_beats=beats[1:],
        )
        return beat0, ctx

    def generate_living_idle_arc(
        self,
        *,
        scene_state: PhysicalSceneState,
        afterglow: bool,
        epoch: int,
        origin_window_id: int,
    ) -> list[PresenceBeat]:
        """Generate 3 fresh, non-looping living silent idle beats on the EXACT SAME KV prefix.

        If `scene_state` is non-default (tight close-up, side profile, prop, wearable), Beat 1
        physically exits back to baseline portrait so stunts NEVER lock permanently!
        """
        with self._lock:
            host = self.host
            gov = self.governance
            hp = self.hp
            recent_acts = list(self._recent_idle_actions[-6:])
            silent_s = max(0.0, self._clock() - self._last_speech_m)

        is_en = host.persona.language == "en"
        def_fr = host.visual.framing
        ref2_on = self._controls.has_ref2()
        eff_scene = scene_state.copy()
        if ref2_on:
            eff_scene.persist = True
        non_def = (not eff_scene.persist) and eff_scene.is_non_default(def_fr)
        ctrl_note = self._controls.to_llm_cue_note(is_en=is_en)
        with self._lock:
            mood_note = self._inner_mood_note_locked(is_en=is_en)
        if mood_note:
            ctrl_note = f"{ctrl_note} {mood_note}".strip()
        cue = build_living_idle_arc_cue(
            is_en=is_en,
            gender=host.persona.gender,
            scene_state=eff_scene,
            default_framing=def_fr,
            afterglow=afterglow,
            recent_actions=recent_acts,
            silent_s=silent_s,
            ctrl_note=ctrl_note,
        )
        raw, llm_s = self._call_llm_shared(
            cue,
            temperature=hp.llm.temp_idle_arc,
            max_tokens=hp.llm.max_tokens_idle_arc,
            timeout_s=hp.llm.idle_arc_timeout_s,
            include_history=True,
        )
        with self._lock:
            self._idle_arc_calls += 1

        crea = gov.creative
        raw_idle_items: list[str] = []
        if raw:
            j_idle = _extract_json_object(raw)
            if j_idle and isinstance(j_idle.get("idle"), list):
                raw_idle_items = [str(x).strip() for x in j_idle["idle"] if str(x).strip()]
            else:
                for ln in raw.replace("\r\n", "\n").splitlines():
                    m = re.match(r"^IDLE\s*[123]\s*[:：]\s*(.+)$", ln.strip(), re.I)
                    if m:
                        raw_idle_items.append(m.group(1).strip())

        parsed: list[tuple[str, str]] = []  # (shot_en, concise_action_en)
        for act_raw in raw_idle_items:
            if act_raw and (not CJK_RE.search(act_raw)) and (not crea.find_banned_visual(act_raw)):
                shot_clean = sanitize_direct_shot_en(
                    act_raw,
                    is_silent=True,
                    bust_portrait_guard=(not non_def),
                    static_camera_lock=True,
                    max_words=44,
                )
                concise = sanitize_visual_intent(
                    act_raw, is_silent=True, envelope=host.visual.motion_envelope, bust_portrait_guard=(not non_def)
                )
                if shot_clean:
                    plain = re.sub(r"\[Shot\s*\d+\]|<[^>]+>|\(S\d+\)", "", shot_clean).strip()
                    parsed.append((shot_clean, concise or " ".join(plain.split()[:16]).rstrip(" .,;")))
                elif concise:
                    parsed.append(("", concise))

        if not parsed:
            return []

        with self._lock:
            self._recent_idle_actions.extend(a for _, a in parsed)
            if len(self._recent_idle_actions) > 12:
                self._recent_idle_actions = self._recent_idle_actions[-12:]

        pui = host.effective_presence_ui()
        baseline_ss = eff_scene.baseline(def_fr)
        beats: list[PresenceBeat] = []
        n_target = max(1, min(3, int(hp.runtime.presence_arc_beats)))
        for i, (shot_en, act_en) in enumerate(parsed[:n_target]):
            # Beat 1 transitions out of non-default stunts (incl. lighting_fx) to baseline; Beats 2-3 remain cleanly in baseline!
            b_start = eff_scene.copy() if i == 0 else baseline_ss.copy()
            b_end = baseline_ss.copy()
            expr = VisualExprState.AFTERGLOW.value if (afterglow and i == 0) else VisualExprState.CALM_PRESENCE.value
            beats.append(
                PresenceBeat(
                    action_en=act_en,
                    summary_en=act_en[:64],
                    thought=pui.idle_thought,
                    shot_en=shot_en,
                    expr_state=expr,
                    mood="calm_warm",
                    epoch=epoch,
                    origin_window_id=origin_window_id,
                    llm_s=llm_s if i == 0 else 0.0,
                    start_scene_state=b_start,
                    end_scene_state=b_end,
                    exits_stunt=(non_def and i == 0),
                )
            )
        return beats

    def plan_revert_bridge_beats(
        self,
        *,
        scene_state: PhysicalSceneState,
        controls: LiveControlParams,
        reason: str = "clear_ref2",
    ) -> list[WindowBeat]:
        """Plan a smooth continuous 2-beat Cut-Out Arc back to `<Picture 1>` (Beat 0 spoken push-in + Beat 1 settle)."""
        with self._lock:
            host = self.host
            hp = self.hp
            gov = self.governance
            onset_u, _ = self._unit_budgets_locked(scene_state)
            win_dur = self.window_s
        is_en = host.persona.language == "en"
        def_fr = host.visual.framing
        pui = host.effective_presence_ui()
        clean_ss = PhysicalSceneState(framing=def_fr)
        ctrl_note = controls.to_llm_cue_note(is_en=is_en)

        cue = build_revert_bridge_cue(
            is_en=is_en,
            scene_state=scene_state,
            default_framing=def_fr,
            units=onset_u,
            ctrl_note=ctrl_note,
        )
        raw, llm_s = self._call_llm_shared(
            cue,
            temperature=max(0.5, hp.llm.temp_onset - 0.1),
            max_tokens=260,
            timeout_s=min(3.5, hp.llm.timeout_s),
        )
        say_line = ""
        shot_line = ""
        if raw:
            j_obj = _extract_json_object(raw)
            if j_obj and isinstance(j_obj.get("beats"), list) and j_obj["beats"]:
                b0 = j_obj["beats"][0]
                if isinstance(b0, dict):
                    raw_say = str(b0.get("say") or "").strip()
                    if raw_say:
                        safe_c, was_red, g_notes = guard_spoken_egress(raw_say, gov, is_en=is_en)
                        if (not was_red) and ("empty_say_fallback" not in g_notes):
                            say_line = clip_speech_cleanly(safe_c, max_units=onset_u[1], is_en=is_en)
                    raw_shot = str(b0.get("shot_en") or b0.get("shot") or "").strip()
                    if raw_shot and not gov.creative.find_banned_visual(raw_shot):
                        shot_line = sanitize_direct_shot_en(
                            raw_shot,
                            is_silent=False,
                            bust_portrait_guard=False,
                            static_camera_lock=False,
                            max_words=85,
                        )

        if not say_line:
            say_line = (
                "Alright, let's switch back into my usual comfy look and keep chatting."
                if is_en
                else "行，这身就先试到这儿，换回平时最顺手的装扮咱们继续聊。"
            )
        if not shot_line:
            shot_line = (
                "[Shot 1] <Subject 1> (S1) transitions smoothly back into <Picture 1>'s original outfit and studio, "
                "meeting the lens with a relaxed natural smile while speaking with <Audio 1>: <SPEAK>"
            )

        chars, pred_s, lead_s, tail_s = self._compute_timing(say_line, is_en=is_en, win_dur=win_dur, win_in_turn=0)
        lbl = (
            "Smoothly returning to original look"
            if is_en
            else ("自然切回原装" if reason == "clear_ref2" else "自然回到初始状态")
        )
        b_bridge = WindowBeat(
            say=say_line,
            action_en="smoothly transitions back into exact original <Picture 1> outfit, relaxed posture, and baseline studio",
            shot_en=shot_line,
            turn_position=TurnPosition.SOLO,
            next_action="pause",
            is_stunt_mode=False,
            is_revert_origin=True,
            start_scene_state=scene_state.copy(),
            end_scene_state=clean_ss.copy(),
            broadcast_state=BroadcastState.SOLO_TALK.value,
            expr_state=VisualExprState.WARM_CHAT.value,
            mood="calm_warm",
            topic=pui.scene_tag,
            thought=lbl,
            win_in_turn=0,
            window_dur_s=win_dur,
            pred_speech_s=pred_s,
            lead_s=lead_s,
            tail_s=tail_s,
            chars=chars,
            is_audience=False,
            llm_s=llm_s,
            action_source="revert_bridge_spoken",
            pending_history_user="[回切原装]" if not is_en else "[Return to baseline]",
            pending_history_assistant=say_line,
            skip_history_commit=False,
        )
        b_settle = WindowBeat(
            say="",
            action_en="settles calmly into exact original <Picture 1> portrait poise with softly closed lips",
            turn_position=TurnPosition.SOLO,
            next_action="pause",
            is_stunt_mode=False,
            is_revert_origin=True,
            start_scene_state=clean_ss.copy(),
            end_scene_state=clean_ss.copy(),
            broadcast_state=BroadcastState.PRESENCE_IDLE.value,
            expr_state=VisualExprState.AFTERGLOW.value,
            mood="calm_warm",
            topic=pui.idle_chapter,
            thought=pui.idle_thought,
            win_in_turn=1,
            window_dur_s=win_dur,
            lead_s=win_dur,
            is_audience=False,
            action_source="revert_bridge_settle",
            skip_history_commit=True,
        )
        return [b_bridge, b_settle]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_s = self._total_llm_s / self._calls if self._calls else 0.0
            return {
                "calls": self._calls,
                "idle_arc_calls": self._idle_arc_calls,
                "avg_llm_s": round(avg_s, 3),
                "last_llm_s": round(self._last_llm_s, 3),
                "history_msgs": len(self._history),
                "sys_prompt_chars": len(self._system_prompt),
                "eff_s_per_unit": round(self._eff_s_per_unit, 3),
                "consecutive_idle_talks": self._consecutive_idle_talks,
                "next_idle_delay_s": round(self._next_idle_delay_s, 1),
            }
