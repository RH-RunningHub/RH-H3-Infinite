"""Thread-Safe Continuous 4D Affect Model (`rh_infinite/agent/cognition/affect.py`).

Stepped on EVERY actually-aired beat (gifts, danmaku, stunts, solo talk, living idle) so
`voice_tone_en` and Studio mood telemetry stay genuinely alive and responsive!
"""

from __future__ import annotations

from collections import deque
import threading

from ..schema.host import HostPackage
from ..schema.window import AffectState, BroadcastState


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


class AffectModel:
    """Mean-reverting 4D emotional state (valence, arousal, warmth, playfulness) synchronized with 5D UI sliders."""

    def __init__(self, host: HostPackage) -> None:
        self._lock = threading.Lock()
        self._host = host
        self._slider_bias: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._slider_label: str = ""
        self._state = self._make_baseline(host)
        self._history: deque[AffectState] = deque(maxlen=4)

    @staticmethod
    def _make_baseline(host: HostPackage) -> AffectState:
        p = host.persona
        st = AffectState(
            valence=p.base_valence,
            arousal=p.base_arousal,
            warmth=p.base_warmth,
            playfulness=p.base_playfulness,
        )
        st.mood_label = AffectModel._classify(st, host)
        return st

    @staticmethod
    def _classify(st: AffectState, host: HostPackage, *, slider_label: str = "") -> str:
        if slider_label:
            return slider_label
        ba = host.persona.base_arousal
        if st.valence < 0.45:
            return "intense"
        if st.arousal < max(0.32, ba - 0.10):
            return "reflective"
        if st.playfulness >= 0.75 and st.arousal >= ba + 0.04:
            return "playful"
        if st.warmth >= 0.85 and st.valence >= 0.78:
            return "tender"
        if st.valence >= 0.76 and st.arousal >= ba + 0.07:
            return "bright"
        return "warm"

    def reload_host(self, new_host: HostPackage, *, reset: bool = True) -> None:
        with self._lock:
            self._host = new_host
            if reset:
                self._slider_bias = (0.0, 0.0, 0.0, 0.0)
                self._slider_label = ""
                self._state = self._make_baseline(new_host)
                self._history.clear()
            else:
                self._state.mood_label = self._classify(
                    self._state, new_host, slider_label=self._slider_label
                )

    def set_slider_bias(
        self,
        bias: tuple[float, float, float, float] | None,
        *,
        label: str = "",
        snap_alpha: float = 0.65,
    ) -> AffectState:
        """Apply continuous external slider bias so 4D telemetry, LLM mood, and voice tone stay unified."""
        bv, ba, bw, bp = bias if bias is not None else (0.0, 0.0, 0.0, 0.0)
        eff_label = (label or "").strip()
        with self._lock:
            p = self._host.persona
            s = self._state
            self._history.append(AffectState(s.valence, s.arousal, s.warmth, s.playfulness, s.mood_label))
            self._slider_bias = (bv, ba, bw, bp)
            self._slider_label = eff_label
            tv = _clamp01(p.base_valence + bv)
            ta = _clamp01(p.base_arousal + ba)
            tw = _clamp01(p.base_warmth + bw)
            tp = _clamp01(p.base_playfulness + bp)
            a = _clamp01(snap_alpha)
            s.valence = _clamp01(s.valence + a * (tv - s.valence))
            s.arousal = _clamp01(s.arousal + a * (ta - s.arousal))
            s.warmth = _clamp01(s.warmth + a * (tw - s.warmth))
            s.playfulness = _clamp01(s.playfulness + a * (tp - s.playfulness))
            s.mood_label = self._classify(s, self._host, slider_label=eff_label)
            return AffectState(s.valence, s.arousal, s.warmth, s.playfulness, s.mood_label)

    def current(self) -> AffectState:
        with self._lock:
            s = self._state
            return AffectState(s.valence, s.arousal, s.warmth, s.playfulness, s.mood_label)

    def current_dict(self) -> dict[str, object]:
        with self._lock:
            p = self._host.persona
            v = self._host.vocal
            return self._state.to_dict(
                base_arousal=p.base_arousal,
                base_warmth=p.base_warmth,
                timbre_en=v.timbre_en,
                tone_anchors=v.tone_anchors,
            )

    def voice_tone_en(self) -> str:
        with self._lock:
            p = self._host.persona
            v = self._host.vocal
            return self._state.voice_tone_en(
                base_arousal=p.base_arousal,
                base_warmth=p.base_warmth,
                timbre_en=v.timbre_en,
                tone_anchors=v.tone_anchors,
            )

    def step(self, state: BroadcastState | str, *, intent: str = "") -> AffectState:
        """Apply bounded mean-reverting perturbation when a window is committed to air."""
        st_val = state.value if isinstance(state, BroadcastState) else str(state)
        # (dv, da, dw, dp, step_alpha)
        deltas: dict[str, tuple[float, float, float, float, float]] = {
            BroadcastState.GIFT_THANK.value: (+0.14, +0.16, +0.12, +0.10, 0.45),
            BroadcastState.DANMAKU_REPLY.value: (+0.07, +0.10, +0.05, +0.08, 0.35),
            BroadcastState.WELCOME_JOIN.value: (+0.06, +0.06, +0.08, +0.04, 0.28),
            BroadcastState.SOLO_TALK.value: (+0.04, +0.06, +0.03, +0.06, 0.25),
            BroadcastState.VIBE_QUIET.value: (+0.02, -0.10, +0.06, -0.08, 0.30),
            BroadcastState.PRESENCE_IDLE.value: (0.00, -0.06, +0.01, -0.05, 0.22),
        }
        dv, da, dw, dp, alpha = deltas.get(st_val, (0.0, 0.0, 0.0, 0.0, 0.20))
        if intent == "action_request":
            da += 0.08
            dp += 0.10
        elif intent == "emotional_share":
            dw += 0.10
            da -= 0.04
            dp -= 0.08
        elif intent == "tease":
            dp += 0.10
            dv += 0.05

        with self._lock:
            p = self._host.persona
            s = self._state
            bv, ba_off, bw, bp = self._slider_bias
            self._history.append(AffectState(s.valence, s.arousal, s.warmth, s.playfulness, s.mood_label))
            tv = _clamp01(p.base_valence + dv + bv)
            ta = _clamp01(p.base_arousal + da + ba_off)
            tw = _clamp01(p.base_warmth + dw + bw)
            tp = _clamp01(p.base_playfulness + dp + bp)
            # Gentle pull toward biased baseline (natural decay back toward baseline + active sliders!)
            s.valence = _clamp01(s.valence + alpha * (tv - s.valence))
            s.arousal = _clamp01(s.arousal + alpha * (ta - s.arousal))
            s.warmth = _clamp01(s.warmth + alpha * (tw - s.warmth))
            s.playfulness = _clamp01(s.playfulness + alpha * (tp - s.playfulness))
            s.mood_label = self._classify(s, self._host, slider_label=self._slider_label)
            return AffectState(s.valence, s.arousal, s.warmth, s.playfulness, s.mood_label)

    def rollback_last(self) -> None:
        with self._lock:
            if self._history:
                self._state = self._history.pop()
