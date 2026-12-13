"""Continuous 4D Affect & Tone Engine with inertia damping (`rh_infinite/agent/cognition/affect.py`)."""

from __future__ import annotations

import threading

from ..schema.events import PerceivedBundle
from ..schema.host import HostPersonaSpec
from ..schema.plan import AffectState, BroadcastState


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _lerp(cur: float, tgt: float, alpha: float) -> float:
    return _clamp01((1.0 - alpha) * cur + alpha * tgt)


class AffectModel:
    """Maintains smooth inertia-damped host affect & speaking tone across turns."""

    def __init__(self, persona: HostPersonaSpec) -> None:
        self._base = AffectState(
            valence=persona.base_valence,
            arousal=persona.base_arousal,
            warmth=persona.base_warmth,
            playfulness=persona.base_playfulness,
            mood_label="calm_warm",
        )
        self._cur = AffectState(
            valence=persona.base_valence,
            arousal=persona.base_arousal,
            warmth=persona.base_warmth,
            playfulness=persona.base_playfulness,
            mood_label="calm_warm",
        )
        self._lock = threading.Lock()

    def current(self) -> AffectState:
        with self._lock:
            return AffectState(
                valence=self._cur.valence,
                arousal=self._cur.arousal,
                warmth=self._cur.warmth,
                playfulness=self._cur.playfulness,
                mood_label=self._cur.mood_label,
            )

    def _label_for(self, s: AffectState) -> str:
        if s.arousal <= 0.42:
            return "reflective"
        if s.playfulness >= 0.78 and s.valence >= 0.72:
            return "playful"
        if s.arousal >= 0.72 and s.valence >= 0.78:
            return "amused"
        if s.arousal >= 0.64:
            return "curious"
        return "calm_warm"

    def step(self, state: BroadcastState, bundle: PerceivedBundle | None = None) -> AffectState:
        """Smoothly advance affect toward the target implied by the current broadcast state & viewer event."""
        with self._lock:
            t_v, t_a, t_w, t_p = self._base.valence, self._base.arousal, self._base.warmth, self._base.playfulness
            alpha = 0.28

            if state == BroadcastState.GIFT_THANK:
                t_v, t_a, t_w, t_p, alpha = 0.96, 0.84, 0.96, 0.78, 0.70
            elif state in (BroadcastState.VIBE_QUIET, BroadcastState.PRESENCE_IDLE):
                t_v, t_a, t_w, t_p, alpha = 0.78, 0.36, 0.86, 0.48, 0.50
            elif state == BroadcastState.DANMAKU_REPLY and bundle is not None:
                if bundle.intent == "emotional_share":
                    t_v, t_a, t_w, t_p, alpha = 0.68, 0.56, 0.95, 0.45, 0.55
                elif bundle.intent == "tease":
                    t_v, t_a, t_w, t_p, alpha = 0.88, 0.76, 0.82, 0.90, 0.60
                elif bundle.intent == "direct_question":
                    t_v, t_a, t_w, t_p, alpha = 0.82, 0.70, 0.86, 0.72, 0.55
                else:
                    t_v, t_a, t_w, t_p, alpha = 0.82, 0.68, 0.86, 0.74, 0.50
            elif state == BroadcastState.DANMAKU_FOLLOWUP:
                t_v, t_a, t_w, t_p, alpha = 0.80, 0.65, 0.85, 0.74, 0.35
            elif state == BroadcastState.STREAM_OPENING:
                t_v, t_a, t_w, t_p, alpha = 0.86, 0.68, 0.88, 0.72, 0.50
            elif state == BroadcastState.SOLO_HOOK_PIVOT:
                t_v, t_a, t_w, t_p, alpha = self._base.valence + 0.04, self._base.arousal + 0.05, self._base.warmth, self._base.playfulness + 0.04, 0.30

            self._cur.valence = _lerp(self._cur.valence, t_v, alpha)
            self._cur.arousal = _lerp(self._cur.arousal, t_a, alpha)
            self._cur.warmth = _lerp(self._cur.warmth, t_w, alpha)
            self._cur.playfulness = _lerp(self._cur.playfulness, t_p, alpha)
            self._cur.mood_label = self._label_for(self._cur)
            return AffectState(
                valence=self._cur.valence,
                arousal=self._cur.arousal,
                warmth=self._cur.warmth,
                playfulness=self._cur.playfulness,
                mood_label=self._cur.mood_label,
            )
