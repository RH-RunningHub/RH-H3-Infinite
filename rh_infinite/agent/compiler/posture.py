"""Cross-window `VisualPostureTracker` & Closed Low-Velocity Micro-Expression Vocabulary.

Eliminates free-form LLM English pose jumps (`shaking head`, `glances down`, `mimicking`, `touching`)
by deterministically mapping discrete semantic `VisualExprState` labels into certified, front-facing,
centered static-shot micro-expressions, including smooth speech->idle Afterglow and 4-state Living Presence.
"""

from __future__ import annotations

from ..schema.plan import VisualExprState, VisualPostureState

# Certified front-facing, centered, low-velocity speaking micro-expressions (ZERO head-turn/hand-near-face!)
SAFE_ONSET_CUES: dict[str, tuple[str, ...]] = {
    VisualExprState.WARM_CHAT.value: (
        "her eyes soften warmly with an easy smile",
        "she wears a relaxed friendly smile while looking straight forward",
    ),
    VisualExprState.BRIGHT_SMILE.value: (
        "her eyes brighten happily with a warm sunlit smile",
        "a cheerful bright smile lights up her eyes",
    ),
    VisualExprState.AMUSED_CHUCKLE.value: (
        "her eyes crinkle lightly with an amused grin",
        "a playful amused smile curves her lips warmly",
    ),
    VisualExprState.CURIOUS_LISTEN.value: (
        "her eyebrows lift lightly with bright curious eyes",
        "her gaze looks forward with warm attentive curiosity",
    ),
    VisualExprState.SOFT_EMPATHY.value: (
        "her eyes soften with genuine warmth and a gentle smile",
        "she gives a tiny sympathetic nod with a warm reassuring smile",
    ),
    VisualExprState.GRATEFUL_BEAM.value: (
        "her eyes light up happily with a radiant grateful smile",
        "her eyes crinkle with genuine delight and a bright warm smile",
    ),
}

SAFE_MID_CUES: dict[str, str] = {
    VisualExprState.WARM_CHAT.value: "keeping an easy warm smile and steady gaze forward",
    VisualExprState.BRIGHT_SMILE.value: "with bright warm eyes and a relaxed cheerful smile",
    VisualExprState.AMUSED_CHUCKLE.value: "with amused crinkles at the corners of her eyes",
    VisualExprState.CURIOUS_LISTEN.value: "with attentive bright eyes and a subtle relaxed nod",
    VisualExprState.SOFT_EMPATHY.value: "with gentle warm eyes and a calm supportive expression",
    VisualExprState.GRATEFUL_BEAM.value: "with a radiant warm smile and bright appreciative eyes",
}

# Smooth emotional afterglow right after finishing speech -> entering PRESENCE_IDLE
AFTERGLOW_CUES: tuple[str, ...] = (
    "letting her warm lingering smile ease gently as she breathes softly and listens calmly",
    "keeping a soft amused afterglow in her eyes while her lips rest gently closed",
)

# 4-state gentle Living Presence micro-cycle for calm empty livestreaming (never stiff or static!)
LIVING_PRESENCE_CUES: tuple[str, ...] = (
    "blinking naturally with a calm warm smile as gentle breeze lifts loose strands of her hair",
    "breathing easily with bright relaxed eyes and a soft contented smile looking straight forward",
    "giving a tiny relaxed nod while enjoying the coastal breeze with her lips softly closed",
    "resting in an easy sunlit smile with calm attentive eyes looking gently forward",
)


class VisualPostureTracker:
    """Tracks continuous facial expression & posture momentum across adjacent H3 windows."""

    def __init__(self) -> None:
        self.state = VisualPostureState()
        self._step = 0
        self._presence_i = 0
        self._afterglow_i = 0
        self.prev_was_speech = False

    def resolve_speech_cues(
        self,
        expr_state: str,
        *,
        resumes: bool,
    ) -> tuple[str, str]:
        """Return certified `(onset_cue, mid_cue)` from the closed low-velocity vocabulary."""
        key = expr_state if expr_state in SAFE_ONSET_CUES else VisualExprState.WARM_CHAT.value
        pool = SAFE_ONSET_CUES[key]
        onset = pool[self._step % len(pool)]
        mid = SAFE_MID_CUES[key]
        if resumes:
            mid = "maintaining the same steady warm expression smoothly"
        self._step += 1
        return onset, mid

    def resolve_presence_cue(self, *, force_afterglow: bool = False) -> tuple[str, bool]:
        """Return `(presence_cue, used_afterglow)` for a silent `PRESENCE_IDLE` window."""
        if force_afterglow or self.prev_was_speech:
            cue = AFTERGLOW_CUES[self._afterglow_i % len(AFTERGLOW_CUES)]
            self._afterglow_i += 1
            return cue, True
        cue = LIVING_PRESENCE_CUES[self._presence_i % len(LIVING_PRESENCE_CUES)]
        self._presence_i += 1
        return cue, False

    def commit(self, resolved_cue: str, *, is_speech: bool, continues: bool) -> None:
        self.prev_was_speech = is_speech
        self.state.prev_was_laugh = False
        self.state.ended_mid_speech = continues if is_speech else False
        self.state.last_visual_cue = resolved_cue
