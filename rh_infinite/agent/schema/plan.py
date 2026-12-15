"""Cognitive, timeline, posture, rendering, and trace schemas (`rh_infinite/agent/schema/plan.py`)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

from .events import PerceivedBundle


class BroadcastMode(str, enum.Enum):
    PASSIVE = "passive"      # Empty living presence when idle; organic unbounded reaction on interaction
    PROACTIVE = "proactive"  # Continuous autonomous broadcast (preserved & upgraded)


class VisualExprState(str, enum.Enum):
    """Closed low-velocity front-facing micro-expression states (prevents close-up pose-jump cuts!)."""

    WARM_CHAT = "warm_chat"
    BRIGHT_SMILE = "bright_smile"
    AMUSED_CHUCKLE = "amused_chuckle"
    CURIOUS_LISTEN = "curious_listen"
    SOFT_EMPATHY = "soft_empathy"
    GRATEFUL_BEAM = "grateful_beam"
    AFTERGLOW = "afterglow"
    CALM_PRESENCE = "calm_presence"


class BroadcastState(str, enum.Enum):
    STREAM_OPENING = "stream_opening"
    SOLO_TALK = "solo_talk"
    SOLO_DEEPEN = "solo_deepen"
    SOLO_HOOK_PIVOT = "solo_hook_pivot"
    DANMAKU_REPLY = "danmaku_reply"
    DANMAKU_FOLLOWUP = "danmaku_followup"
    GIFT_THANK = "gift_thank"
    VIBE_QUIET = "vibe_quiet"
    PRESENCE_IDLE = "presence_idle"


@dataclass
class AffectState:
    """Continuous 4D affect vector with inertia damping (drives both Chinese tone and H3 English voice_tone)."""

    valence: float = 0.75      # 0=gloomy .. 1=bright/happy
    arousal: float = 0.58      # 0=calm/sleepy .. 1=excited/energetic
    warmth: float = 0.80       # 0=cool/dry .. 1=warm/affectionate
    playfulness: float = 0.72  # 0=serious .. 1=teasing/humorous
    mood_label: str = "calm_warm"

    def voice_tone_en(self) -> str:
        if self.arousal >= 0.72 and self.valence >= 0.78:
            return "bright, delighted, and warmly energetic"
        if self.playfulness >= 0.75 and self.valence >= 0.68:
            return "playful, cheerful, and lively"
        if self.arousal >= 0.65:
            return "curious, engaged, and upbeat"
        if self.arousal <= 0.42:
            return "gentle, candid, and unhurried"
        return "warm, relaxed, and conversational"

    def pause_scale(self) -> float:
        # Higher energy slightly tightens pauses; calmer mood slightly breathes longer
        return round(max(0.82, min(1.22, 1.15 - 0.42 * self.arousal)), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "warmth": round(self.warmth, 3),
            "playfulness": round(self.playfulness, 3),
            "mood_label": self.mood_label,
            "voice_tone_en": self.voice_tone_en(),
        }


@dataclass(frozen=True)
class TurnDirective:
    """Deterministic director plan telling `HostRealizer` WHAT to achieve this turn."""

    state: BroadcastState
    goal_zh: str
    target_affect: AffectState
    bundle: PerceivedBundle | None = None
    require_nickname_echo: bool = False
    require_direct_answer: bool = False
    require_vivid_reaction: bool = False
    force_quiet: bool = False
    must_not_be_quiet: bool = False
    ask_hook_question: bool = False
    pivot_options: tuple[tuple[str, str], ...] = ()
    avoid_words: tuple[str, ...] = ()
    avoid_topics: tuple[str, ...] = ()
    recommended_rhythm: str = "flow"  # "flow" | "beat" | "expectant" | "quiet"


@dataclass
class UtteranceDraft:
    """Structured realization produced by `HostRealizer` and verified by `CritiqueGate`."""

    thought: str
    topic: str
    mood: str
    speech: str
    rhythm: str  # "flow" | "beat" | "expectant" | "quiet"
    expr_state: str = VisualExprState.WARM_CHAT.value
    visual_intent_en: str = ""
    anecdote_tag: str = ""
    viewer_fact_zh: str = ""
    llm_s: float = 0.0
    retries: int = 0
    critique_notes: list[str] = field(default_factory=list)


class Boundary(enum.IntEnum):
    MINOR = 0     # prosodic split inside a comma-free clause (avoid cutting here!)
    PHRASE = 1    # comma ，、
    CLAUSE = 2    # semicolon / colon / ellipsis ；：…
    SENTENCE = 3  # full stop / exclamation 。！
    QUESTION = 4  # question ？
    THOUGHT = 5   # intentional beat / expectant pause at end of turn
    TOPIC = 6     # fresh topic pivot

    @property
    def inside_sentence(self) -> bool:
        return self in (Boundary.MINOR, Boundary.PHRASE, Boundary.CLAUSE)


@dataclass
class TimelineUnit:
    """One atomic unit on the window-agnostic continuous speech/pause timeline."""

    kind: str  # "speak" | "quiet"
    turn_id: int
    sentence_id: int
    epoch: int = 0
    text: str = ""
    chars: int = 0
    dur: float = 0.0
    after: Boundary = Boundary.PHRASE
    gap: float = 0.25
    is_turn_start: bool = False
    is_new_arc: bool = False
    broadcast_state: str = BroadcastState.SOLO_TALK.value
    mood: str = "calm_warm"
    expr_state: str = VisualExprState.WARM_CHAT.value
    voice_tone_en: str = "warm, relaxed, and conversational"
    visual_intent_en: str = ""
    thought: str = ""
    topic: str = ""
    anecdote_tag: str = ""
    bundle: PerceivedBundle | None = None
    llm_s: float = 0.0
    quiet_why: str = ""


@dataclass
class CarryState:
    """Exact acoustic state carried across the 4.25s physical window seam."""

    silence_s: float = 0.0
    target_gap_s: float = 0.0
    after: Boundary | None = None
    prev_continued: bool = False


@dataclass
class EmbodimentState:
    """Continuous physical body/gaze/expression state persisted across adjacent broadcast windows."""

    posture_en: str = "facing forward upright with relaxed shoulders"
    gaze_en: str = "ahead"
    facial_tone: str = "relaxed closed-lip smile"
    recent_actions: list[str] = field(default_factory=list)
    recent_themes: list[str] = field(default_factory=list)


@dataclass
class PresenceBeat:
    """One 4.25s silent-presence storyboard beat inside a coherent multi-window `PresenceArc`."""

    action_en: str
    summary_en: str
    start_posture_en: str
    end_posture_en: str
    thought: str
    arc_theme: str = ""
    expr_state: str = VisualExprState.CALM_PRESENCE.value
    mood: str = "calm_warm"
    epoch: int = 0
    llm_s: float = 0.0


@dataclass
class PackedWindow:
    """One 4.25s window committed AT AIR TIME from the continuous timeline buffer."""

    audio_mode: str  # "on_screen_speech" | "silent_or_foley"
    say: str
    chars: int
    pred_speech_s: float
    lead_s: float
    tail_s: float
    resumes: bool
    continues: bool
    crosses_turns: bool
    broadcast_state: str
    mood: str
    voice_tone_en: str
    visual_intent_en: str
    lead_why: str
    tail_why: str
    thought: str
    topic: str
    expr_state: str = VisualExprState.WARM_CHAT.value
    prev_closed_lip: bool = True
    is_first_window: bool = False
    afterglow: bool = False
    anecdote_tag: str = ""
    bundle: PerceivedBundle | None = None
    llm_s: float = 0.0
    consumed_units: int = 0
    start_posture_en: str = ""
    end_posture_en: str = ""
    presence_summary_en: str = ""


@dataclass
class VisualPostureState:
    """Continuous cross-window visual posture & facial expression momentum tracker."""

    prev_was_laugh: bool = False
    last_visual_cue: str = ""
    ended_mid_speech: bool = False
    smile_level: float = 0.6
    end_posture_en: str = ""


@dataclass
class RenderPlan:
    """Compiled H3 Ref2VA window instruction + metadata handed to the 8-GPU engine."""

    window_id: int
    audio_mode: str
    uses_audio_ref: bool
    spoken_line: str
    chars: int
    pred_speech_s: float
    lead_s: float
    tail_s: float
    is_cutoff: bool
    resumes: bool
    crosses_turns: bool
    short_tail: bool
    broadcast_state: str
    route_tag: str
    chapter: str
    topic_note: str
    thought: str
    body_en: str
    prompt: str
    prompt_state: str = "SOFT_ONSET"
    broadcast_mode: str = BroadcastMode.PASSIVE.value
    event: dict[str, Any] | None = None
    llm_s: float = 0.0
    arc_beats: int = 0
    affect: dict[str, Any] = field(default_factory=dict)
    dynamic: bool = True

    def to_engine_dict(self) -> dict[str, Any]:
        return {
            "audio_mode": self.audio_mode,
            "uses_audio_ref": self.uses_audio_ref,
            "spoken_line": self.spoken_line,
            "chars": self.chars,
            "pred_speech_s": self.pred_speech_s,
            "lead_s": self.lead_s,
            "tail_s": self.tail_s,
            "is_cutoff": self.is_cutoff,
            "resumes": self.resumes,
            "crosses_turns": self.crosses_turns,
            "short_tail": self.short_tail,
            "broadcast_state": self.broadcast_state,
            "broadcast_mode": self.broadcast_mode,
            "prompt_state": self.prompt_state,
            "arc_beats": self.arc_beats,
            "body_en": self.body_en,
            "prompt": self.prompt,
            "route_tag": self.route_tag,
            "chapter": self.chapter,
            "topic_note": self.topic_note,
            "thought": self.thought,
            "event": self.event,
            "llm_s": self.llm_s,
            "affect": self.affect,
            "dynamic": self.dynamic,
        }


@dataclass
class AgentTrace:
    """Full end-to-end observability trace for a single aired window (`agent_trace.jsonl`)."""

    window_id: int
    ts: float
    host_id: str
    broadcast_state: str
    route_tag: str
    bundle_summary: str
    room_silent_s: float
    affect: dict[str, Any]
    chapter: str
    thought: str
    spoken_line: str
    chars: int
    lead_s: float
    tail_s: float
    is_cutoff: bool
    resumes: bool
    body_en: str
    llm_s: float
    prompt_preview: str
    prompt_state: str = "SOFT_ONSET"
    broadcast_mode: str = BroadcastMode.PASSIVE.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "ts": round(self.ts, 3),
            "host_id": self.host_id,
            "broadcast_mode": self.broadcast_mode,
            "broadcast_state": self.broadcast_state,
            "prompt_state": self.prompt_state,
            "route_tag": self.route_tag,
            "bundle_summary": self.bundle_summary,
            "room_silent_s": round(self.room_silent_s, 1),
            "affect": self.affect,
            "chapter": self.chapter,
            "thought": self.thought,
            "spoken_line": self.spoken_line,
            "chars": self.chars,
            "lead_s": self.lead_s,
            "tail_s": self.tail_s,
            "is_cutoff": self.is_cutoff,
            "resumes": self.resumes,
            "body_en": self.body_en,
            "llm_s": self.llm_s,
            "prompt_preview": self.prompt_preview,
        }
