"""Transactional 4-tier memory schemas (`rh_infinite/agent/schema/memory.py`)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CommittedRecord:
    """Single immutable record that has TRULY aired or been received in the live room."""

    seq: int
    t_s: float
    speaker: str       # "host" | "viewer" | "gift" | "quiet" | "join"
    text: str
    user_id: str = ""
    nickname: str = ""
    topic: str = ""
    window_id: int = -1
    action: str = ""


@dataclass
class EpisodeRecord:
    """Mid-term consolidated show segment (prevents 1-3h anecdote repetition & enables callbacks)."""

    episode_id: int
    topic: str
    gist: str
    anecdotes: list[str] = field(default_factory=list)
    entities: set[str] = field(default_factory=set)
    t_start: float = 0.0
    t_end: float = 0.0
    beats: int = 1
    status: str = "active"  # "active" | "completed" | "paused"


@dataclass
class ViewerProfile:
    """Per-viewer relationship & preference profile keyed by `user_id` (1-to-Many audience!)."""

    user_id: str
    nickname: str
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    message_count: int = 0
    gift_count: int = 0
    gift_history: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    recent_messages: list[str] = field(default_factory=list)
    is_returning_fan: bool = False

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "nickname": self.nickname,
            "first_seen_s": self.first_seen_s,
            "last_seen_s": self.last_seen_s,
            "message_count": self.message_count,
            "gift_count": self.gift_count,
            "gift_history": self.gift_history[-12:],
            "facts": self.facts[-8:],
            "recent_messages": self.recent_messages[-6:],
            "is_returning_fan": self.is_returning_fan,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ViewerProfile:
        return cls(
            user_id=str(d.get("user_id", "viewer_anon")),
            nickname=str(d.get("nickname", "观众")),
            first_seen_s=float(d.get("first_seen_s", 0.0)),
            last_seen_s=float(d.get("last_seen_s", 0.0)),
            message_count=int(d.get("message_count", 0)),
            gift_count=int(d.get("gift_count", 0)),
            gift_history=list(d.get("gift_history", [])),
            facts=list(d.get("facts", [])),
            recent_messages=list(d.get("recent_messages", [])),
            is_returning_fan=bool(d.get("is_returning_fan", False)),
        )


@dataclass
class RoomState:
    """Real-time broadcast room state shared by ShowDirector & ContextAssembler."""

    now_s: float = 0.0
    aired_windows: int = 0
    last_viewer_event_s: float = -999.0
    last_hook_s: float = -999.0
    consecutive_speech_windows: int = 0
    consecutive_quiet_windows: int = 0
    active_viewer_id: str = ""
    active_viewer_nickname: str = ""
    active_viewer_topic: str = ""
    viewer_focus_left: int = 0
    unanswered_hook: bool = False
    current_thought: str = ""

    @property
    def danmaku_silent_s(self) -> float:
        if self.last_viewer_event_s < 0:
            return self.now_s
        return max(0.0, self.now_s - self.last_viewer_event_s)
