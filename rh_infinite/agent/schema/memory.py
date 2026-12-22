"""Lightweight Transactional Memory Schema (`rh_infinite/agent/schema/memory.py`).

Clean, bounded L1/L2/L3 dataclasses (zero write-only dead fields, language-aware defaults).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EpisodeRecord:
    """Compact topic episode record for L2 conversational continuity."""

    episode_id: int
    topic: str
    kind: str = "chat"              # "chat" | "gift" | "idle_talk" | "welcome"
    start_s: float = 0.0
    end_s: float = 0.0
    beats: int = 0
    gist: str = ""
    closed: bool = False


@dataclass
class ViewerProfile:
    """Bounded per-viewer L3 memory feeding compact `[ViewerCtx]` into WindowBrain."""

    user_id: str
    nickname: str
    visits: int = 1
    first_seen_ts: float = field(default_factory=time.time)
    last_seen_ts: float = field(default_factory=time.time)
    total_messages: int = 0
    total_gifts: int = 0
    gift_history: list[str] = field(default_factory=list)
    recent_messages: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)

    @property
    def is_returning_fan(self) -> bool:
        return self.visits >= 2 or self.total_messages >= 2 or self.total_gifts >= 1

    def compact_ctx_tag(self, *, is_en: bool = False) -> str:
        """Compact 1-line viewer hint injected ONLY when genuinely informative (zero noise)."""
        bits: list[str] = []
        if self.total_gifts >= 1 and self.gift_history:
            last_g = self.gift_history[-1]
            bits.append(f"gifted {last_g} ({self.total_gifts}x)" if is_en else f"送过{last_g}({self.total_gifts}次)")
        elif self.total_messages >= 3:
            bits.append(f"regular({self.total_messages} msgs)" if is_en else f"老粉(互动{self.total_messages}次)")
        if self.facts:
            bits.append(self.facts[-1][:28])
        if not bits:
            return ""
        return (" | ".join(bits)) if is_en else ("·".join(bits))

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "nickname": self.nickname,
            "visits": self.visits,
            "first_seen_ts": self.first_seen_ts,
            "last_seen_ts": self.last_seen_ts,
            "total_messages": self.total_messages,
            "total_gifts": self.total_gifts,
            "gift_history": self.gift_history[-8:],
            "recent_messages": self.recent_messages[-6:],
            "facts": self.facts[-6:],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, default_nick: str = "Viewer") -> "ViewerProfile":
        return cls(
            user_id=str(d.get("user_id", "anon")),
            nickname=str(d.get("nickname", "") or default_nick),
            visits=int(d.get("visits", 1)),
            first_seen_ts=float(d.get("first_seen_ts", time.time())),
            last_seen_ts=float(d.get("last_seen_ts", time.time())),
            total_messages=int(d.get("total_messages", 0)),
            total_gifts=int(d.get("total_gifts", 0)),
            gift_history=[str(x) for x in d.get("gift_history", [])][-8:],
            recent_messages=[str(x) for x in d.get("recent_messages", [])][-6:],
            facts=[str(x) for x in d.get("facts", [])][-6:],
        )


@dataclass
class RoomState:
    """Current broadcast room telemetry state (updated strictly on window commit)."""

    stream_elapsed_s: float = 0.0
    danmaku_silent_s: float = 0.0
    last_audience_event_s: float = -1e9
    total_windows: int = 0
    consecutive_speech_windows: int = 0
    current_thought: str = ""
    active_topic: str = ""
