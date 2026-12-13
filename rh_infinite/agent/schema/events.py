"""Strongly typed multi-source livestream perception events (`rh_infinite/agent/schema/events.py`)."""

from __future__ import annotations

import enum
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Union


class EventPriority(enum.IntEnum):
    CRITICAL = 0  # High-tier gifts / explicit urgent stage commands
    HIGH = 1      # Viewer danmaku / small gifts / live voice input
    NORMAL = 2    # Returning fan join / casual reaction
    LOW = 3       # New viewer join / ambient tick / engine feedback


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class DanmakuEvent:
    """Public-chat danmaku message sent by a viewer on screen."""

    text: str
    user_id: str = "viewer_anon"
    nickname: str = "观众"
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: _new_id("dm"))
    priority: EventPriority = EventPriority.HIGH
    raw_channel: str = "web_chat"


@dataclass(frozen=True)
class GiftEvent:
    """Virtual gift / tip sent by a viewer during the livestream."""

    gift_name: str
    count: int = 1
    note: str = ""
    value_tier: str = "normal"  # "small" | "normal" | "high"
    user_id: str = "viewer_anon"
    nickname: str = "观众"
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: _new_id("gift"))
    priority: EventPriority = EventPriority.CRITICAL


@dataclass(frozen=True)
class ViewerJoinEvent:
    """Viewer entering the livestream room."""

    user_id: str
    nickname: str
    is_returning_fan: bool = False
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: _new_id("join"))
    priority: EventPriority = EventPriority.LOW


@dataclass(frozen=True)
class StageCmdEvent:
    """Explicit audience/director stage instruction (quiet breather, topic request, mood nudge)."""

    kind: str  # "quiet" | "topic" | "mood"
    text: str = ""
    user_id: str = "viewer_anon"
    nickname: str = "观众"
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: _new_id("cmd"))
    priority: EventPriority = EventPriority.HIGH


@dataclass(frozen=True)
class VoiceInputEvent:
    """Future-ready streaming voice / ASR viewer co-host input."""

    transcript: str
    user_id: str = "viewer_voice"
    nickname: str = "连麦观众"
    is_final: bool = True
    prosody_hint: str = ""
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: _new_id("asr"))
    priority: EventPriority = EventPriority.CRITICAL


@dataclass(frozen=True)
class EngineFeedbackEvent:
    """Closed-loop proprioception sent back by the H3 render engine after a window renders."""

    window_id: int
    aired_text: str
    audio_rms: float
    seam_score: float
    rtf: float
    actual_tail_s: float
    ts: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: _new_id("fb"))
    priority: EventPriority = EventPriority.LOW


InputEvent = Union[
    DanmakuEvent,
    GiftEvent,
    ViewerJoinEvent,
    StageCmdEvent,
    VoiceInputEvent,
    EngineFeedbackEvent,
]


@dataclass(frozen=True)
class PerceivedBundle:
    """Coalesced & prioritized attention bundle emitted by `BroadcastArbiter`."""

    bundle_kind: str  # "gift" | "danmaku" | "multi_danmaku" | "quiet" | "join" | "voice"
    intent: str       # "gift_celebrate" | "direct_question" | "emotional_share" | "tease" | "casual_chat" | "silence_request" | "welcome"
    primary: InputEvent
    secondary: tuple[InputEvent, ...] = ()
    epoch: int = 0
    created_ts: float = field(default_factory=time.time)

    def all_events(self) -> list[InputEvent]:
        return [self.primary, *self.secondary]

    def primary_user(self) -> tuple[str, str]:
        ev = self.primary
        uid = getattr(ev, "user_id", "viewer_anon")
        nick = getattr(ev, "nickname", "观众")
        return str(uid), str(nick)

    def summary(self, lang: str = "zh") -> str:
        """Language-aware human-readable summary for logs, memory, prompts, and Web HUD."""
        if str(lang).strip().lower() == "en":
            ev = self.primary
            if isinstance(ev, GiftEvent):
                cnt_s = f"x{ev.count} " if ev.count > 1 else ""
                extra = f' (note: "{ev.note}")' if ev.note else ""
                return f'@{ev.nickname} sent {cnt_s}"{ev.gift_name}"{extra}'
            if isinstance(ev, DanmakuEvent):
                if self.secondary:
                    others = "; ".join(
                        f"@{getattr(x, 'nickname', 'Viewer')}: {getattr(x, 'text', '')}"
                        for x in self.secondary
                        if isinstance(x, DanmakuEvent)
                    )
                    return f"@{ev.nickname}: {ev.text}" + (f" | also in chat: {others}" if others else "")
                return f"@{ev.nickname}: {ev.text}"
            if isinstance(ev, StageCmdEvent):
                return f"@{ev.nickname} [{ev.kind}]: {ev.text}"
            if isinstance(ev, ViewerJoinEvent):
                return f"@{ev.nickname} joined the stream"
            if isinstance(ev, VoiceInputEvent):
                return f"Voice @{ev.nickname}: {ev.transcript}"
            return str(ev)
        return self.summary_zh()

    def summary_zh(self) -> str:
        """Human-readable Chinese summary for logs, memory, and Web HUD."""
        ev = self.primary
        if isinstance(ev, GiftEvent):
            cnt_s = f"×{ev.count}" if ev.count > 1 else ""
            extra = f"（附言：{ev.note}）" if ev.note else ""
            return f"@{ev.nickname} 送出「{ev.gift_name}{cnt_s}」{extra}"
        if isinstance(ev, DanmakuEvent):
            if self.secondary:
                others = "；".join(
                    f"@{getattr(x, 'nickname', '观众')}: {getattr(x, 'text', '')}"
                    for x in self.secondary
                    if isinstance(x, DanmakuEvent)
                )
                return f"@{ev.nickname}: {ev.text}" + (f" ｜ 另附公屏：{others}" if others else "")
            return f"@{ev.nickname}: {ev.text}"
        if isinstance(ev, StageCmdEvent):
            return f"@{ev.nickname} [{ev.kind}]: {ev.text}"
        if isinstance(ev, ViewerJoinEvent):
            return f"@{ev.nickname} 进入了直播间"
        if isinstance(ev, VoiceInputEvent):
            return f"连麦 @{ev.nickname}: {ev.transcript}"
        return str(ev)

    def to_legacy_dict(self, lang: str = "zh") -> dict[str, Any]:
        """Backward-compatible event dict for `live_log.jsonl` & Web UI feed."""
        ev = self.primary
        uid, nick = self.primary_user()
        is_en = str(lang).strip().lower() == "en"
        if isinstance(ev, GiftEvent):
            return {
                "type": "gift",
                "user_id": uid,
                "nickname": nick,
                "gift_name": ev.gift_name,
                "count": ev.count,
                "text": self.summary(lang),
                "ts": ev.ts,
            }
        if isinstance(ev, StageCmdEvent) and ev.kind == "quiet":
            return {
                "type": "silent",
                "user_id": uid,
                "nickname": nick,
                "text": ev.text or ("Quiet pause" if is_en else "安静陪播片刻"),
                "ts": ev.ts,
            }
        return {
            "type": "chat",
            "user_id": uid,
            "nickname": nick,
            "text": self.summary(lang),
            "ts": ev.ts,
        }
