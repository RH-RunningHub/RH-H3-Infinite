"""Typed Audience, Stage-Command & Engine-Feedback Events (`rh_infinite/agent/schema/events.py`).

Fixes:
  - Clean `VoiceInputEvent` (no phantom `duration_s` crash).
  - Language-aware fallback nicknames (never leaks Chinese `"观众"` into English hosts).
  - Removed dead `created_ts` and `to_legacy_dict()`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Union


class EventPriority(IntEnum):
    BACKGROUND = 10   # Routine joins, low-signal chatter
    NORMAL = 20       # Regular danmaku
    HIGH = 30         # Substantive question, stunt request, returning fan, small gift
    CRITICAL = 40     # High-value/super gift, voice call-in, stage command


@dataclass(frozen=True)
class DanmakuEvent:
    text: str
    user_id: str = "anon"
    nickname: str = ""
    ts: float = field(default_factory=time.time)
    event_id: str = ""
    priority: EventPriority = EventPriority.NORMAL
    is_returning_fan: bool = False


@dataclass(frozen=True)
class GiftEvent:
    gift_name: str
    count: int = 1
    note: str = ""
    user_id: str = "anon"
    nickname: str = ""
    value_tier: str = "small"   # "small" | "high" | "super"
    ts: float = field(default_factory=time.time)
    event_id: str = ""
    priority: EventPriority = EventPriority.HIGH


@dataclass(frozen=True)
class ViewerJoinEvent:
    user_id: str = "anon"
    nickname: str = ""
    ts: float = field(default_factory=time.time)
    event_id: str = ""
    priority: EventPriority = EventPriority.BACKGROUND
    is_returning_fan: bool = False


@dataclass(frozen=True)
class StageCmdEvent:
    kind: str                   # "quiet" | "topic" | "mood" | "mode" | "action" | "sing" | "stop_sing"
    text: str = ""
    user_id: str = "director"
    nickname: str = ""
    ts: float = field(default_factory=time.time)
    event_id: str = ""
    priority: EventPriority = EventPriority.CRITICAL
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceInputEvent:
    transcript: str
    user_id: str = "caller"
    nickname: str = ""
    is_final: bool = True
    prosody_hint: str = ""
    ts: float = field(default_factory=time.time)
    event_id: str = ""
    priority: EventPriority = EventPriority.CRITICAL


@dataclass(frozen=True)
class EngineFeedbackEvent:
    """Closed-loop proprioception from H3/Realita live driver (consumed by adaptive pacing & telemetry)."""

    window_id: int
    aired_text: str = ""
    audio_rms: float = 0.0
    seam_score: float = 0.0
    rtf: float = 0.0
    actual_tail_s: float = 0.0
    window_s: float = 0.0
    ts: float = field(default_factory=time.time)


AudienceEvent = Union[DanmakuEvent, GiftEvent, ViewerJoinEvent, StageCmdEvent, VoiceInputEvent]


def default_viewer_label(language: str) -> str:
    return "Viewer" if language == "en" else "观众"


def default_caller_label(language: str) -> str:
    return "Caller" if language == "en" else "连麦观众"


@dataclass
class PerceivedBundle:
    """Coalesced multi-channel audience bundle emitted by `BroadcastArbiter.pop_bundle()`."""

    primary: AudienceEvent
    secondary: list[AudienceEvent] = field(default_factory=list)
    piggyback_gifts: list[GiftEvent] = field(default_factory=list)
    piggyback_joins: list[ViewerJoinEvent] = field(default_factory=list)
    bundle_kind: str = "danmaku"    # "danmaku" | "gift" | "join" | "quiet" | "stage_cmd" | "voice" | "room_vibe"
    intent: str = "chat"            # "direct_question" | "action_request" | "emotional_share" | "tease" | "gift_thank" | "welcome_join" | "room_vibe" | "quiet" | "chat"
    selection_score: float = 0.0
    epoch: int = 0
    dropped_count: int = 0
    vibe_count: int = 0
    vibe_tag: str = ""

    def all_events(self) -> list[AudienceEvent]:
        out: list[AudienceEvent] = [self.primary]
        out.extend(self.secondary)
        out.extend(self.piggyback_gifts)
        out.extend(self.piggyback_joins)
        return out

    def primary_user(self, language: str = "zh") -> tuple[str, str]:
        uid = getattr(self.primary, "user_id", "") or "anon"
        nick = (getattr(self.primary, "nickname", "") or "").strip() or default_viewer_label(language)
        return uid, nick

    def primary_text(self) -> str:
        ev = self.primary
        if isinstance(ev, DanmakuEvent):
            return ev.text
        if isinstance(ev, GiftEvent):
            return f"{ev.gift_name} {ev.note}".strip()
        if isinstance(ev, VoiceInputEvent):
            return ev.transcript
        if isinstance(ev, StageCmdEvent):
            return ev.text
        return ""

    def summary(self, language: str = "zh") -> str:
        """Compact, language-pure human-readable event summary for WindowBrain UserCue & UI."""
        is_en = language == "en"
        fallback_nick = default_viewer_label(language)
        ev = self.primary
        nick = (getattr(ev, "nickname", "") or "").strip() or fallback_nick

        if self.bundle_kind == "room_vibe":
            tag = self.vibe_tag or ("cheers" if is_en else "互动刷屏")
            n = max(2, self.vibe_count)
            head = (
                f"Chat wave ({n} viewers chiming in with '{tag}')"
                if is_en
                else f"公屏一阵刷屏「{tag}」（共{n}条）"
            )
        elif isinstance(ev, GiftEvent):
            cnt_s = f"x{ev.count}" if ev.count > 1 else ""
            note_s = f" ({ev.note})" if ev.note else ""
            if is_en:
                head = f"Gift from @{nick}: {ev.gift_name}{cnt_s}{note_s}"
            else:
                head = f"@{nick} 送出{ev.gift_name}{cnt_s}{note_s}"
            if self.secondary:
                others = [
                    f"@{((getattr(s, 'nickname', '') or '').strip() or fallback_nick)}({getattr(s, 'gift_name', '')})"
                    for s in self.secondary[:3]
                ]
                sep = "; also " if is_en else "；还有 "
                head += sep + ", ".join(others)
        elif isinstance(ev, ViewerJoinEvent):
            names = [nick]
            for s in self.secondary[:2]:
                sn = (getattr(s, "nickname", "") or "").strip()
                if sn and sn not in names:
                    names.append(sn)
            if is_en:
                head = f"Joined: {', '.join('@' + n for n in names)}"
            else:
                head = f"进房：{'、'.join('@' + n for n in names)}"
        elif isinstance(ev, VoiceInputEvent):
            cn = (ev.nickname or "").strip() or default_caller_label(language)
            head = f"Voice @{cn}: {ev.transcript}" if is_en else f"连麦 @{cn}：{ev.transcript}"
        elif isinstance(ev, StageCmdEvent):
            if ev.kind in ("director_ref2", "emotion_panel"):
                head = ev.text
            else:
                head = f"Stage[{ev.kind}]: {ev.text}" if is_en else f"场控[{ev.kind}]：{ev.text}"
        else:
            txt = getattr(ev, "text", "")
            head = f"@{nick}: {txt}"
            if self.secondary:
                extra_parts = [
                    f"@{((getattr(s, 'nickname', '') or '').strip() or fallback_nick)}: {getattr(s, 'text', '')}"
                    for s in self.secondary[:2]
                    if getattr(s, "text", "")
                ]
                if extra_parts:
                    head += (" | also " if is_en else " ｜ 同时 ") + "; ".join(extra_parts)

        extras: list[str] = []
        if self.piggyback_gifts:
            g_bits = [
                f"@{((g.nickname or '').strip() or fallback_nick)}({g.gift_name}x{g.count})"
                for g in self.piggyback_gifts[:2]
            ]
            extras.append(("gifts: " if is_en else "顺带礼物：") + ", ".join(g_bits))
        if self.piggyback_joins:
            j_bits = [
                f"@{((j.nickname or '').strip() or fallback_nick)}"
                for j in self.piggyback_joins[:2]
            ]
            extras.append(("joined: " if is_en else "刚进房：") + ", ".join(j_bits))

        if extras:
            return head + (" | " if is_en else " ｜ ") + (" | " if is_en else " ｜ ").join(extras)
        return head
