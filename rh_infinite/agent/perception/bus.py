"""Hardened Thread-Safe Perception Event Bus (`rh_infinite/agent/perception/bus.py`).

Fixes all 5 bus bugs found in audit:
  1. Deterministic SHA1 `user_id` computed AFTER extracting `parsed_nick` from `"XXX进入了直播间"`
     (no cross-restart `hash()` salt drift; no joiner UID collision!).
  2. Partial-line safe JSONL tailer (only advances `_inbox_pos` on complete `\\n`-terminated lines!).
  3. Safe numeric/type coercion in `parse_raw_event()` (malformed `count:""` or `ts:"bad"` NEVER traps polling!).
  4. Honors `gift_high_count_threshold` instead of hardcoding `cnt >= 5`.
  5. Event-driven `wait_for_event(timeout_s)` Condition variable eliminates 100Hz busy-polling in runtime!
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from ..schema.events import (
    AudienceEvent,
    DanmakuEvent,
    EngineFeedbackEvent,
    EventPriority,
    GiftEvent,
    StageCmdEvent,
    ViewerJoinEvent,
    VoiceInputEvent,
)
from .nlu import ANONYMOUS_NICKNAMES

# Platform bridge join messages often arrive as type="chat" (`"杜甫进入了直播间"`, `"Alex joined the live"`).
_CHAT_JOIN_TEXT_RE = re.compile(
    r"^\s*(?P<nick>.{1,36}?)\s*"
    r"(?:进入了直播间|进入直播间|进入房间|来到了直播间|来了直播间|加入直播间|joined\s+the\s+(?:live|stream|room))\s*[!！。.~～]*$",
    re.I,
)


def _deterministic_uid(nick: str) -> str:
    h = hashlib.sha1(nick.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"u_{h}"


def _safe_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def parse_raw_event(
    raw: dict[str, Any],
    *,
    gift_high_count_threshold: int = 5,
) -> AudienceEvent | None:
    """Normalize an external JSON dict (Web Studio, Douyin/Bilibili bridge, CLI) into a typed `AudienceEvent`."""
    if not isinstance(raw, dict):
        return None
    et = str(raw.get("type", "chat")).strip().lower()
    ts = _safe_float(raw.get("ts"), time.time())
    eid = str(raw.get("event_id") or uuid.uuid4().hex[:10])
    raw_nick = str(raw.get("nickname") or raw.get("user") or "").strip()
    raw_uid = str(raw.get("user_id") or "").strip()
    returning = bool(raw.get("is_returning_fan", False))

    if et in ("silent", "quiet"):
        text = str(raw.get("text") or "").strip()
        return StageCmdEvent(kind="quiet", text=text, user_id=raw_uid or "viewer", nickname=raw_nick, ts=ts, event_id=eid)

    if et in ("stage_cmd", "stage", "cmd"):
        kind = str(raw.get("kind") or raw.get("cmd") or "topic").strip().lower()
        text = str(raw.get("text") or "").strip()
        extra = raw.get("extra") if isinstance(raw.get("extra"), dict) else {}
        return StageCmdEvent(
            kind=kind,
            text=text,
            user_id=raw_uid or "director",
            nickname=raw_nick,
            ts=ts,
            event_id=eid,
            extra=dict(extra),
        )

    if et == "gift":
        gname = str(raw.get("gift_name") or "").strip()
        note = str(raw.get("note") or raw.get("text") or "").strip()
        if not gname:
            gname = note[:16] if note else "小礼物"
            note = ""
        cnt = max(1, _safe_int(raw.get("count"), 1))
        raw_tier = str(raw.get("value_tier") or "").strip().lower()
        if raw_tier in ("super", "high", "small"):
            tier = raw_tier
        else:
            tier = "high" if cnt >= max(1, int(gift_high_count_threshold)) else "small"
        prio = EventPriority.CRITICAL if tier in ("high", "super") else EventPriority.HIGH
        uid = raw_uid or (_deterministic_uid(raw_nick) if raw_nick else f"u_{eid[:8]}")
        return GiftEvent(
            gift_name=gname,
            count=cnt,
            note=note,
            user_id=uid,
            nickname=raw_nick,
            value_tier=tier,
            ts=ts,
            event_id=eid,
            priority=prio,
        )

    if et in ("join", "enter", "member", "viewer_join"):
        uid = raw_uid or (_deterministic_uid(raw_nick) if raw_nick else f"u_{eid[:8]}")
        return ViewerJoinEvent(
            user_id=uid,
            nickname=raw_nick,
            ts=ts,
            event_id=eid,
            priority=EventPriority.HIGH if returning else EventPriority.BACKGROUND,
            is_returning_fan=returning,
        )

    if et == "voice":
        transcript = str(raw.get("transcript") or raw.get("text") or "").strip()
        if not transcript:
            return None
        uid = raw_uid or (_deterministic_uid(raw_nick) if raw_nick else f"u_{eid[:8]}")
        return VoiceInputEvent(
            transcript=transcript,
            user_id=uid,
            nickname=raw_nick,
            is_final=bool(raw.get("is_final", True)),
            prosody_hint=str(raw.get("prosody_hint") or "").strip(),
            ts=ts,
            event_id=eid,
        )

    # Default: danmaku / chat (auto-classify platform bridge `"XXX进入了直播间"` BEFORE computing UID!)
    text = str(raw.get("text") or "").strip()
    if not text:
        return None
    m_join = _CHAT_JOIN_TEXT_RE.match(text)
    if m_join:
        parsed_nick = m_join.group("nick").strip().lstrip("@")
        eff_nick = raw_nick if (raw_nick and raw_nick.lower() not in ANONYMOUS_NICKNAMES) else parsed_nick
        uid = raw_uid or (_deterministic_uid(eff_nick) if eff_nick else f"u_{eid[:8]}")
        return ViewerJoinEvent(
            user_id=uid,
            nickname=eff_nick,
            ts=ts,
            event_id=eid,
            priority=EventPriority.HIGH if returning else EventPriority.BACKGROUND,
            is_returning_fan=returning,
        )

    uid = raw_uid or (_deterministic_uid(raw_nick) if raw_nick else f"u_{eid[:8]}")
    return DanmakuEvent(
        text=text,
        user_id=uid,
        nickname=raw_nick,
        ts=ts,
        event_id=eid,
        priority=EventPriority.HIGH if returning else EventPriority.NORMAL,
        is_returning_fan=returning,
    )


class PerceptionBus:
    """Thread-safe event bus with partial-line-safe JSONL tailing and Condition wakeup."""

    def __init__(
        self,
        inbox_path: str | Path | None = None,
        *,
        max_event_age_s: float = 90.0,
        gift_high_count_threshold: int = 5,
    ) -> None:
        self.inbox_path: Path | None = Path(inbox_path) if inbox_path else None
        self.max_event_age_s = float(max_event_age_s)
        self.gift_high_count_threshold = max(1, int(gift_high_count_threshold))

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._events: deque[AudienceEvent] = deque(maxlen=512)
        self._feedback: deque[EngineFeedbackEvent] = deque(maxlen=64)
        self._inbox_pos: int = 0
        self._last_inbox_mtime_ns: int = -1
        self._last_inbox_size: int = -1

        if self.inbox_path is not None and self.inbox_path.exists():
            try:
                st = self.inbox_path.stat()
                self._inbox_pos = st.st_size
                self._last_inbox_size = st.st_size
                self._last_inbox_mtime_ns = st.st_mtime_ns
            except OSError:
                self._inbox_pos = 0

    def set_gift_high_count_threshold(self, threshold: int) -> None:
        with self._lock:
            self.gift_high_count_threshold = max(1, int(threshold))

    def push_event(self, ev: AudienceEvent) -> None:
        with self._cv:
            self._events.append(ev)
            self._cv.notify_all()

    def push_raw(self, raw: dict[str, Any]) -> AudienceEvent | None:
        ev = parse_raw_event(raw, gift_high_count_threshold=self.gift_high_count_threshold)
        if ev is not None:
            self.push_event(ev)
        return ev

    def push_feedback(self, fb: EngineFeedbackEvent) -> None:
        with self._lock:
            self._feedback.append(fb)

    def drain_feedback(self) -> list[EngineFeedbackEvent]:
        with self._lock:
            out = list(self._feedback)
            self._feedback.clear()
            return out

    def latest_feedback(self) -> EngineFeedbackEvent | None:
        with self._lock:
            return self._feedback[-1] if self._feedback else None

    def poll_inbox_file(self) -> int:
        """Non-blocking stat-guarded JSONL tailer (only reads when file size/mtime changed; never drops partial lines!)."""
        if self.inbox_path is None:
            return 0
        try:
            st = self.inbox_path.stat()
        except OSError:
            return 0

        with self._cv:
            st_ino = int(getattr(st, "st_ino", 0))
            if (
                st_ino == getattr(self, "_last_inbox_ino", 0)
                and st.st_size == self._last_inbox_size
                and st.st_mtime_ns == self._last_inbox_mtime_ns
            ):
                return 0
            if st_ino != getattr(self, "_last_inbox_ino", 0) or st.st_size < self._inbox_pos:
                self._inbox_pos = 0
            start_pos = self._inbox_pos
            thresh = self.gift_high_count_threshold

            added_evs: list[AudienceEvent] = []
            new_pos = start_pos
            now_t = time.time()
            try:
                with self.inbox_path.open("rb") as f:
                    f.seek(start_pos)
                    while True:
                        line_bytes = f.readline()
                        if not line_bytes:
                            break
                        # Partial-line protection: if writer hasn't flushed '\n', stop and retry next poll!
                        if not line_bytes.endswith(b"\n"):
                            break
                        new_pos = f.tell()
                        line = line_bytes.decode("utf-8", errors="ignore").strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        ts = _safe_float(obj.get("ts"), now_t)
                        if self.max_event_age_s > 0 and (now_t - ts) > self.max_event_age_s:
                            continue
                        ev = parse_raw_event(obj, gift_high_count_threshold=thresh)
                        if ev is not None:
                            added_evs.append(ev)
            except OSError:
                return 0

            self._inbox_pos = new_pos
            self._last_inbox_ino = st_ino
            self._last_inbox_size = st.st_size
            self._last_inbox_mtime_ns = st.st_mtime_ns
            if added_evs:
                self._events.extend(added_evs)
                self._cv.notify_all()
            return len(added_evs)

    def peek_has_events(self) -> bool:
        """Pure read-only non-mutating check for buffered or unread inbox events (safe from watcher threads!)."""
        with self._lock:
            if self._events:
                return True
            inbox_p = self.inbox_path
            pos = self._inbox_pos
        if inbox_p is not None:
            try:
                st = inbox_p.stat()
                if st.st_size > pos:
                    return True
            except OSError:
                pass
        return False

    def drain(self) -> list[AudienceEvent]:
        self.poll_inbox_file()
        with self._lock:
            if not self._events:
                return []
            out = list(self._events)
            self._events.clear()
            return out

    def wait_for_event(self, timeout_s: float = 0.08) -> None:
        """Sleep efficiently on Condition until an event arrives or timeout elapses (eliminates 100Hz spin)."""
        self.poll_inbox_file()
        with self._cv:
            if self._events:
                return
            self._cv.wait(timeout=max(0.01, timeout_s))

    def wake(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def clear(self, *, seek_eof: bool = True) -> None:
        with self._cv:
            self._events.clear()
            if seek_eof and self.inbox_path is not None and self.inbox_path.exists():
                try:
                    st = self.inbox_path.stat()
                    self._inbox_pos = st.st_size
                    self._last_inbox_size = st.st_size
                    self._last_inbox_mtime_ns = st.st_mtime_ns
                except OSError:
                    pass
            self._cv.notify_all()
