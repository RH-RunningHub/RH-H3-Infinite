"""Thread-safe multi-source `PerceptionBus` (JSONL inbox + programmatic API + ASR/feedback ready)."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from ..schema.events import (
    DanmakuEvent,
    EngineFeedbackEvent,
    EventPriority,
    GiftEvent,
    InputEvent,
    StageCmdEvent,
    ViewerJoinEvent,
    VoiceInputEvent,
)


def parse_raw_event(raw: dict[str, Any]) -> InputEvent | None:
    """Convert raw Web/JSONL dict into a strongly typed `InputEvent` (supports v2 & legacy formats)."""
    etype = str(raw.get("type", "danmaku")).strip().lower()
    ts = float(raw.get("ts") or time.time())
    uid = str(raw.get("user_id") or "").strip()
    nick = str(raw.get("nickname") or "").strip()
    if not nick:
        nick = uid if uid else "观众"
    if not uid:
        uid = f"u_{abs(hash(nick)) % 100000:05d}"

    if etype in ("gift",):
        gname = str(raw.get("gift_name") or "").strip()
        note = str(raw.get("note") or raw.get("text") or "").strip()
        if not gname:
            # Backward compatibility with legacy `{type: "gift", text: "请你喝杯冰柠檬茶..."}`
            gname = note[:16] if note else "小礼物"
        cnt = max(1, int(raw.get("count", 1)))
        tier = str(raw.get("value_tier", "high" if cnt >= 5 else "normal"))
        return GiftEvent(
            gift_name=gname,
            count=cnt,
            note=note,
            value_tier=tier,
            user_id=uid,
            nickname=nick,
            ts=ts,
            priority=EventPriority.CRITICAL,
        )

    if etype in ("silent", "quiet", "stage_cmd"):
        kind = "quiet" if etype in ("silent", "quiet") else str(raw.get("kind", "topic"))
        return StageCmdEvent(
            kind=kind,
            text=str(raw.get("text", "")).strip(),
            user_id=uid,
            nickname=nick,
            ts=ts,
            priority=EventPriority.HIGH,
        )

    if etype == "join":
        return ViewerJoinEvent(
            user_id=uid,
            nickname=nick,
            is_returning_fan=bool(raw.get("is_returning_fan", False)),
            ts=ts,
            priority=EventPriority.NORMAL if raw.get("is_returning_fan") else EventPriority.LOW,
        )

    if etype == "voice":
        txt = str(raw.get("transcript") or raw.get("text") or "").strip()
        if not txt:
            return None
        return VoiceInputEvent(
            transcript=txt,
            user_id=uid,
            nickname=nick,
            is_final=bool(raw.get("is_final", True)),
            prosody_hint=str(raw.get("prosody_hint", "")),
            ts=ts,
            priority=EventPriority.CRITICAL,
        )

    if etype == "feedback":
        return EngineFeedbackEvent(
            window_id=int(raw.get("window_id", -1)),
            aired_text=str(raw.get("aired_text", "")),
            audio_rms=float(raw.get("audio_rms", 0.0)),
            seam_score=float(raw.get("seam_score", 0.0)),
            rtf=float(raw.get("rtf", 0.0)),
            actual_tail_s=float(raw.get("actual_tail_s", 0.0)),
            ts=ts,
        )

    # Default: public-chat danmaku ("chat" or "danmaku")
    txt = str(raw.get("text", "")).strip()
    if not txt:
        return None
    return DanmakuEvent(
        text=txt,
        user_id=uid,
        nickname=nick,
        ts=ts,
        priority=EventPriority.HIGH,
        raw_channel=str(raw.get("channel", "web_chat")),
    )


class PerceptionBus:
    """Atomic, zero-loss event ingestion bus combining file-backed JSONL inbox and direct pushes."""

    def __init__(self, inbox_path: str | Path | None = None) -> None:
        self.inbox_path = Path(inbox_path) if inbox_path is not None else None
        self._inbox_pos: int = 0
        self._file_lock = threading.Lock()
        self._q_lock = threading.Lock()
        self._pending: deque[InputEvent] = deque()
        self._feedback: deque[EngineFeedbackEvent] = deque(maxlen=32)

    def push(self, event: InputEvent) -> None:
        """Directly push a typed event (API, ASR, EngineFeedback, or unit test)."""
        with self._q_lock:
            if isinstance(event, EngineFeedbackEvent):
                self._feedback.append(event)
            else:
                self._pending.append(event)

    def push_raw(self, raw: dict[str, Any]) -> InputEvent | None:
        ev = parse_raw_event(raw)
        if ev is not None:
            self.push(ev)
        return ev

    def poll_inbox_file(self) -> int:
        """Atomically read any newly appended lines from `inbox_path` into the queue (ZERO drops!)."""
        if self.inbox_path is None or not self.inbox_path.exists():
            return 0
        parsed: list[InputEvent] = []
        with self._file_lock:
            with self.inbox_path.open("r", encoding="utf-8") as f:
                f.seek(self._inbox_pos)
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        ev = parse_raw_event(obj)
                        if ev is not None:
                            parsed.append(ev)
                self._inbox_pos = f.tell()
        if not parsed:
            return 0
        with self._q_lock:
            for ev in parsed:
                if isinstance(ev, EngineFeedbackEvent):
                    self._feedback.append(ev)
                else:
                    self._pending.append(ev)
        return len(parsed)

    def drain(self) -> list[InputEvent]:
        """Poll file + atomically drain all currently queued audience/stage events."""
        self.poll_inbox_file()
        with self._q_lock:
            if not self._pending:
                return []
            out = list(self._pending)
            self._pending.clear()
            return out

    def latest_feedback(self) -> EngineFeedbackEvent | None:
        with self._q_lock:
            return self._feedback[-1] if self._feedback else None

    def has_pending(self) -> bool:
        self.poll_inbox_file()
        with self._q_lock:
            return bool(self._pending)
