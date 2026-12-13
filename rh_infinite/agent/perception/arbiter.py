"""Broadcast attention arbiter: priority queuing, 400ms burst coalescing, multi-danmaku batching, and Epoch preemption."""

from __future__ import annotations

import re
import threading
import time

from ..schema.events import (
    DanmakuEvent,
    EventPriority,
    GiftEvent,
    InputEvent,
    PerceivedBundle,
    StageCmdEvent,
    ViewerJoinEvent,
    VoiceInputEvent,
)

QUESTION_RE = re.compile(r"[？?]|(怎么样|好不好|冷不冷|热不热|晒不晒|喜欢什么|爱吃|推荐|在哪|哪里|多久|几点|真的吗|是不是|有没有|伤头发|咋样|什么)|\b(what|how|why|where|which|do you|are you|is it|recommend|favorite)\b", re.I)
EMOTION_RE = re.compile(r"(好累|加班|熬夜|难过|开心|好冷|好热|饿了|失眠|烦死了|崩溃|压力大|羡慕|太好看了|好好看|美哭)|\b(tired|exhausted|stressed|love|awesome|amazing|gorgeous|cozy|vibes|late night)\b", re.I)
TEASE_RE = re.compile(r"(哈哈|笑死|离谱|社死|偷懒|摸鱼|假发|鸡窝|翻车|吃货)|\b(haha|lol|lmao|roast|no way|bro|dude)\b", re.I)


def classify_intent(ev: InputEvent) -> str:
    if isinstance(ev, GiftEvent):
        return "gift_celebrate"
    if isinstance(ev, StageCmdEvent) and ev.kind == "quiet":
        return "silence_request"
    if isinstance(ev, ViewerJoinEvent):
        return "welcome"
    txt = ev.transcript if isinstance(ev, VoiceInputEvent) else getattr(ev, "text", "")
    if QUESTION_RE.search(txt):
        return "direct_question"
    if EMOTION_RE.search(txt):
        return "emotional_share"
    if TEASE_RE.search(txt):
        return "tease"
    return "casual_chat"


def _event_rank(ev: InputEvent) -> tuple[int, float]:
    """Lower tuple = higher priority (P0 gifts/voice > direct questions > normal danmaku > joins)."""
    prio = int(ev.priority)
    intent = classify_intent(ev)
    if isinstance(ev, GiftEvent) and ev.value_tier == "high":
        prio = -1
    elif isinstance(ev, DanmakuEvent) and intent == "direct_question":
        prio = int(EventPriority.HIGH) - 0  # tie-break ahead via sub-score
    sub = 0 if intent in ("gift_celebrate", "silence_request", "direct_question") else (1 if intent == "emotional_share" else 2)
    return (prio * 10 + sub, ev.ts)


class BroadcastArbiter:
    """Arbitrates concurrent multi-viewer livestream events into prioritized, coalesced `PerceivedBundle`s."""

    def __init__(self, *, coalesce_window_s: float = 0.35, max_secondary: int = 2) -> None:
        self.coalesce_window_s = float(coalesce_window_s)
        self.max_secondary = int(max_secondary)
        self._lock = threading.Lock()
        self._queue: list[InputEvent] = []
        self._first_arrival_mono: float | None = None
        self._epoch: int = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def ingest(self, events: list[InputEvent]) -> tuple[bool, int]:
        """Ingest newly arrived events. Returns `(preempted_idle, new_epoch)`."""
        if not events:
            return False, self.epoch
        preempt = False
        with self._lock:
            now_m = time.monotonic()
            for ev in events:
                if self._first_arrival_mono is None:
                    self._first_arrival_mono = now_m
                self._queue.append(ev)
                if ev.priority <= EventPriority.HIGH:
                    preempt = True
            if preempt:
                self._epoch += 1
            return preempt, self._epoch

    def has_ready_bundle(self, *, force_flush: bool = False) -> bool:
        with self._lock:
            if not self._queue:
                return False
            if force_flush or self.coalesce_window_s <= 0.0:
                return True
            # Gifts / voice / quiet commands fire immediately without waiting for burst coalescing!
            if any(isinstance(e, (GiftEvent, VoiceInputEvent)) or (isinstance(e, StageCmdEvent) and e.kind == "quiet") for e in self._queue):
                return True
            assert self._first_arrival_mono is not None
            return (time.monotonic() - self._first_arrival_mono) >= self.coalesce_window_s

    def pop_bundle(self, *, force_flush: bool = False) -> PerceivedBundle | None:
        """Pop the highest-priority coalesced `PerceivedBundle` ready for immediate host response."""
        with self._lock:
            if not self._queue:
                return None
            if not force_flush and self.coalesce_window_s > 0.0:
                urgent = any(
                    isinstance(e, (GiftEvent, VoiceInputEvent)) or (isinstance(e, StageCmdEvent) and e.kind == "quiet")
                    for e in self._queue
                )
                if not urgent and self._first_arrival_mono is not None:
                    if (time.monotonic() - self._first_arrival_mono) < self.coalesce_window_s:
                        return None

            # 1. Coalesce consecutive rapid danmaku from the SAME user_id into one combined message!
            coalesced: list[InputEvent] = []
            by_uid_dm: dict[str, int] = {}
            for ev in self._queue:
                if isinstance(ev, DanmakuEvent):
                    if ev.user_id in by_uid_dm:
                        idx = by_uid_dm[ev.user_id]
                        prev = coalesced[idx]
                        assert isinstance(prev, DanmakuEvent)
                        merged_txt = prev.text.rstrip("，。！？ ") + "，" + ev.text
                        coalesced[idx] = DanmakuEvent(
                            text=merged_txt[:120],
                            user_id=prev.user_id,
                            nickname=prev.nickname,
                            ts=ev.ts,
                            event_id=prev.event_id,
                            priority=min(prev.priority, ev.priority),
                            raw_channel=prev.raw_channel,
                        )
                    else:
                        by_uid_dm[ev.user_id] = len(coalesced)
                        coalesced.append(ev)
                else:
                    coalesced.append(ev)

            # 2. Rank events by livestream priority
            coalesced.sort(key=_event_rank)
            primary = coalesced[0]
            rest = coalesced[1:]

            # 3. Bundle up to `max_secondary` complementary events (e.g. multiple viewers chatting simultaneously)
            secondary: list[InputEvent] = []
            remaining: list[InputEvent] = []
            for ev in rest:
                if isinstance(primary, DanmakuEvent) and isinstance(ev, DanmakuEvent) and len(secondary) < self.max_secondary:
                    secondary.append(ev)
                elif isinstance(primary, GiftEvent) and isinstance(ev, GiftEvent) and ev.user_id == primary.user_id:
                    # Merge rapid combo gifts from same viewer!
                    primary = GiftEvent(
                        gift_name=primary.gift_name,
                        count=primary.count + ev.count,
                        note=primary.note or ev.note,
                        value_tier="high" if (primary.count + ev.count) >= 3 else primary.value_tier,
                        user_id=primary.user_id,
                        nickname=primary.nickname,
                        ts=ev.ts,
                        event_id=primary.event_id,
                        priority=EventPriority.CRITICAL,
                    )
                else:
                    remaining.append(ev)

            self._queue = remaining
            self._first_arrival_mono = time.monotonic() if remaining else None

            if isinstance(primary, GiftEvent):
                bkind = "gift"
            elif isinstance(primary, StageCmdEvent) and primary.kind == "quiet":
                bkind = "quiet"
            elif isinstance(primary, VoiceInputEvent):
                bkind = "voice"
            elif isinstance(primary, ViewerJoinEvent):
                bkind = "join"
            elif secondary:
                bkind = "multi_danmaku"
            else:
                bkind = "danmaku"

            return PerceivedBundle(
                bundle_kind=bkind,
                intent=classify_intent(primary),
                primary=primary,
                secondary=tuple(secondary),
                epoch=self._epoch,
            )

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)
