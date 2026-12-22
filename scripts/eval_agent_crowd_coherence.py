#!/usr/bin/env python3
"""5-Scenario Live LLM Coherence & Concurrency Eval for BroadcastArbiter v2 + LiveHostRuntime.

Tests realistic high-concurrency livestream scenarios end-to-end through:
  BroadcastArbiter (3-channel attention + cooldowns + spotlight window + piggyback weaving)
  -> ShowDirector -> PromptAssembler -> Live LLM -> TurnRealizer -> RollingWindowPacker

Requires runtime env vars (never hardcode keys):
  H3_LLM_BASE_URL, H3_LLM_MODEL, H3_LLM_API_KEY (optional H3_LLM_THINKING=off)
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from rh_infinite.agent import BroadcastMode, DanmakuEvent, GiftEvent, LiveAgentRuntime, ViewerJoinEvent


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


def _drain_turn_windows(
    rt: LiveAgentRuntime,
    clock: _FakeClock,
    *,
    max_windows: int = 6,
) -> dict[str, Any]:
    """Trigger one turn (or idle check) and drain ALL windows belonging to that turn."""
    t0 = time.perf_counter()
    first = rt.next_plan()
    first_dt = time.perf_counter() - t0
    windows = [first]
    speeches = [first.spoken_line.strip()] if first.spoken_line.strip() else []
    clock.advance(4.25)

    # Drain remaining windows of the SAME turn still queued
    while len(windows) < max_windows and (len(rt._beat_queue) > 0 or (rt._active_turn is not None and not rt._active_turn.done)):  # noqa: SLF001
        nxt = rt.next_plan()
        windows.append(nxt)
        if nxt.spoken_line.strip():
            speeches.append(nxt.spoken_line.strip())
        clock.advance(4.25)

    return {
        "first_latency_s": round(first_dt, 2),
        "llm_s": round(float(first.llm_s), 2),
        "num_windows": len(windows),
        "states": [w.broadcast_state for w in windows],
        "full_speech": "".join(speeches),
        "window_speeches": speeches,
        "event_handled": first.event,
        "pool": rt.arbiter_stats()["pool_sizes"],
        "stats": rt.arbiter_stats(),
    }


def main() -> int:
    base_url = os.environ.get("H3_LLM_BASE_URL", "").strip()
    model = os.environ.get("H3_LLM_MODEL", "").strip()
    api_key = os.environ.get("H3_LLM_API_KEY", "").strip()
    if not base_url or not model:
        print("ERROR: Set H3_LLM_BASE_URL and H3_LLM_MODEL env vars before running live eval.", file=sys.stderr)
        return 2

    clock = _FakeClock(1000.0)
    rt = LiveAgentRuntime(
        "linxi_glasses_zh_3dcg",
        mode=BroadcastMode.PASSIVE,
        relay_url=base_url,
        api_key=api_key,
        model=model,
        start_workers=False,
        clock_fn=clock,
    )

    results: list[tuple[str, bool, str]] = []

    # ── S1: 30x Water Flood + 1 High-Value Q + 2 Small Gifts (incl. 3x combo) + 2 Joins ──
    print("\n=== S1: 30x Flood + High-Value Q + 2 Small Gifts (3x combo) + 2 Joins ===")
    spam_pool = ["666", "111", "哈哈哈", "打卡", "主播好美", "来了来了"]
    evs_s1: list[Any] = [
        DanmakuEvent(text=spam_pool[i % len(spam_pool)], user_id=f"sp_{i}", nickname=f"路人{i}")
        for i in range(30)
    ]
    evs_s1 += [
        DanmakuEvent(
            text="林汐你这副银丝细框眼镜戴一整晚会压鼻梁吗？推荐怎么挑镜框呀？",
            user_id="u_azhe",
            nickname="阿哲",
        ),
        GiftEvent(gift_name="小心心", count=1, value_tier="small", user_id="u_xy", nickname="小鱼"),
        GiftEvent(gift_name="小心心", count=2, value_tier="small", user_id="u_xy", nickname="小鱼"),
        GiftEvent(gift_name="荧光棒", count=1, value_tier="small", user_id="u_lz", nickname="老周"),
        ViewerJoinEvent(user_id="u_ymz", nickname="夜猫子"),
        ViewerJoinEvent(user_id="u_xm", nickname="小满"),
    ]
    rt.arbiter.ingest(evs_s1)
    clock.advance(1.0)
    r1 = _drain_turn_windows(rt, clock)
    print(f"  Latency: {r1['first_latency_s']}s (LLM {r1['llm_s']}s) | Windows: {r1['num_windows']} | Pool: {r1['pool']}")
    print(f"  Event handled: {r1['event_handled']}")
    print(f"  Window lines:  {r1['window_speeches']}")
    print(f"  Full speech:   {r1['full_speech']}")
    ev1_txt = r1["event_handled"].get("text", "") if r1["event_handled"] else ""
    s1_ok = (
        r1["pool"]["danmaku"] == 0
        and r1["pool"]["gifts"] == 0
        and r1["pool"]["joins"] == 0
        and "阿哲" in ev1_txt
        and ("阿哲" in r1["full_speech"] or "鼻梁" in r1["full_speech"] or "镜框" in r1["full_speech"])
        and ("小鱼" in r1["full_speech"] or "老周" in r1["full_speech"] or "心" in r1["full_speech"])
    )
    results.append(("S1_flood_piggyback", s1_ok, r1["full_speech"]))

    # ── S2: Conversation-Thread Continuity vs Off-Topic + 15x Spam ──
    print("\n=== S2: Conversation-Thread Continuity vs Off-Topic + 15x Spam ===")
    clock.advance(2.0)
    evs_s2: list[Any] = [
        DanmakuEvent(text=spam_pool[i % len(spam_pool)], user_id=f"sp2_{i}", nickname=f"水军{i}")
        for i in range(15)
    ]
    evs_s2 += [
        DanmakuEvent(text="今天天气怎么样啊？", user_id="u_off", nickname="路人甲"),
        DanmakuEvent(
            text="鼻梁那块硅胶鼻托会留红印吗？我戴细框老往下滑",
            user_id="u_yk",
            nickname="眼镜控",
        ),
    ]
    rt.arbiter.ingest(evs_s2)
    clock.advance(1.0)
    r2 = _drain_turn_windows(rt, clock)
    print(f"  Latency: {r2['first_latency_s']}s (LLM {r2['llm_s']}s) | Windows: {r2['num_windows']} | Pool: {r2['pool']}")
    print(f"  Event handled: {r2['event_handled']}")
    print(f"  Window lines:  {r2['window_speeches']}")
    print(f"  Full speech:   {r2['full_speech']}")
    ev2_txt = r2["event_handled"].get("text", "") if r2["event_handled"] else ""
    s2_ok = (
        "眼镜控" in ev2_txt
        and ("鼻托" in r2["full_speech"] or "红印" in r2["full_speech"] or "滑" in r2["full_speech"] or "眼镜控" in r2["full_speech"])
    )
    results.append(("S2_thread_continuity", s2_ok, r2["full_speech"]))

    # ── S3: High-Tier Gift Celebration ──
    print("\n=== S3: High-Tier Super Rocket Gift + Note + 5x Spam ===")
    clock.advance(5.0)
    evs_s3: list[Any] = [
        DanmakuEvent(text="666", user_id=f"sp3_{i}", nickname=f"吃瓜{i}") for i in range(5)
    ] + [
        GiftEvent(
            gift_name="超级火箭",
            count=1,
            note="姐姐凑近笑一个",
            value_tier="super",
            user_id="u_star",
            nickname="星辰大佬",
        ),
    ]
    rt.arbiter.ingest(evs_s3)
    clock.advance(1.5)
    r3 = _drain_turn_windows(rt, clock)
    print(f"  Latency: {r3['first_latency_s']}s (LLM {r3['llm_s']}s) | Windows: {r3['num_windows']} | Pool: {r3['pool']}")
    print(f"  Event handled: {r3['event_handled']}")
    print(f"  Window lines:  {r3['window_speeches']}")
    print(f"  Full speech:   {r3['full_speech']}")
    s3_ok = (
        bool(r3["event_handled"])
        and r3["event_handled"].get("type") == "gift"
        and "星辰" in r3["full_speech"]
        and ("火箭" in r3["full_speech"] or "凑近" in r3["full_speech"] or "笑" in r3["full_speech"])
    )
    results.append(("S3_high_gift", s3_ok, r3["full_speech"]))

    # ── S4: Welcome Batching (VIP Priority) + Welcome Cooldown Silencing ──
    print("\n=== S4: Welcome Batching (VIP Priority) + Cooldown Silencing ===")
    clock.advance(25.0)  # clear welcome cooldown from S1 piggyback & expire leftover S3 spam
    rt.arbiter.ingest([
        ViewerJoinEvent(user_id="u_j1", nickname="新粉A"),
        ViewerJoinEvent(user_id="u_j2", nickname="新粉B"),
        ViewerJoinEvent(user_id="u_j3", nickname="新粉C"),
        ViewerJoinEvent(user_id="u_vip", nickname="白夜", is_returning_fan=True),
    ])
    clock.advance(1.0)
    r4a = _drain_turn_windows(rt, clock)
    print(f"  [Batch A] Latency: {r4a['first_latency_s']}s (LLM {r4a['llm_s']}s) | Windows: {r4a['num_windows']} | Pool: {r4a['pool']}")
    print(f"  [Batch A] Event:   {r4a['event_handled']}")
    print(f"  [Batch A] Speech:  {r4a['full_speech']}")

    # 5s later (still inside 22s welcome_cooldown_s) -> newcomer MUST NOT trigger speech!
    clock.advance(5.0)
    rt.arbiter.ingest([ViewerJoinEvent(user_id="u_j4", nickname="新粉D")])
    clock.advance(1.0)
    r4b = _drain_turn_windows(rt, clock)
    print(f"  [Cooldown B] States: {r4b['states']} | Speech: {r4b['full_speech']!r}")
    s4_ok = (
        "白夜" in r4a["full_speech"]
        and r4a["pool"]["joins"] == 0
        and r4b["full_speech"] == ""
        and r4b["states"][0].lower() == "presence_idle"
    )
    results.append(("S4_welcome_batch_cooldown", s4_ok, f"A={r4a['full_speech']} | B_silent={r4b['full_speech'] == ''}"))

    # ── S5: Pure Water Cheer Burst -> Room Vibe Collective Nod (No @粉1 Callout) ──
    print("\n=== S5: Pure Water Cheer Burst -> Room Vibe Collective Nod ===")
    clock.advance(25.0)  # clear vibe cooldown & expire old joins
    vibe_texts = ["666", "太美了", "好好看", "666", "绝美", "爱了"]
    rt.arbiter.ingest([
        DanmakuEvent(text=t, user_id=f"u_v{i}", nickname=f"粉{i}")
        for i, t in enumerate(vibe_texts)
    ])
    clock.advance(1.0)
    r5 = _drain_turn_windows(rt, clock)
    print(f"  Latency: {r5['first_latency_s']}s (LLM {r5['llm_s']}s) | Windows: {r5['num_windows']} | Pool: {r5['pool']}")
    print(f"  Event handled: {r5['event_handled']}")
    print(f"  Window lines:  {r5['window_speeches']}")
    print(f"  Full speech:   {r5['full_speech']}")
    s5_ok = (
        bool(r5["full_speech"])
        and "粉" not in r5["full_speech"]
        and "666" not in r5["full_speech"]
        and r5["pool"]["danmaku"] == 0
    )
    results.append(("S5_room_vibe_burst", s5_ok, r5["full_speech"]))

    print("\n==================== SUMMARY ====================")
    passed = 0
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{tag}] {name}: {detail}")
    print(f"Score: {passed}/{len(results)}")
    print(f"Arbiter Final Stats: {rt.arbiter_stats()}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
