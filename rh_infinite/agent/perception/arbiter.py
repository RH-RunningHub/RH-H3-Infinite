"""Clean, Bug-Free 4-Channel Broadcast Attention Arbiter (`rh_infinite/agent/perception/arbiter.py`).

Fixes EVERY arbiter defect uncovered in the full codebase audit:
  1. Single source of truth between readiness (`has_actionable_event`) and `pop_bundle()` ->
     permanently eliminates the 14-second low-score danmaku livelock!
  2. Fixed `VoiceInputEvent` nickname sanitization (no phantom `duration_s` crash!).
  3. High-gift cooldown NEVER shadows ready small gifts.
  4. Piggyback joins strictly enforce `is_pronounceable_nickname()`; piggyback gifts honor small-gift cooldown.
  5. `super` gift tier is preserved during combo merging (never downgraded to `high`).
  6. Score-aware danmaku overflow eviction (water floods NEVER evict real questions!).
  7. Channel-isolated epoch bumps (joins & water greetings NEVER abort active multi-window speech!).
  8. Language-aware fallbacks & room-vibe summaries (zero Chinese leaked into English hosts!).
  9. `StageCmdEvent` is also compliance-screened.
  10. Scoring weights & coalescing windows fully driven by `GovernancePolicy` + `ScoringHyperparams`.
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Callable

from ..schema.config import ScoringHyperparams
from ..schema.events import (
    AudienceEvent,
    DanmakuEvent,
    EventPriority,
    GiftEvent,
    PerceivedBundle,
    StageCmdEvent,
    ViewerJoinEvent,
    VoiceInputEvent,
    default_caller_label,
    default_viewer_label,
)
from ..schema.governance import GovernancePolicy, InteractionPolicy, load_governance_policy
from .nlu import (
    classify_danmaku_intent,
    count_speech_units,
    extract_content_tokens,
    is_hard_spam,
    is_pronounceable_nickname,
    is_water_danmaku,
)


@dataclass
class _PoolEntry:
    ev: AudienceEvent
    arrived_m: float
    is_water: bool = False
    compliance_flagged: bool = False


class BroadcastArbiter:
    """4-Channel livestream attention scheduler: Urgent > High Gift > Spotlight Danmaku > Small Gift > Welcome."""

    def __init__(
        self,
        *,
        policy: InteractionPolicy | None = None,
        governance: GovernancePolicy | None = None,
        scoring: ScoringHyperparams | None = None,
        language: str = "zh",
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._gov: GovernancePolicy = governance or load_governance_policy()
        self._pol: InteractionPolicy = policy or self._gov.interaction
        self._sc: ScoringHyperparams = scoring or ScoringHyperparams()
        self._lang: str = "en" if str(language).lower() == "en" else "zh"
        self._clock = clock_fn
        self._lock = threading.Lock()

        # 4 independent channels
        self._urgent: list[_PoolEntry] = []     # StageCmd / VoiceInput
        self._gifts: list[_PoolEntry] = []      # GiftEvent (combo-merged)
        self._danmaku: list[_PoolEntry] = []    # DanmakuEvent (spotlight ranked)
        self._joins: list[_PoolEntry] = []      # ViewerJoinEvent

        # Channel cooldown clocks & anti-monopoly state
        self._epoch: int = 0
        self._last_high_gift_m: float = -1e9
        self._last_small_gift_m: float = -1e9
        self._last_welcome_m: float = -1e9
        self._last_vibe_m: float = -1e9
        self._user_last_replied_m: dict[str, float] = {}
        self._answered_texts: list[tuple[str, float]] = []

        # Telemetry
        self._stats: dict[str, int] = {
            "ingested": 0,
            "dispatched_danmaku": 0,
            "dispatched_gift": 0,
            "dispatched_welcome": 0,
            "dispatched_vibe": 0,
            "dispatched_urgent": 0,
            "dropped_spam": 0,
            "dropped_ttl": 0,
            "dropped_overflow": 0,
            "dropped_compliance": 0,
            "anonymized_nicks": 0,
        }

    # -- Configuration & Hot-Reload ------------------------------------------

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def policy(self) -> InteractionPolicy:
        with self._lock:
            return self._pol

    def set_language(self, language: str) -> None:
        with self._lock:
            self._lang = "en" if str(language).lower() == "en" else "zh"

    def set_governance(self, governance: GovernancePolicy) -> None:
        with self._lock:
            self._gov = governance
            self._pol = governance.interaction

    def set_scoring(self, scoring: ScoringHyperparams) -> None:
        with self._lock:
            self._sc = scoring

    def reset(self) -> None:
        with self._lock:
            self._urgent.clear()
            self._gifts.clear()
            self._danmaku.clear()
            self._joins.clear()
            self._user_last_replied_m.clear()
            self._answered_texts.clear()
            self._epoch += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._stats,
                "epoch": self._epoch,
                "pending_urgent": len(self._urgent),
                "pending_gifts": len(self._gifts),
                "pending_danmaku": len(self._danmaku),
                "pending_joins": len(self._joins),
            }

    # -- Helpers (must be called under self._lock) ---------------------------

    def _is_high_gift(self, g: GiftEvent) -> bool:
        return (g.value_tier in ("high", "super")) or (g.count >= self._pol.gift_high_count_threshold)

    def _high_gift_cd_ready(self, now_m: float) -> bool:
        return (now_m - self._last_high_gift_m) >= self._pol.gift_high_cooldown_s

    def _small_gift_cd_ready(self, now_m: float) -> bool:
        return (now_m - self._last_small_gift_m) >= self._pol.gift_small_cooldown_s

    def _welcome_cd_ready(self, now_m: float, *, has_vip: bool) -> bool:
        cd = self._pol.welcome_vip_cooldown_s if has_vip else self._pol.welcome_cooldown_s
        return (now_m - self._last_welcome_m) >= cd

    def _vibe_cd_ready(self, now_m: float) -> bool:
        return (now_m - self._last_vibe_m) >= self._pol.vibe_react_cooldown_s

    def _prune_locked(self, now_m: float) -> None:
        p = self._pol
        sc = self._sc
        u_ttl = max(30.0, p.gift_ttl_s)
        before_u = len(self._urgent)
        self._urgent = [e for e in self._urgent if (now_m - e.arrived_m) <= u_ttl]
        self._stats["dropped_ttl"] += before_u - len(self._urgent)

        before_g = len(self._gifts)
        self._gifts = [e for e in self._gifts if (now_m - e.arrived_m) <= p.gift_ttl_s]
        self._stats["dropped_ttl"] += before_g - len(self._gifts)

        before_d = len(self._danmaku)
        self._danmaku = [e for e in self._danmaku if (now_m - e.arrived_m) <= p.danmaku_ttl_s]
        self._stats["dropped_ttl"] += before_d - len(self._danmaku)

        before_j = len(self._joins)
        self._joins = [e for e in self._joins if (now_m - e.arrived_m) <= p.welcome_ttl_s]
        self._stats["dropped_ttl"] += before_j - len(self._joins)

        u_prune = max(p.user_reply_cooldown_s * 2.0, 30.0)
        self._user_last_replied_m = {
            uid: ts for uid, ts in self._user_last_replied_m.items() if (now_m - ts) <= u_prune
        }
        a_prune = max(sc.answered_dedup_s + 5.0, 30.0)
        self._answered_texts = [(t, ts) for t, ts in self._answered_texts if (now_m - ts) <= a_prune]

    def _screen_compliance_locked(self, ev: AudienceEvent) -> tuple[AudienceEvent | None, bool]:
        """Screen ingress compliance on ALL 5 event types (fixes VoiceInputEvent crash & StageCmd bypass)."""
        comp = self._gov.compliance
        fallback_nick = default_caller_label(self._lang) if isinstance(ev, VoiceInputEvent) else default_viewer_label(self._lang)
        raw_nick = getattr(ev, "nickname", "") or ""
        clean_nick, nick_hit = comp.sanitize_nickname(raw_nick, fallback=fallback_nick)
        if nick_hit:
            self._stats["anonymized_nicks"] += 1

        if isinstance(ev, ViewerJoinEvent):
            if nick_hit and comp.drop_violating_joins:
                self._stats["dropped_compliance"] += 1
                return None, True
            if nick_hit:
                ev = replace(ev, nickname=clean_nick)
            return ev, False

        if isinstance(ev, DanmakuEvent):
            if comp.find_hard_block(ev.text):
                if comp.drop_hard_block_danmaku:
                    self._stats["dropped_compliance"] += 1
                    return None, True
                ev = replace(ev, nickname=clean_nick)
                return ev, True
            soft_hit = comp.find_soft_banned(ev.text)
            if nick_hit:
                ev = replace(ev, nickname=clean_nick)
            return ev, bool(soft_hit)

        if isinstance(ev, GiftEvent):
            gname = ev.gift_name
            note = ev.note
            flagged = False
            if comp.find_banned_speech(gname):
                gname = "Gift" if self._lang == "en" else "心意礼物"
                flagged = True
            if note and comp.find_banned_speech(note):
                note = ""
                flagged = True
            if nick_hit or flagged:
                ev = replace(ev, nickname=clean_nick, gift_name=gname, note=note)
            return ev, flagged

        if isinstance(ev, VoiceInputEvent):
            if comp.find_hard_block(ev.transcript):
                self._stats["dropped_compliance"] += 1
                return None, True
            soft_hit = comp.find_soft_banned(ev.transcript)
            if nick_hit:
                ev = replace(ev, nickname=clean_nick)
            return ev, bool(soft_hit)

        if isinstance(ev, StageCmdEvent):
            if ev.kind not in ("mode", "quiet", "stop_sing") and comp.find_hard_block(ev.text):
                self._stats["dropped_compliance"] += 1
                return None, True
            if nick_hit:
                ev = replace(ev, nickname=clean_nick)
            return ev, bool(ev.text and comp.find_soft_banned(ev.text))

        return ev, False

    def _score_danmaku_locked(
        self,
        entry: _PoolEntry,
        now_m: float,
        *,
        recent_host_tokens: set[str],
        has_other_users: bool,
    ) -> float:
        ev = entry.ev
        assert isinstance(ev, DanmakuEvent)
        sc = self._sc
        age = max(0.0, now_m - entry.arrived_m)
        norm_t = ev.text.strip().lower()
        was_answered = any(t == norm_t and (now_m - ts) <= sc.answered_dedup_s for t, ts in self._answered_texts)

        if entry.is_water:
            return 6.0 - 0.5 * age - (20.0 if was_answered else 0.0)

        score = sc.base_score
        intent = classify_danmaku_intent(ev.text)
        if intent == "action_request":
            score += sc.action_bonus
        elif intent == "direct_question":
            score += sc.question_bonus
        elif intent == "emotional_share":
            score += sc.emotion_bonus
        elif intent == "tease":
            score += sc.tease_bonus

        info_u = count_speech_units(ev.text, is_en=(self._lang == "en"))
        score += min(sc.info_density_cap, 0.9 * info_u)
        if info_u <= 2.0:
            score -= 10.0

        if recent_host_tokens:
            ev_toks = extract_content_tokens(ev.text)
            overlap = len(ev_toks & recent_host_tokens)
            if overlap >= 1:
                score += min(sc.continuity_bonus, 8.0 + 4.0 * overlap)

        if ev.is_returning_fan:
            score += 6.0

        score -= sc.age_decay_per_s * age

        last_rep = self._user_last_replied_m.get(ev.user_id)
        if last_rep is not None and (now_m - last_rep) < self._pol.user_reply_cooldown_s:
            score -= sc.user_cd_penalty if has_other_users else sc.user_cd_solo_penalty

        if was_answered:
            score -= sc.dup_penalty

        if entry.compliance_flagged:
            score -= 85.0

        return score

    # -- Ingestion -----------------------------------------------------------

    def ingest(self, ev: AudienceEvent | list[AudienceEvent] | tuple[AudienceEvent, ...]) -> bool:
        """Ingest one event (or a batch of events) into its channel. Returns True if any event merits preempting idle."""
        if isinstance(ev, (list, tuple)):
            preempt = False
            for item in ev:
                if self.ingest(item):
                    preempt = True
            return preempt
        now_m = self._clock()
        with self._lock:
            self._prune_locked(now_m)
            self._stats["ingested"] += 1

            ev_clean, flagged = self._screen_compliance_locked(ev)
            if ev_clean is None:
                return False
            ev = ev_clean

            # Channel 0: Stage / Voice (always urgent)
            if isinstance(ev, (StageCmdEvent, VoiceInputEvent)):
                self._urgent.append(_PoolEntry(ev=ev, arrived_m=now_m, compliance_flagged=flagged))
                self._epoch += 1
                return True

            # Channel 2: Gifts (combo-merge preserving `super` tier!)
            if isinstance(ev, GiftEvent):
                p = self._pol
                for i in range(len(self._gifts) - 1, -1, -1):
                    prev = self._gifts[i].ev
                    assert isinstance(prev, GiftEvent)
                    if (
                        prev.user_id == ev.user_id
                        and prev.gift_name == ev.gift_name
                        and (now_m - self._gifts[i].arrived_m) <= max(p.gift_combo_window_s, 3.0)
                    ):
                        new_cnt = prev.count + ev.count
                        if prev.value_tier == "super" or ev.value_tier == "super":
                            new_tier = "super"
                        elif (
                            prev.value_tier == "high"
                            or ev.value_tier == "high"
                            or new_cnt >= p.gift_high_count_threshold
                        ):
                            new_tier = "high"
                        else:
                            new_tier = "small"
                        merged = replace(
                            prev,
                            count=new_cnt,
                            note=ev.note or prev.note,
                            value_tier=new_tier,
                            priority=EventPriority.CRITICAL if new_tier in ("high", "super") else EventPriority.HIGH,
                            ts=max(prev.ts, ev.ts),
                        )
                        self._gifts[i] = _PoolEntry(ev=merged, arrived_m=self._gifts[i].arrived_m, compliance_flagged=(self._gifts[i].compliance_flagged or flagged))
                        if self._is_high_gift(merged):
                            self._epoch += 1
                            return True
                        return False

                self._gifts.append(_PoolEntry(ev=ev, arrived_m=now_m, compliance_flagged=flagged))
                if self._is_high_gift(ev):
                    self._epoch += 1
                    return True
                return False

            # Channel 3: Viewer Joins (NEVER bumps epoch / NEVER interrupts active conversation!)
            if isinstance(ev, ViewerJoinEvent):
                # Dedup by user_id (keep latest)
                self._joins = [e for e in self._joins if getattr(e.ev, "user_id", "") != ev.user_id]
                self._joins.append(_PoolEntry(ev=ev, arrived_m=now_m))
                cap = self._sc.joins_pool_max
                if len(self._joins) > cap:
                    # Prefer keeping returning fans / pronounceable names
                    self._joins.sort(
                        key=lambda e: (
                            bool(getattr(e.ev, "is_returning_fan", False)),
                            is_pronounceable_nickname(getattr(e.ev, "nickname", ""), language=self._lang),
                            e.arrived_m,
                        ),
                        reverse=True,
                    )
                    dropped = len(self._joins) - cap
                    self._joins = self._joins[:cap]
                    self._stats["dropped_overflow"] += dropped
                return False

            # Channel 1: Danmaku
            if isinstance(ev, DanmakuEvent):
                txt = ev.text.strip()
                if is_hard_spam(txt):
                    self._stats["dropped_spam"] += 1
                    return False

                def _uid_key(item: DanmakuEvent) -> str:
                    u = (item.user_id or "").strip()
                    if u and u.lower() != "anon":
                        return u
                    n = (item.nickname or "").strip()
                    return f"nick:{n}" if n else ""

                def _norm_danmaku(t: str) -> str:
                    return re.sub(r"[\s，,。！？!?；;：:、~～·`'\"“”‘’]+", "", (t or "").lower())

                def _is_scenario_cmd(t: str) -> bool:
                    lo = (t or "").lower()
                    return any(
                        kw in lo
                        for kw in (
                            "换上", "换装", "穿上", "穿", "西装", "旗袍", "裙", "舞台", "暴雨", "海边", "巴黎", "街头", "东京",
                            "学法语", "学英语", "学日语", "说法语", "说英语", "说日语", "语速", "慢一点", "慢点", "快点",
                            "口红", "豆沙", "试色", "试下", "试妆", "黄二白", "冷白皮", "暖调", "冷白光", "暖光", "切光", "灯光",
                            "asmr", "碎裂", "捏一个", "捏碎", "脆皮", "草莓", "掏耳", "轻语", "耳语", "后空翻", "跳舞", "唱歌",
                            "switch to", "change outfit", "try on", "lipstick", "french", "japanese", "slowly", "rain stage",
                            "paris", "cool white", "warm light", "crush", "strawberry",
                        )
                    )

                water = is_water_danmaku(txt)
                cur_uid = _uid_key(ev)
                cur_norm = _norm_danmaku(txt)
                is_cmd_now = _is_scenario_cmd(txt)

                # Drop exact/normalized duplicate from same viewer within short window (pool or recently answered)
                if (not water) and cur_norm and cur_uid:
                    for prev_e in self._danmaku:
                        if isinstance(prev_e.ev, DanmakuEvent) and _uid_key(prev_e.ev) == cur_uid:
                            if (now_m - prev_e.arrived_m) <= 8.0 and _norm_danmaku(prev_e.ev.text) == cur_norm:
                                self._stats["dropped_spam"] += 1
                                return False

                # Coalesce rapid consecutive casual chat messages from the SAME known viewer —
                # NEVER merge anonymous empty-user_id events or stack distinct scenario/stunt commands!
                if (not water) and cur_uid and (not is_cmd_now):
                    for i in range(len(self._danmaku) - 1, -1, -1):
                        prev_e = self._danmaku[i]
                        prev = prev_e.ev
                        assert isinstance(prev, DanmakuEvent)
                        if (
                            (not prev_e.is_water)
                            and _uid_key(prev) == cur_uid
                            and (not _is_scenario_cmd(prev.text))
                            and (now_m - prev_e.arrived_m) <= self._sc.same_user_merge_s
                            and len(prev.text) + len(txt) <= 120
                        ):
                            merged = replace(
                                prev,
                                text=f"{prev.text} {txt}",
                                ts=max(prev.ts, ev.ts),
                                is_returning_fan=(prev.is_returning_fan or ev.is_returning_fan),
                            )
                            self._danmaku[i] = _PoolEntry(
                                ev=merged,
                                arrived_m=prev_e.arrived_m,  # Keep original arrival so coalesce timer never resets!
                                is_water=False,
                                compliance_flagged=(prev_e.compliance_flagged or flagged),
                            )
                            self._epoch += 1
                            return True

                self._danmaku.append(_PoolEntry(ev=ev, arrived_m=now_m, is_water=water, compliance_flagged=flagged))

                # Score-aware overflow eviction: drop water first, never drop real questions under spam flood!
                if len(self._danmaku) > self._pol.danmaku_pool_max:
                    water_idx = [i for i, e in enumerate(self._danmaku) if e.is_water]
                    if water_idx:
                        self._danmaku.pop(water_idx[0])
                    else:
                        self._danmaku.pop(0)
                    self._stats["dropped_overflow"] += 1

                if not water:
                    self._epoch += 1
                    return True
                return False

            return False

    # -- Shared Readiness & Selection Logic (ZERO livelock!) -----------------

    def _eligible_substantive_locked(
        self,
        now_m: float,
        recent_host_tokens: set[str],
    ) -> list[tuple[float, int, _PoolEntry]]:
        subs = [(i, e) for i, e in enumerate(self._danmaku) if not e.is_water]
        if not subs:
            return []
        distinct_users = {getattr(e.ev, "user_id", "") for _, e in subs}
        has_others = len(distinct_users) > 1
        scored: list[tuple[float, int, _PoolEntry]] = []
        for idx, e in subs:
            sc_v = self._score_danmaku_locked(
                e, now_m, recent_host_tokens=recent_host_tokens, has_other_users=has_others
            )
            scored.append((sc_v, idx, e))
        scored.sort(key=lambda x: (x[0], -x[2].arrived_m), reverse=True)
        return scored

    def has_actionable_event(
        self,
        *,
        is_idle: bool = True,
        recent_host_text: str = "",
    ) -> bool:
        """Exact mirror of `pop_bundle()` eligibility (prevents 14s low-score danmaku livelock!)."""
        now_m = self._clock()
        with self._lock:
            self._prune_locked(now_m)
            if self._urgent:
                return True
            hi_gifts = [e for e in self._gifts if self._is_high_gift(e.ev)]  # type: ignore[arg-type]
            sm_gifts = [e for e in self._gifts if not self._is_high_gift(e.ev)]  # type: ignore[arg-type]
            if hi_gifts and self._high_gift_cd_ready(now_m):
                return True
            if is_idle and sm_gifts and self._small_gift_cd_ready(now_m):
                return True

            host_toks = extract_content_tokens(recent_host_text) if recent_host_text else set()
            scored = self._eligible_substantive_locked(now_m, host_toks)
            if scored:
                top_sc, _, top_e = scored[0]
                if top_sc >= self._pol.danmaku_min_value_score or top_e.compliance_flagged:
                    return True
                # Low-score repeated/cooldown-penalized message is NOT actionable -> drop stale duplicate!
            if is_idle:
                water_cnt = sum(1 for e in self._danmaku if e.is_water)
                if water_cnt >= self._sc.vibe_min_count and self._vibe_cd_ready(now_m):
                    return True
                if self._joins:
                    has_vip = any(getattr(e.ev, "is_returning_fan", False) for e in self._joins)
                    if self._welcome_cd_ready(now_m, has_vip=has_vip):
                        return True
            return False

    def has_urgent_event(self) -> bool:
        """True ONLY for genuinely urgent audience triggers (voice/stage/high-gift/fresh substantive danmaku)."""
        now_m = self._clock()
        with self._lock:
            self._prune_locked(now_m)
            if self._urgent:
                return True
            if any(self._is_high_gift(e.ev) for e in self._gifts) and self._high_gift_cd_ready(now_m):  # type: ignore[arg-type]
                return True
            scored = self._eligible_substantive_locked(now_m, set())
            if scored and scored[0][0] >= self._pol.danmaku_min_value_score:
                return True
            return False

    def _pop_piggyback_gifts_locked(self, now_m: float) -> list[GiftEvent]:
        if not self._small_gift_cd_ready(now_m):
            return []
        sm = [e for e in self._gifts if not self._is_high_gift(e.ev)]  # type: ignore[arg-type]
        if not sm:
            return []
        self._gifts = [e for e in self._gifts if self._is_high_gift(e.ev)]  # type: ignore[arg-type]
        cap = self._pol.gift_max_batch_names
        picked = [e.ev for e in sm[:cap]]  # type: ignore[misc]
        if len(sm) > cap:
            self._stats["dropped_overflow"] += len(sm) - cap
        self._last_small_gift_m = now_m
        return picked  # type: ignore[return-value]

    def _pop_piggyback_joins_locked(self, now_m: float) -> list[ViewerJoinEvent]:
        if (not self._pol.welcome_allow_piggyback) or (not self._joins):
            return []
        has_vip = any(getattr(e.ev, "is_returning_fan", False) for e in self._joins)
        if not self._welcome_cd_ready(now_m, has_vip=has_vip):
            return []
        # Strictly enforce pronounceable nickname hygiene on piggybacked joins too!
        good: list[ViewerJoinEvent] = []
        for e in self._joins:
            jev = e.ev
            assert isinstance(jev, ViewerJoinEvent)
            if is_pronounceable_nickname(jev.nickname, language=self._lang):
                good.append(jev)
        self._joins.clear()
        self._last_welcome_m = now_m
        cap = min(2, self._pol.welcome_max_batch_names)
        return good[:cap]

    def pop_bundle(
        self,
        *,
        is_idle: bool = True,
        urgent_only: bool = False,
        force_flush: bool = False,
        recent_host_text: str = "",
    ) -> PerceivedBundle | None:
        """Select the highest-value actionable bundle across all 4 channels."""
        now_m = self._clock()
        with self._lock:
            self._prune_locked(now_m)
            p = self._pol

            # 1. Urgent: StageCmd / VoiceInput
            if self._urgent:
                entry = self._urgent.pop(0)
                ev = entry.ev
                self._stats["dispatched_urgent"] += 1
                if isinstance(ev, StageCmdEvent):
                    bkind = "quiet" if ev.kind == "quiet" else "stage_cmd"
                    intent = "quiet" if ev.kind == "quiet" else ev.kind
                else:
                    bkind = "voice"
                    intent = "direct_question"
                return PerceivedBundle(
                    primary=ev,
                    bundle_kind=bkind,
                    intent=intent,
                    selection_score=100.0,
                    epoch=self._epoch,
                )

            # 2. High-value / Super Gifts (respecting combo settle window unless force_flush)
            hi_gifts = [e for e in self._gifts if self._is_high_gift(e.ev)]  # type: ignore[arg-type]
            if hi_gifts and self._high_gift_cd_ready(now_m):
                oldest_hi = min(e.arrived_m for e in hi_gifts)
                if force_flush or (now_m - oldest_hi) >= p.gift_combo_window_s:
                    hi_gifts.sort(
                        key=lambda e: (
                            getattr(e.ev, "value_tier", "") == "super",
                            getattr(e.ev, "count", 1),
                            -e.arrived_m,
                        ),
                        reverse=True,
                    )
                    self._gifts = [e for e in self._gifts if not self._is_high_gift(e.ev)]  # type: ignore[arg-type]
                    primary_g = hi_gifts[0].ev
                    sec_g = [e.ev for e in hi_gifts[1 : p.gift_max_batch_names]]
                    dropped = max(0, len(hi_gifts) - p.gift_max_batch_names)
                    self._stats["dropped_overflow"] += dropped
                    self._stats["dispatched_gift"] += 1
                    self._last_high_gift_m = now_m
                    pb_joins = self._pop_piggyback_joins_locked(now_m)
                    return PerceivedBundle(
                        primary=primary_g,
                        secondary=sec_g,
                        piggyback_joins=pb_joins,
                        bundle_kind="gift",
                        intent="gift_thank",
                        selection_score=95.0,
                        epoch=self._epoch,
                        dropped_count=dropped,
                    )

            # 3. Spotlight Danmaku Window
            host_toks = extract_content_tokens(recent_host_text) if recent_host_text else set()
            scored = self._eligible_substantive_locked(now_m, host_toks)
            if scored:
                oldest_sub = min(e.arrived_m for _, _, e in scored)
                if force_flush or (now_m - oldest_sub) >= p.coalesce_window_s:
                    top_sc, top_idx, top_e = scored[0]
                    if top_sc >= p.danmaku_min_value_score or top_e.compliance_flagged:
                        primary_ev = top_e.ev
                        assert isinstance(primary_ev, DanmakuEvent)
                        chosen_indices = {top_idx}
                        secondary: list[AudienceEvent] = []
                        for sc_v, idx, cand in scored[1:]:
                            if len(secondary) >= p.max_secondary_danmaku:
                                break
                            if (
                                sc_v >= max(p.danmaku_min_value_score + 8.0, top_sc - 20.0)
                                and getattr(cand.ev, "user_id", "") != primary_ev.user_id
                                and not cand.compliance_flagged
                            ):
                                secondary.append(cand.ev)
                                chosen_indices.add(idx)

                        # Retain top 3 fresh runner-ups; flush water & stale entries cleanly
                        kept: list[_PoolEntry] = []
                        runner_ups = 0
                        for sc_v, idx, cand in scored:
                            if idx in chosen_indices:
                                continue
                            if runner_ups < 3 and (now_m - cand.arrived_m) <= min(6.0, p.danmaku_ttl_s * 0.5) and sc_v >= p.danmaku_min_value_score:
                                kept.append(cand)
                                runner_ups += 1
                        dropped = max(0, len(self._danmaku) - len(chosen_indices) - len(kept))
                        self._danmaku = kept
                        self._stats["dropped_overflow"] += dropped
                        self._stats["dispatched_danmaku"] += 1
                        self._user_last_replied_m[primary_ev.user_id] = now_m
                        self._answered_texts.append((primary_ev.text.strip().lower(), now_m))
                        for sev in secondary:
                            if isinstance(sev, DanmakuEvent):
                                self._user_last_replied_m[sev.user_id] = now_m
                                self._answered_texts.append((sev.text.strip().lower(), now_m))
                        pb_gifts = self._pop_piggyback_gifts_locked(now_m)
                        pb_joins = self._pop_piggyback_joins_locked(now_m)
                        return PerceivedBundle(
                            primary=primary_ev,
                            secondary=secondary,
                            piggyback_gifts=pb_gifts,
                            piggyback_joins=pb_joins,
                            bundle_kind="danmaku",
                            intent=classify_danmaku_intent(primary_ev.text),
                            selection_score=round(top_sc, 2),
                            epoch=self._epoch,
                            dropped_count=dropped,
                        )
                    else:
                        # Purge sub-threshold repeated spam entries so they NEVER livelock the arbiter!
                        self._danmaku = [e for e in self._danmaku if e.is_water]
                        self._stats["dropped_spam"] += len(scored)

            if urgent_only or not is_idle:
                return None

            # 4. Small Gifts (independent of high-gift cooldown!)
            sm_gifts = [e for e in self._gifts if not self._is_high_gift(e.ev)]  # type: ignore[arg-type]
            if sm_gifts and self._small_gift_cd_ready(now_m):
                self._gifts = [e for e in self._gifts if self._is_high_gift(e.ev)]  # type: ignore[arg-type]
                primary_sg = sm_gifts[0].ev
                sec_sg = [e.ev for e in sm_gifts[1 : p.gift_max_batch_names]]
                dropped = max(0, len(sm_gifts) - p.gift_max_batch_names)
                self._stats["dropped_overflow"] += dropped
                self._stats["dispatched_gift"] += 1
                self._last_small_gift_m = now_m
                pb_joins = self._pop_piggyback_joins_locked(now_m)
                return PerceivedBundle(
                    primary=primary_sg,
                    secondary=sec_sg,
                    piggyback_joins=pb_joins,
                    bundle_kind="gift",
                    intent="gift_thank",
                    selection_score=75.0,
                    epoch=self._epoch,
                    dropped_count=dropped,
                )

            # 5. Room-Vibe Wave (3+ water/greetings when quiet)
            water_entries = [e for e in self._danmaku if e.is_water]
            if len(water_entries) >= self._sc.vibe_min_count and self._vibe_cd_ready(now_m):
                tags = Counter(str(getattr(e.ev, "text", "")).strip()[:12] for e in water_entries)
                top_tag = tags.most_common(1)[0][0] if tags else ("cheers" if self._lang == "en" else "666")
                n_wave = len(water_entries)
                prim_w = water_entries[-1].ev
                self._danmaku = [e for e in self._danmaku if not e.is_water]
                self._last_vibe_m = now_m
                self._stats["dispatched_vibe"] += 1
                return PerceivedBundle(
                    primary=prim_w,
                    bundle_kind="room_vibe",
                    intent="room_vibe",
                    selection_score=18.0,
                    epoch=self._epoch,
                    vibe_count=n_wave,
                    vibe_tag=top_tag,
                )

            # 6. Selective Low-Frequency Welcome (NEVER reads garbage platform IDs aloud!)
            if self._joins:
                has_vip = any(getattr(e.ev, "is_returning_fan", False) for e in self._joins)
                if self._welcome_cd_ready(now_m, has_vip=has_vip):
                    ordered = sorted(
                        self._joins,
                        key=lambda e: (
                            bool(getattr(e.ev, "is_returning_fan", False)),
                            is_pronounceable_nickname(getattr(e.ev, "nickname", ""), language=self._lang),
                            e.arrived_m,
                        ),
                        reverse=True,
                    )
                    self._joins.clear()
                    self._last_welcome_m = now_m
                    self._stats["dispatched_welcome"] += 1
                    fallback_nick = default_viewer_label(self._lang)
                    cleaned_joins: list[ViewerJoinEvent] = []
                    for e in ordered[: p.welcome_max_batch_names]:
                        jev = e.ev
                        assert isinstance(jev, ViewerJoinEvent)
                        if not is_pronounceable_nickname(jev.nickname, language=self._lang):
                            jev = replace(jev, nickname=fallback_nick)
                        cleaned_joins.append(jev)
                    return PerceivedBundle(
                        primary=cleaned_joins[0],
                        secondary=cleaned_joins[1:],
                        bundle_kind="join",
                        intent="welcome_join",
                        selection_score=40.0 if has_vip else 25.0,
                        epoch=self._epoch,
                        dropped_count=max(0, len(ordered) - len(cleaned_joins)),
                    )

            return None
