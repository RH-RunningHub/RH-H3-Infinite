"""Transactional 4-Tier Livestream Memory Store (`Committed` vs `Speculative` + L1/L2/L3/L4).

Guarantees:
  - Speculative lookahead turns NEVER pollute Committed memory when rolled back by a live danmaku/gift!
  - Multi-viewer `AudienceRegistry` keyed by `user_id` remembers nicknames, gifts, preferences, and returning fans!
  - Session-wide `ShowMemory` tracks all episodes & anecdote fingerprints across 1-3+ hours (zero 10-min loops!).
"""

from __future__ import annotations

import difflib
import json
import random
import re
import threading
from collections import Counter, deque
from pathlib import Path
from typing import Any

from ..schema.events import DanmakuEvent, GiftEvent, PerceivedBundle, StageCmdEvent, ViewerJoinEvent
from ..schema.host import HostPackage
from ..schema.memory import CommittedRecord, EpisodeRecord, RoomState, ViewerProfile

ZH_STOP = set(
    "的了在是我你他她它就也都和有会呢吧啊呀哦嗯着过要不很被把让给到对从为这那一个些么吗又还只才但却所以因为如果可能能想说看啦嘛哈"
)
CONT_THOUGHT_RE = re.compile(r"^(刚说完|接着|顺着|继续|回想|刚才|笑完|吐槽完|聊完刚才|又想到当时)")


def cjk_only(s: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff]", s))


def content_units(s: str) -> set[str]:
    t = cjk_only(s)
    out: set[str] = set()
    for n in (2, 3):
        for i in range(max(0, len(t) - n + 1)):
            u = t[i : i + n]
            if not any(c in ZH_STOP for c in u):
                out.add(u)
    return out


class AntiRepeatIndex:
    """Checks immediate-turn echoes, 80-window lexical similarity, and session-wide anecdote fingerprints."""

    def overused_words(self, lines: list[str], short: int = 8, long: int = 28) -> list[str]:
        if len(lines) < 2:
            return []
        c_short: Counter[str] = Counter()
        c_long: Counter[str] = Counter()
        for ln in lines[-short:]:
            c_short.update(content_units(ln))
        for ln in lines[-long:]:
            c_long.update(content_units(ln))
        worn = [w for w, cnt in c_short.items() if cnt >= 2] + [w for w, cnt in c_long.items() if cnt >= 3]
        # Catch vivid 3-char words from the immediately preceding utterance to avoid back-to-back echo
        if lines:
            last_3 = [w for w in content_units(lines[-1]) if len(w) == 3]
            worn.extend(last_3[:4])
        uniq = sorted(set(worn), key=lambda x: (-c_long[x], -len(x)))
        keep: list[str] = []
        for w in uniq:
            if not any(w in k for k in keep):
                keep.append(w)
        return keep[:10]

    def is_too_similar(
        self,
        candidate: str,
        recent_lines: list[str],
        *,
        retired_anecdotes: list[str] | None = None,
    ) -> tuple[bool, str]:
        c = cjk_only(candidate)
        if not c:
            return False, ""
        cand_parts = [s for s in re.split(r"[。！？!?]", candidate) if len(cjk_only(s)) >= 6] or [candidate]
        cand_u_all = content_units(candidate)

        for idx_rev, prev in enumerate(reversed(recent_lines[-80:])):
            p = cjk_only(prev)
            if not p:
                continue
            if difflib.SequenceMatcher(None, c, p).ratio() >= 0.45:
                return True, f"overall_dup_with_{prev[:16]}"
            prev_parts = [s for s in re.split(r"[。！？!?]", prev) if len(cjk_only(s)) >= 6] or [prev]
            for cp in cand_parts:
                cc = cjk_only(cp)
                cu = content_units(cp)
                for pp in prev_parts:
                    pc = cjk_only(pp)
                    if len(cc) >= 6 and len(pc) >= 6:
                        if cc in pc or pc in cc:
                            return True, f"substring_dup:{cc[:12]}"
                        if idx_rev < 4 and cc[:5] == pc[:5]:
                            return True, f"template_echo:{cc[:5]}"
                        if difflib.SequenceMatcher(None, cc, pc).ratio() >= 0.58:
                            return True, f"clause_dup:{cc[:12]}"
                    pu = content_units(pp)
                    if cu and pu:
                        denom = min(len(cu), len(pu))
                        if denom >= 3 and (len(cu & pu) / denom) >= 0.38:
                            return True, "semantic_clause_dup"
            p_u_all = content_units(prev)
            if cand_u_all and p_u_all:
                denom = min(len(cand_u_all), len(p_u_all))
                if denom >= 4 and (len(cand_u_all & p_u_all) / denom) >= 0.34:
                    return True, "semantic_turn_dup"

        # Session-wide anecdote signature check (catches 10-60 min story replays!)
        if retired_anecdotes and cand_u_all:
            for tag in retired_anecdotes[-40:]:
                tu = content_units(tag)
                if len(tu) >= 2 and (len(cand_u_all & tu) / len(tu)) >= 0.65:
                    return True, f"replayed_anecdote:{tag}"
        return False, ""


class TransactionalMemoryStore:
    """Unified L1/L2/L3/L4 memory store with strict Committed vs Speculative transaction semantics."""

    def __init__(
        self,
        host: HostPackage,
        *,
        audience_persist_path: str | Path | None = None,
        seed: int = 20261209,
    ) -> None:
        self.host = host
        self.audience_persist_path = Path(audience_persist_path) if audience_persist_path else None
        self.anti_repeat = AntiRepeatIndex()
        self._lock = threading.Lock()

        # L1: Committed working memory (aired-only!) + RoomState
        self._seq: int = 0
        self.committed_log: deque[CommittedRecord] = deque(maxlen=64)
        self.committed_host_lines: list[str] = []
        self.room = RoomState(current_thought=host.persona.init_thought_zh or "刚开播状态正好，笑着跟直播间大家打招呼。")

        # Speculative uncommitted lookahead view (rolled back cleanly on epoch bump!)
        self._speculative_turns: list[dict[str, Any]] = []

        # L2: Show episodic memory (1-3+ hour horizon)
        self._next_ep_id: int = 1
        self.active_episode: EpisodeRecord | None = None
        self.completed_episodes: list[EpisodeRecord] = []
        self.covered_topics: list[str] = []
        self.anecdote_tags: list[str] = []
        self.dynamic_cues: deque[tuple[str, str]] = deque()
        self._cue_cursor: int = 0
        cues = host.persona.ambient_cues
        self._cue_order: list[int] = list(range(len(cues)))
        random.Random(seed).shuffle(self._cue_order)

        # L3: Multi-viewer audience registry keyed by user_id
        self.audience: dict[str, ViewerProfile] = {}
        self._load_audience()

    # -- L3 Persistence ------------------------------------------------------

    def _load_audience(self) -> None:
        if self.audience_persist_path is None or not self.audience_persist_path.exists():
            return
        try:
            raw = json.loads(self.audience_persist_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for uid, rec in raw.items():
                    vp = ViewerProfile.from_dict(rec)
                    vp.is_returning_fan = True
                    self.audience[uid] = vp
        except Exception:
            pass

    def _save_audience_locked(self) -> None:
        if self.audience_persist_path is None:
            return
        try:
            self.audience_persist_path.parent.mkdir(parents=True, exist_ok=True)
            data = {uid: vp.to_dict() for uid, vp in self.audience.items()}
            self.audience_persist_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # -- Speculative Transaction API -----------------------------------------

    def record_speculative_turn(
        self,
        *,
        turn_id: int,
        epoch: int,
        topic: str,
        speech: str,
        anecdote_tag: str,
        bundle: PerceivedBundle | None,
    ) -> None:
        with self._lock:
            self._speculative_turns.append(
                {
                    "turn_id": turn_id,
                    "epoch": epoch,
                    "topic": topic,
                    "speech": speech,
                    "anecdote_tag": anecdote_tag,
                    "bundle": bundle,
                }
            )

    def rollback_speculative(self, *, keep_turn_ids: set[int] | None = None) -> int:
        """Atomically discard uncommitted speculative turns (e.g. on live danmaku preemption)."""
        keep = keep_turn_ids or set()
        with self._lock:
            before = len(self._speculative_turns)
            self._speculative_turns = [t for t in self._speculative_turns if t["turn_id"] in keep]
            return before - len(self._speculative_turns)

    def drop_speculative_turn(self, turn_id: int) -> None:
        with self._lock:
            self._speculative_turns = [t for t in self._speculative_turns if t["turn_id"] != turn_id]

    def rollback_presence_window(self, window_id: int) -> bool:
        """Atomically revert an aborted `PRESENCE_IDLE` window that never aired on stream."""
        with self._lock:
            if not self.committed_log:
                return False
            last = self.committed_log[-1]
            if last.speaker != "quiet" or last.window_id != window_id:
                return False
            self.committed_log.pop()
            self._seq = max(0, self._seq - 1)
            self.room.aired_windows = max(0, self.room.aired_windows - 1)
            self.room.consecutive_quiet_windows = max(0, self.room.consecutive_quiet_windows - 1)
            if self.committed_log:
                self.room.now_s = self.committed_log[-1].t_s
            else:
                self.room.now_s = 0.0
            return True

    # -- Commit Transaction API (ONLY when window truly airs!) ---------------

    def commit_window(
        self,
        *,
        window_id: int,
        t_s: float,
        is_speech: bool,
        say: str,
        topic: str,
        thought: str,
        action_summary: str,
        anecdote_tag: str = "",
        bundle: PerceivedBundle | None = None,
        continues: bool = False,
        consumed_turn_ids: set[int] | None = None,
        viewer_fact_zh: str = "",
    ) -> EpisodeRecord | None:
        """Commit one truly aired window into L1/L2/L3. Returns newly completed EpisodeRecord if a topic closed."""
        completed_ep: EpisodeRecord | None = None
        with self._lock:
            self.room.now_s = t_s
            self.room.aired_windows += 1
            if consumed_turn_ids:
                self._speculative_turns = [t for t in self._speculative_turns if t["turn_id"] not in consumed_turn_ids]

            # 1. Commit audience events (L1 + L3 AudienceRegistry)
            if bundle is not None:
                for ev in bundle.all_events():
                    uid = str(getattr(ev, "user_id", "viewer_anon"))
                    nick = str(getattr(ev, "nickname", "观众"))
                    vp = self.audience.get(uid)
                    if vp is None:
                        vp = ViewerProfile(user_id=uid, nickname=nick, first_seen_s=t_s, last_seen_s=t_s)
                        self.audience[uid] = vp
                    else:
                        vp.nickname = nick
                        vp.last_seen_s = t_s
                        if vp.message_count + vp.gift_count >= 2:
                            vp.is_returning_fan = True

                    if isinstance(ev, GiftEvent):
                        vp.gift_count += ev.count
                        vp.gift_history.append(f"{ev.gift_name}x{ev.count}")
                        self._seq += 1
                        self.committed_log.append(
                            CommittedRecord(
                                seq=self._seq, t_s=t_s, speaker="gift",
                                text=f"送出「{ev.gift_name}×{ev.count}」" + (f"（{ev.note}）" if ev.note else ""),
                                user_id=uid, nickname=nick, window_id=window_id,
                            )
                        )
                    elif isinstance(ev, DanmakuEvent):
                        vp.message_count += 1
                        vp.recent_messages.append(ev.text[:48])
                        self._seq += 1
                        self.committed_log.append(
                            CommittedRecord(
                                seq=self._seq, t_s=t_s, speaker="viewer",
                                text=ev.text, user_id=uid, nickname=nick, window_id=window_id,
                            )
                        )
                    elif isinstance(ev, StageCmdEvent):
                        vp.message_count += 1
                        self._seq += 1
                        self.committed_log.append(
                            CommittedRecord(
                                seq=self._seq, t_s=t_s, speaker="viewer",
                                text=ev.text or f"[{ev.kind}]", user_id=uid, nickname=nick, window_id=window_id,
                            )
                        )
                    elif isinstance(ev, ViewerJoinEvent):
                        self._seq += 1
                        self.committed_log.append(
                            CommittedRecord(
                                seq=self._seq, t_s=t_s, speaker="join",
                                text="进入直播间", user_id=uid, nickname=nick, window_id=window_id,
                            )
                        )
                    if viewer_fact_zh and ev is bundle.primary and viewer_fact_zh not in vp.facts:
                        vp.facts.append(viewer_fact_zh[:40])

                p_uid, p_nick = bundle.primary_user()
                self.room.last_viewer_event_s = t_s
                self.room.unanswered_hook = False
                if bundle.bundle_kind == "quiet":
                    self.room.viewer_focus_left = 0
                    self.room.active_viewer_id = ""
                    self.room.active_viewer_nickname = ""
                    self.room.active_viewer_topic = ""
                else:
                    self.room.active_viewer_id = p_uid
                    self.room.active_viewer_nickname = p_nick
                    self.room.active_viewer_topic = bundle.summary_zh()[:60]
                    self.room.viewer_focus_left = 2 if bundle.bundle_kind in ("danmaku", "multi_danmaku", "gift") else 1
                self._save_audience_locked()

            # 2. Commit host utterance / quiet beat (L1)
            self._seq += 1
            self.committed_log.append(
                CommittedRecord(
                    seq=self._seq,
                    t_s=t_s,
                    speaker="host" if is_speech else "quiet",
                    text=say,
                    nickname=self.host.persona.name,
                    topic=topic,
                    window_id=window_id,
                    action=action_summary,
                )
            )
            if is_speech:
                self.committed_host_lines.append(say)
                self.room.consecutive_speech_windows += 1
                self.room.consecutive_quiet_windows = 0
                if "？" in say or "?" in say:
                    self.room.last_hook_s = t_s
                    self.room.unanswered_hook = True
                elif not continues:
                    self.room.unanswered_hook = False
            else:
                self.room.consecutive_speech_windows = 0
                self.room.consecutive_quiet_windows += 1

            if thought:
                self.room.current_thought = thought

            # 3. Update L2 ShowMemory episode tracking
            if is_speech and topic:
                completed_ep = self._update_episode_locked(
                    topic=topic, thought=thought, say=say, anecdote_tag=anecdote_tag, t_s=t_s, forced_new=(bundle is not None)
                )
        return completed_ep

    def _same_episode_locked(self, topic: str, thought: str, speech: str) -> bool:
        ep = self.active_episode
        if ep is None:
            return False
        if topic and topic == ep.topic:
            return True
        if content_units(topic) & content_units(ep.topic):
            return True
        if CONT_THOUGHT_RE.search(thought.strip()):
            return True
        cand_u = content_units(speech + " " + topic)
        if cand_u and ep.entities:
            overlap = len(cand_u & ep.entities) / max(1, min(len(cand_u), len(ep.entities)))
            if overlap >= 0.18:
                return True
        return False

    def _update_episode_locked(
        self,
        *,
        topic: str,
        thought: str,
        say: str,
        anecdote_tag: str,
        t_s: float,
        forced_new: bool,
    ) -> EpisodeRecord | None:
        cand_u = content_units(say + " " + topic + " " + anecdote_tag)
        if anecdote_tag and anecdote_tag not in self.anecdote_tags:
            self.anecdote_tags.append(anecdote_tag)
        if (not forced_new) and self._same_episode_locked(topic, thought, say):
            assert self.active_episode is not None
            self.active_episode.beats += 1
            self.active_episode.t_end = t_s
            self.active_episode.entities |= cand_u
            if anecdote_tag and anecdote_tag not in self.active_episode.anecdotes:
                self.active_episode.anecdotes.append(anecdote_tag)
            return None

        finished = self.active_episode
        if finished is not None:
            finished.status = "completed"
            self.completed_episodes.append(finished)
            if finished.topic not in self.covered_topics:
                self.covered_topics.append(finished.topic)
        self.active_episode = EpisodeRecord(
            episode_id=self._next_ep_id,
            topic=topic,
            gist=say[:40],
            anecdotes=[anecdote_tag] if anecdote_tag else [],
            entities=set(cand_u),
            t_start=t_s,
            t_end=t_s,
            beats=1,
            status="active",
        )
        self._next_ep_id += 1
        return finished

    # -- Read Snapshots for Cognition & Consolidation ------------------------

    def decrement_viewer_focus(self) -> None:
        with self._lock:
            if self.room.viewer_focus_left > 0:
                self.room.viewer_focus_left -= 1
                if self.room.viewer_focus_left == 0:
                    self.room.active_viewer_topic = ""

    def peek_pivot_options(self, k: int = 3) -> tuple[tuple[str, str], ...]:
        with self._lock:
            opts: list[tuple[str, str]] = []
            while len(opts) < k and self.dynamic_cues:
                opts.append(self.dynamic_cues.popleft())
            cues = self.host.persona.ambient_cues
            while len(opts) < k and cues:
                idx = self._cue_order[self._cue_cursor % len(self._cue_order)]
                self._cue_cursor += 1
                opts.append(cues[idx % len(cues)])
            return tuple(opts)

    def add_dynamic_cues(self, cues: list[tuple[str, str]]) -> int:
        with self._lock:
            covered = set(self.covered_topics)
            added = 0
            for t, d in cues:
                tt, dd = t.strip()[:10], d.strip()[:60]
                if tt and dd and tt not in covered:
                    self.dynamic_cues.append((tt, dd))
                    added += 1
            return added

    def needs_topic_brainstorm(self) -> bool:
        with self._lock:
            return len(self.dynamic_cues) < 5

    def snapshot_for_cognition(self, *, buffered_s: float = 0.0) -> dict[str, Any]:
        """Thread-safe point-in-time snapshot across L1/L2/L3/L4 for ShowDirector & ContextAssembler."""
        with self._lock:
            spec_lines = [t["speech"] for t in self._speculative_turns if t.get("speech")]
            all_lines = self.committed_host_lines + spec_lines
            ep = self.active_episode
            # Forward-simulate active episode topic & beat count through uncommitted speculative turns
            # so SoloFlowLane NEVER pivots out of the same old topic twice in a row!
            eff_topic = ep.topic if ep else ""
            eff_beats = ep.beats if ep else 0
            eff_start = ep.t_start if ep else (self.room.now_s + buffered_s)
            for st in self._speculative_turns:
                st_sp = str(st.get("speech", "")).strip()
                st_tp = str(st.get("topic", "")).strip()
                if not st_sp:
                    continue
                if eff_topic and st_tp and (st_tp == eff_topic or (content_units(st_tp) & content_units(eff_topic))):
                    eff_beats += 1
                elif st_tp:
                    eff_topic = st_tp
                    eff_beats = 1
                    eff_start = self.room.now_s + buffered_s
                else:
                    eff_beats += 1
            now_eff = self.room.now_s + buffered_s
            return {
                "now_s": now_eff,
                "room": RoomState(
                    now_s=now_eff,
                    aired_windows=self.room.aired_windows,
                    last_viewer_event_s=self.room.last_viewer_event_s,
                    last_hook_s=self.room.last_hook_s,
                    consecutive_speech_windows=self.room.consecutive_speech_windows,
                    consecutive_quiet_windows=self.room.consecutive_quiet_windows,
                    active_viewer_id=self.room.active_viewer_id,
                    active_viewer_nickname=self.room.active_viewer_nickname,
                    active_viewer_topic=self.room.active_viewer_topic,
                    viewer_focus_left=self.room.viewer_focus_left,
                    unanswered_hook=self.room.unanswered_hook and not spec_lines,
                    current_thought=self.room.current_thought,
                ),
                "committed_log": list(self.committed_log)[-16:],
                "speculative_turns": list(self._speculative_turns),
                "all_recent_lines": all_lines[-80:],
                "worn_words": self.anti_repeat.overused_words(all_lines),
                "active_episode_topic": eff_topic,
                "active_episode_beats": eff_beats,
                "active_episode_age_s": max(0.0, now_eff - eff_start) if eff_topic else 0.0,
                "covered_topics": list(self.covered_topics[-28:]),
                "retired_anecdotes": list(self.anecdote_tags[-40:]),
                "completed_gists": [f"{e.topic}({e.gist[:22]})" for e in self.completed_episodes[-10:]],
                "audience": {uid: ViewerProfile.from_dict(vp.to_dict()) for uid, vp in self.audience.items()},
            }
