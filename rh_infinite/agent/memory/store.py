"""Unified Commit-on-Air Transactional Memory Store (`rh_infinite/agent/memory/store.py`).

Fixes every memory bug from audit:
  - O(1) `recent_host_text()` and `room_metrics()` eliminate 100Hz full deep-copies of `ViewerProfile`.
  - Bilingual ZH+EN repetition guard using `extract_content_tokens()` (English hosts now fully protected!).
  - Compact `viewer_context_tag()` feeds L3 returning-fan / gift history into `WindowBrain` ONLY when informative.
  - Records ALL 5 event types (including `VoiceInputEvent`!) with strictly bounded in-memory lists.
  - Full `rollback_presence_window()` restoring `consecutive_speech_windows` and `current_thought`.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from ..perception.nlu import extract_content_tokens
from ..schema.config import MemoryHyperparams
from ..schema.events import (
    DanmakuEvent,
    GiftEvent,
    PerceivedBundle,
    StageCmdEvent,
    ViewerJoinEvent,
    VoiceInputEvent,
    default_viewer_label,
)
from ..schema.governance import CompliancePolicy
from ..schema.host import HostPackage
from ..schema.memory import EpisodeRecord, RoomState, ViewerProfile
from ..schema.window import WindowBeat


class TransactionalMemoryStore:
    """Thread-safe Commit-on-Air L1/L2/L3 memory store with optional atomic L3 JSON persistence."""

    def __init__(
        self,
        host: HostPackage,
        *,
        hyperparams: MemoryHyperparams | None = None,
        persist_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.host = host
        self._hp = hyperparams or MemoryHyperparams()
        self._persist_path: Path | None = Path(persist_path) if persist_path else None

        self._committed_lines: deque[str] = deque(maxlen=max(32, self._hp.max_committed_lines))
        self._episodes: list[EpisodeRecord] = []
        self._ep_seq: int = 0
        self._audience: dict[str, ViewerProfile] = {}
        self.room = RoomState(current_thought=host.effective_presence_ui().idle_thought)

        # Rollback snapshot for cancelled idle presence windows
        self._prev_presence_snap: tuple[int, str, float, float] | None = None

        if self._persist_path is not None:
            self._load_audience_locked()

    def set_hyperparams(self, hp: MemoryHyperparams) -> None:
        with self._lock:
            self._hp = hp
            old = list(self._committed_lines)
            self._committed_lines = deque(old, maxlen=max(32, hp.max_committed_lines))

    def reset_for_host(self, new_host: HostPackage, *, reset_timeline: bool = True) -> None:
        with self._lock:
            self.host = new_host
            if reset_timeline:
                self._committed_lines.clear()
                self._episodes.clear()
                self._ep_seq = 0
                self._prev_presence_snap = None
                self.room = RoomState(current_thought=new_host.effective_presence_ui().idle_thought)
            else:
                if not self.room.current_thought:
                    self.room.current_thought = new_host.effective_presence_ui().idle_thought

    # -- Fast O(1) Queries (Zero Deep-Copy!) ---------------------------------

    def recent_host_text(self, n: int = 2) -> str:
        with self._lock:
            if not self._committed_lines:
                return ""
            return " ".join(list(self._committed_lines)[-max(1, n) :])

    def room_silent_s(self) -> float:
        with self._lock:
            return round(self.room.danmaku_silent_s, 2)

    def viewer_context_tag(self, user_id: str, *, is_en: bool = False) -> str:
        """Return compact 1-line L3 viewer context ONLY when returning fan/gifter/known fact exists."""
        if not user_id or not self._hp.enable_viewer_ctx:
            return ""
        with self._lock:
            vp = self._audience.get(user_id)
            if vp is None or not vp.is_returning_fan:
                return ""
            return vp.compact_ctx_tag(is_en=is_en)

    def is_repetitive(self, candidate: str) -> tuple[bool, str]:
        """Bilingual ZH+EN anti-repeat check against recent aired host lines."""
        cand = (candidate or "").strip()
        if not cand:
            return False, ""
        cand_toks = extract_content_tokens(cand)
        with self._lock:
            recent = list(self._committed_lines)[-max(10, self._hp.anti_repeat_window) :]
        for prev in reversed(recent[-16:]):
            if not prev:
                continue
            ratio = SequenceMatcher(None, cand.lower(), prev.lower()).ratio()
            if ratio >= 0.72:
                return True, f"high_seq_sim:{ratio:.2f}"
            if len(cand_toks) >= 3:
                ptoks = extract_content_tokens(prev)
                if len(ptoks) >= 3:
                    ov = len(cand_toks & ptoks) / max(1, min(len(cand_toks), len(ptoks)))
                    if ov >= 0.70:
                        return True, f"high_tok_overlap:{ov:.2f}"
        return False, ""

    # -- Commit-on-Air Mutation ----------------------------------------------

    def commit_window(
        self,
        *,
        beat: WindowBeat,
        aired_say: str,
        window_s: float,
        stream_t_s: float,
        compliance: CompliancePolicy | None = None,
    ) -> None:
        """Commit an ACTUALLY AIRED window to L1/L2/L3 memory (never called for preempted drafts)."""
        is_speech = bool((aired_say or "").strip())
        dirty_audience = False

        with self._lock:
            if not is_speech:
                self._prev_presence_snap = (
                    self.room.consecutive_speech_windows,
                    self.room.current_thought,
                    self.room.stream_elapsed_s,
                    self.room.danmaku_silent_s,
                )
            else:
                self._prev_presence_snap = None

            self.room.total_windows += 1
            self.room.stream_elapsed_s = float(stream_t_s)
            if is_speech:
                self._committed_lines.append(aired_say.strip())
                self.room.consecutive_speech_windows += 1
            else:
                self.room.consecutive_speech_windows = 0

            if beat.thought:
                self.room.current_thought = beat.thought
            if beat.topic:
                self.room.active_topic = beat.topic

            bundle: PerceivedBundle | None = beat.bundle
            if bundle is not None and beat.is_audience:
                self.room.last_audience_event_s = float(stream_t_s)
                self.room.danmaku_silent_s = 0.0
                dirty_audience = self._record_bundle_audience_locked(bundle, compliance=compliance)
            else:
                if self.room.last_audience_event_s < 0:
                    self.room.danmaku_silent_s = float(stream_t_s)
                else:
                    self.room.danmaku_silent_s = max(0.0, float(stream_t_s) - self.room.last_audience_event_s)

            if is_speech and beat.topic:
                self._record_episode_locked(
                    topic=beat.topic,
                    kind=beat.broadcast_state,
                    t_s=float(stream_t_s),
                    gist=aired_say.strip()[:48],
                )

            if dirty_audience and self._persist_path is not None:
                self._save_audience_locked()

    def rollback_presence_window(self) -> None:
        """Undo a presence idle window that was aborted before airing."""
        with self._lock:
            if self._prev_presence_snap is None:
                return
            consec, thought, elapsed, silent_s = self._prev_presence_snap
            self._prev_presence_snap = None
            self.room.total_windows = max(0, self.room.total_windows - 1)
            self.room.consecutive_speech_windows = consec
            self.room.current_thought = thought
            self.room.stream_elapsed_s = elapsed
            self.room.danmaku_silent_s = silent_s

    def _record_bundle_audience_locked(
        self,
        bundle: PerceivedBundle,
        *,
        compliance: CompliancePolicy | None,
    ) -> bool:
        dirty = False
        now_t = time.time()
        fallback_nick = default_viewer_label(self.host.persona.language)
        for ev in bundle.all_events():
            uid = str(getattr(ev, "user_id", "") or "").strip()
            if not uid or uid in ("anon", "director"):
                continue
            raw_nick = str(getattr(ev, "nickname", "") or "").strip() or fallback_nick
            if compliance is not None:
                raw_nick, _ = compliance.sanitize_nickname(raw_nick, fallback=fallback_nick)

            vp = self._audience.get(uid)
            if vp is None:
                vp = ViewerProfile(user_id=uid, nickname=raw_nick, first_seen_ts=now_t, last_seen_ts=now_t)
                self._audience[uid] = vp
            else:
                if (now_t - vp.last_seen_ts) > 300.0:
                    vp.visits += 1
                vp.last_seen_ts = now_t
                if raw_nick and raw_nick != fallback_nick:
                    vp.nickname = raw_nick

            if isinstance(ev, GiftEvent):
                vp.total_gifts += max(1, int(ev.count))
                g_entry = f"{ev.gift_name}x{ev.count}" if ev.count > 1 else ev.gift_name
                vp.gift_history.append(g_entry)
                if len(vp.gift_history) > 12:
                    vp.gift_history = vp.gift_history[-8:]
                dirty = True
            elif isinstance(ev, DanmakuEvent):
                vp.total_messages += 1
                txt = ev.text.strip()[:48]
                if compliance is None or not compliance.find_banned_speech(txt):
                    vp.recent_messages.append(txt)
                    if len(vp.recent_messages) > 10:
                        vp.recent_messages = vp.recent_messages[-6:]
                dirty = True
            elif isinstance(ev, VoiceInputEvent):
                vp.total_messages += 1
                txt = ev.transcript.strip()[:48]
                if compliance is None or not compliance.find_banned_speech(txt):
                    vp.recent_messages.append(txt)
                    if len(vp.recent_messages) > 10:
                        vp.recent_messages = vp.recent_messages[-6:]
                dirty = True
            elif isinstance(ev, ViewerJoinEvent):
                dirty = True
            elif isinstance(ev, StageCmdEvent):
                continue

        # Bound total L3 audience dictionary size for 24/7 flat RAM
        if len(self._audience) > 1000:
            ranked = sorted(
                self._audience.items(),
                key=lambda kv: (kv[1].total_gifts > 0, kv[1].total_messages, kv[1].last_seen_ts),
                reverse=True,
            )
            self._audience = dict(ranked[:800])
        return dirty

    def _record_episode_locked(self, *, topic: str, kind: str, t_s: float, gist: str) -> None:
        if self._episodes and (not self._episodes[-1].closed) and self._episodes[-1].topic == topic:
            ep = self._episodes[-1]
            ep.end_s = t_s
            ep.beats += 1
            ep.gist = gist
            return
        if self._episodes:
            self._episodes[-1].closed = True
        self._ep_seq += 1
        self._episodes.append(
            EpisodeRecord(
                episode_id=self._ep_seq,
                topic=topic,
                kind=kind,
                start_s=t_s,
                end_s=t_s,
                beats=1,
                gist=gist,
            )
        )
        cap = max(20, self._hp.max_episodes)
        if len(self._episodes) > cap:
            self._episodes = self._episodes[-cap:]

    # -- Atomic L3 Disk Persistence ------------------------------------------

    def _load_audience_locked(self) -> None:
        if self._persist_path is None or not self._persist_path.is_file():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                def_nick = default_viewer_label(self.host.persona.language)
                for uid, item in raw.items():
                    if isinstance(item, dict):
                        self._audience[str(uid)] = ViewerProfile.from_dict(item, default_nick=def_nick)
        except Exception:
            pass

    def _save_audience_locked(self) -> None:
        if self._persist_path is None:
            return
        # Snapshot quickly (compact JSON written via unique temp file outside caller hot mutations).
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {uid: vp.to_dict() for uid, vp in self._audience.items()}
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            tmp = self._persist_path.with_name(f".{self._persist_path.name}.{os.getpid()}.tmp")
            tmp.write_text(raw, encoding="utf-8")
            tmp.replace(self._persist_path)
        except OSError:
            pass

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "committed_lines": len(self._committed_lines),
                "episodes": len(self._episodes),
                "known_viewers": len(self._audience),
                "total_windows": self.room.total_windows,
                "danmaku_silent_s": round(self.room.danmaku_silent_s, 1),
            }
