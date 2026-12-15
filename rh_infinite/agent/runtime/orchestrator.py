"""3-Lane Asynchronous Real-Time Livestream Host Runtime (`rh_infinite/agent/runtime/orchestrator.py`).

Supports BOTH broadcast modes seamlessly on the same modular backbone (switchable live at runtime!):
  - `BroadcastMode.PASSIVE` (default):
      * Idle / no viewer interaction -> 0-LLM Living Presence (`PRESENCE_IDLE`, `stack_silent, nca=0`)
        with smooth post-speech Afterglow and 4-state micro-presence cycle.
      * Viewer interaction arrives -> `FastReplyLane` realizes ONE coherent, variable-length reaction
        (10–130+ chars, zero fixed turn count, locked voice tone) and streams it freely across as many
        continuous 4.25s windows as needed before settling naturally back into Living Presence!
  - `BroadcastMode.PROACTIVE` (preserved continuous autonomous broadcast):
      * Keeps 7–10s of natural continuous solo lookahead ready with 0ms seam stall and Epoch preemption.
"""

from __future__ import annotations

import copy
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..cognition.affect import AffectModel
from ..cognition.critique import CritiqueGate
from ..cognition.director import ShowDirector
from ..cognition.presence_planner import PresenceArcPlanner
from ..cognition.realizer import HostRealizer
from ..compiler.h3_compiler import H3PromptCompiler
from ..grounding.loader import load_host_package
from ..memory.assembler import ContextAssembler
from ..memory.consolidator import AsyncShowConsolidator
from ..memory.store import TransactionalMemoryStore
from ..perception.arbiter import BroadcastArbiter
from ..perception.bus import PerceptionBus
from ..schema.events import EngineFeedbackEvent, EventPriority, InputEvent, PerceivedBundle, StageCmdEvent
from ..schema.host import HostPackage
from ..schema.plan import (
    AgentTrace,
    Boundary,
    BroadcastMode,
    BroadcastState,
    CarryState,
    EmbodimentState,
    PackedWindow,
    PresenceBeat,
    RenderPlan,
    TimelineUnit,
    VisualExprState,
)
from ..timeline.acoustic import TimelineConfig, build_turn_units
from ..timeline.packer import RollingWindowPacker
from .llm_gateway import LLMGateway
from .tracer import TraceLogger


class LiveHostRuntime:
    """First-principles modular Real-Time Multimodal Livestream Host Agent Runtime."""

    def __init__(
        self,
        host: HostPackage | str | Path = "beach",
        *,
        mode: BroadcastMode | str = BroadcastMode.PASSIVE,
        relay_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        inbox_path: str | Path | None = None,
        trace_path: str | Path | None = None,
        audience_persist_path: str | Path | None = None,
        llm_call_fn: Callable[..., str | None] | None = None,
        start_workers: bool = True,
        coalesce_window_s: float = 0.25,
        passive_instant_wake: bool = True,
        window_s: float = 4.25,
        idle_window_s: float | None = None,
        seed: int = 20261209,
    ) -> None:
        self.host: HostPackage = host if isinstance(host, HostPackage) else load_host_package(host)
        self.mode: BroadcastMode = mode if isinstance(mode, BroadcastMode) else BroadcastMode(str(mode).strip().lower())
        self.passive_instant_wake = bool(passive_instant_wake)
        self.idle_window_s: float = float(idle_window_s) if (idle_window_s is not None and idle_window_s > 0) else float(window_s)
        self.gateway: LLMGateway | None = None if llm_call_fn is not None else LLMGateway(relay_url=relay_url, api_key=api_key, model=model)
        llm_fn: Callable[..., str | None] = llm_call_fn if llm_call_fn is not None else self.gateway  # type: ignore[assignment]

        # Core decoupled subsystems
        self.bus = PerceptionBus(inbox_path=inbox_path)
        self.arbiter = BroadcastArbiter(coalesce_window_s=coalesce_window_s)
        self.memory = TransactionalMemoryStore(
            self.host,
            audience_persist_path=audience_persist_path,
            seed=seed,
        )
        self.consolidator = AsyncShowConsolidator(
            self.memory,
            llm_fn,
            should_brainstorm_fn=lambda: self.mode == BroadcastMode.PROACTIVE,
        )
        self.assembler = ContextAssembler(self.host)
        self.affect = AffectModel(self.host.persona)
        self.director = ShowDirector(self.memory, self.affect, mode=self.mode)
        self.critique = CritiqueGate(self.host, self.memory.anti_repeat)
        self.realizer = HostRealizer(self.host, self.assembler, self.critique, llm_fn, mode=self.mode)
        self.presence_planner = PresenceArcPlanner(self.host, llm_fn)
        self.tl_cfg = TimelineConfig.from_vocal(self.host.vocal, window_s=window_s, language=self.host.persona.language)
        self.packer = RollingWindowPacker(self.tl_cfg)
        self.compiler = H3PromptCompiler(self.host, idle_window_s=self.idle_window_s)
        self.tracer = TraceLogger(trace_path)

        # Shared timeline & transaction state
        self._rng = random.Random(seed)
        self._state_lock = threading.Lock()
        self._timeline_cv = threading.Condition(self._state_lock)
        self._timeline: list[TimelineUnit] = []
        self._presence_queue: list[PresenceBeat] = []
        self._embodiment = EmbodimentState()
        self._presence_backoff_until: float = 0.0
        self._carry = CarryState()
        self._turn_seq = 0
        self._sentence_seq = 0
        self._window_id = 0
        self._t_s = 0.0
        self._handling_audience = False
        self._fast_llm_busy = False
        self._turn_viewer_facts: dict[int, str] = {}
        self._feedback_history: list[EngineFeedbackEvent] = []
        self._last_presence_snap: dict[str, Any] | None = None

        # Async worker lifecycle
        self._stop = threading.Event()
        self._workers_started = False
        self._fast_thread: threading.Thread | None = None
        self._solo_thread: threading.Thread | None = None

        if start_workers:
            self.start()

    # -- Lifecycle, Mode Switching & Input Injection -------------------------

    def start(self) -> None:
        if self._workers_started:
            return
        self._workers_started = True
        self.consolidator.start()
        self._fast_thread = threading.Thread(target=self._fast_reply_loop, daemon=True, name="fast-reply-lane")
        self._solo_thread = threading.Thread(target=self._solo_flow_loop, daemon=True, name="solo-flow-lane")
        self._fast_thread.start()
        self._solo_thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._timeline_cv:
            self._timeline_cv.notify_all()
        self.consolidator.close()
        self.tracer.close()

    def set_mode(self, mode: BroadcastMode | str) -> BroadcastMode:
        """Hot-switch between `passive` (empty presence + organic reaction) and `proactive` live!"""
        m = mode if isinstance(mode, BroadcastMode) else BroadcastMode(str(mode).strip().lower())
        with self._timeline_cv:
            if m == self.mode:
                return m
            self.mode = m
            self.director.set_mode(m)
            self.realizer.set_mode(m)
            if m == BroadcastMode.PASSIVE:
                # Flush idle proactive solo lookahead so stream settles gently into Embodied Presence
                self._preempt_speculative_locked()
            else:
                self._presence_queue.clear()
            self._timeline_cv.notify_all()
        print(f"[LiveHostRuntime] Switched broadcast mode -> {m.value}", flush=True)
        return m

    def push_event(self, event: InputEvent) -> None:
        self.bus.push(event)

    def push_raw_event(self, raw: dict[str, Any]) -> InputEvent | None:
        return self.bus.push_raw(raw)

    def report_feedback(self, ev: EngineFeedbackEvent) -> None:
        self.bus.push(ev)
        with self._state_lock:
            self._feedback_history.append(ev)
            if len(self._feedback_history) > 32:
                self._feedback_history = self._feedback_history[-32:]

    # -- Internal Timeline & Preemption Helpers ------------------------------

    def _buffered_s_locked(self) -> float:
        return sum(u.dur + u.gap for u in self._timeline)

    def _unit_priority(self, unit: TimelineUnit) -> int:
        bs = unit.broadcast_state
        if bs == BroadcastState.GIFT_THANK.value:
            return int(EventPriority.CRITICAL)
        if bs in (BroadcastState.DANMAKU_REPLY.value, BroadcastState.VIBE_QUIET.value):
            return int(EventPriority.HIGH)
        return int(EventPriority.NORMAL)

    def _preempt_speculative_locked(self, *, incoming_priority: int = int(EventPriority.HIGH)) -> None:
        """Priority-aware preemption of speculative lookahead units & uncommitted memory!

        Rules:
          1. ONLY preempts queued units with STRICTLY LOWER priority (`unit_prio > incoming_priority`):
             - `CRITICAL` (gift / voice / quiet) preempts solo AND ongoing danmaku replies, NEVER another
               un-aired `GIFT_THANK`.
             - `HIGH` (danmaku) preempts solo/proactive monologues, NEVER an un-aired `GIFT_THANK` or
               another queued `DANMAKU_REPLY` from the same burst!
          2. All-or-nothing sentence completion: ONLY preserves the tail of an interrupted `<cutoff>`
             sentence if the ENTIRE remaining sentence (ending at `>= Boundary.SENTENCE`) fits in `<= 12` chars!
             NEVER preserves a half-word `Boundary.MINOR` fragment.
        """
        # Instantly clear queued speculative silent-presence beats when an audience event arrives!
        self._presence_queue.clear()
        # 1. Preserve any leading prefix of equal-or-higher-priority audience turns (never wipe an un-aired gift!)
        protected: list[TimelineUnit] = []
        rest_start = 0
        for idx, u in enumerate(self._timeline):
            if self._unit_priority(u) <= incoming_priority:
                protected.append(u)
                rest_start = idx + 1
            else:
                break
        tail = self._timeline[rest_start:]
        if not tail:
            return

        # 2. Only when cutting at the very front of an active `<cutoff>` sentence can we keep its short tail
        kept: list[TimelineUnit] = list(protected)
        if not protected and self._carry.prev_continued and tail:
            first_sid = tail[0].sentence_id
            cand: list[TimelineUnit] = []
            rem_chars = 0
            completed_sentence = False
            for u in tail:
                if u.sentence_id != first_sid:
                    break
                if rem_chars + u.chars > 12:
                    break
                cand.append(u)
                rem_chars += u.chars
                if u.after >= Boundary.SENTENCE:
                    completed_sentence = True
                    break
            if completed_sentence and cand:
                kept.extend(cand)
            else:
                self._carry = CarryState(
                    silence_s=self._carry.silence_s,
                    target_gap_s=0.25,
                    after=Boundary.PHRASE,
                    prev_continued=False,
                )
        kept_tids = {u.turn_id for u in kept}
        self._timeline = kept
        for tid in list(self._turn_viewer_facts.keys()):
            if tid not in kept_tids:
                self._turn_viewer_facts.pop(tid, None)
        self.memory.rollback_speculative(keep_turn_ids=kept_tids)

    def _ingest_bus_and_preempt(self) -> bool:
        """Drain bus -> apply live mode commands -> ingest audience events -> preempt if needed."""
        events = self.bus.drain()
        if not events:
            return False
        audience_events: list[InputEvent] = []
        for ev in events:
            if isinstance(ev, StageCmdEvent) and ev.kind == "mode":
                try:
                    self.set_mode(ev.text)
                except ValueError:
                    pass
                continue
            audience_events.append(ev)
        if not audience_events:
            return False
        preempt, _ = self.arbiter.ingest(audience_events)
        if preempt:
            best_prio = min(
                int(EventPriority.CRITICAL) if (isinstance(e, StageCmdEvent) and e.kind == "quiet") else int(e.priority)
                for e in audience_events
            )
            with self._timeline_cv:
                self._handling_audience = True
                self._preempt_speculative_locked(incoming_priority=best_prio)
                self._timeline_cv.notify_all()
        return preempt

    def _append_turn(
        self,
        *,
        draft: Any,
        directive: Any,
        epoch: int,
        is_audience: bool,
        check_epoch: int | None = None,
        check_turn_seq: int | None = None,
    ) -> bool:
        with self._timeline_cv:
            if check_epoch is not None:
                if self.arbiter.epoch != check_epoch or self._handling_audience:
                    return False
            if check_turn_seq is not None and self._turn_seq != check_turn_seq:
                return False

            self._turn_seq += 1
            tid = self._turn_seq
            is_new_arc = directive.state in (
                BroadcastState.STREAM_OPENING,
                BroadcastState.SOLO_HOOK_PIVOT,
                BroadcastState.DANMAKU_REPLY,
                BroadcastState.GIFT_THANK,
                BroadcastState.VIBE_QUIET,
            )
            units, next_sid = build_turn_units(
                draft,
                turn_id=tid,
                start_sentence_id=self._sentence_seq,
                epoch=epoch,
                broadcast_state=directive.state,
                affect=directive.target_affect,
                cfg=self.tl_cfg,
                rng=self._rng,
                is_new_arc=is_new_arc,
                bundle=directive.bundle,
            )
            self._sentence_seq = next_sid
            self._timeline.extend(units)
            if draft.viewer_fact_zh:
                self._turn_viewer_facts[tid] = draft.viewer_fact_zh
            self.memory.record_speculative_turn(
                turn_id=tid,
                epoch=epoch,
                topic=draft.topic,
                speech=draft.speech,
                anecdote_tag=draft.anecdote_tag,
                bundle=directive.bundle,
            )
            if is_audience:
                if self.arbiter.pending_count() == 0 and not self.bus.has_pending():
                    self._handling_audience = False
            self._timeline_cv.notify_all()
            return True

    # -- Background Lanes ----------------------------------------------------

    def _fast_reply_loop(self) -> None:
        while not self._stop.is_set():
            self._ingest_bus_and_preempt()
            # Zero-coalesce passive wake: when silent in PASSIVE mode (no timeline units & no active LLM call),
            # dispatch the VERY FIRST arriving danmaku in <10ms instead of sleeping 250ms!
            instant_wake = False
            if self.passive_instant_wake and self.mode == BroadcastMode.PASSIVE:
                with self._state_lock:
                    instant_wake = (not self._timeline) and (not self._fast_llm_busy)
            bundle = self.arbiter.pop_bundle(force_flush=instant_wake)
            if bundle is None:
                if self._handling_audience and self.arbiter.pending_count() == 0 and not self.bus.has_pending():
                    with self._timeline_cv:
                        self._handling_audience = False
                        self._timeline_cv.notify_all()
                time.sleep(0.01)
                continue

            with self._state_lock:
                self._handling_audience = True
                self._fast_llm_busy = True
                if bundle.bundle_kind != "join":
                    b_prio = (
                        int(EventPriority.CRITICAL)
                        if bundle.bundle_kind in ("gift", "voice", "quiet")
                        else int(bundle.primary.priority)
                    )
                    self._preempt_speculative_locked(incoming_priority=b_prio)
                buf_s = self._buffered_s_locked()

            snap = self.memory.snapshot_for_cognition(buffered_s=buf_s)
            directive = self.director.direct(snap, bundle=bundle)
            try:
                draft = self.realizer.realize(snap, directive, is_aborted_fn=self._stop.is_set)
            finally:
                with self._state_lock:
                    self._fast_llm_busy = False
            if draft is not None:
                self._append_turn(
                    draft=draft,
                    directive=directive,
                    epoch=bundle.epoch,
                    is_audience=True,
                    check_epoch=None,
                )
            else:
                with self._timeline_cv:
                    self._handling_audience = False
                    self._timeline_cv.notify_all()

    def _solo_flow_loop(self) -> None:
        while not self._stop.is_set():
            if self.mode == BroadcastMode.PASSIVE:
                # PASSIVE mode keeps the brain AWAKE in silent-presence modality (`PresenceArcLane`):
                # asynchronously plans continuous 3-window embodied visual arcs (~1 call / 13s, 0ms render wait!)
                with self._state_lock:
                    q_len = len(self._presence_queue)
                    has_tl = bool(self._timeline)
                    busy = self._handling_audience
                    emb_snap = copy.deepcopy(self._embodiment)
                    # Chain seamlessly from the last already-queued beat's end posture!
                    if self._presence_queue:
                        emb_snap.posture_en = self._presence_queue[-1].end_posture_en
                        tail_acts = [b.summary_en for b in self._presence_queue if b.summary_en]
                        if tail_acts:
                            emb_snap.recent_actions = (emb_snap.recent_actions + tail_acts)[-8:]
                        tail_th = [b.arc_theme for b in self._presence_queue if b.arc_theme]
                        if tail_th:
                            emb_snap.recent_themes = (emb_snap.recent_themes + tail_th)[-6:]
                    need_afterglow = bool(self.compiler.posture.prev_was_speech and q_len == 0)
                    my_turn_seq = self._turn_seq
                    backoff_until = self._presence_backoff_until
                    host_id_snap = self.host.host_id

                if (
                    busy
                    or has_tl
                    or q_len >= 2
                    or self.arbiter.pending_count() > 0
                    or self.bus.has_pending()
                    or time.monotonic() < backoff_until
                ):
                    time.sleep(0.08)
                    continue

                my_epoch = self.arbiter.epoch
                snap = self.memory.snapshot_for_cognition(buffered_s=0.0)
                aff = self.affect.current()
                beats = self.presence_planner.plan_arc(
                    snap=snap,
                    embodiment=emb_snap,
                    affect=aff,
                    epoch=my_epoch,
                    afterglow=need_afterglow,
                    num_beats=3,
                    window_s=self.idle_window_s,
                    is_aborted_fn=lambda: (
                        self._stop.is_set()
                        or self.mode != BroadcastMode.PASSIVE
                        or self.arbiter.epoch != my_epoch
                        or self._handling_audience
                        or self._turn_seq != my_turn_seq
                        or self.host.host_id != host_id_snap
                    ),
                )
                with self._state_lock:
                    if not beats:
                        self._presence_backoff_until = time.monotonic() + 8.0
                    elif (
                        self.mode == BroadcastMode.PASSIVE
                        and self.arbiter.epoch == my_epoch
                        and (not self._handling_audience)
                        and self._turn_seq == my_turn_seq
                        and self.host.host_id == host_id_snap
                    ):
                        self._presence_queue.extend(beats)
                        self._presence_backoff_until = 0.0
                continue

            with self._state_lock:
                buf_s = self._buffered_s_locked()
                busy = self._handling_audience
                my_turn_seq = self._turn_seq
            if busy or self.arbiter.pending_count() > 0 or self.bus.has_pending() or buf_s >= 7.5:
                time.sleep(0.06)
                continue

            my_epoch = self.arbiter.epoch
            snap = self.memory.snapshot_for_cognition(buffered_s=buf_s)
            directive = self.director.direct(snap, bundle=None)
            if directive.state == BroadcastState.PRESENCE_IDLE:
                time.sleep(0.08)
                continue
            draft = self.realizer.realize(
                snap,
                directive,
                is_aborted_fn=lambda: (
                    self._stop.is_set()
                    or self.mode == BroadcastMode.PASSIVE
                    or self.arbiter.epoch != my_epoch
                    or self._handling_audience
                    or self._turn_seq != my_turn_seq
                ),
            )
            if draft is None:
                continue
            self._append_turn(
                draft=draft,
                directive=directive,
                epoch=my_epoch,
                is_audience=False,
                check_epoch=my_epoch,
                check_turn_seq=my_turn_seq,
            )

    # -- Synchronous Generation Helper (for evals & emergency fallback) ------

    def _generate_one_turn_sync(self, *, force_flush_arbiter: bool = True) -> None:
        self._ingest_bus_and_preempt()
        bundle = self.arbiter.pop_bundle(force_flush=force_flush_arbiter)
        if bundle is None and self.mode == BroadcastMode.PASSIVE:
            return
        with self._state_lock:
            if bundle is not None and bundle.bundle_kind != "join":
                b_prio = (
                    int(EventPriority.CRITICAL)
                    if bundle.bundle_kind in ("gift", "voice", "quiet")
                    else int(bundle.primary.priority)
                )
                self._preempt_speculative_locked(incoming_priority=b_prio)
            buf_s = self._buffered_s_locked()
        snap = self.memory.snapshot_for_cognition(buffered_s=buf_s)
        directive = self.director.direct(snap, bundle=bundle)
        draft = self.realizer.realize(snap, directive)
        if draft is not None:
            self._append_turn(
                draft=draft,
                directive=directive,
                epoch=bundle.epoch if bundle is not None else self.arbiter.epoch,
                is_audience=(bundle is not None),
                check_epoch=None,
            )

    def _make_presence_window(self, *, wid: int) -> tuple[PackedWindow, CarryState, PresenceBeat | None]:
        """Synthesize a 0ms Embodied Living Presence window (`PRESENCE_IDLE` / Afterglow).

        Consumes the next pre-planned continuous `PresenceBeat` from `_presence_queue` when ready
        (0ms wait!), carrying continuous `start_posture_en -> end_posture_en` across windows;
        falls back smoothly when cold-starting or offline.
        """
        W = self.idle_window_s
        afterglow = self.compiler.posture.prev_was_speech
        aff = self.affect.step(BroadcastState.PRESENCE_IDLE)
        pui = self.host.effective_presence_ui()

        beat: PresenceBeat | None = None
        if self._presence_queue:
            cand = self._presence_queue[0]
            if cand.epoch == self.arbiter.epoch:
                beat = self._presence_queue.pop(0)
            else:
                self._presence_queue.clear()

        if beat is not None:
            self._embodiment.posture_en = beat.end_posture_en or self._embodiment.posture_en
            if beat.summary_en:
                self._embodiment.recent_actions = (self._embodiment.recent_actions + [beat.summary_en])[-8:]
            if beat.arc_theme and (not self._embodiment.recent_themes or self._embodiment.recent_themes[-1] != beat.arc_theme):
                self._embodiment.recent_themes = (self._embodiment.recent_themes + [beat.arc_theme])[-6:]

        win = PackedWindow(
            audio_mode="silent_or_foley",
            say="",
            chars=0,
            pred_speech_s=0.0,
            lead_s=W,
            tail_s=0.0,
            resumes=False,
            continues=False,
            crosses_turns=False,
            broadcast_state=BroadcastState.PRESENCE_IDLE.value,
            mood=beat.mood if beat is not None else aff.mood_label,
            expr_state=(
                beat.expr_state
                if beat is not None
                else (VisualExprState.AFTERGLOW.value if afterglow else VisualExprState.CALM_PRESENCE.value)
            ),
            voice_tone_en=aff.voice_tone_en(),
            visual_intent_en=beat.action_en if beat is not None else "",
            lead_why="",
            tail_why="",
            thought=(beat.thought if beat is not None else pui.idle_thought),
            topic=(pui.idle_chapter),
            prev_closed_lip=True,
            is_first_window=(wid == 0),
            afterglow=afterglow,
            llm_s=beat.llm_s if beat is not None else 0.0,
            consumed_units=0,
            start_posture_en=beat.start_posture_en if beat is not None else self._embodiment.posture_en,
            end_posture_en=beat.end_posture_en if beat is not None else "",
            presence_summary_en=beat.summary_en if beat is not None else "",
        )
        new_carry = CarryState(
            silence_s=self._carry.silence_s + W,
            target_gap_s=0.0,
            after=Boundary.TOPIC,
            prev_continued=False,
        )
        return win, new_carry, beat

    def reload_host(self, new_host: HostPackage, *, reset_timeline: bool = False) -> None:
        """Hot-reload HostPackage persona, prompts, UI metadata, and compiler in <50ms without restarting!"""
        with self._state_lock:
            self.host = new_host
            self.memory.host = new_host
            self.director.reload_host(new_host)
            self.realizer.reload_host(new_host)
            self.presence_planner.reload_host(new_host)
            self.compiler = H3PromptCompiler(new_host, idle_window_s=self.idle_window_s)
            self._presence_queue.clear()
            self._presence_backoff_until = 0.0
            if reset_timeline:
                self._timeline.clear()
                self._last_presence_snap = None
                self._embodiment = EmbodimentState()
                self._carry = CarryState()
                self._window_id = 0

    # -- Low-Latency Preemption & Presence Rollback Probes -------------------

    def has_urgent_event(self) -> bool:
        """Non-blocking check (safe to call between DiT steps!) for an arriving or ready viewer reaction."""
        self._ingest_bus_and_preempt()
        with self._state_lock:
            has_aud_units = any(
                u.broadcast_state in (
                    BroadcastState.GIFT_THANK.value,
                    BroadcastState.DANMAKU_REPLY.value,
                    BroadcastState.VIBE_QUIET.value,
                )
                for u in self._timeline
            )
            return has_aud_units or self._handling_audience or self.arbiter.pending_count() > 0 or self.bus.has_pending()

    def has_ready_audience_speech(self) -> bool:
        """True once the LLM reply units are ALREADY on `_timeline` (0ms LLM wait if we abort idle DiT now!)."""
        self._ingest_bus_and_preempt()
        with self._state_lock:
            return any(
                u.broadcast_state in (
                    BroadcastState.GIFT_THANK.value,
                    BroadcastState.DANMAKU_REPLY.value,
                    BroadcastState.VIBE_QUIET.value,
                )
                for u in self._timeline
            )

    def cancel_last_presence_window(self) -> bool:
        """Atomically roll back an in-flight `PRESENCE_IDLE` window aborted before emission."""
        with self._state_lock:
            snap = self._last_presence_snap
            if snap is None or self._window_id != snap["window_id"] + 1:
                return False
            self._window_id = snap["window_id"]
            self._t_s = snap["t_s"]
            self._carry = snap["carry"]
            self.compiler.posture = snap["posture"]
            if "embodiment" in snap:
                self._embodiment = snap["embodiment"]
            self._last_presence_snap = None
        self.memory.rollback_presence_window(snap["window_id"])
        return True

    # -- Public Air-Time Commit API ------------------------------------------

    def next_plan(self, *, max_wait_s: float | None = None) -> RenderPlan:
        """Pack, compile, and commit exactly ONE 4.25s broadcast window AT AIR TIME.

        When `max_wait_s` is provided by a real-time live driver (e.g., `0.0..0.20s` based on
        available playback buffer slack), this method NEVER blocks the GPU render loop on an
        in-flight LLM call: if background reply/solo generation hasn't completed within
        `max_wait_s`, it emits a 0ms Living Presence window immediately and airs the ready reply
        on the very next window with zero video stall.
        """
        self._ingest_bus_and_preempt()
        realtime_nonblocking = max_wait_s is not None

        if self._workers_started:
            aud_budget = min(4.5, max(0.0, float(max_wait_s))) if realtime_nonblocking else 4.5
            if aud_budget > 0.0:
                deadline = time.perf_counter() + aud_budget
                with self._timeline_cv:
                    while (self._handling_audience or self.arbiter.pending_count() > 0) and time.perf_counter() < deadline:
                        rem = deadline - time.perf_counter()
                        if rem <= 0:
                            break
                        self._timeline_cv.wait(timeout=min(0.05, rem))

            # Only wait for solo lookahead in PROACTIVE mode; PASSIVE mode emits instant 0ms Presence!
            if self.mode == BroadcastMode.PROACTIVE:
                look_budget = min(2.5, max(0.0, float(max_wait_s))) if realtime_nonblocking else 2.5
                if look_budget > 0.0:
                    look_deadline = time.perf_counter() + look_budget
                    with self._timeline_cv:
                        while self._buffered_s_locked() < 3.0 and not self._timeline and time.perf_counter() < look_deadline:
                            rem = look_deadline - time.perf_counter()
                            if rem <= 0:
                                break
                            self._timeline_cv.wait(timeout=min(0.05, rem))

                if not realtime_nonblocking:
                    with self._state_lock:
                        empty = not self._timeline
                    if empty:
                        self._generate_one_turn_sync(force_flush_arbiter=True)
        else:
            # Deterministic synchronous mode (for offline evals & unit tests!)
            while True:
                self._ingest_bus_and_preempt()
                has_ev = self.arbiter.pending_count() > 0
                with self._state_lock:
                    buf_s = self._buffered_s_locked()
                    has_units = bool(self._timeline)
                if has_ev:
                    self._generate_one_turn_sync(force_flush_arbiter=True)
                    continue
                if self.mode == BroadcastMode.PASSIVE:
                    break
                if buf_s >= 5.2 and has_units:
                    break
                self._generate_one_turn_sync(force_flush_arbiter=True)
                with self._state_lock:
                    if self._timeline and self._timeline[0].kind == "quiet":
                        break

        # Atomically pop exactly ONE window from the continuous timeline (or emit 0ms Embodied Presence!)
        with self._state_lock:
            wid = self._window_id
            t_s = self._t_s
            if not self._timeline and (self.mode == BroadcastMode.PASSIVE or realtime_nonblocking):
                self._last_presence_snap = {
                    "window_id": wid,
                    "t_s": t_s,
                    "carry": copy.deepcopy(self._carry),
                    "posture": copy.deepcopy(self.compiler.posture),
                    "embodiment": copy.deepcopy(self._embodiment),
                }
                win, new_carry, _ = self._make_presence_window(wid=wid)
                consumed_units: list[TimelineUnit] = []
                self._carry = new_carry
            else:
                self._last_presence_snap = None
                win, new_carry = self.packer.pack_first_window(self._timeline, self._carry)
                win.is_first_window = (wid == 0)
                consumed_units = self._timeline[: win.consumed_units]
                self._timeline = self._timeline[win.consumed_units :]
                self._carry = new_carry
                if win.audio_mode == "on_screen_speech":
                    self._embodiment.posture_en = "facing forward warmly engaged with relaxed shoulders"
                    # Discard stale silent-presence plans built before this spoken turn
                    self._presence_queue.clear()

            remaining_tids = {u.turn_id for u in self._timeline}
            consumed_tids = {u.turn_id for u in consumed_units}
            fully_finished_tids = consumed_tids - remaining_tids
            viewer_fact_zh = ""
            for tid in consumed_tids:
                if tid in self._turn_viewer_facts:
                    viewer_fact_zh = self._turn_viewer_facts.pop(tid)
                    break

            self._window_id += 1
            step_dur = (
                (self.idle_window_s + 17.0 / 24.0 if wid == 0 else self.idle_window_s)
                if win.audio_mode != "on_screen_speech"
                else (self.tl_cfg.window_s + 17.0 / 24.0 if wid == 0 else self.tl_cfg.window_s)
            )
            self._t_s += step_dur

        # Compile pure UI-free, static-camera single-take MiniMax-H3 Ref2VA prompt!
        prompt, action_summary, prompt_state = self.compiler.compile_detailed(win)
        is_speech = win.audio_mode == "on_screen_speech" and bool(win.say.strip())

        # Commit ONLY truly aired content to L1/L2/L3 memory!
        completed_ep = self.memory.commit_window(
            window_id=wid,
            t_s=t_s,
            is_speech=is_speech,
            say=win.say,
            topic=win.topic,
            thought=win.thought,
            action_summary=action_summary,
            anecdote_tag=win.anecdote_tag,
            bundle=win.bundle,
            continues=win.continues,
            consumed_turn_ids=fully_finished_tids,
            viewer_fact_zh=viewer_fact_zh,
        )
        if win.broadcast_state == BroadcastState.DANMAKU_FOLLOWUP.value and win.bundle is None:
            self.memory.decrement_viewer_focus()
        if completed_ep is not None:
            self.consolidator.enqueue_episode(completed_ep)

        route_tag = self._route_tag_for(win)
        lang = self.host.persona.language
        pui = self.host.effective_presence_ui()
        event_dict = self._serialize_bundle(win.bundle, lang=lang)
        aff_dict = self.affect.current().to_dict()
        snap_post = self.memory.snapshot_for_cognition()
        arc_beats = int(snap_post["active_episode_beats"])
        room_silent_s = float(snap_post["room"].danmaku_silent_s)

        plan = RenderPlan(
            window_id=wid,
            audio_mode="on_screen_speech" if is_speech else "silent_or_foley",
            uses_audio_ref=is_speech,
            spoken_line=win.say if is_speech else "",
            chars=win.chars if is_speech else 0,
            pred_speech_s=win.pred_speech_s if is_speech else 0.0,
            lead_s=win.lead_s,
            tail_s=win.tail_s,
            is_cutoff=win.continues,
            resumes=win.resumes,
            crosses_turns=win.crosses_turns,
            short_tail=(is_speech and not win.continues and win.tail_s < 0.45),
            broadcast_state=win.broadcast_state,
            broadcast_mode=self.mode.value,
            prompt_state=prompt_state,
            route_tag=route_tag,
            chapter=win.topic or pui.idle_chapter,
            topic_note=win.thought[:48],
            thought=win.thought,
            body_en=action_summary,
            prompt=prompt,
            event=event_dict,
            llm_s=win.llm_s,
            arc_beats=arc_beats,
            affect=aff_dict,
            dynamic=True,
        )

        self.tracer.log(
            AgentTrace(
                window_id=wid,
                ts=time.time(),
                host_id=self.host.host_id,
                broadcast_mode=self.mode.value,
                broadcast_state=win.broadcast_state,
                prompt_state=prompt_state,
                route_tag=route_tag,
                bundle_summary=win.bundle.summary(lang) if win.bundle is not None else "",
                room_silent_s=room_silent_s,
                affect=aff_dict,
                chapter=plan.chapter,
                thought=plan.thought,
                spoken_line=plan.spoken_line,
                chars=plan.chars,
                lead_s=plan.lead_s,
                tail_s=plan.tail_s,
                is_cutoff=plan.is_cutoff,
                resumes=plan.resumes,
                body_en=plan.body_en,
                llm_s=plan.llm_s,
                prompt_preview=prompt[:240],
            )
        )
        return plan

    def step_sync(self, events: list[InputEvent | dict[str, Any]] | None = None) -> RenderPlan:
        if events:
            for ev in events:
                if isinstance(ev, dict):
                    self.push_raw_event(ev)
                else:
                    self.push_event(ev)
        return self.next_plan()

    @staticmethod
    def _route_tag_for(win: Any) -> str:
        if win.audio_mode != "on_screen_speech":
            return "silent"
        if win.bundle is not None:
            if win.bundle.bundle_kind == "gift":
                return "gift"
            return "reply"
        return "chat"

    @staticmethod
    def _serialize_bundle(bundle: PerceivedBundle | None, *, lang: str = "zh") -> dict[str, Any] | None:
        if bundle is None:
            return None
        uid, nick = bundle.primary_user()
        return {
            "type": bundle.bundle_kind,
            "intent": bundle.intent,
            "user_id": uid,
            "nickname": nick,
            "text": bundle.summary(lang),
            "count": len(bundle.all_events()),
            "ts": float(getattr(bundle.primary, "ts", 0.0)),
        }
