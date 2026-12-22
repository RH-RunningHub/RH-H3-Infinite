"""Clean Single-Track Window-Native Agent Runtime (`rh_infinite/agent/runtime/engine.py`).

Unified single-track runtime replacing legacy dual-track orchestration shims:
  - Single cognitive engine: `WindowBrain` (speech onset, 0ms parallel continuation, non-looping
    living 3-beat idle arcs with automatic stunt exit, breathable adaptive idle talk).
  - Single physical state: `self._scene_state` (zero 3-way posture split-brain).
  - Strict Commit-on-Air: KV history, L1/L2/L3 memory, and 4D `AffectModel` commit ONLY when a
    window actually enters rendering (preempted/redacted drafts NEVER pollute state).
  - Event-driven wakeup (`bus.wait_for_event`) + O(1) memory queries -> zero 100Hz CPU/deep-copy spin.
  - Closed-loop `report_feedback()` driving adaptive speech pacing.
  - Injected `EngineCompiler` (`H3PromptCompiler` or `RealitaPromptCompiler`) -> zero wasted work.
  - Deep-merge `reload_governance`, transactional `reload_host` (`_host_epoch`), live `reload_hyperparams`.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from ..cognition.affect import AffectModel
from ..cognition.brain import WindowBrain
from ..compilers.base import EngineCompiler
from ..compilers.h3 import H3PromptCompiler
from ..grounding.registry import get_default_registry
from ..memory.store import TransactionalMemoryStore
from ..perception.arbiter import BroadcastArbiter
from ..perception.bus import PerceptionBus
from ..schema.config import AgentHyperparams
from ..schema.events import (
    AudienceEvent,
    EngineFeedbackEvent,
    PerceivedBundle,
    StageCmdEvent,
    default_viewer_label,
)
from ..schema.governance import GovernancePolicy, load_governance_policy
from ..schema.host import HostPackage
from ..schema.window import (
    ActiveTurnContext,
    AgentTrace,
    BroadcastMode,
    BroadcastState,
    LiveControlParams,
    PhysicalSceneState,
    PresenceBeat,
    RenderPlan,
    TurnPosition,
    VisualExprState,
    WindowBeat,
)
from .llm_gateway import LLMGateway
from .tracer import TraceLogger


def _deep_merge_dicts(base: dict[str, Any] | None, patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base) if isinstance(base, dict) else {}
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dicts(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class LiveAgentRuntime:
    """Single-track, thread-safe, engine-agnostic livestream host agent runtime."""

    def __init__(
        self,
        host: str | Path | HostPackage = "linxi_glasses_zh_3dcg",
        *,
        mode: str | BroadcastMode = BroadcastMode.PASSIVE,
        governance: str | Path | GovernancePolicy | None = None,
        hyperparams: AgentHyperparams | dict[str, Any] | None = None,
        compiler: EngineCompiler | None = None,
        relay_url: str = "",
        api_key: str = "",
        model: str = "gpt-4o-mini",
        llm_messages_fn: Callable[..., str | None] | None = None,
        inbox_path: str | Path | None = None,
        trace_path: str | Path | None = None,
        audience_persist_path: str | Path | None = None,
        window_s: float = 2.833,
        idle_window_s: float = 2.125,
        onset_window_s: float | None = None,
        start_workers: bool = True,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host: HostPackage = get_default_registry().load(host)
        self.mode: BroadcastMode = (
            mode if isinstance(mode, BroadcastMode) else BroadcastMode(str(mode or "passive").strip().lower())
        )
        self.hp: AgentHyperparams = (
            hyperparams
            if isinstance(hyperparams, AgentHyperparams)
            else AgentHyperparams.from_dict(hyperparams)
        )

        self._custom_governance: GovernancePolicy | None = governance if isinstance(governance, GovernancePolicy) else None
        self._governance_preset: str | Path | None = None if isinstance(governance, GovernancePolicy) else governance
        self._governance_patch: dict[str, Any] | None = None
        self.governance: GovernancePolicy = load_governance_policy(
            governance, host_override=self.host.governance_override
        )

        self.window_s: float = max(1.2, float(window_s))
        self.idle_window_s: float = max(1.2, float(idle_window_s))
        self.onset_window_s: float = max(1.2, float(onset_window_s if onset_window_s is not None else self.window_s))
        self._clock = clock_fn

        # LLM Gateway (or injected test callable)
        self.gateway: LLMGateway | None = None
        if llm_messages_fn is not None:
            msg_fn = llm_messages_fn
        else:
            self.gateway = LLMGateway(
                relay_url=relay_url,
                api_key=api_key,
                model=model,
                hyperparams=self.hp.llm,
            )
            msg_fn = self.gateway.chat_messages

        # Core Single-Track Subsystems
        self.bus = PerceptionBus(
            inbox_path=inbox_path,
            max_event_age_s=self.hp.runtime.max_event_age_s,
            gift_high_count_threshold=self.governance.interaction.gift_high_count_threshold,
        )
        self.arbiter = BroadcastArbiter(
            governance=self.governance,
            scoring=self.hp.scoring,
            language=self.host.persona.language,
            clock_fn=clock_fn,
        )
        self.memory = TransactionalMemoryStore(
            self.host,
            hyperparams=self.hp.memory,
            persist_path=audience_persist_path,
        )
        self.affect = AffectModel(self.host)
        self.window_brain = WindowBrain(
            self.host,
            msg_fn,
            governance=self.governance,
            hyperparams=self.hp,
            window_s=self.window_s,
            onset_window_s=self.onset_window_s,
            clock_fn=clock_fn,
        )
        self.window_brain.set_affect_getter(self.affect.current)
        self.compiler: EngineCompiler = compiler if compiler is not None else H3PromptCompiler(self.host)
        self.tracer = TraceLogger(
            trace_path,
            max_bytes=self.hp.runtime.trace_max_mb * 1024 * 1024,
        )

        # Single Synchronized State Plane
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._beat_queue: deque[WindowBeat] = deque()
        self._active_turn: ActiveTurnContext | None = None
        self._presence_queue: deque[PresenceBeat] = deque()
        self._scene_state: PhysicalSceneState = PhysicalSceneState(framing=self.host.visual.framing)
        self._live_controls: LiveControlParams = LiveControlParams()
        self._prev_scene_snap: PhysicalSceneState | None = None
        self._last_popped_presence: PresenceBeat | None = None
        self._last_emitted_beat: WindowBeat | None = None
        self._last_emitted_win_s: float = 0.0

        self._window_id: int = 0
        self._stream_t_s: float = 0.0
        self._turn_seq: int = 0
        self._host_epoch: int = 0
        self._session_version: int = 1

        # Busy flags (audience vs idle-talk cleanly separated!)
        self._audience_llm_busy: bool = False
        self._idle_talk_llm_busy: bool = False
        self._presence_llm_busy: bool = False
        self._presence_fail_until_m: float = 0.0
        self._last_aired_was_speech: bool = False
        self._last_aired_chars: int = 0

        # Background Worker Lanes (2 clean daemon threads: audience/continuation + living presence)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        if start_workers:
            t_fast = threading.Thread(target=self._reply_worker_loop, name="agent-reply-lane", daemon=True)
            t_pres = threading.Thread(target=self._presence_worker_loop, name="agent-presence-lane", daemon=True)
            t_fast.start()
            t_pres.start()
            self._threads = [t_fast, t_pres]

    # -- External Event & Mode Control ---------------------------------------

    def push_event(self, ev: AudienceEvent) -> None:
        self.bus.push_event(ev)

    def push_raw_event(self, raw: dict[str, Any]) -> AudienceEvent | None:
        return self.bus.push_raw(raw)

    def set_mode(self, mode: str | BroadcastMode) -> None:
        new_mode = mode if isinstance(mode, BroadcastMode) else BroadcastMode(str(mode).strip().lower())
        with self._cv:
            if new_mode == self.mode:
                return
            self.mode = new_mode
            if new_mode == BroadcastMode.PASSIVE:
                # Clear speculative non-audience solo turns cleanly
                self._beat_queue = deque(b for b in self._beat_queue if b.is_audience)
                if self._active_turn is not None and not self._active_turn.is_audience:
                    self._active_turn.done = True
            self._cv.notify_all()
        self.bus.wake()

    def set_session_version(self, version: int) -> None:
        with self._lock:
            self._session_version = max(1, int(version))

    def report_feedback(
        self,
        *,
        window_id: int,
        aired_text: str = "",
        audio_rms: float = 0.0,
        seam_score: float = 0.0,
        rtf: float = 0.0,
        actual_tail_s: float = 0.0,
        window_s: float = 0.0,
    ) -> None:
        """Closed-loop driver proprioception -> adapts vocal pace inside `WindowBrain`."""
        fb = EngineFeedbackEvent(
            window_id=window_id,
            aired_text=aired_text,
            audio_rms=audio_rms,
            seam_score=seam_score,
            rtf=rtf,
            actual_tail_s=actual_tail_s,
            window_s=window_s or self.window_s,
        )
        self.bus.push_feedback(fb)
        if aired_text.strip() and actual_tail_s >= 0.0:
            with self._lock:
                chars = len(aired_text.strip()) if aired_text.strip() else self._last_aired_chars
            self.window_brain.apply_feedback_pace(
                chars=chars, actual_tail_s=actual_tail_s, window_s=fb.window_s
            )

    # -- Hot Reload (Transactional, Deep-Merge, Race-Free!) ------------------

    def reload_governance(
        self,
        *,
        preset: str | Path | None = None,
        policy: GovernancePolicy | None = None,
        patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._cv:
            if policy is not None:
                self._custom_governance = policy
                self._governance_preset = None
                self._governance_patch = copy.deepcopy(patch) if patch else None
                new_gov = policy.merge_patch(patch) if patch else policy
            else:
                if preset is not None:
                    self._custom_governance = None
                    self._governance_preset = preset
                    self._governance_patch = copy.deepcopy(patch) if patch else None
                elif patch:
                    self._governance_patch = _deep_merge_dicts(self._governance_patch, patch)
                base_src = self._custom_governance if self._custom_governance is not None else self._governance_preset
                new_gov = load_governance_policy(
                    base_src,
                    host_override=self.host.governance_override,
                    runtime_patch=self._governance_patch,
                )

            self.governance = new_gov
            self.bus.set_gift_high_count_threshold(new_gov.interaction.gift_high_count_threshold)
            self.arbiter.set_governance(new_gov)
            self.window_brain.reload(governance=new_gov, reset_history=False)
            self._cv.notify_all()
            return new_gov.to_dict()

    def reload_hyperparams(self, patch: dict[str, Any] | AgentHyperparams) -> dict[str, Any]:
        with self._cv:
            new_hp = patch if isinstance(patch, AgentHyperparams) else self.hp.merge_patch(patch)
            self.hp = new_hp
            if self.gateway is not None:
                self.gateway.set_hyperparams(new_hp.llm)
            self.arbiter.set_scoring(new_hp.scoring)
            self.memory.set_hyperparams(new_hp.memory)
            self.window_brain.reload(hyperparams=new_hp, reset_history=False)
            self._cv.notify_all()
            return new_hp.to_dict()

    def reload_host(
        self,
        new_host: str | Path | HostPackage,
        *,
        reset_timeline: bool = True,
    ) -> HostPackage:
        pkg = get_default_registry().load(new_host)
        with self._cv:
            self.host = pkg
            self._host_epoch += 1
            base_src = self._custom_governance if self._custom_governance is not None else self._governance_preset
            self.governance = load_governance_policy(
                base_src,
                host_override=pkg.governance_override,
                runtime_patch=self._governance_patch,
            )
            self.bus.set_gift_high_count_threshold(self.governance.interaction.gift_high_count_threshold)
            self.arbiter.set_language(pkg.persona.language)
            self.arbiter.set_governance(self.governance)
            self.compiler.reload_host(pkg)
            self.affect.reload_host(pkg, reset=reset_timeline)
            self.memory.reset_for_host(pkg, reset_timeline=reset_timeline)
            self.window_brain.reload(
                host=pkg,
                governance=self.governance,
                reset_history=reset_timeline,
            )
            if reset_timeline:
                self.bus.clear(seek_eof=True)
                self.arbiter.reset()
                self._beat_queue.clear()
                self._active_turn = None
                self._presence_queue.clear()
                self._scene_state = PhysicalSceneState(framing=pkg.visual.framing)
                self._prev_scene_snap = None
                self._last_popped_presence = None
                self._last_aired_was_speech = False
                # Clear stale emotion sliders when switching to a brand-new host timeline
                if self._live_controls.is_emotion_active():
                    self._live_controls = self._live_controls.merge_patch(
                        {"emotion_sliders": {k: 0 for k in ("gentle", "shy", "jealous", "dark", "cute")}}
                    )
                    self.window_brain.set_controls(self._live_controls)
                    set_ctrl = getattr(self.compiler, "set_controls", None)
                    if callable(set_ctrl):
                        set_ctrl(self._live_controls)
            else:
                # Preserve live physical scene continuity during hot persona edits!
                self._presence_queue.clear()
            self._cv.notify_all()
        self.bus.wake()
        return pkg

    def governance_dict(self) -> dict[str, Any]:
        with self._lock:
            return self.governance.to_dict()

    def live_controls(self) -> LiveControlParams:
        with self._lock:
            return self._live_controls.copy()

    def live_controls_dict(self) -> dict[str, Any]:
        with self._lock:
            return self._live_controls.to_dict()

    def ensure_ref2_caption(self, ctrl: LiveControlParams) -> LiveControlParams:
        """Auto-inspect `<Picture 2>` with the configured VLM when no rich English visual caption exists yet.

        Gives both the Agent LLM and MiniMax-H3 the exact visual ground truth (colors, neckline, sleeves,
        skirt/dress, or prop details) so the Agent never guesses an unrelated outfit like 'suit jacket'!
        """
        if not ctrl.has_ref2():
            return ctrl
        # Skip if already captioned or preset already provides a rich >=5-word English description
        if ctrl.ref2_caption_en.strip():
            return ctrl
        raw_d = (ctrl.ref2_desc or "").strip()
        if raw_d and raw_d.isascii() and len(raw_d.split()) >= 5:
            return ctrl
        gw = self.gateway
        if gw is None or not hasattr(gw, "describe_image"):
            return ctrl
        try:
            cap = gw.describe_image(ctrl.ref2_path, hint=raw_d, timeout_s=8.0)
        except Exception:
            cap = {}
        if not cap:
            return ctrl
        patch: dict[str, Any] = {}
        if cap.get("en"):
            patch["ref2_caption_en"] = cap["en"]
        if cap.get("zh"):
            patch["ref2_caption_zh"] = cap["zh"]
        if ctrl.ref2_role == "auto" and cap.get("role") in ("outfit", "prop", "stage", "makeup"):
            if ctrl.inferred_ref2_role() in ("", "general"):
                patch["ref2_role"] = cap["role"]
        return ctrl.merge_patch(patch) if patch else ctrl

    def set_live_controls(
        self,
        patch: dict[str, Any] | LiveControlParams,
        *,
        notify_agent: bool = True,
    ) -> dict[str, Any]:
        """Update minimal human-UI inputs (`<Picture 2>` hot-swap & optional emotion sliders)."""
        with self._cv:
            prev = self._live_controls.copy()
            nxt = (
                patch.copy()
                if isinstance(patch, LiveControlParams)
                else self._live_controls.merge_patch(patch)
            )
            self._live_controls = nxt
            dv, da, dw, dp, m_label = nxt.emotion_affect_bias()
            self.affect.set_slider_bias((dv, da, dw, dp), label=m_label)
            self.window_brain.set_controls(nxt)
            set_ctrl = getattr(self.compiler, "set_controls", None)
            if callable(set_ctrl):
                set_ctrl(nxt)
            # Flush prefetched idle beats so the next rendered window reflects new Ref2 / emotion immediately
            self._presence_queue.clear()
            self._cv.notify_all()

        if notify_agent:
            self.dispatch_live_control_event(
                patch if isinstance(patch, dict) else {},
                prev_controls=prev,
            )
        return nxt.to_dict()

    def request_smooth_revert_to_origin(self, *, reason: str = "reset_all") -> None:
        """Clear all accumulated scene overrides and enqueue a deterministic smooth transition back to `<Picture 1>`."""
        is_en = self.host.persona.language == "en"
        def_fr = self.host.visual.framing
        pui = self.host.effective_presence_ui()
        clean_ss = PhysicalSceneState(framing=def_fr)
        lbl = (
            "Smoothly returning to original host baseline"
            if is_en
            else ("已移除参考图2，丝滑回到主播初始状态" if reason == "clear_ref2" else "已一键丝滑回到主播初始状态")
        )
        ev = StageCmdEvent(
            kind="revert_origin",
            nickname="Director" if is_en else "导播",
            text=lbl,
        )
        bundle = PerceivedBundle(
            primary=ev,
            bundle_kind="stage_cmd",
            intent="revert_origin",
            selection_score=100.0,
            epoch=self.arbiter.epoch,
        )
        with self._cv:
            prev_ss = self._scene_state.copy()
            self._scene_state = clean_ss.copy()
            self._beat_queue.clear()
            if self._active_turn is not None:
                self._active_turn.done = True
                self._active_turn.planned_beats.clear()
            self._presence_queue.clear()

            revert_beat = WindowBeat(
                say="",
                action_en="smoothly returns to exact original <Picture 1> outfit, clean natural look, empty relaxed hands, and baseline studio",
                turn_position=TurnPosition.SOLO,
                next_action="pause",
                is_stunt_mode=False,
                is_revert_origin=True,
                start_scene_state=prev_ss,
                end_scene_state=clean_ss.copy(),
                broadcast_state=BroadcastState.PRESENCE_IDLE.value,
                expr_state=VisualExprState.CALM_PRESENCE.value,
                mood="calm_warm",
                topic=pui.idle_chapter,
                thought=lbl,
                bundle=bundle,
                window_dur_s=self.idle_window_s,
                lead_s=self.idle_window_s,
                is_audience=False,
                action_source="director_revert_origin",
                skip_history_commit=True,
            )
            self._beat_queue.append(revert_beat)
            # Queue 1 clean baseline anchor follow-up beat (preemptible by any incoming chat!)
            self._presence_queue.append(
                PresenceBeat(
                    action_en="holds a poised, relaxed gaze forward in original <Picture 1> outfit and studio with softly closed lips",
                    summary_en="Settled cleanly in original baseline portrait",
                    thought=pui.idle_thought,
                    expr_state=VisualExprState.CALM_PRESENCE.value,
                    mood="calm_warm",
                    epoch=self.arbiter.epoch,
                    origin_window_id=self._window_id,
                    start_scene_state=clean_ss.copy(),
                    end_scene_state=clean_ss.copy(),
                    exits_stunt=False,
                )
            )
            self._cv.notify_all()
        self.bus.wake()

    def dispatch_live_control_event(
        self,
        patch: dict[str, Any],
        *,
        prev_controls: LiveControlParams | None = None,
    ) -> None:
        """Emit Agent reaction or smooth origin revert AFTER any Ref2 prefix encode has completed."""
        prev = prev_controls if prev_controls is not None else LiveControlParams()
        nxt = self.live_controls()
        is_en = self.host.persona.language == "en"

        want_reset = bool(patch.get("reset_all"))
        want_clear_ref2 = bool(patch.get("clear_ref2"))
        want_revert = bool(patch.get("revert_to_origin")) or want_reset or (want_clear_ref2 and prev.has_ref2())
        if want_revert:
            self.request_smooth_revert_to_origin(reason="clear_ref2" if (want_clear_ref2 and not want_reset) else "reset_all")
            return

        # Reference Image 2 triggered -> smoothly transition in-character (NEVER break 4th wall with "导播/导演"!)
        if bool(patch.get("trigger_agent")) and nxt.has_ref2():
            with self._cv:
                self._scene_state = PhysicalSceneState(framing=self.host.visual.framing)
                # Drop un-aired speculative non-audience beats, while retaining `_active_turn.spoken_so_far`
                # so onset receives smooth conversational pivot context instead of an abrupt cut-off!
                self._beat_queue = deque(b for b in self._beat_queue if b.is_audience)
                if self._active_turn is not None and not self._active_turn.is_audience:
                    self._active_turn.done = True
                    self._active_turn.planned_beats.clear()
                self._presence_queue.clear()
                self._cv.notify_all()
            role = nxt.inferred_ref2_role()
            raw_desc = nxt.ref2_desc.strip()
            vis_en = nxt.effective_ref2_desc_en()
            vis_zh = nxt.effective_ref2_desc_zh()
            role_zh = {"outfit": "新穿搭造型", "prop": "手边好物", "stage": "新场景氛围", "makeup": "新妆容色号"}.get(role, "新视觉元素")
            if is_en:
                desc_full = vis_en or raw_desc
                cmd_txt = desc_full or f"naturally showcase this new {role} on camera"
                ui_lbl = f"Ref2 ({role}): {raw_desc or vis_en}" if (raw_desc or vis_en) else f"Ref2 ({role}) triggered"
            else:
                if vis_zh:
                    cmd_txt = f"自然切入展示{role_zh}（画面实拍：{vis_zh}）"
                elif raw_desc:
                    cmd_txt = f"自然切入展示{role_zh}：{raw_desc}"
                else:
                    cmd_txt = f"顺势自然换上或展示这套{role_zh}"
                ui_lbl = f"参考图2 · {raw_desc or vis_zh}" if (raw_desc or vis_zh) else f"参考图2 · 切换{role_zh}"
            self.push_event(
                StageCmdEvent(
                    kind="director_ref2",
                    nickname="",
                    text=cmd_txt,
                    extra={"ref2_role": role, "ref2_desc": vis_en or raw_desc, "ui_label": ui_lbl},
                )
            )

        # Emotion sliders changed meaningfully -> sync & notify intelligently (never swallow alongside Ref2,
        # avoid preempting chat on minor downward nudges, and cleanly clear residual mood FX when zeroed!)
        if nxt.emotion_sliders != prev.emotion_sliders:
            prev_active = prev.active_emotions()
            nxt_active = nxt.active_emotions()
            prev_map = dict(prev_active)
            nxt_map = dict(nxt_active)
            zh_labels = {"gentle": "温柔", "shy": "羞涩", "jealous": "醋意", "dark": "黑化", "cute": "反差萌"}
            if not nxt_active and prev_active:
                # Sliders cleared back to 0: release transient mood lighting/wearables without interrupting Ref2/chat outfit!
                with self._cv:
                    if not nxt.has_ref2():
                        self._scene_state.lighting_fx = ""
                        if not self._scene_state.persist:
                            self._scene_state.wearables = ""
                    self._presence_queue.clear()
                    self._cv.notify_all()
            elif nxt_active:
                prev_dom = prev_active[0][0] if prev_active else ""
                nxt_dom, nxt_dom_v = nxt_active[0]
                newly_activated = any(k not in prev_map for k in nxt_map)
                significant_rise = any((v - prev_map.get(k, 0)) >= 20 for k, v in nxt_active)
                dom_changed = nxt_dom != prev_dom
                if newly_activated or significant_rise or dom_changed:
                    desc = (
                        ", ".join(f"{k}={v}%" for k, v in nxt_active)
                        if is_en
                        else "、".join(f"{zh_labels.get(k, k)}{v}%" for k, v in nxt_active)
                    )
                    self.push_event(
                        StageCmdEvent(
                            kind="emotion_panel",
                            nickname="",
                            text=(f"Mood naturally shifts toward: {desc}" if is_en else f"此刻心境自然流露出：{desc}"),
                            extra={
                                "emotion_sliders": dict(nxt.emotion_sliders),
                                "emotion_intensity": int(nxt_dom_v),
                                "ui_label": (f"Mood · {desc}" if is_en else f"情绪氛围 · {desc}"),
                            },
                        )
                    )

    def plan_staged_ref2_cut_in(
        self,
        staged_ctrl: LiveControlParams,
        patch: dict[str, Any] | None = None,
    ) -> tuple[list[WindowBeat], ActiveTurnContext | None]:
        """Plan a continuous multi-window Ref2 Cut-In Arc OFF the live lock so the stream NEVER freezes."""
        is_en = self.host.persona.language == "en"
        with self._lock:
            cur_scene = self._scene_state.copy()
            active = self._active_turn
            pivot_ctx = (
                active
                if (active is not None and active.spoken_so_far and (not active.done or self._last_aired_was_speech))
                else None
            )
            self._turn_seq += 1
            tid = self._turn_seq
            ep = self.arbiter.epoch

        role = staged_ctrl.inferred_ref2_role()
        raw_desc = staged_ctrl.ref2_desc.strip()
        vis_en = staged_ctrl.effective_ref2_desc_en()
        vis_zh = staged_ctrl.effective_ref2_desc_zh()
        role_zh = {"outfit": "新穿搭造型", "prop": "手边好物", "stage": "新场景氛围", "makeup": "新妆容色号"}.get(role, "新视觉元素")
        if is_en:
            desc_full = vis_en or raw_desc
            cmd_txt = desc_full or f"naturally showcase this new {role} on camera"
            ui_lbl = f"Ref2 ({role}): {raw_desc or vis_en}" if (raw_desc or vis_en) else f"Ref2 ({role}) triggered"
        else:
            if vis_zh:
                cmd_txt = f"自然切入展示{role_zh}（画面实拍：{vis_zh}）"
            elif raw_desc:
                cmd_txt = f"自然切入展示{role_zh}：{raw_desc}"
            else:
                cmd_txt = f"顺势自然换上或展示这套{role_zh}"
            ui_lbl = f"参考图2 · {raw_desc or vis_zh}" if (raw_desc or vis_zh) else f"参考图2 · 切换{role_zh}"

        ev = StageCmdEvent(
            kind="director_ref2",
            nickname="",
            text=cmd_txt,
            extra={"ref2_role": role, "ref2_desc": vis_en or raw_desc, "ui_label": ui_lbl},
        )
        bundle = PerceivedBundle(
            primary=ev,
            bundle_kind="stage_cmd",
            intent="director_ref2",
            selection_score=100.0,
            epoch=ep,
        )
        beat0, ctx = self.window_brain.start_turn_window0(
            bundle,
            turn_id=tid,
            epoch=ep,
            scene_state=cur_scene,
            pivot_from_turn=pivot_ctx,
            controls_override=staged_ctrl,
        )
        # Preserve exact starting framing on Beat 0 so `h3.py` compiles a smooth pull-out bridge (zero Frame-0 jump cut!)
        if beat0.start_scene_state is None:
            beat0.start_scene_state = cur_scene.copy()
        else:
            beat0.start_scene_state.framing = cur_scene.framing
        return [beat0], ctx

    def plan_staged_revert_cut_out(self, *, reason: str = "clear_ref2") -> list[WindowBeat]:
        """Plan a continuous 2-beat spoken Cut-Out Arc OFF the live lock returning smoothly to `<Picture 1>`."""
        with self._lock:
            cur_scene = self._scene_state.copy()
            cur_ctrl = self._live_controls.copy()
        return self.window_brain.plan_revert_bridge_beats(
            scene_state=cur_scene,
            controls=cur_ctrl,
            reason=reason,
        )

    def commit_staged_transition(
        self,
        controls: LiveControlParams,
        beats: list[WindowBeat] | None = None,
        ctx: ActiveTurnContext | None = None,
        *,
        reset_scene_to_baseline: bool = False,
    ) -> dict[str, Any]:
        """Atomically swap live controls + queue pre-planned transition arc right on a window boundary."""
        def_fr = self.host.visual.framing
        with self._cv:
            nxt = controls.copy()
            self._live_controls = nxt
            self.window_brain.set_controls(nxt)
            set_ctrl = getattr(self.compiler, "set_controls", None)
            if callable(set_ctrl):
                set_ctrl(nxt)
            self._presence_queue.clear()

            if beats:
                # Preserve exact current live framing as Beat 0's `start_scene_state.framing` in case framing
                # changed while background prep was running!
                live_fr = self._scene_state.framing
                if beats[0].start_scene_state is not None:
                    beats[0].start_scene_state.framing = live_fr
                else:
                    beats[0].start_scene_state = self._scene_state.copy()

                # Keep any un-aired high-priority gift; place transition arc at the very front so Beat 0 airs NEXT!
                preserved_gifts = [
                    b for b in self._beat_queue if b.broadcast_state == BroadcastState.GIFT_THANK.value
                ]
                self._beat_queue.clear()
                for b in beats:
                    self._beat_queue.append(b)
                for g in preserved_gifts:
                    self._beat_queue.append(g)

                if ctx is not None:
                    self._active_turn = ctx
                elif self._active_turn is not None:
                    self._active_turn.done = True
                    self._active_turn.planned_beats.clear()
            elif reset_scene_to_baseline:
                self._scene_state = PhysicalSceneState(framing=def_fr)
            self._cv.notify_all()
        self.bus.wake()
        return nxt.to_dict()

    # -- Driver Preemption Probes (Strictly Scoped to Real Audience Events!) -

    def peek_has_urgent_event(self) -> bool:
        """Pure READ-ONLY check for urgent audience events (ZERO mutation — safe from 30ms watcher threads!)."""
        with self._lock:
            if self._audience_llm_busy:
                return True
            if any(b.is_audience and b.is_speech for b in self._beat_queue):
                return True
        if self.arbiter.has_urgent_event():
            return True
        return self.bus.peek_has_events()

    def has_urgent_event(self) -> bool:
        self._ingest_bus()
        with self._lock:
            if self._audience_llm_busy:
                return True
            if any(b.is_audience and b.is_speech for b in self._beat_queue):
                return True
        return self.arbiter.has_urgent_event()

    def has_ready_audience_speech(self) -> bool:
        with self._lock:
            return any(b.is_audience and b.is_speech for b in self._beat_queue)

    def rollback_preempted_plan(self) -> None:
        """Atomically restore an un-aired window (spoken OR idle) when GPU lease 409 preempts `generate_window`."""
        with self._cv:
            beat = self._last_emitted_beat
            win_s = self._last_emitted_win_s
            self._last_emitted_beat = None
            self._last_emitted_win_s = 0.0
            if beat is None:
                return
            if not beat.is_speech:
                # Delegate idle rollback to standard presence rollback path (without re-locking)
                if self._prev_scene_snap is not None:
                    self._scene_state = self._prev_scene_snap
                    self._prev_scene_snap = None
                if self._last_popped_presence is not None:
                    self._presence_queue.appendleft(self._last_popped_presence)
                    self._last_popped_presence = None
                if self._window_id > 0:
                    self._window_id -= 1
                    self._stream_t_s = max(0.0, self._stream_t_s - (win_s or self.idle_window_s))
                self._cv.notify_all()
                is_idle = True
            else:
                if self._prev_scene_snap is not None:
                    self._scene_state = self._prev_scene_snap
                    self._prev_scene_snap = None
                # Re-queue spoken beat at the very front so audience reply/gift is NEVER silently swallowed!
                self._beat_queue.appendleft(beat)
                if self._window_id > 0:
                    self._window_id -= 1
                    self._stream_t_s = max(0.0, self._stream_t_s - (win_s or self.window_s))
                self._cv.notify_all()
                is_idle = False
        self.affect.rollback_last()
        if is_idle:
            self.memory.rollback_presence_window()

    def cancel_last_presence_window(self) -> None:
        """Full atomic rollback when `driver.py` aborts an in-flight idle window for an incoming danmaku."""
        with self._cv:
            if self._prev_scene_snap is not None:
                self._scene_state = self._prev_scene_snap
                self._prev_scene_snap = None
            if self._last_popped_presence is not None:
                self._presence_queue.appendleft(self._last_popped_presence)
                self._last_popped_presence = None
            self._last_emitted_beat = None
            self._last_emitted_win_s = 0.0
            self._last_aired_was_speech = False
            self._last_aired_chars = 0
            if self._window_id > 0:
                self._window_id -= 1
                self._stream_t_s = max(0.0, self._stream_t_s - self.idle_window_s)
            self._cv.notify_all()
        self.affect.rollback_last()
        self.memory.rollback_presence_window()

    # -- Bus Ingestion -------------------------------------------------------

    def _ingest_bus(self) -> bool:
        evs = self.bus.drain()
        if not evs:
            return False
        preempted = False
        for ev in evs:
            if isinstance(ev, StageCmdEvent) and ev.kind == "mode":
                raw_m = (ev.text or "").strip().lower()
                if raw_m in ("passive", "proactive"):
                    self.set_mode(raw_m)
                continue
            if self.arbiter.ingest(ev):
                preempted = True
        if preempted:
            with self._cv:
                # Preempt ONLY non-audience speculative solo turns (NEVER wipe un-aired gifts/replies!)
                self._beat_queue = deque(b for b in self._beat_queue if b.is_audience)
                if self._active_turn is not None and not self._active_turn.is_audience:
                    self._active_turn.done = True
                    self._active_turn.planned_beats.clear()
                self._presence_queue.clear()
                self._cv.notify_all()
        return preempted

    # -- Core Single-Track Cognitive Step (Used by Worker & Sync Mode) -------

    def _step_reply_once(self, *, force_flush: bool = False) -> bool:
        """Produce at most ONE `WindowBeat` (Priority: Audience Onset > Parallel Continuation > Idle Talk)."""
        self._ingest_bus()
        with self._lock:
            q_len = len(self._beat_queue)
            has_gift_queued = any(b.broadcast_state == BroadcastState.GIFT_THANK.value for b in self._beat_queue)
            active = self._active_turn
            turn_in_progress = active is not None and not active.done
            aud_turn_active = turn_in_progress and bool(active and active.is_audience)
            cur_scene = self._scene_state.copy()
            cur_mode = self.mode
            host_ep = self._host_epoch

        recent_txt = self.memory.recent_host_text(2)

        # 1. Audience Onset: while an audience multi-window reply is in progress, only URGENT events preempt!
        bundle = self.arbiter.pop_bundle(
            is_idle=(q_len == 0 and not turn_in_progress),
            urgent_only=(q_len > 0 or aud_turn_active),
            force_flush=force_flush,
            recent_host_text=recent_txt,
        )
        if bundle is not None:
            with self._lock:
                self._audience_llm_busy = True
                self._turn_seq += 1
                tid = self._turn_seq
                # Provide smooth conversational pivot if host was just speaking (incl. just-preempted turn or Ref2 cue!)
                pivot_ctx = (
                    active
                    if (
                        active is not None
                        and active.spoken_so_far
                        and (not active.done or self._last_aired_was_speech)
                    )
                    else None
                )

            uid, _ = bundle.primary_user(self.host.persona.language)
            vctx = self.memory.viewer_context_tag(uid, is_en=(self.host.persona.language == "en"))
            try:
                beat, ctx = self.window_brain.start_turn_window0(
                    bundle,
                    turn_id=tid,
                    epoch=bundle.epoch,
                    scene_state=cur_scene,
                    viewer_ctx=vctx,
                    pivot_from_turn=pivot_ctx,
                )
                with self._cv:
                    if self._host_epoch == host_ep:
                        # Preserve any un-aired high-priority gift window already queued!
                        if not has_gift_queued:
                            self._beat_queue.clear()
                        self._beat_queue.append(beat)
                        self._active_turn = ctx
                        self._presence_queue.clear()
                        self._cv.notify_all()
                return True
            finally:
                with self._cv:
                    self._audience_llm_busy = False
                    self._cv.notify_all()

        # 2. Hidden Parallel Continuation (0ms extra onset latency while GPU renders previous window!)
        if q_len == 0 and active is not None and not active.done:
            is_aud_cont = active.is_audience
            with self._lock:
                if is_aud_cont:
                    self._audience_llm_busy = True
                else:
                    self._idle_talk_llm_busy = True
            try:
                beat = self.window_brain.continue_turn_window(active, scene_state=cur_scene)
                with self._cv:
                    if self._host_epoch != host_ep:
                        return False
                    if (not is_aud_cont) and (self.arbiter.epoch != active.epoch or self.arbiter.has_urgent_event()):
                        active.done = True
                        return False
                    active.windows_emitted += 1
                    active.spoken_so_far.append(beat.say)
                    active.done = (beat.next_action != "continue") or (active.windows_emitted >= active.max_windows)
                    self._beat_queue.append(beat)
                    self._cv.notify_all()
                return True
            finally:
                with self._cv:
                    if is_aud_cont:
                        self._audience_llm_busy = False
                    else:
                        self._idle_talk_llm_busy = False
                    self._cv.notify_all()

        # 3. Breathable Adaptive Idle Talk (or PROACTIVE continuous solo host talk)
        if q_len == 0 and (active is None or active.done):
            due, silent_s = self.window_brain.should_trigger_idle_talk()
            want_solo = due or (cur_mode == BroadcastMode.PROACTIVE and silent_s >= 3.0)
            if want_solo and not self.arbiter.has_actionable_event(is_idle=True, recent_host_text=recent_txt):
                ep_before = self.arbiter.epoch
                with self._lock:
                    self._idle_talk_llm_busy = True
                    self._turn_seq += 1
                    tid = self._turn_seq
                try:
                    beat, ctx = self.window_brain.start_idle_talk_window0(
                        turn_id=tid,
                        epoch=ep_before,
                        silent_s=max(silent_s, 15.0) if cur_mode == BroadcastMode.PROACTIVE else silent_s,
                        scene_state=cur_scene,
                    )
                    with self._cv:
                        if (
                            self._host_epoch == host_ep
                            and self.arbiter.epoch == ep_before
                            and not self._beat_queue
                        ):
                            self._beat_queue.append(beat)
                            self._active_turn = ctx
                            self._presence_queue.clear()
                            self._cv.notify_all()
                            return True
                    return False
                finally:
                    with self._cv:
                        self._idle_talk_llm_busy = False
                        self._cv.notify_all()

        return False

    def _reply_worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                did = self._step_reply_once(force_flush=False)
                if not did:
                    # Event-driven wait on Condition (zero 100Hz CPU/I/O spin!)
                    self.bus.wait_for_event(timeout_s=0.06)
            except Exception:
                self._stop.wait(0.25)

    def _presence_worker_loop(self) -> None:
        """Prefetches non-looping living 3-beat idle arcs on the EXACT SAME WindowBrain KV prefix!"""
        while not self._stop.is_set():
            try:
                with self._lock:
                    if self.mode == BroadcastMode.PROACTIVE:
                        need = False
                    else:
                        q_len = len(self._presence_queue)
                        busy = self._audience_llm_busy or self._idle_talk_llm_busy or self._presence_llm_busy
                        has_speech_q = bool(self._beat_queue) or (
                            self._active_turn is not None and not self._active_turn.done
                        )
                        now_m = self._clock()
                        need = (
                            (not busy)
                            and (not has_speech_q)
                            and (q_len < self.hp.runtime.presence_prefetch_depth)
                            and (now_m >= self._presence_fail_until_m)
                        )
                        if need:
                            self._presence_llm_busy = True
                            base_ss = (
                                self._presence_queue[-1].end_scene_state.copy()
                                if (self._presence_queue and self._presence_queue[-1].end_scene_state is not None)
                                else self._scene_state.copy()
                            )
                            afterglow = self._last_aired_was_speech and (q_len == 0)
                            wid = self._window_id
                            host_ep = self._host_epoch
                if not need:
                    self._stop.wait(0.08)
                    continue

                ep = self.arbiter.epoch
                try:
                    beats = self.window_brain.generate_living_idle_arc(
                        scene_state=base_ss,
                        afterglow=afterglow,
                        epoch=ep,
                        origin_window_id=wid,
                    )
                    with self._cv:
                        if beats and self._host_epoch == host_ep and self.arbiter.epoch == ep and not self._beat_queue:
                            self._presence_queue.extend(beats)
                            self._cv.notify_all()
                        elif not beats:
                            self._presence_fail_until_m = self._clock() + self.hp.runtime.presence_fail_backoff_s
                finally:
                    with self._lock:
                        self._presence_llm_busy = False
            except Exception:
                with self._lock:
                    self._presence_llm_busy = False
                self._stop.wait(0.3)

    # -- Synchronous Window Emission (Called Once Per Rendered Video Window) -

    def _fallback_idle_beat(self, scene_state: PhysicalSceneState) -> WindowBeat:
        """Offline/cold-boot living presence fallback (also cleanly exits any non-default stunt!)."""
        pui = self.host.effective_presence_ui()
        def_fr = self.host.visual.framing
        eff_ss = scene_state.copy()
        if self._live_controls.has_ref2():
            eff_ss.persist = True
        non_def = (not eff_ss.persist) and eff_ss.is_non_default(def_fr)
        poss = "his" if self.host.persona.gender == "male" else "her"
        act = (
            f"returns comfortably to {poss} relaxed front-facing portrait posture with lips softly closed"
            if non_def
            else f"holds a poised, relaxed gaze forward with lips softly closed and calm natural breathing"
        )
        return WindowBeat(
            say="",
            action_en=act,
            turn_position=TurnPosition.SOLO,
            next_action="pause",
            start_scene_state=eff_ss.copy(),
            end_scene_state=eff_ss.baseline(def_fr),
            broadcast_state=BroadcastState.PRESENCE_IDLE.value,
            expr_state=(
                VisualExprState.AFTERGLOW.value if self._last_aired_was_speech else VisualExprState.CALM_PRESENCE.value
            ),
            mood="calm_warm",
            topic=pui.idle_chapter,
            thought=pui.idle_thought,
            window_dur_s=self.idle_window_s,
            lead_s=self.idle_window_s,
            is_audience=False,
            action_source="presence_fallback",
            skip_history_commit=True,
        )

    def _presence_to_window_beat(self, pb: PresenceBeat, scene_state: PhysicalSceneState) -> WindowBeat:
        pui = self.host.effective_presence_ui()
        def_fr = self.host.visual.framing
        b_start = pb.start_scene_state.copy() if pb.start_scene_state is not None else scene_state.copy()
        b_end = pb.end_scene_state.copy() if pb.end_scene_state is not None else scene_state.baseline(def_fr)
        # Always synchronize outfit & live `outfit_ttl` from current `_scene_state` (prevents stale prefetch TTL reset!)
        b_start.outfit = scene_state.outfit
        b_start.outfit_ttl = scene_state.outfit_ttl
        b_end.outfit = scene_state.outfit if scene_state.outfit_ttl > 0 else ""
        b_end.outfit_ttl = scene_state.outfit_ttl
        return WindowBeat(
            say="",
            action_en=pb.action_en,
            shot_en=pb.shot_en,
            turn_position=TurnPosition.SOLO,
            next_action="pause",
            start_scene_state=b_start,
            end_scene_state=b_end,
            broadcast_state=BroadcastState.PRESENCE_IDLE.value,
            expr_state=pb.expr_state,
            mood=pb.mood,
            topic=pui.idle_chapter,
            thought=pb.thought or pui.idle_thought,
            window_dur_s=self.idle_window_s,
            lead_s=self.idle_window_s,
            is_audience=False,
            llm_s=pb.llm_s,
            action_source="living_idle_arc",
            skip_history_commit=True,
        )

    def _serialize_bundle(self, bundle: PerceivedBundle | None) -> dict[str, Any] | None:
        if bundle is None:
            return None
        is_en = self.host.persona.language == "en"
        ev = bundle.primary
        comp = self.governance.compliance
        fallback_nick = default_viewer_label("en" if is_en else "zh")
        raw_nick = str(getattr(ev, "nickname", "") or "")
        if bundle.bundle_kind == "stage_cmd":
            nick = raw_nick or ("Director" if is_en else "导播")
            extra_d = getattr(ev, "extra", None) or {}
            summary = str(extra_d.get("ui_label") or bundle.summary("en" if is_en else "zh"))
        else:
            nick, _ = comp.sanitize_nickname(raw_nick, fallback=fallback_nick)
            summary = bundle.summary("en" if is_en else "zh")
        if comp.find_banned_speech(summary):
            summary = "[Compliance filtered]" if is_en else "[已合规过滤]"
        return {
            "type": bundle.bundle_kind,
            "intent": bundle.intent,
            "nickname": nick,
            "user_id": str(getattr(ev, "user_id", "")),
            "text": summary,
            "ts": float(getattr(ev, "ts", time.time())),
            "selection_score": bundle.selection_score,
        }

    def next_plan(self, *, max_wait_s: float | None = None) -> RenderPlan:
        """Emit the next engine-ready `RenderPlan` and atomically Commit-on-Air."""
        self._ingest_bus()

        # Sync mode (`start_workers=False`, used in deterministic unit tests & offline evals)
        if not self._threads:
            self._step_reply_once(force_flush=True)

        # Bounded wait ONLY when an urgent audience reply is actively in flight or ready to flush
        wait_budget = self.hp.runtime.audience_wait_budget_s if max_wait_s is None else max(0.0, float(max_wait_s))
        if wait_budget > 0.0:
            deadline = time.perf_counter() + wait_budget
            while True:
                with self._cv:
                    if self._beat_queue:
                        break
                    in_flight = self._audience_llm_busy or self.arbiter.has_urgent_event()
                    rem = deadline - time.perf_counter()
                    if (not in_flight) or rem <= 0.0:
                        break
                    self._cv.wait(timeout=min(0.03, rem))

        # Pop next WindowBeat (Spoken Queue > Living Presence Arc > Fallback Presence)
        popped_presence: PresenceBeat | None = None
        with self._lock:
            cur_scene = self._scene_state.copy()
            if self._beat_queue:
                beat = self._beat_queue.popleft()
            elif self._presence_queue:
                popped_presence = self._presence_queue.popleft()
                beat = self._presence_to_window_beat(popped_presence, cur_scene)
            else:
                beat = self._fallback_idle_beat(cur_scene)

            wid = self._window_id
            host_snap = self.host
            gov_snap = self.governance
            mode_snap = self.mode
            sv_snap = self._session_version

            # 1. Step 4D AffectModel for this aired beat (drives live `voice_tone_en` & Studio UI!)
            intent = beat.bundle.intent if beat.bundle is not None else ""
            self.affect.step(beat.broadcast_state, intent=intent)
            affect_dict = self.affect.current_dict()
            voice_tone_en = str(affect_dict.get("voice_tone_en") or host_snap.vocal.timbre_en)

            # 2. Compile engine-native prompt under `_cv` so `reload_host()`/`set_controls()` can never tear state mid-compile.
            compiled = self.compiler.compile(
                beat,
                scene_state=cur_scene,
                voice_tone_en=voice_tone_en,
                governance=gov_snap,
                window_id=wid,
            )

        # 3. Commit-on-Air across Runtime, WindowBrain KV History, and TransactionalMemoryStore
        actual_win_s = (
            self.idle_window_s
            if not compiled.uses_audio_ref
            else (self.onset_window_s if beat.fast_onset else self.window_s)
        )
        with self._cv:
            self._prev_scene_snap = cur_scene.copy()
            self._last_emitted_beat = beat
            self._last_emitted_win_s = actual_win_s
            if not compiled.uses_audio_ref:
                self._last_popped_presence = popped_presence
            else:
                self._last_popped_presence = None

            self._scene_state = compiled.end_scene_state.copy()
            # Tick bounded outfit TTL during quiet idle ONLY when Agent did NOT mark `persist=True`
            if (not compiled.uses_audio_ref) and self._scene_state.outfit and (not self._scene_state.persist):
                if self._scene_state.outfit_ttl > 1:
                    self._scene_state.outfit_ttl -= 1
                else:
                    self._scene_state.outfit = ""
                    self._scene_state.outfit_ttl = 0
                    self._presence_queue.clear()  # Flush stale outfit-era prefetched idle beats immediately!
            # Tick bounded temporary FX TTL (makeup try-on / lighting / close-up / wearable) when not permanently persisted via Ref2
            def_fr_now = host_snap.visual.framing
            if (
                (not self._live_controls.has_ref2())
                and (not self._scene_state.persist)
                and self._scene_state.has_transient_fx(def_fr_now)
            ):
                if self._scene_state.fx_ttl > 1:
                    self._scene_state.fx_ttl -= 1
                elif self._scene_state.fx_ttl == 1 or (not compiled.uses_audio_ref):
                    self._scene_state.fx_ttl = 0
                    self._scene_state.framing = def_fr_now
                    self._scene_state.orientation = "front"
                    self._scene_state.skin_makeup = ""
                    self._scene_state.lighting_fx = ""
                    self._scene_state.held_prop = ""
                    self._scene_state.wearables = ""
                    self._presence_queue.clear()
            self._window_id += 1
            self._stream_t_s += actual_win_s
            stream_t_now = self._stream_t_s
            self._last_aired_was_speech = compiled.uses_audio_ref
            self._last_aired_chars = beat.chars
            self._cv.notify_all()

        aired_say = beat.say if compiled.uses_audio_ref else ""
        self.window_brain.commit_aired_beat(beat)
        self.memory.commit_window(
            beat=beat,
            aired_say=aired_say,
            window_s=actual_win_s,
            stream_t_s=stream_t_now,
            compliance=gov_snap.compliance,
        )

        pui = host_snap.effective_presence_ui()
        chapter = beat.topic or (pui.idle_chapter if not compiled.uses_audio_ref else pui.scene_tag)
        ev_dict = self._serialize_bundle(beat.bundle)

        # Log actual dynamic H3 content (`detailed_description` + `overall_soundscape` + `non_diegetic_music`)
        # instead of truncating at 240 chars of immutable `subject_definitions:`!
        dyn_idx = compiled.prompt.find("detailed_description:")
        trace_prompt = (
            compiled.prompt[dyn_idx : dyn_idx + 1600]
            if dyn_idx >= 0
            else compiled.prompt[:1600]
        )

        trace = AgentTrace(
            ts=time.time(),
            window_id=wid,
            session_version=sv_snap,
            host_id=host_snap.host_id,
            engine=self.compiler.engine_name,
            broadcast_mode=mode_snap.value,
            broadcast_state=beat.broadcast_state,
            prompt_state=compiled.prompt_state,
            route_tag=compiled.route_tag,
            audio_mode=compiled.audio_mode,
            turn_position=beat.turn_position.value,
            spoken_line=aired_say,
            chars=beat.chars if compiled.uses_audio_ref else 0,
            pred_speech_s=beat.pred_speech_s if compiled.uses_audio_ref else 0.0,
            lead_s=beat.lead_s if compiled.uses_audio_ref else actual_win_s,
            tail_s=beat.tail_s if compiled.uses_audio_ref else 0.0,
            window_s=actual_win_s,
            llm_s=beat.llm_s,
            action_source=beat.action_source,
            body_en=compiled.body_en,
            camera_en=compiled.camera_en,
            sfx_en=compiled.sfx_en,
            affect=affect_dict,
            end_scene_state=compiled.end_scene_state.to_dict(),
            critique_notes=list(beat.critique_notes),
            policy_flag=beat.policy_flag,
            event_summary=(ev_dict["text"] if ev_dict else ""),
            room_silent_s=self.memory.room_silent_s(),
            prompt_preview=trace_prompt,
        )
        self.tracer.log(trace)

        return RenderPlan(
            window_id=wid,
            audio_mode=compiled.audio_mode,
            uses_audio_ref=compiled.uses_audio_ref,
            spoken_line=aired_say,
            chars=beat.chars if compiled.uses_audio_ref else 0,
            pred_speech_s=beat.pred_speech_s if compiled.uses_audio_ref else 0.0,
            lead_s=beat.lead_s if compiled.uses_audio_ref else actual_win_s,
            tail_s=beat.tail_s if compiled.uses_audio_ref else 0.0,
            window_s=actual_win_s,
            turn_position=beat.turn_position.value,
            has_more_in_turn=beat.has_more_in_turn,
            prompt=compiled.prompt,
            body_en=compiled.body_en,
            camera_en=compiled.camera_en,
            sfx_en=compiled.sfx_en,
            expr_state=beat.expr_state,
            prompt_state=compiled.prompt_state,
            route_tag=compiled.route_tag,
            broadcast_mode=mode_snap.value,
            broadcast_state=beat.broadcast_state,
            chapter=chapter,
            topic_note=chapter[:48],
            thought=beat.thought,
            affect=affect_dict,
            event=ev_dict,
            has_sfx=compiled.has_sfx,
            fast_onset=beat.fast_onset and compiled.uses_audio_ref,
            end_scene_state=compiled.end_scene_state.to_dict(),
            policy_flag=beat.policy_flag,
            engine_extra=compiled.engine_extra,
        )

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            scene_d = self._scene_state.to_dict()
            q_len = len(self._beat_queue)
            p_len = len(self._presence_queue)
            mode_v = self.mode.value
            wid = self._window_id
        return {
            "host_id": self.host.host_id,
            "engine": self.compiler.engine_name,
            "mode": mode_v,
            "window_id": wid,
            "queued_beats": q_len,
            "queued_presence": p_len,
            "scene_state": scene_d,
            "affect": self.affect.current_dict(),
            "brain": self.window_brain.stats(),
            "arbiter": self.arbiter.stats(),
            "memory": self.memory.stats(),
            "gateway": self.gateway.stats() if self.gateway is not None else None,
            "hyperparams": self.hp.to_dict(),
            "governance_preset": self.governance.preset_id,
            "live_controls": self.live_controls_dict(),
        }

    def close(self) -> None:
        self._stop.set()
        self.bus.wake()
        with self._cv:
            self._cv.notify_all()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        if self.gateway is not None:
            self.gateway.close()
        self.tracer.close()
