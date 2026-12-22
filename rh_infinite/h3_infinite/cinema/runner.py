"""Cinema Production Orchestrator (`runner.py`) — Dual Backend (`1gpu` Direct Seam-Zero + `serve` Thin Client).

Supports BOTH execution modes through ONE clean `CinemaRunner` API:
  - `backend="1gpu"` (`--tier 2+2 | 3+3 | 4+4`): Calls `H3TwoPassEngine` directly in-process
    (zero server daemon needed, `< 24 GiB` peak VRAM on 1x RTX 5090, works 100% offline with
    `--storyboard <json> --no-vlm-guard` and zero LLM API keys!).
  - `backend="serve"`: Connects as a `0.5s` thin client to `rh-infinite serve` via
    `rh_infinite.serve.client.H3ServerClient` with cooperative lease preemption, O(1) Handle-branching
    Best-of-2 / single-shot reroll, and `/dev/shm` zero-copy IPC.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Literal

from ..core.omni_ref import DECODE_CUT
from .anchor_harvester import AnchorHarvester
from .compiler import compile_window_prompt_and_refs
from .director import CinemaDirector, CinemaLLMClient
from .guard import CinemaQualityGuard, GuardResult
from .mastering import assemble_film, save_shot_artifacts
from .schema import StoryboardPlan, WindowPlan, WorldState

EventCallback = Callable[[dict[str, Any]], None]
CinemaBackend = Literal["1gpu", "serve"]


class CinemaRunner:
    """Unified General AIGC Long-Video Cinema Runner (`1gpu` direct Seam-Zero OR `serve` thin client)."""

    def __init__(
        self,
        *,
        backend: CinemaBackend = "1gpu",
        tier: str = "3+3",
        model_server_url: str | None = None,
        llm_client: CinemaLLMClient | None = None,
        enable_vlm_guard: bool | None = None,
        device: int = 0,
    ) -> None:
        if backend not in ("1gpu", "serve"):
            raise ValueError(f"Unsupported CinemaRunner backend={backend!r}; expected '1gpu' or 'serve'")
        self.backend: CinemaBackend = backend
        self.tier: str = tier if tier in ("2+2", "3+3", "4+4") else "3+3"
        self.device = int(device)
        self.enable_vlm_guard_override = enable_vlm_guard
        self.llm: CinemaLLMClient | None = llm_client
        self._director: CinemaDirector | None = None
        self._client: Any = None
        self.model_server_url: str | None = model_server_url

    @property
    def director(self) -> CinemaDirector:
        if self._director is None:
            if self.llm is None:
                self.llm = CinemaLLMClient()
            self._director = CinemaDirector(llm=self.llm)
        return self._director

    def _get_serve_client(self) -> Any:
        if self._client is None:
            from rh_infinite.serve.client import H3ServerClient
            from rh_infinite.serve.protocol import DEFAULT_MODEL_SERVER_HOST, DEFAULT_MODEL_SERVER_PORT

            url = self.model_server_url or f"http://{DEFAULT_MODEL_SERVER_HOST}:{DEFAULT_MODEL_SERVER_PORT}"
            self.model_server_url = url
            self._client = H3ServerClient(base_url=url)
        return self._client

    def _emit(self, cb: EventCallback | None, event: dict[str, Any]) -> None:
        if cb is not None:
            try:
                cb(event)
            except Exception:
                pass

    def _chain_style_header(self, plan: StoryboardPlan, win: WindowPlan) -> str:
        if win.transition_in != "CONTINUE":
            return ""
        idx = next((i for i, w in enumerate(plan.windows) if w.window_id == win.window_id), 0)
        for prev_i in range(idx, -1, -1):
            pw = plan.windows[prev_i]
            if prev_i == 0 or pw.transition_in != "CONTINUE":
                return pw.lighting_style or plan.spec.visual_style_en
        return plan.spec.visual_style_en

    def _make_guard(self, plan: StoryboardPlan) -> CinemaQualityGuard:
        want_vlm = (
            bool(self.enable_vlm_guard_override)
            if self.enable_vlm_guard_override is not None
            else bool(plan.spec.enable_vlm_guard)
        )
        llm = self.llm
        if want_vlm and llm is None:
            try:
                llm = CinemaLLMClient(require_api_key=True)
            except Exception:
                want_vlm = False
        return CinemaQualityGuard(llm=llm if want_vlm else None, enable_vlm=want_vlm)

    # ------------------------------------------------------------------
    # 1-GPU Direct Seam-Zero Two-Pass Execution (zero server required!)
    # ------------------------------------------------------------------
    def _render_project_1gpu(
        self,
        plan: StoryboardPlan,
        project_dir: Path,
        *,
        on_event: EventCallback | None = None,
        bgm_path: Path | None = None,
        max_windows: int | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        from ..single_gpu.two_pass import H3TwoPassEngine

        t0 = time.perf_counter()
        project_dir = Path(project_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        plan_path = project_dir / "storyboard.json"
        plan.save(plan_path)

        eff_tier = self.tier or getattr(plan.spec, "quality_tier", "3+3")
        harvester = AnchorHarvester(project_dir)
        guard = self._make_guard(plan)
        world_state = WorldState()
        telemetry: list[dict[str, Any]] = []

        target_wins = plan.windows[: int(max_windows)] if (max_windows and max_windows > 0) else plan.windows
        n_wins = len(target_wins)
        peak_vram_max = 0.0

        self._emit(on_event, {"type": "status", "stage": "loading_1gpu_engine", "tier": eff_tier})
        engine = H3TwoPassEngine(device=self.device)
        prev_hist_v: Any = None
        prev_hist_a: Any = None
        prev_tail_rgb: Any = None

        try:
            for idx, win in enumerate(target_wins):
                if cancel_event is not None and cancel_event.is_set():
                    self._emit(on_event, {"type": "cancelled", "done_windows": len(telemetry), "total": n_wins})
                    return {"cancelled": True, "done_windows": len(telemetry), "total_windows": n_wins}
                next_trans = target_wins[idx + 1].transition_in if (idx + 1) < n_wins else "CUT"
                is_last_in_chain = next_trans != "CONTINUE"
                use_hist = (idx > 0) and (win.transition_in == "CONTINUE") and (prev_hist_v is not None)

                win.status = "rendering"
                self._emit(
                    on_event,
                    {
                        "type": "window_start",
                        "window_id": win.window_id,
                        "index": idx,
                        "total": n_wins,
                        "shot_id": win.shot_id,
                        "transition": win.transition_in,
                        "latent_frames": win.latent_frames,
                        "backend": "1gpu",
                        "tier": eff_tier,
                    },
                )

                chain_style = self._chain_style_header(plan, win)
                cw = compile_window_prompt_and_refs(
                    win,
                    registry=plan.registry,
                    spec=plan.spec,
                    next_window_transition=next_trans,
                    chain_style_header=chain_style,
                    observed_end_state=(world_state.last_visual_summary if win.transition_in == "CONTINUE" else ""),
                )
                if not cw.is_valid:
                    raise RuntimeError(f"Window {win.window_id} failed compile firewall: {cw.errors}")
                win.compiled_prompt = cw.prompt

                ref_images = [r.path for r in cw.ref_specs if r.kind == "image"]
                ref_videos = [(r.path, bool(r.include_video_audio)) for r in cw.ref_specs if r.kind == "video"]
                ref_audios = [r.path for r in cw.ref_specs if r.kind == "audio"]
                has_any_audio_ref = bool(ref_audios) or any(has_a for _, has_a in ref_videos)
                ref_counts = {"images": len(ref_images), "videos": len(ref_videos), "audios": len(ref_audios)}

                n_initial = 2 if (plan.spec.enable_best_of_2 and win.hero_shot) else 1
                aud_cut = DECODE_CUT if use_hist else 0
                candidates: list[tuple[dict[str, Any], GuardResult, int]] = []
                for c_i in range(n_initial):
                    if cancel_event is not None and cancel_event.is_set():
                        self._emit(on_event, {"type": "cancelled", "done_windows": len(telemetry), "total": n_wins})
                        return {"cancelled": True, "done_windows": len(telemetry), "total_windows": n_wins}
                    c_seed = int(win.seed) + c_i * 101
                    out = engine.render_window(
                        prompt=cw.prompt,
                        width=plan.spec.width,
                        height=plan.spec.height,
                        latent_frames=win.latent_frames,
                        seed=c_seed,
                        ref_images=ref_images,
                        ref_videos=ref_videos,
                        ref_audios=ref_audios,
                        tier=eff_tier,
                        two_pass=True,
                        with_hist=use_hist,
                        history_video=prev_hist_v if use_hist else None,
                        history_audio=prev_hist_a if use_hist else None,
                        prev_tail_rgb=prev_tail_rgb if use_hist else None,
                        decode_pixels=True,
                        is_last=is_last_in_chain,
                        next_is_continue=(not is_last_in_chain),
                        uses_audio_ref=has_any_audio_ref,
                    )
                    g = guard.inspect_window(
                        win=win,
                        rgb=out["rgb"],
                        wav=out["wav"],
                        registry=plan.registry,
                        world_state=world_state,
                        sr=out["sample_rate"],
                        audio_cut_frames=aud_cut,
                        mutate_world_state=False,
                    )
                    candidates.append((out, g, c_seed))

                best_idx = max(range(len(candidates)), key=lambda i: (candidates[i][1].passed, candidates[i][1].score))
                win_out, win_g, win_seed = candidates[best_idx]
                if win_g.passed and win_g.vlm_observation:
                    if win_g.vlm_observation.get("observed_end_state"):
                        world_state.last_visual_summary = str(win_g.vlm_observation["observed_end_state"])
                    if win_g.vlm_observation.get("lighting_notes"):
                        world_state.lighting_notes = str(win_g.vlm_observation["lighting_notes"])
                win.seed = win_seed
                peak_vram_max = max(peak_vram_max, float(win_out["peak_vram_gib"]))

                prev_hist_v = win_out["history_video_pub"]
                prev_hist_a = win_out["history_audio_raw"]
                prev_tail_rgb = win_out.get("vae_tail_rgb")

                harv = harvester.harvest_after_window(
                    win=win,
                    rgb=win_out["rgb"],
                    wav=win_out["wav"],
                    registry=plan.registry,
                    sr=win_out["sample_rate"],
                    audio_cut_frames=aud_cut,
                    refresh_non_locked=True,
                )
                saved = save_shot_artifacts(
                    project_dir=project_dir,
                    win=win,
                    rgb=win_out["rgb"],
                    wav=win_out["wav"],
                    sr=win_out["sample_rate"],
                    audio_cut_frames=aud_cut,
                )
                win.status = "done"
                win.qa_report = {
                    **win_g.to_dict(),
                    "backend": "1gpu",
                    "tier": eff_tier,
                    "candidates_tried": len(candidates),
                    "timing": win_out["timing"],
                    "vram_max_gb": win_out["peak_vram_gib"],
                    "ref_counts": ref_counts,
                    "slot_map": cw.slot_map,
                    "harvested": harv,
                }
                world_state.last_scene_id = win.scene_id
                world_state.completed_windows += 1

                dirty_ids = set(harv["visuals"].keys()) | set(harv["audios"].keys())
                for j in range(idx + 1, len(plan.windows)):
                    wj = plan.windows[j]
                    uses_dirty = (
                        any(b.asset_id in dirty_ids for b in wj.refs.visuals)
                        or any(b.asset_id in dirty_ids for b in wj.refs.videos)
                        or any(b.asset_id in dirty_ids for b in wj.refs.audios)
                    )
                    if uses_dirty or (j == idx + 1 and wj.transition_in == "CONTINUE"):
                        nt_j = plan.windows[j + 1].transition_in if (j + 1) < len(plan.windows) else "CUT"
                        cw_j = compile_window_prompt_and_refs(
                            wj,
                            registry=plan.registry,
                            spec=plan.spec,
                            next_window_transition=nt_j,
                            chain_style_header=self._chain_style_header(plan, wj),
                            observed_end_state=(world_state.last_visual_summary if (j == idx + 1 and wj.transition_in == "CONTINUE") else ""),
                        )
                        wj.compiled_prompt = cw_j.prompt
                plan.save(plan_path)

                rec = {
                    "window_id": win.window_id,
                    "shot_id": win.shot_id,
                    "scene_id": win.scene_id,
                    "transition": win.transition_in,
                    "latent_frames": win.latent_frames,
                    "frames": int(win_out["rgb"].shape[0]),
                    "refs": ref_counts,
                    "slot_map": cw.slot_map,
                    "candidates": len(candidates),
                    "qa_passed": win_g.passed,
                    "qa_score": win_g.score,
                    "timing": win_out["timing"],
                    "vram_max_gb": win_out["peak_vram_gib"],
                    "harvested_visuals": list(harv["visuals"].keys()),
                    "harvested_audios": list(harv["audios"].keys()),
                    "preview_mp4": saved["preview_mp4"],
                }
                telemetry.append(rec)
                print(
                    f"  [Cinema-1GPU:{eff_tier} W{win.window_id:02d}/{n_wins} {win.shot_id} {win.transition_in}] "
                    f"refs={ref_counts} DiT={win_out['timing'].get('dit_s', 0):.2f}s "
                    f"VAE={win_out['timing'].get('vae_s', 0):.2f}s VRAM={win_out['peak_vram_gib']:.2f}G "
                    f"QA={win_g.score:.1f} harv={list(harv['visuals'].keys())}",
                    flush=True,
                )
                self._emit(on_event, {"type": "window_done", **rec})

            self._emit(on_event, {"type": "status", "stage": "mastering"})
            master_info = assemble_film(plan, project_dir, bgm_path=bgm_path)
            plan.save(plan_path)

            summary = {
                "backend": "1gpu",
                "tier": eff_tier,
                "project_id": plan.spec.project_id,
                "title": plan.spec.title,
                "genre": plan.spec.genre,
                "style_skill": plan.spec.style_skill,
                "width": plan.spec.width,
                "height": plan.spec.height,
                "total_windows": n_wins,
                "wall_s": round(time.perf_counter() - t0, 2),
                "peak_vram_max_gib": round(peak_vram_max, 3),
                "master": master_info,
                "windows": telemetry,
            }
            (project_dir / "render_report.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self._emit(on_event, {"type": "complete", **summary})
            return summary
        finally:
            engine.close()

    # ------------------------------------------------------------------
    # Multi-GPU Persistent Model Server Thin Client (`backend="serve"`)
    # ------------------------------------------------------------------
    def _prepare_window_serve(
        self,
        *,
        owner: str,
        win: WindowPlan,
        plan: StoryboardPlan,
        next_transition: str,
        world_state: WorldState,
    ) -> tuple[Any, dict[str, Any]]:
        """Compile prompt/refs and hoist `encode_prefix` once per window across Best-of-2/retries."""
        client = self._get_serve_client()
        chain_style = self._chain_style_header(plan, win)
        cw = compile_window_prompt_and_refs(
            win,
            registry=plan.registry,
            spec=plan.spec,
            next_window_transition=next_transition,
            chain_style_header=chain_style,
            observed_end_state=(world_state.last_visual_summary if win.transition_in == "CONTINUE" else ""),
        )
        if not cw.is_valid:
            raise RuntimeError(f"Window {win.window_id} failed compile firewall: {cw.errors}")
        win.compiled_prompt = cw.prompt

        pfx = client.encode_prefix(
            references=cw.ref_specs,
            width=plan.spec.width,
            height=plan.spec.height,
            target_t=1536,
            owner=owner,
            cache_namespace="cinema",
        )
        return cw, pfx

    def _render_single_candidate_serve(
        self,
        *,
        owner: str,
        win: WindowPlan,
        plan: StoryboardPlan,
        parent_handle_id: str | None,
        is_last_in_chain: bool,
        seed: int,
        next_transition: str,
        world_state: WorldState,
        guard: CinemaQualityGuard,
        prepared: tuple[Any, dict[str, Any]] | None = None,
        abort_id: str | None = None,
    ) -> tuple[Any, GuardResult, dict[str, Any]]:
        client = self._get_serve_client()
        if prepared is None:
            cw, pfx = self._prepare_window_serve(
                owner=owner,
                win=win,
                plan=plan,
                next_transition=next_transition,
                world_state=world_state,
            )
        else:
            cw, pfx = prepared
        has_any_audio_ref = any(
            (r.kind == "audio") or (r.kind == "video" and r.include_video_audio) for r in cw.ref_specs
        )
        tier_steps = {"2+2": 4, "3+3": 6, "4+4": 8}.get(self.tier, 6)
        eff_steps = int(tier_steps)
        eff_lt = min(42, int(win.latent_frames))
        is_cont = (win.transition_in == "CONTINUE") and (parent_handle_id is not None)
        res = client.generate_window(
            owner=owner,
            prefix_id=pfx["prefix_id"],
            prompt=cw.prompt,
            width=plan.spec.width,
            height=plan.spec.height,
            latent_frames=eff_lt,
            seed=seed,
            transition="CONTINUE" if is_cont else "CUT",
            parent_handle_id=parent_handle_id if is_cont else None,
            is_last=is_last_in_chain,
            uses_audio_ref=has_any_audio_ref,
            sparse_mode="off",
            steps=eff_steps,
            abort_id=abort_id,
            stabilize={
                "enable_spectral_cov": is_cont,
                "spectral_blend": 0.25,
                "profile": "stunt",
                "apply_deflicker": False,
                "deflicker_reset": (not is_cont),
            },
            engine_kwargs={"tier": self.tier},
        )
        assert res.rgb is not None and res.wav is not None
        g = guard.inspect_window(
            win=win,
            rgb=res.rgb,
            wav=res.wav,
            registry=plan.registry,
            world_state=world_state,
            sr=res.sample_rate,
            audio_cut_frames=(DECODE_CUT if is_cont else 0),
            mutate_world_state=False,
        )
        meta = {
            "prefix_id": pfx["prefix_id"],
            "prefix_hit": pfx["cache_hit"],
            "prefix_s": pfx["seconds"],
            "ref_counts": pfx["counts"],
            "ncv": pfx["ncv"],
            "nca": pfx["nca"],
            "is_zero_ref": cw.is_zero_ref,
            "slot_map": cw.slot_map,
            "subject_map": cw.subject_map,
            "seed": seed,
        }
        return res, g, meta

    def _render_project_serve(
        self,
        plan: StoryboardPlan,
        project_dir: Path,
        *,
        on_event: EventCallback | None = None,
        bgm_path: Path | None = None,
        release_handles_on_finish: bool = False,
        max_windows: int | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        from rh_infinite.serve.client import H3ModelServerError

        t0 = time.perf_counter()
        project_dir = Path(project_dir)
        project_dir.mkdir(parents=True, exist_ok=True)
        plan_path = project_dir / "storyboard.json"
        plan.save(plan_path)

        client = self._get_serve_client()
        owner = f"cinema_{plan.spec.project_id}_{os.getpid()}"
        self._emit(on_event, {"type": "status", "stage": "acquiring_lease", "owner": owner})
        client.wait_ready(timeout_s=240.0)
        client.acquire_lease(owner=owner, role="cinema", preempt=True, timeout_s=35.0)

        harvester = AnchorHarvester(project_dir)
        guard = self._make_guard(plan)
        world_state = WorldState()
        telemetry: list[dict[str, Any]] = []

        target_wins = plan.windows[: int(max_windows)] if (max_windows and max_windows > 0) else plan.windows
        n_wins = len(target_wins)

        try:
            for idx, win in enumerate(target_wins):
                if cancel_event is not None and cancel_event.is_set():
                    self._emit(on_event, {"type": "cancelled", "done_windows": len(telemetry), "total": n_wins})
                    return {"cancelled": True, "done_windows": len(telemetry), "total_windows": n_wins}
                next_trans = target_wins[idx + 1].transition_in if (idx + 1) < n_wins else "CUT"
                is_last_in_chain = next_trans != "CONTINUE"
                parent_hid = (
                    target_wins[idx - 1].handle_id
                    if (idx > 0 and win.transition_in == "CONTINUE")
                    else None
                )

                win.status = "rendering"
                base_abort_id = f"{owner}_w{win.window_id}"
                self._emit(
                    on_event,
                    {
                        "type": "window_start",
                        "window_id": win.window_id,
                        "index": idx,
                        "total": n_wins,
                        "done_count": idx,
                        "progress": int(round(10 + (idx / max(1, n_wins)) * 82)),
                        "shot_id": win.shot_id,
                        "transition": win.transition_in,
                        "latent_frames": win.latent_frames,
                        "backend": "serve",
                        "abort_id": f"{base_abort_id}_c0",
                    },
                )

                prepared = self._prepare_window_serve(
                    owner=owner,
                    win=win,
                    plan=plan,
                    next_transition=next_trans,
                    world_state=world_state,
                )
                candidates: list[tuple[Any, GuardResult, dict[str, Any]]] = []
                n_initial = 2 if (plan.spec.enable_best_of_2 and win.hero_shot) else 1
                for c_i in range(n_initial):
                    if cancel_event is not None and cancel_event.is_set():
                        c_hids = [c[0].handle_id for c in candidates if getattr(c[0], "handle_id", None)]
                        if c_hids:
                            try:
                                client.release_handles(c_hids)
                            except H3ModelServerError:
                                pass
                        self._emit(on_event, {"type": "cancelled", "done_windows": len(telemetry), "total": n_wins})
                        return {"cancelled": True, "done_windows": len(telemetry), "total_windows": n_wins}
                    c_abort_id = f"{base_abort_id}_c{c_i}"
                    if c_i > 0:
                        self._emit(on_event, {"type": "status", "stage": f"rendering_w{win.window_id}", "abort_id": c_abort_id})
                    res, g, meta = self._render_single_candidate_serve(
                        owner=owner,
                        win=win,
                        plan=plan,
                        parent_handle_id=parent_hid,
                        is_last_in_chain=is_last_in_chain,
                        seed=win.seed + c_i * 101,
                        next_transition=next_trans,
                        world_state=world_state,
                        guard=guard,
                        prepared=prepared,
                        abort_id=c_abort_id,
                    )
                    candidates.append((res, g, meta))

                if not any(g.passed for _, g, _ in candidates):
                    if cancel_event is not None and cancel_event.is_set():
                        c_hids = [c[0].handle_id for c in candidates if getattr(c[0], "handle_id", None)]
                        if c_hids:
                            try:
                                client.release_handles(c_hids)
                            except H3ModelServerError:
                                pass
                        self._emit(on_event, {"type": "cancelled", "done_windows": len(telemetry), "total": n_wins})
                        return {"cancelled": True, "done_windows": len(telemetry), "total_windows": n_wins}
                    r_abort_id = f"{base_abort_id}_retry"
                    self._emit(on_event, {"type": "status", "stage": f"retrying_w{win.window_id}", "abort_id": r_abort_id})
                    res_r, g_r, meta_r = self._render_single_candidate_serve(
                        owner=owner,
                        win=win,
                        plan=plan,
                        parent_handle_id=parent_hid,
                        is_last_in_chain=is_last_in_chain,
                        seed=win.seed + 777,
                        next_transition=next_trans,
                        world_state=world_state,
                        guard=guard,
                        prepared=prepared,
                        abort_id=r_abort_id,
                    )
                    candidates.append((res_r, g_r, meta_r))

                best_idx = max(range(len(candidates)), key=lambda i: (candidates[i][1].passed, candidates[i][1].score))
                win_res, win_g, win_meta = candidates[best_idx]
                if win_g.passed and win_g.vlm_observation:
                    if win_g.vlm_observation.get("observed_end_state"):
                        world_state.last_visual_summary = str(win_g.vlm_observation["observed_end_state"])
                    if win_g.vlm_observation.get("lighting_notes"):
                        world_state.lighting_notes = str(win_g.vlm_observation["lighting_notes"])
                losers = [
                    candidates[i][0].handle_id
                    for i in range(len(candidates))
                    if i != best_idx and candidates[i][0].handle_id
                ]
                if losers:
                    try:
                        client.release_handles(losers)
                    except H3ModelServerError:
                        pass

                assert win_res.rgb is not None and win_res.wav is not None
                win.handle_id = win_res.handle_id
                win.seed = int(win_meta["seed"])

                aud_cut = DECODE_CUT if (win.transition_in == "CONTINUE" and parent_hid is not None) else 0
                harv = harvester.harvest_after_window(
                    win=win,
                    rgb=win_res.rgb,
                    wav=win_res.wav,
                    registry=plan.registry,
                    sr=win_res.sample_rate,
                    audio_cut_frames=aud_cut,
                    refresh_non_locked=True,
                )
                saved = save_shot_artifacts(
                    project_dir=project_dir,
                    win=win,
                    rgb=win_res.rgb,
                    wav=win_res.wav,
                    sr=win_res.sample_rate,
                    audio_cut_frames=aud_cut,
                )
                win.status = "done"
                win.qa_report = {
                    **win_g.to_dict(),
                    "backend": "serve",
                    "candidates_tried": len(candidates),
                    "timing": win_res.timing,
                    "vram_max_gb": win_res.vram_max_gb,
                    "ref_counts": win_meta["ref_counts"],
                    "slot_map": win_meta["slot_map"],
                    "harvested": harv,
                }
                world_state.last_scene_id = win.scene_id
                world_state.completed_windows += 1

                dirty_ids = set(harv["visuals"].keys()) | set(harv["audios"].keys())
                for j in range(idx + 1, len(plan.windows)):
                    wj = plan.windows[j]
                    uses_dirty = (
                        any(b.asset_id in dirty_ids for b in wj.refs.visuals)
                        or any(b.asset_id in dirty_ids for b in wj.refs.videos)
                        or any(b.asset_id in dirty_ids for b in wj.refs.audios)
                    )
                    if uses_dirty or (j == idx + 1 and wj.transition_in == "CONTINUE"):
                        nt_j = plan.windows[j + 1].transition_in if (j + 1) < len(plan.windows) else "CUT"
                        cw_j = compile_window_prompt_and_refs(
                            wj,
                            registry=plan.registry,
                            spec=plan.spec,
                            next_window_transition=nt_j,
                            chain_style_header=self._chain_style_header(plan, wj),
                            observed_end_state=(world_state.last_visual_summary if (j == idx + 1 and wj.transition_in == "CONTINUE") else ""),
                        )
                        wj.compiled_prompt = cw_j.prompt
                plan.save(plan_path)

                rec = {
                    "window_id": win.window_id,
                    "index": idx,
                    "total": n_wins,
                    "done_count": idx + 1,
                    "progress": int(round(10 + ((idx + 1) / max(1, n_wins)) * 82)),
                    "shot_id": win.shot_id,
                    "scene_id": win.scene_id,
                    "transition": win.transition_in,
                    "latent_frames": win.latent_frames,
                    "frames": int(win_res.rgb.shape[0]),
                    "refs": win_meta["ref_counts"],
                    "slot_map": win_meta["slot_map"],
                    "candidates": len(candidates),
                    "qa_passed": win_g.passed,
                    "qa_score": win_g.score,
                    "timing": win_res.timing,
                    "vram_max_gb": win_res.vram_max_gb,
                    "harvested_visuals": list(harv["visuals"].keys()),
                    "harvested_audios": list(harv["audios"].keys()),
                    "preview_mp4": saved["preview_mp4"],
                    "thumbnail_png": saved.get("thumbnail_png", ""),
                }
                telemetry.append(rec)
                self._emit(on_event, {"type": "window_done", **rec})

            self._emit(on_event, {"type": "status", "stage": "mastering", "progress": 95, "total": n_wins, "done_count": n_wins})
            master_info = assemble_film(plan, project_dir, bgm_path=bgm_path)
            plan.save(plan_path)

            summary = {
                "backend": "serve",
                "tier": self.tier,
                "project_id": plan.spec.project_id,
                "title": plan.spec.title,
                "genre": plan.spec.genre,
                "style_skill": plan.spec.style_skill,
                "width": plan.spec.width,
                "height": plan.spec.height,
                "total_windows": n_wins,
                "wall_s": round(time.perf_counter() - t0, 2),
                "master": master_info,
                "windows": telemetry,
            }
            (project_dir / "render_report.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self._emit(on_event, {"type": "complete", **summary})
            return summary
        finally:
            if release_handles_on_finish:
                try:
                    client.release_handles(owner=owner)
                except H3ModelServerError:
                    pass
            try:
                client.release_lease(owner=owner)
            except H3ModelServerError:
                pass

    def render_project(
        self,
        plan: StoryboardPlan,
        project_dir: Path,
        *,
        on_event: EventCallback | None = None,
        bgm_path: Path | None = None,
        release_handles_on_finish: bool = False,
        max_windows: int | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """Render all (or up to `max_windows`) windows of `plan` and assemble `final_master.mp4`."""
        if self.backend == "1gpu":
            return self._render_project_1gpu(
                plan,
                project_dir,
                on_event=on_event,
                bgm_path=bgm_path,
                max_windows=max_windows,
                cancel_event=cancel_event,
            )
        return self._render_project_serve(
            plan,
            project_dir,
            on_event=on_event,
            bgm_path=bgm_path,
            release_handles_on_finish=release_handles_on_finish,
            max_windows=max_windows,
            cancel_event=cancel_event,
        )

    def reroll_single_window(
        self,
        plan: StoryboardPlan,
        project_dir: Path,
        *,
        window_id: int,
        new_seed: int | None = None,
        bgm_path: Path | None = None,
    ) -> dict[str, Any]:
        """Re-render ONLY ONE shot and losslessly re-assemble `final_master.mp4` in `< 0.8s`."""
        t0 = time.perf_counter()
        project_dir = Path(project_dir)
        idx = next((i for i, w in enumerate(plan.windows) if w.window_id == int(window_id)), -1)
        if idx < 0:
            raise ValueError(f"Window {window_id} not found")

        win = plan.windows[idx]
        next_trans = plan.windows[idx + 1].transition_in if (idx + 1) < len(plan.windows) else "CUT"
        is_last_in_chain = next_trans != "CONTINUE"
        seed = int(new_seed) if new_seed is not None else (int(win.seed) + 333)
        guard = self._make_guard(plan)
        harvester = AnchorHarvester(project_dir)

        if self.backend == "1gpu":
            from ..single_gpu.two_pass import H3TwoPassEngine

            engine = H3TwoPassEngine(device=self.device)
            try:
                cw = compile_window_prompt_and_refs(
                    win,
                    registry=plan.registry,
                    spec=plan.spec,
                    next_window_transition=next_trans,
                    chain_style_header=self._chain_style_header(plan, win),
                )
                if not cw.is_valid:
                    raise RuntimeError(f"Window {win.window_id} failed compile firewall: {cw.errors}")
                win.compiled_prompt = cw.prompt
                ref_images = [r.path for r in cw.ref_specs if r.kind == "image"]
                ref_videos = [(r.path, bool(r.include_video_audio)) for r in cw.ref_specs if r.kind == "video"]
                ref_audios = [r.path for r in cw.ref_specs if r.kind == "audio"]
                has_any_audio_ref = bool(ref_audios) or any(has_a for _, has_a in ref_videos)
                out = engine.render_window(
                    prompt=cw.prompt,
                    width=plan.spec.width,
                    height=plan.spec.height,
                    latent_frames=win.latent_frames,
                    seed=seed,
                    ref_images=ref_images,
                    ref_videos=ref_videos,
                    ref_audios=ref_audios,
                    tier=self.tier,
                    two_pass=True,
                    with_hist=False,
                    decode_pixels=True,
                    is_last=is_last_in_chain,
                    next_is_continue=(not is_last_in_chain),
                    uses_audio_ref=has_any_audio_ref,
                )
                g = guard.inspect_window(
                    win=win, rgb=out["rgb"], wav=out["wav"], registry=plan.registry, world_state=WorldState(), sr=out["sample_rate"]
                )
                win.seed = seed
                harvester.harvest_after_window(
                    win=win, rgb=out["rgb"], wav=out["wav"], registry=plan.registry, sr=out["sample_rate"], audio_cut_frames=0
                )
                saved = save_shot_artifacts(
                    project_dir=project_dir, win=win, rgb=out["rgb"], wav=out["wav"], sr=out["sample_rate"], audio_cut_frames=0
                )
                win.status = "done"
                win.qa_report = {**g.to_dict(), "timing": out["timing"], "vram_max_gb": out["peak_vram_gib"], "slot_map": cw.slot_map}
                master_info = assemble_film(plan, project_dir, bgm_path=bgm_path)
                plan.save(project_dir / "storyboard.json")
                return {
                    "ok": True,
                    "backend": "1gpu",
                    "window_id": win.window_id,
                    "seed": seed,
                    "reroll_total_s": round(time.perf_counter() - t0, 2),
                    "timing": out["timing"],
                    "qa": g.to_dict(),
                    "preview_mp4": saved["preview_mp4"],
                    "master": master_info,
                }
            finally:
                engine.close()

        from rh_infinite.serve.client import H3ModelServerError

        client = self._get_serve_client()
        parent_hid = plan.windows[idx - 1].handle_id if (idx > 0 and win.transition_in == "CONTINUE") else None
        owner = f"cinema_reroll_{plan.spec.project_id}_{os.getpid()}"
        client.wait_ready(timeout_s=120.0)
        client.acquire_lease(owner=owner, role="cinema", preempt=True, timeout_s=30.0)
        try:
            old_hid = win.handle_id
            res, g, meta = self._render_single_candidate_serve(
                owner=owner,
                win=win,
                plan=plan,
                parent_handle_id=parent_hid,
                is_last_in_chain=is_last_in_chain,
                seed=seed,
                next_transition=next_trans,
                world_state=WorldState(),
                guard=guard,
            )
            assert res.rgb is not None and res.wav is not None
            win.handle_id = res.handle_id
            win.seed = seed
            if old_hid and old_hid != res.handle_id:
                try:
                    client.release_handles([old_hid])
                except H3ModelServerError:
                    pass
            aud_cut = DECODE_CUT if (win.transition_in == "CONTINUE" and parent_hid is not None) else 0
            harvester.harvest_after_window(
                win=win, rgb=res.rgb, wav=res.wav, registry=plan.registry, sr=res.sample_rate, audio_cut_frames=aud_cut
            )
            saved = save_shot_artifacts(
                project_dir=project_dir, win=win, rgb=res.rgb, wav=res.wav, sr=res.sample_rate, audio_cut_frames=aud_cut
            )
            win.status = "done"
            win.qa_report = {**g.to_dict(), "timing": res.timing, "vram_max_gb": res.vram_max_gb, "slot_map": meta["slot_map"]}

            master_info = assemble_film(plan, project_dir, bgm_path=bgm_path)
            plan.save(project_dir / "storyboard.json")
            return {
                "ok": True,
                "backend": "serve",
                "window_id": win.window_id,
                "seed": seed,
                "reroll_total_s": round(time.perf_counter() - t0, 2),
                "timing": res.timing,
                "qa": g.to_dict(),
                "preview_mp4": saved["preview_mp4"],
                "master": master_info,
            }
        finally:
            try:
                client.release_lease(owner=owner)
            except H3ModelServerError:
                pass
