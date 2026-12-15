"""Unified RH-H3 Infinite Live Stream Driver (`driver.py`).

Supports all 3 hardware tiers cleanly:
  - **8-GPU (`TP4xCP2`)**: Connects to the persistent `rh-infinite serve` daemon (`~0.5s` boot,
    `/dev/shm` zero-copy IPC, cooperative lease yielding, step-level idle-abort, `RTF < 1.0`),
    or runs in-process when `direct=True`.
  - **4-GPU (`TP4xCP1`)**: Runs either against `rh-infinite serve --gpus 4` or directly in-process
    via `H3DirectLiveEngine(gpus=4)` on single PCIe Switch GPUs 0–3 (zero CP2 ring comm).
  - **1-GPU (`buffered_streaming`)**: Wraps `H3DirectLiveEngine(gpus=1)` (`SingleGPUHybridExp4c` +
    `H3TwoPassEngine`), explicitly tagged `topology="buffered_streaming"` and `realtime_capable=False`
    in both `ready.json` and `live_summary.json`.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from rh_infinite.agent.grounding import load_host_package, resolve_host_asset
from rh_infinite.agent.live_evolution import LiveEvolutionBrain, compile_physical_h3_prompt
from rh_infinite.agent.schema.host import HostPackage, HostPersonaSpec, PresenceUISpec
from rh_infinite.common.config import StudioConfig

from ..core.omni_ref import DECODE_CUT, h3_window_spec
from .topologies import H3DirectLiveEngine, HardwareTopology, resolve_topology


def _make_audio_polish(host_pkg: HostPackage, cfg: StudioConfig) -> Any:
    from rh_infinite.common.physics import LiveAudioBedPolish
    if cfg.audio.bed_db_override is not None:
        host_bed_db = float(cfg.audio.bed_db_override)
    else:
        host_bed_db = (
            -62.0
            if host_pkg.vocal.ambient_bed_db <= -48.0
            else max(-58.0, host_pkg.vocal.ambient_bed_db - 6.0)
        )
    return LiveAudioBedPolish(
        sr=cfg.audio.sample_rate_in,
        bed_db=host_bed_db,
        floor_db=min(-68.0, host_pkg.vocal.ambient_floor_db),
        bed_seconds=24,
    )


def _patch_host_persona(base_host: HostPackage, patch: dict[str, Any]) -> HostPackage:
    p = base_host.persona
    pui = base_host.effective_presence_ui()
    new_persona = HostPersonaSpec(
        name=str(patch.get("name") or p.name),
        role_summary_zh=str(patch.get("role_summary") or p.role_summary_zh),
        background_zh=str(patch.get("background") or p.background_zh),
        traits_zh=tuple(patch["traits"]) if patch.get("traits") else p.traits_zh,
        base_valence=p.base_valence,
        base_arousal=p.base_arousal,
        base_warmth=p.base_warmth,
        base_playfulness=p.base_playfulness,
        broadcast_style=p.broadcast_style,
        topic_domains_zh=tuple(patch["topic_domains"]) if patch.get("topic_domains") else p.topic_domains_zh,
        ambient_cues=p.ambient_cues,
        fallback_lines=p.fallback_lines,
        init_thought_zh=str(patch.get("init_thought") or p.init_thought_zh),
        init_log_zh=p.init_log_zh,
        gender=str(patch.get("gender") or p.gender),
        language=str(patch.get("language") or p.language),
    )
    new_pui = PresenceUISpec(
        locale=str(patch.get("locale") or patch.get("language") or pui.locale),
        scene_tag=str(patch.get("scene_tag") or pui.scene_tag),
        idle_chapter=str(patch.get("idle_chapter") or pui.idle_chapter),
        idle_thought=str(patch.get("idle_thought") or pui.idle_thought),
        idle_feed_label=str(patch.get("idle_feed_label") or pui.idle_feed_label),
        afterglow_feed_label=str(patch.get("afterglow_feed_label") or pui.afterglow_feed_label),
        idle_state_label=str(patch.get("idle_state_label") or pui.idle_state_label),
        quiet_state_label=str(patch.get("quiet_state_label") or pui.quiet_state_label),
        input_placeholder=str(patch.get("input_placeholder") or pui.input_placeholder),
        viewer_presets=tuple(patch["viewer_presets"]) if patch.get("viewer_presets") else pui.viewer_presets,
        default_viewer=str(patch.get("default_viewer") or pui.default_viewer),
    )
    return replace(
        base_host,
        display_title=str(patch.get("display_title") or base_host.display_title),
        persona=new_persona,
        presence_ui=new_pui,
    )


class SessionControlPoller:
    """Non-blocking JSONL tail reader for dynamic `reload_persona` and `switch_session` commands."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0

    def poll_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            sz = self.path.stat().st_size
            if sz <= self.offset:
                return []
            with self.path.open("rb") as f:
                f.seek(self.offset)
                raw = f.read()
                self.offset = f.tell()
            out: list[dict[str, Any]] = []
            for ln in raw.decode("utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
            return out
        except OSError:
            return []


def _resolve_live_host_assets(
    host_pkg: HostPackage,
    *,
    ref_image_override: Path | None = None,
    ref_audio_override: Path | None = None,
) -> tuple[Path, Path | None, str]:
    ref_img = Path(ref_image_override) if ref_image_override else resolve_host_asset(host_pkg.visual.ref_image_path)
    ref_aud = Path(ref_audio_override) if ref_audio_override else resolve_host_asset(host_pkg.vocal.ref_audio_path)
    if not ref_img.is_file():
        raise FileNotFoundError(f"Host reference image not found: {ref_img}")
    init_say = (
        "Hey everyone, welcome in!"
        if host_pkg.persona.language == "en"
        else "哈喽大家好呀，欢迎来到直播间！"
    )
    base_prompt = compile_physical_h3_prompt(
        "smiles warmly while looking forward with bright eyes",
        init_say,
        host=host_pkg,
    )
    return ref_img, (ref_aud if ref_aud.is_file() else None), base_prompt


def _run_direct_live(
    cfg: StudioConfig,
    *,
    out_dir: Path,
    topology: HardwareTopology,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """Run in-process live streaming (`8-GPU TP4xCP2`, `4-GPU TP4xCP1`, or `1-GPU buffered_streaming`)."""
    import torch
    from rh_infinite.common.egress.manager import EgressManager

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inbox_path = out_dir / "live_inbox.jsonl"
    ctrl_path = out_dir / "session_control.jsonl"
    log_path = out_dir / "live_log.jsonl"
    ready_path = out_dir / "ready.json"

    host_pkg = load_host_package(cfg.engine.host)
    live_width = int(cfg.engine.width) if int(cfg.engine.width) > 0 else int(host_pkg.visual.width)
    live_height = int(cfg.engine.height) if int(cfg.engine.height) > 0 else int(host_pkg.visual.height)
    speech_spec = h3_window_spec(cfg.engine.latent_frames)
    idle_spec = h3_window_spec(cfg.engine.idle_latent_frames)
    num_windows = int(max_windows) if max_windows is not None else int(cfg.engine.num_windows)

    ref_img_ov = Path(cfg.engine.ref_image) if cfg.engine.ref_image else None
    ref_aud_ov = Path(cfg.engine.ref_audio) if cfg.engine.ref_audio else None
    explicit_pt = cfg.engine.prefix_pt if cfg.engine.prefix_pt and Path(cfg.engine.prefix_pt).is_file() else None

    engine = H3DirectLiveEngine(
        cfg,
        gpus=topology.gpus,
        init_width=live_width,
        init_height=live_height,
    )
    engine.load()
    ref_img, ref_aud, base_prompt = _resolve_live_host_assets(
        host_pkg, ref_image_override=ref_img_ov, ref_audio_override=ref_aud_ov
    )
    pfx = engine.set_host_refs(
        host_pkg=host_pkg,
        ref_image=ref_img,
        ref_audio=ref_aud,
        ref_image_override=ref_img_ov,
        ref_audio_override=ref_aud_ov,
        width=live_width,
        height=live_height,
        base_prompt=base_prompt,
        explicit_prefix_pt=explicit_pt,
    )

    brain = LiveEvolutionBrain(
        relay_url=cfg.agent.llm_base_url,
        api_key=cfg.agent.llm_api_key or None,
        model=cfg.agent.llm_model or None,
        inbox_path=inbox_path,
        scene=host_pkg,
        mode=cfg.agent.mode,
        trace_path=out_dir / "agent_trace.jsonl",
        audience_persist_path=out_dir / "audience_memory.json",
        window_s=speech_spec["window_s"],
        idle_window_s=idle_spec["window_s"],
    )
    audio_polish = _make_audio_polish(host_pkg, cfg)
    egress = EgressManager(
        out_dir,
        width=live_width,
        height=live_height,
        host_id=host_pkg.host_id,
        encoder_cfg=cfg.encoder,
        audio_sr_in=cfg.audio.sample_rate_in,
        audio_sr_out=cfg.audio.sample_rate_out,
        limiter_target=cfg.audio.limiter_target,
        xfade_ms=cfg.audio.xfade_ms,
        audio_polish=audio_polish,
        enable_hls=cfg.egress.hls_enabled,
        enable_record_mp4=(cfg.egress.record_mp4 or num_windows > 0),
        initial_rtmp_targets=cfg.egress.rtmp_targets,
        initial_srt_targets=cfg.egress.srt_targets,
    )

    session_version = 1

    def _write_ready() -> None:
        pui = host_pkg.effective_presence_ui()
        payload: dict[str, Any] = {
            "ready": True,
            "live_agent": True,
            "decoupled_driver": False,
            "direct_mode": True,
            "gpus": topology.gpus,
            "topology": topology.mode,
            "streaming_mode": topology.streaming_class,
            "realtime_capable": topology.realtime_capable,
            "ts": time.time(),
            "session_version": session_version,
            "stream_epoch": egress.hub.epoch,
            "num_windows": num_windows,
            "width": live_width,
            "height": live_height,
            "host_id": host_pkg.host_id,
            "host_name": host_pkg.persona.name,
            "display_title": host_pkg.display_title,
            "presence_ui": pui.to_dict(),
            "broadcast_mode": brain.runtime.mode.value,
            "prefix_id": pfx["prefix_id"],
        }
        tmp = ready_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(ready_path)
        cfg.save_effective_config(out_dir)

    _write_ready()
    ctrl_poller = SessionControlPoller(ctrl_path)

    stopping = False

    def _on_sig(_sig: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

    log_f = log_path.open("w", encoding="utf-8")
    dit_times: list[float] = []
    vae_times: list[float] = []
    e2e_times: list[float] = []
    seam_vals: list[float] = []
    prev_last_rgb: np.ndarray | None = None
    cur_f = 0
    w_idx = 0
    seg_w_idx = 0
    vram_peak = 0.0
    stream_start = time.perf_counter()

    try:
        while not stopping and (num_windows == 0 or w_idx < num_windows):
            for cmd in ctrl_poller.poll_all():
                act = str(cmd.get("action", "")).strip().lower()
                if act == "reload_persona":
                    host_pkg = _patch_host_persona(host_pkg, cmd)
                    brain.reload_host(host_pkg, reset_timeline=False)
                    session_version += 1
                    _write_ready()
                elif act == "switch_session":
                    req_host = str(cmd.get("host") or host_pkg.host_id)
                    new_host = load_host_package(req_host)
                    if isinstance(cmd.get("persona_patch"), dict):
                        new_host = _patch_host_persona(new_host, cmd["persona_patch"])
                    new_w = int(cmd.get("width") or 0) or new_host.visual.width
                    new_h = int(cmd.get("height") or 0) or new_host.visual.height
                    new_img = Path(cmd["ref_image"]) if cmd.get("ref_image") else None
                    new_aud = Path(cmd["ref_audio"]) if cmd.get("ref_audio") else None
                    r_i, r_a, b_p = _resolve_live_host_assets(
                        new_host, ref_image_override=new_img, ref_audio_override=new_aud
                    )
                    pfx = engine.set_host_refs(
                        host_pkg=new_host,
                        ref_image=r_i,
                        ref_audio=r_a,
                        ref_image_override=new_img,
                        ref_audio_override=new_aud,
                        width=new_w,
                        height=new_h,
                        base_prompt=b_p,
                    )
                    host_pkg = new_host
                    live_width, live_height = new_w, new_h
                    egress.reconfigure(
                        width=live_width,
                        height=live_height,
                        host_id=host_pkg.host_id,
                        audio_polish=_make_audio_polish(host_pkg, cfg),
                    )
                    brain.reload_host(host_pkg, reset_timeline=True)
                    prev_last_rgb = None
                    cur_f = 0
                    seg_w_idx = 0
                    session_version += 1
                    _write_ready()

            is_last = num_windows > 0 and w_idx == num_windows - 1
            is_seg_w0 = seg_w_idx == 0
            meta_w = brain.next_plan()
            use_speech_slot = bool(meta_w["uses_audio_ref"])
            cur_lt = speech_spec["latent_frames"] if use_speech_slot else idle_spec["latent_frames"]

            res = engine.generate_window(
                prompt=meta_w["prompt"],
                latent_frames=cur_lt,
                seed=cfg.engine.seed + w_idx,
                is_seg_w0=is_seg_w0,
                is_last=is_last,
                uses_audio_ref=use_speech_slot,
            )
            post_np = res["rgb"]
            wav_np = res["wav"]
            wave_t = torch.from_numpy(wav_np)
            if wave_t.ndim == 2:
                wave_t = wave_t.unsqueeze(0)
            emit_len = int(post_np.shape[0])
            win_dur_s = emit_len / 24.0
            cut = 0 if is_seg_w0 else DECODE_CUT
            aud_rms = float(np.sqrt(np.mean(wav_np.astype(np.float32) ** 2) + 1e-12))

            if prev_last_rgb is not None:
                seam_j = float(np.abs(post_np[0].astype(np.float32) - prev_last_rgb.astype(np.float32)).mean())
                d_b = [
                    float(np.abs(post_np[k].astype(np.float32) - post_np[k - 1].astype(np.float32)).mean())
                    for k in range(1, min(6, emit_len))
                ]
                seam_peak = max([seam_j, *d_b])
                seam_vals.append(seam_peak)
            else:
                seam_j = seam_peak = 0.0
            prev_last_rgb = post_np[-1].copy()

            egress.submit_async(post_np, wave_t, cur_f, cut, is_silent=(not use_speech_slot))

            tm = res["timing"]
            dt_qwen = float(tm.get("qwen_s", 0.0))
            dt_dit = float(tm.get("dit_s", 0.0))
            dt_vae = float(tm.get("vae_s", 0.0))
            dt_e2e = float(tm.get("total_s", dt_qwen + dt_dit + dt_vae))
            vram_peak = max(vram_peak, float(res.get("vram_max_gb", 0.0)))
            if seg_w_idx >= 1 or num_windows == 1:
                dit_times.append(dt_dit)
                vae_times.append(dt_vae)
                e2e_times.append(dt_e2e)
            rtf = dt_e2e / max(0.01, win_dur_s)

            rec = {
                "window": w_idx,
                "topology": topology.mode,
                "streaming_mode": topology.streaming_class,
                "realtime_capable": topology.realtime_capable,
                "host_id": host_pkg.host_id,
                "width": live_width,
                "height": live_height,
                "t_stream_s": round(cur_f / 24.0, 2),
                "window_s": round(win_dur_s, 3),
                "latent_frames": int(cur_lt),
                "mode": meta_w["audio_mode"],
                "say": meta_w["spoken_line"],
                "qwen_s": round(dt_qwen, 3),
                "dit_s": round(dt_dit, 3),
                "vae_s": round(dt_vae, 3),
                "e2e_s": round(dt_e2e, 3),
                "rtf": round(rtf, 3),
                "seam": round(seam_j, 2),
                "seam_peak": round(seam_peak, 2),
                "audio_rms": round(aud_rms, 4),
            }
            brain.report_feedback(
                window_id=w_idx,
                aired_text=meta_w["spoken_line"],
                audio_rms=aud_rms,
                seam_score=seam_peak,
                rtf=rtf,
                actual_tail_s=float(meta_w.get("tail_s", 0.0)),
            )
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()
            print(
                f"  [H3-Direct:{topology.mode} W{w_idx:03d} {live_width}x{live_height}] "
                f"Q={dt_qwen:.2f}s DiT={dt_dit:.2f}s VAE={dt_vae:.2f}s = {dt_e2e:.2f}s (RTF={rtf:.3f}) | "
                f"seam={seam_peak:.2f}",
                flush=True,
            )
            cur_f += emit_len
            w_idx += 1
            seg_w_idx += 1
    finally:
        brain.close()
        log_f.close()
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_mp4 = out_dir / f"{host_pkg.host_id}_{topology.mode}_{live_width}x{live_height}_{w_idx}w_{ts_str}.mp4"
        egress.close(out_mp4=out_mp4 if (cfg.egress.record_mp4 or num_windows > 0) else None)
        engine.close()

    summary = {
        "driver": "direct_h3_live_driver",
        "gpus": topology.gpus,
        "topology": topology.mode,
        "streaming_mode": topology.streaming_class,
        "realtime_capable": topology.realtime_capable,
        "host_id": host_pkg.host_id,
        "width": live_width,
        "height": live_height,
        "num_windows": w_idx,
        "duration_s": round(cur_f / 24.0, 2),
        "wall_s": round(time.perf_counter() - stream_start, 2),
        "dit_steady_s": round(float(np.mean(dit_times)), 4) if dit_times else 0.0,
        "vae_steady_s": round(float(np.mean(vae_times)), 4) if vae_times else 0.0,
        "e2e_steady_s": round(float(np.mean(e2e_times)), 4) if e2e_times else 0.0,
        "rtf_steady": round(float(np.mean(e2e_times)) / speech_spec["window_s"], 4) if e2e_times else 0.0,
        "peak_vram_max_gib": round(vram_peak, 2),
        "seam_mean": round(float(np.mean(seam_vals)), 2) if seam_vals else 0.0,
        "seam_max": round(float(np.max(seam_vals)), 2) if seam_vals else 0.0,
        "mp4_path": str(out_mp4) if out_mp4.exists() else "",
    }
    (out_dir / "live_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== DIRECT H3 LIVE COMPLETE ({topology.mode}) ===\n{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)
    return summary


def run_live_driver(
    cfg: StudioConfig,
    *,
    out_dir: Path,
    gpus: int = 8,
    model_server_url: str | None = None,
    owner_id: str | None = None,
    direct: bool = False,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """Run the unified RH-H3 Infinite Live Driver across 8-GPU, 4-GPU, and 1-GPU topologies."""
    topology = resolve_topology(gpus)
    if direct or topology.gpus == 1:
        return _run_direct_live(cfg, out_dir=Path(out_dir), topology=topology, max_windows=max_windows)

    # Server-backed decoupled thin driver (~0.5s startup via rh_infinite.serve.client)
    import torch
    from rh_infinite.common.egress.manager import EgressManager
    from rh_infinite.serve.client import H3ModelServerError, H3ServerClient
    from rh_infinite.serve.protocol import DEFAULT_MODEL_SERVER_HOST, DEFAULT_MODEL_SERVER_PORT, RefSpec

    t_boot = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inbox_path = out_dir / "live_inbox.jsonl"
    ctrl_path = out_dir / "session_control.jsonl"
    log_path = out_dir / "live_log.jsonl"
    ready_path = out_dir / "ready.json"

    num_windows = int(max_windows) if max_windows is not None else int(cfg.engine.num_windows)
    owner = owner_id or f"live_{os.getpid()}"
    server_url = model_server_url or f"http://{DEFAULT_MODEL_SERVER_HOST}:{DEFAULT_MODEL_SERVER_PORT}"
    client = H3ServerClient(base_url=server_url)

    print(f"[H3-LiveDriver] Connecting to resident Model Server at {server_url} (owner={owner})...", flush=True)
    health = client.wait_ready(timeout_s=360.0)
    print(
        f"[H3-LiveDriver] Connected in {time.perf_counter() - t_boot:.2f}s "
        f"(topology={health.get('topology', topology.mode)}, VRAM={health.get('vram_allocated_gb')})",
        flush=True,
    )

    host_pkg = load_host_package(cfg.engine.host)
    live_width = int(cfg.engine.width) if int(cfg.engine.width) > 0 else int(host_pkg.visual.width)
    live_height = int(cfg.engine.height) if int(cfg.engine.height) > 0 else int(host_pkg.visual.height)
    speech_spec = h3_window_spec(cfg.engine.latent_frames)
    idle_spec = h3_window_spec(cfg.engine.idle_latent_frames)
    lead_s = float(cfg.engine.lead_s)

    ref_img_ov = Path(cfg.engine.ref_image) if cfg.engine.ref_image else None
    ref_aud_ov = Path(cfg.engine.ref_audio) if cfg.engine.ref_audio else None
    explicit_pt = cfg.engine.prefix_pt if cfg.engine.prefix_pt and Path(cfg.engine.prefix_pt).is_file() else None

    client.acquire_lease(owner=owner, role="live", preempt=True, timeout_s=30.0)
    try:
        def _encode_live_prefix(
            pkg: HostPackage, w: int, h: int, img_ov: Path | None, aud_ov: Path | None, exp_pt: str | None = None
        ) -> dict[str, Any]:
            ref_img, ref_aud, base_prompt = _resolve_live_host_assets(
                pkg, ref_image_override=img_ov, ref_audio_override=aud_ov
            )
            refs = [RefSpec(kind="image", path=str(ref_img), role="live_host", priority="hero", asset_id=pkg.host_id)]
            if ref_aud is not None:
                refs.append(
                    RefSpec(kind="audio", path=str(ref_aud), role="voice", priority="hero", asset_id=f"{pkg.host_id}_voice")
                )
            return client.encode_prefix(
                references=refs,
                width=w,
                height=h,
                target_t=cfg.engine.target_text_tokens,
                base_prompt=base_prompt,
                owner=owner,
                cache_namespace="live",
                explicit_prefix_pt=exp_pt,
            )

        pfx_resp = _encode_live_prefix(host_pkg, live_width, live_height, ref_img_ov, ref_aud_ov, explicit_pt)
        active_prefix_id = pfx_resp["prefix_id"]

        brain = LiveEvolutionBrain(
            relay_url=cfg.agent.llm_base_url,
            api_key=cfg.agent.llm_api_key or None,
            model=cfg.agent.llm_model or None,
            inbox_path=inbox_path,
            scene=host_pkg,
            mode=cfg.agent.mode,
            trace_path=out_dir / "agent_trace.jsonl",
            audience_persist_path=out_dir / "audience_memory.json",
            window_s=speech_spec["window_s"],
            idle_window_s=idle_spec["window_s"],
        )

        active_sparse = cfg.sparse_attn.should_enable(live_width, live_height)
        existing_canvases = [str(k) for k in (health.get("active_canvases") or [])]
        want_tag = f"{live_width}x{live_height}_T{speech_spec['latent_frames']}_"
        already_warm = sum(1 for k in existing_canvases if k.startswith(want_tag)) >= 2
        if not already_warm:
            warm_say = (
                host_pkg.persona.fallback_lines[0][1]
                if host_pkg.persona.fallback_lines
                else ("Hey everyone, welcome in!" if host_pkg.persona.language == "en" else "哈喽大家好呀，欢迎来到直播间！")
            )
            for use_aud, prompt_w in (
                (True, compile_physical_h3_prompt("", warm_say, host=host_pkg)),
                (False, compile_physical_h3_prompt("", "", is_silent=True, host=host_pkg)),
            ):
                wr = client.generate_window(
                    owner=owner,
                    prefix_id=active_prefix_id,
                    prompt=prompt_w,
                    width=live_width,
                    height=live_height,
                    latent_frames=speech_spec["latent_frames"] if use_aud else idle_spec["latent_frames"],
                    seed=9001 if use_aud else 9002,
                    transition="CUT",
                    uses_audio_ref=use_aud,
                    sparse_mode=cfg.sparse_attn.mode,
                    stabilize={"enable_spectral_cov": False, "apply_deflicker": False},
                )
                if wr.handle_id:
                    client.release_handles([wr.handle_id])

        audio_polish = _make_audio_polish(host_pkg, cfg)
        egress = EgressManager(
            out_dir,
            width=live_width,
            height=live_height,
            host_id=host_pkg.host_id,
            encoder_cfg=cfg.encoder,
            audio_sr_in=cfg.audio.sample_rate_in,
            audio_sr_out=cfg.audio.sample_rate_out,
            limiter_target=cfg.audio.limiter_target,
            xfade_ms=cfg.audio.xfade_ms,
            audio_polish=audio_polish,
            enable_hls=cfg.egress.hls_enabled,
            enable_record_mp4=(cfg.egress.record_mp4 or num_windows > 0),
            initial_rtmp_targets=cfg.egress.rtmp_targets,
            initial_srt_targets=cfg.egress.srt_targets,
        )
    except BaseException:
        try:
            client.release_handles(owner=owner)
            client.release_lease(owner=owner)
        except H3ModelServerError:
            pass
        client.close()
        raise

    session_version = 1
    lease_paused = False

    def _write_ready() -> None:
        pui = host_pkg.effective_presence_ui()
        payload: dict[str, Any] = {
            "ready": True,
            "live_agent": True,
            "decoupled_driver": True,
            "model_server_url": server_url,
            "gpus": topology.gpus,
            "topology": topology.mode,
            "streaming_mode": topology.streaming_class,
            "realtime_capable": topology.realtime_capable,
            "lease_owner": owner,
            "lease_paused": lease_paused,
            "ts": time.time(),
            "session_version": session_version,
            "stream_epoch": egress.hub.epoch,
            "num_windows": num_windows,
            "width": live_width,
            "height": live_height,
            "aspect": f"{live_width}:{live_height}",
            "host_id": host_pkg.host_id,
            "host_name": host_pkg.persona.name,
            "display_title": host_pkg.display_title,
            "language": host_pkg.persona.language,
            "gender": host_pkg.persona.gender,
            "style": host_pkg.visual.style,
            "role_summary": host_pkg.persona.role_summary_zh,
            "background": host_pkg.persona.background_zh,
            "scene": host_pkg.host_id,
            "presence_ui": pui.to_dict(),
            "quick_actions": list(host_pkg.quick_actions),
            "broadcast_mode": brain.runtime.mode.value,
            "transport": "fmp4",
            "lead_s": round(lead_s, 3),
            "idle_abort": bool(cfg.engine.idle_abort),
            "latent_frames": speech_spec["latent_frames"],
            "idle_latent_frames": idle_spec["latent_frames"],
            "window_s": speech_spec["window_s"],
            "idle_window_s": idle_spec["window_s"],
            "sparse_attn": {
                "enabled": active_sparse,
                "mode": cfg.sparse_attn.mode,
                "dense_layers": cfg.sparse_attn.dense_layers,
                "win_frames": cfg.sparse_attn.win_frames,
                "halo_frames": cfg.sparse_attn.halo_frames,
            },
            "prefix_id": active_prefix_id,
        }
        tmp = ready_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(ready_path)
        cfg.save_effective_config(out_dir)

    _write_ready()
    ctrl_poller = SessionControlPoller(ctrl_path)

    stopping = False

    def _on_sig(_sig: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

    log_f = log_path.open("w", encoding="utf-8")
    dit_times: list[float] = []
    vae_times: list[float] = []
    e2e_times: list[float] = []
    seam_vals: list[float] = []
    speech_e2e_est = speech_spec["window_s"] * 0.92
    idle_e2e_est = idle_spec["window_s"] * 0.92
    idle_aborts_total = 0
    aborted_just_before = False
    prev_handle_id: str | None = None
    prev_last_rgb: np.ndarray | None = None
    cur_f = 0
    w_idx = 0
    seg_w_idx = 0
    stream_start = time.perf_counter()
    playback_origin_wall: float | None = None
    playback_origin_epoch: float | None = None
    playback_origin_f: int = 0
    last_win_wall: float | None = None
    vram_peak = 0.0

    def _yield_lease_and_wait() -> None:
        nonlocal lease_paused, prev_handle_id, prev_last_rgb, seg_w_idx, playback_origin_wall, playback_origin_epoch
        if prev_handle_id:
            try:
                client.release_handles([prev_handle_id])
            except H3ModelServerError:
                pass
            prev_handle_id = None
        client.release_lease(owner=owner)
        lease_paused = True
        _write_ready()
        print("[H3-LiveDriver] Yielded GPU lease cooperatively -> paused while Cinema/other job runs...", flush=True)
        while not stopping:
            time.sleep(0.5)
            try:
                lst = client.lease_status(owner=owner)
                if lst.get("holder") is None:
                    got = client.acquire_lease(owner=owner, role="live", preempt=False, timeout_s=2.0)
                    if got.get("ok"):
                        break
            except H3ModelServerError:
                pass
        if not stopping:
            lease_paused = False
            seg_w_idx = 0
            prev_last_rgb = None
            playback_origin_wall = None
            playback_origin_epoch = None
            _write_ready()
            print("[H3-LiveDriver] Re-acquired GPU lease -> resuming Live stream!", flush=True)

    try:
        while not stopping and (num_windows == 0 or w_idx < num_windows):
            if seg_w_idx == 0:
                try:
                    if client.lease_status(owner=owner).get("is_preempted"):
                        _yield_lease_and_wait()
                        if stopping:
                            break
                except H3ModelServerError:
                    pass

            for cmd in ctrl_poller.poll_all():
                act = str(cmd.get("action", "")).strip().lower()
                if act == "reload_persona":
                    host_pkg = _patch_host_persona(host_pkg, cmd)
                    brain.reload_host(host_pkg, reset_timeline=False)
                    session_version += 1
                    _write_ready()
                elif act == "switch_session":
                    req_host = str(cmd.get("host") or host_pkg.host_id)
                    new_host = load_host_package(req_host)
                    if isinstance(cmd.get("persona_patch"), dict):
                        new_host = _patch_host_persona(new_host, cmd["persona_patch"])
                    new_w = int(cmd.get("width") or 0) or new_host.visual.width
                    new_h = int(cmd.get("height") or 0) or new_host.visual.height
                    new_img = Path(cmd["ref_image"]) if cmd.get("ref_image") else None
                    new_aud = Path(cmd["ref_audio"]) if cmd.get("ref_audio") else None
                    if cmd.get("sparse_attn") in ("auto", "on", "off"):
                        cfg.sparse_attn.mode = str(cmd["sparse_attn"])
                    pfx_resp = _encode_live_prefix(new_host, new_w, new_h, new_img, new_aud, None)
                    active_prefix_id = pfx_resp["prefix_id"]
                    host_pkg = new_host
                    live_width, live_height = new_w, new_h
                    active_sparse = cfg.sparse_attn.should_enable(live_width, live_height)
                    cfg.engine.host = host_pkg.host_id
                    cfg.engine.width = live_width
                    cfg.engine.height = live_height
                    egress.reconfigure(
                        width=live_width,
                        height=live_height,
                        host_id=host_pkg.host_id,
                        audio_polish=_make_audio_polish(host_pkg, cfg),
                    )
                    brain.reload_host(host_pkg, reset_timeline=True)
                    if prev_handle_id:
                        client.release_handles([prev_handle_id])
                        prev_handle_id = None
                    prev_last_rgb = None
                    cur_f = 0
                    seg_w_idx = 0
                    playback_origin_wall = None
                    playback_origin_epoch = None
                    last_win_wall = None
                    session_version += 1
                    _write_ready()

            is_last = num_windows > 0 and w_idx == num_windows - 1
            is_seg_w0 = seg_w_idx == 0

            buf_rem_now = (
                ((cur_f - playback_origin_f) / 24.0) - (time.perf_counter() - playback_origin_wall)
                if playback_origin_wall is not None
                else 0.0
            )
            # Zero-stall live scheduling: never freeze GPU waiting for LLM when playback buffer is tight!
            safe_plan_wait = (
                max(0.0, min(0.20, buf_rem_now - speech_e2e_est - 0.65))
                if playback_origin_wall is not None
                else 0.0
            )
            meta_w = brain.next_plan(max_wait_s=safe_plan_wait)
            plan_done_epoch = time.time()
            matched_ev = meta_w.get("event")
            use_speech_slot = bool(meta_w["uses_audio_ref"])
            cur_lt = speech_spec["latent_frames"] if use_speech_slot else idle_spec["latent_frames"]

            # Only arm idle-abort when playback buffer safely absorbs the discarded DiT step without stuttering!
            can_abort_idle = bool(
                cfg.engine.idle_abort
                and (not use_speech_slot)
                and (meta_w.get("broadcast_state") == "presence_idle")
                and (not is_last)
                and (not is_seg_w0)
                and (buf_rem_now >= speech_e2e_est + 1.60)
            )
            abort_id = f"ab_{uuid.uuid4().hex[:10]}" if can_abort_idle else None
            stop_watch = threading.Event()
            if can_abort_idle and abort_id:
                def _watch_urgent(aid: str = abort_id) -> None:
                    while not stop_watch.is_set():
                        if brain.has_ready_audience_speech():
                            try:
                                client.abort_window(aid)
                            except H3ModelServerError:
                                pass
                            return
                        stop_watch.wait(0.05)

                threading.Thread(target=_watch_urgent, daemon=True).start()

            release_prev = [prev_handle_id] if ((not is_seg_w0) and prev_handle_id) else None
            try:
                res = client.generate_window(
                    owner=owner,
                    prefix_id=active_prefix_id,
                    prompt=meta_w["prompt"],
                    width=live_width,
                    height=live_height,
                    latent_frames=cur_lt,
                    seed=cfg.engine.seed + w_idx,
                    transition="CUT" if is_seg_w0 else "CONTINUE",
                    parent_handle_id=None if is_seg_w0 else prev_handle_id,
                    is_last=is_last,
                    uses_audio_ref=use_speech_slot,
                    sparse_mode=cfg.sparse_attn.mode,
                    steps=4,
                    stabilize={
                        "enable_spectral_cov": True,
                        "spectral_blend": 0.60,
                        "is_idle": not use_speech_slot,
                        "apply_deflicker": False,
                    },
                    abort_id=abort_id,
                    release_handle_ids=release_prev,
                    zero_copy_pooled=True,
                )
            except H3ModelServerError as exc:
                stop_watch.set()
                if exc.status_code == 409:
                    _yield_lease_and_wait()
                    continue
                raise
            finally:
                stop_watch.set()

            if res.aborted:
                idle_aborts_total += 1
                aborted_just_before = True
                brain.cancel_last_presence_window()
                continue

            prev_handle_id = res.handle_id

            assert res.rgb is not None and res.wav is not None
            post_np = res.rgb
            wave_t = torch.from_numpy(res.wav.copy())
            if wave_t.ndim == 2:
                wave_t = wave_t.unsqueeze(0)
            emit_len = int(post_np.shape[0])
            win_dur_s = emit_len / 24.0
            cut = 0 if is_seg_w0 else DECODE_CUT
            aud_rms = float(np.sqrt(np.mean(res.wav.astype(np.float32) ** 2) + 1e-12))
            # Subsampled luma & seam metrics (~3ms vs ~225ms full-frame scan on critical path!)
            luma_m = float(post_np[::4, ::8, ::8].mean())
            if prev_last_rgb is not None:
                seam_j = float(np.abs(post_np[0, ::4, ::4].astype(np.float32) - prev_last_rgb[::4, ::4].astype(np.float32)).mean())
                d_b = [
                    float(np.abs(post_np[k, ::4, ::4].astype(np.float32) - post_np[k - 1, ::4, ::4].astype(np.float32)).mean())
                    for k in range(1, min(6, emit_len))
                ]
                seam_peak = max([seam_j, *d_b])
                seam_vals.append(seam_peak)
            else:
                seam_j = seam_peak = 0.0
            prev_last_rgb = post_np[-1].copy()

            if playback_origin_wall is None:
                playback_origin_wall = time.perf_counter()
                playback_origin_epoch = time.time()
                playback_origin_f = cur_f

            egress.submit_async(post_np, wave_t, cur_f, cut, is_silent=(not use_speech_slot))
            now_win_wall = time.perf_counter()
            wall_dt_s = round(now_win_wall - last_win_wall, 3) if last_win_wall is not None else 0.0
            last_win_wall = now_win_wall
            gen_done_epoch = time.time()

            dt_qwen = float(res.timing.get("qwen_s", 0.0))
            dt_dit = float(res.timing.get("dit_s", 0.0))
            dt_vae = float(res.timing.get("vae_s", 0.0))
            dt_ipc = float(res.timing.get("ipc_s", 0.0))
            dt_e2e = float(res.timing.get("total_s", dt_qwen + dt_dit + dt_vae + dt_ipc))
            vram_peak = max(vram_peak, float(res.vram_max_gb))
            if seg_w_idx >= 1:
                dit_times.append(dt_dit)
                vae_times.append(dt_vae)
                e2e_times.append(dt_e2e)
                if use_speech_slot:
                    speech_e2e_est = 0.7 * speech_e2e_est + 0.3 * dt_e2e
                else:
                    idle_e2e_est = 0.7 * idle_e2e_est + 0.3 * dt_e2e
            rtf = dt_e2e / max(0.01, win_dur_s)

            ev_sent_ts = float(matched_ev.get("ts", 0.0)) if isinstance(matched_ev, dict) else 0.0
            plan_lat_s = gen_lat_s = air_lat_s = None
            if ev_sent_ts > 0.0 and playback_origin_epoch is not None:
                plan_lat_s = round(max(0.0, plan_done_epoch - ev_sent_ts), 3)
                gen_lat_s = round(max(0.0, gen_done_epoch - ev_sent_ts), 3)
                est_air_epoch = max(
                    gen_done_epoch + 0.08,
                    playback_origin_epoch + ((cur_f - playback_origin_f) / 24.0) + 0.20,
                )
                air_lat_s = round(max(0.0, est_air_epoch - ev_sent_ts), 3)

            sp = res.spectral or {}
            rec = {
                "window": w_idx,
                "topology": topology.mode,
                "realtime_capable": topology.realtime_capable,
                "session_version": session_version,
                "host_id": host_pkg.host_id,
                "width": live_width,
                "height": live_height,
                "t_stream_s": round(cur_f / 24.0, 2),
                "window_s": round(win_dur_s, 3),
                "latent_frames": int(cur_lt),
                "mode": meta_w["audio_mode"],
                "broadcast_mode": meta_w.get("broadcast_mode", cfg.agent.mode),
                "broadcast_state": meta_w.get("broadcast_state", ""),
                "prompt_state": meta_w.get("prompt_state", ""),
                "route_tag": meta_w.get("route_tag", ""),
                "chapter": meta_w.get("chapter", ""),
                "topic_note": meta_w.get("topic_note", ""),
                "thought": meta_w.get("thought", ""),
                "body_en": meta_w.get("body_en", ""),
                "affect": meta_w.get("affect") or {},
                "say": meta_w["spoken_line"],
                "event": matched_ev,
                "plan_latency_s": plan_lat_s,
                "gen_latency_s": gen_lat_s,
                "air_latency_s": air_lat_s,
                "aborted_idle_before": aborted_just_before,
                "qwen_s": round(dt_qwen, 3),
                "dit_s": round(dt_dit, 3),
                "vae_s": round(dt_vae, 3),
                "ipc_s": round(dt_ipc, 4),
                "e2e_s": round(dt_e2e, 3),
                "wall_dt_s": wall_dt_s,
                "rtf": round(rtf, 3),
                "seam": round(seam_j, 2),
                "seam_peak": round(seam_peak, 2),
                "pc_minor": round(float(sp.get("pc_tot", 0.0)), 2),
                "luma": round(luma_m, 1),
                "audio_rms": round(aud_rms, 4),
            }
            aborted_just_before = False
            brain.report_feedback(
                window_id=w_idx,
                aired_text=meta_w["spoken_line"],
                audio_rms=aud_rms,
                seam_score=seam_peak,
                rtf=rtf,
                actual_tail_s=float(meta_w.get("tail_s", 0.0)),
            )
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

            print(
                f"  [W{w_idx:03d} {live_width}x{live_height} t={cur_f / 24:5.1f}s] "
                f"Q={dt_qwen:.2f}s DiT={dt_dit:.2f}s VAE={dt_vae:.2f}s = {dt_e2e:.2f}s (RTF={rtf:.3f}) | "
                f"seam={seam_peak:.2f}",
                flush=True,
            )

            cur_f += emit_len
            w_idx += 1
            seg_w_idx += 1

            if res.lease_preempted:
                _yield_lease_and_wait()
                continue

            if cfg.engine.pace_realtime and playback_origin_wall is not None:
                next_est = (
                    speech_e2e_est
                    if brain.has_urgent_event()
                    else (idle_e2e_est if brain.runtime.mode.value == "passive" else speech_e2e_est)
                )
                target_buf = next_est + lead_s
                while not stopping:
                    if ctrl_path.exists() and ctrl_path.stat().st_size > ctrl_poller.offset:
                        break
                    buf_rem = ((cur_f - playback_origin_f) / 24.0) - (time.perf_counter() - playback_origin_wall)
                    if brain.has_urgent_event() and buf_rem <= (speech_e2e_est + lead_s + 0.15):
                        break
                    if buf_rem <= target_buf:
                        break
                    time.sleep(min(0.02, buf_rem - target_buf))
    finally:
        brain.close()
        log_f.close()
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_mp4 = out_dir / f"{host_pkg.host_id}_{live_width}x{live_height}_{w_idx}w_{ts_str}.mp4"
        egress.close(out_mp4=out_mp4 if num_windows > 0 else None)
        try:
            client.release_handles(owner=owner)
            client.release_lease(owner=owner)
        except H3ModelServerError:
            pass
        client.close()

    summary = {
        "driver": "decoupled_h3_live_driver",
        "model_server_url": server_url,
        "gpus": topology.gpus,
        "topology": topology.mode,
        "streaming_mode": topology.streaming_class,
        "realtime_capable": topology.realtime_capable,
        "host_id": host_pkg.host_id,
        "width": live_width,
        "height": live_height,
        "sparse_attn": active_sparse,
        "num_windows": w_idx,
        "duration_s": round(cur_f / 24.0, 2),
        "wall_s": round(time.perf_counter() - stream_start, 2),
        "dit_steady_s": round(float(np.mean(dit_times)), 4) if dit_times else 0.0,
        "vae_steady_s": round(float(np.mean(vae_times)), 4) if vae_times else 0.0,
        "e2e_steady_s": round(float(np.mean(e2e_times)), 4) if e2e_times else 0.0,
        "rtf_steady": round(float(np.mean(e2e_times)) / speech_spec["window_s"], 4) if e2e_times else 0.0,
        "peak_vram_max_gib": round(vram_peak, 2),
        "seam_mean": round(float(np.mean(seam_vals)), 2) if seam_vals else 0.0,
        "seam_max": round(float(np.max(seam_vals)), 2) if seam_vals else 0.0,
        "mp4_path": str(out_mp4) if out_mp4.exists() else "",
    }
    (out_dir / "live_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


class H3LiveDriver:
    """Object-oriented wrapper around `run_live_driver`."""

    def __init__(
        self,
        cfg: StudioConfig,
        *,
        out_dir: Path,
        gpus: int = 8,
        model_server_url: str | None = None,
        owner_id: str | None = None,
        direct: bool = False,
        max_windows: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.gpus = int(gpus)
        self.model_server_url = model_server_url
        self.owner_id = owner_id
        self.direct = bool(direct)
        self.max_windows = max_windows
        self.topology = resolve_topology(self.gpus)

    def run(self) -> dict[str, Any]:
        return run_live_driver(
            self.cfg,
            out_dir=self.out_dir,
            gpus=self.gpus,
            model_server_url=self.model_server_url,
            owner_id=self.owner_id,
            direct=self.direct,
            max_windows=self.max_windows,
        )


__all__ = [
    "H3LiveDriver",
    "SessionControlPoller",
    "run_live_driver",
]
