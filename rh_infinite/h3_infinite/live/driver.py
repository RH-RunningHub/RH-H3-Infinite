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
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from rh_infinite.agent import (
    AgentHyperparams,
    HostPackage,
    LiveAgentRuntime,
    LiveControlParams,
    SessionControlPoller,
    compile_warmup_h3_prompt,
    load_host_package,
    make_audio_polish,
    resolve_host_asset,
)
from rh_infinite.common.config import StudioConfig

from ..core.omni_ref import DECODE_CUT, h3_window_spec
from .topologies import H3DirectLiveEngine, HardwareTopology, resolve_topology


def _build_agent_hyperparams(cfg: StudioConfig) -> AgentHyperparams:
    raw = dict(getattr(cfg.agent, "hyperparams", None) or {})
    llm_sub = dict(raw.get("llm") or {})
    llm_sub.setdefault("timeout_s", float(getattr(cfg.agent, "llm_timeout_s", 8.5)))
    llm_sub.setdefault("max_retries", int(getattr(cfg.agent, "max_retries", 2)))
    llm_sub.setdefault("thinking_mode", str(getattr(cfg.agent, "llm_thinking", "off") or "off"))
    raw["llm"] = llm_sub
    rt_sub = dict(raw.get("runtime") or {})
    rt_sub.setdefault("seed", int(getattr(cfg.engine, "seed", 20261219)))
    raw["runtime"] = rt_sub
    return AgentHyperparams.from_dict(raw)


def _resolve_live_host_assets(
    host_pkg: HostPackage,
    *,
    ref_image_override: Path | None = None,
    ref_audio_override: Path | None = None,
    controls: LiveControlParams | None = None,
) -> tuple[Path, Path | None, str]:
    ref_img = Path(ref_image_override) if ref_image_override else resolve_host_asset(host_pkg.visual.ref_image_path)
    ref_aud = Path(ref_audio_override) if ref_audio_override else resolve_host_asset(host_pkg.vocal.ref_audio_path)
    if not ref_img.is_file():
        raise FileNotFoundError(f"Host reference image not found: {ref_img}")
    base_prompt = compile_warmup_h3_prompt(
        host_pkg,
        spoken_line=host_pkg.default_opening_line(),
        visual_cue="smiles warmly while looking forward with bright eyes",
        controls=controls,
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

    brain = LiveAgentRuntime(
        host_pkg,
        mode=cfg.agent.mode,
        governance=cfg.agent.governance_preset,
        hyperparams=_build_agent_hyperparams(cfg),
        relay_url=cfg.agent.llm_base_url,
        api_key=cfg.agent.llm_api_key or "",
        model=cfg.agent.llm_model or "gpt-4o-mini",
        inbox_path=inbox_path,
        trace_path=out_dir / "agent_trace.jsonl",
        # Session-scoped clean audience memory by default (avoids cross-session/cross-host stale fan-fact hijacking)
        audience_persist_path=None,
        window_s=speech_spec["window_s"],
        idle_window_s=idle_spec["window_s"],
    )
    audio_polish = make_audio_polish(host_pkg, cfg)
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
            "broadcast_mode": brain.mode.value,
            "governance": brain.governance_dict(),
            "agent_hyperparams": brain.hp.to_dict(),
            "live_controls": brain.live_controls_dict(),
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
    media_f = 0
    media_epoch = egress.hub.epoch
    w_idx = 0
    seg_w_idx = 0
    vram_peak = 0.0
    stream_start = time.perf_counter()

    try:
        while not stopping and (num_windows == 0 or w_idx < num_windows):
            for cmd in ctrl_poller.poll_all():
                act = str(cmd.get("action", "")).strip().lower()
                if act == "reload_persona":
                    host_pkg = host_pkg.with_persona_patch(cmd)
                    brain.reload_host(host_pkg, reset_timeline=False)
                    session_version += 1
                    brain.set_session_version(session_version)
                    _write_ready()
                elif act == "set_governance":
                    try:
                        preset = cmd.get("preset")
                        patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else None
                        gov_d = brain.reload_governance(preset=preset, patch=patch)
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                        print(
                            f"[H3-Direct] Governance updated -> preset={gov_d.get('preset_id')} (v{session_version})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[H3-Direct] set_governance failed ({exc!r}), keeping current policy", flush=True)
                elif act == "set_agent_config":
                    try:
                        patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else {}
                        brain.reload_hyperparams(patch)
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                        print(f"[H3-Direct] Agent hyperparams updated (v{session_version})", flush=True)
                    except Exception as exc:
                        print(f"[H3-Direct] set_agent_config failed ({exc!r}), keeping current config", flush=True)
                elif act == "set_live_controls":
                    try:
                        patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else cmd
                        brain.set_live_controls(patch)
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                    except Exception as exc:
                        print(f"[H3-Direct] set_live_controls failed ({exc!r})", flush=True)
                elif act == "switch_session":
                    req_host = str(cmd.get("host") or host_pkg.host_id)
                    new_host = load_host_package(req_host)
                    if isinstance(cmd.get("persona_patch"), dict):
                        new_host = new_host.with_persona_patch(cmd["persona_patch"])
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
                        audio_polish=make_audio_polish(host_pkg, cfg),
                    )
                    brain.reload_host(host_pkg, reset_timeline=True)
                    prev_last_rgb = None
                    cur_f = 0
                    if egress.hub.epoch != media_epoch:
                        media_f = 0
                        media_epoch = egress.hub.epoch
                    seg_w_idx = 0
                    session_version += 1
                    brain.set_session_version(session_version)
                    _write_ready()

            is_last = num_windows > 0 and w_idx == num_windows - 1
            is_seg_w0 = seg_w_idx == 0
            meta_w = brain.next_plan().to_engine_dict()
            use_speech_slot = bool(meta_w["uses_audio_ref"])
            has_sfx = bool(meta_w.get("has_sfx", False))
            eng_ex = meta_w.get("engine_extra") or {}
            stab_profile = str(eng_ex.get("stabilize_profile") or "baseline")
            egress.set_audio_polish_bypass(str(eng_ex.get("audio_mode") or "") == "asmr_raw")
            cur_lt = speech_spec["latent_frames"] if use_speech_slot else idle_spec["latent_frames"]

            res = engine.generate_window(
                prompt=meta_w["prompt"],
                latent_frames=cur_lt,
                seed=cfg.engine.seed + w_idx,
                is_seg_w0=is_seg_w0,
                is_last=is_last,
                uses_audio_ref=use_speech_slot,
                stabilize_profile=stab_profile,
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

            has_sfx = bool(meta_w.get("has_sfx", False))
            egress.submit_async(post_np, wave_t, cur_f, cut, is_silent=(not use_speech_slot) and (not has_sfx))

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
                "stream_epoch": int(egress.hub.epoch),
                "host_id": host_pkg.host_id,
                "host_name": host_pkg.persona.name,
                "width": live_width,
                "height": live_height,
                "t_stream_s": round(cur_f / 24.0, 2),
                "media_t_start": round(media_f / 24.0, 3),
                "media_t_end": round((media_f + emit_len) / 24.0, 3),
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
            # Measure TRUE acoustic speech tail duration from rendered waveform `wave_t` (replaces fake predicted tail_s!)
            real_tail_s = float(meta_w.get("tail_s", 0.0))
            if meta_w["spoken_line"].strip() and wave_t is not None and len(wave_t) > 0:
                try:
                    w_mono = np.asarray(wave_t, dtype=np.float32)
                    if w_mono.ndim == 3:
                        w_mono = w_mono[0]
                    if w_mono.ndim == 2:
                        w_mono = w_mono.mean(axis=0 if w_mono.shape[0] <= 2 else 1)
                    hop = max(1, int(len(w_mono) / max(1, int(round(win_dur_s / 0.05)))))
                    n_blk = len(w_mono) // hop
                    if n_blk >= 4:
                        blk_rms = np.sqrt(np.mean(w_mono[: n_blk * hop].reshape(n_blk, hop) ** 2, axis=1) + 1e-12)
                        thr = max(0.015, float(blk_rms.max()) * 0.14)
                        active_idx = np.where(blk_rms >= thr)[0]
                        if active_idx.size > 0:
                            speech_end_s = float(active_idx[-1] + 1) * (win_dur_s / n_blk)
                            real_tail_s = round(max(0.0, win_dur_s - speech_end_s), 3)
                except Exception:
                    pass
            brain.report_feedback(
                window_id=w_idx,
                aired_text=meta_w["spoken_line"],
                audio_rms=aud_rms,
                seam_score=seam_peak,
                rtf=rtf,
                actual_tail_s=real_tail_s,
                window_s=win_dur_s,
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
            media_f += emit_len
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
    starting_path = out_dir / "live_starting.json"

    def _write_starting(phase: str, *, host_id_s: str = "", host_name_s: str = "") -> None:
        try:
            tmp_s = starting_path.with_suffix(".json.tmp")
            tmp_s.write_text(
                json.dumps(
                    {
                        "pid": int(os.getpid()),
                        "owner": owner,
                        "host_id": host_id_s or str(cfg.engine.host or ""),
                        "host_name": host_name_s,
                        "phase": phase,
                        "started_at": time.time(),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp_s.replace(starting_path)
        except OSError:
            pass

    def _clear_starting() -> None:
        try:
            if starting_path.is_file():
                starting_path.unlink()
        except OSError:
            pass

    num_windows = int(max_windows) if max_windows is not None else int(cfg.engine.num_windows)
    owner = owner_id or f"live_{os.getpid()}"
    server_url = model_server_url or f"http://{DEFAULT_MODEL_SERVER_HOST}:{DEFAULT_MODEL_SERVER_PORT}"
    client = H3ServerClient(base_url=server_url)

    _write_starting("connecting")
    print(f"[H3-LiveDriver] Connecting to resident Model Server at {server_url} (owner={owner})...", flush=True)
    try:
        health = client.wait_ready(timeout_s=360.0)
    except BaseException:
        _clear_starting()
        raise
    print(
        f"[H3-LiveDriver] Connected in {time.perf_counter() - t_boot:.2f}s "
        f"(topology={health.get('topology', topology.mode)}, VRAM={health.get('vram_allocated_gb')})",
        flush=True,
    )

    host_pkg = load_host_package(cfg.engine.host)
    _write_starting("acquiring_lease", host_id_s=host_pkg.host_id, host_name_s=host_pkg.persona.name)
    live_width = int(cfg.engine.width) if int(cfg.engine.width) > 0 else int(host_pkg.visual.width)
    live_height = int(cfg.engine.height) if int(cfg.engine.height) > 0 else int(host_pkg.visual.height)
    speech_spec = h3_window_spec(cfg.engine.latent_frames)
    idle_spec = h3_window_spec(cfg.engine.idle_latent_frames)
    lead_s = float(cfg.engine.lead_s)

    ref_img_ov = Path(cfg.engine.ref_image) if cfg.engine.ref_image else None
    ref_aud_ov = Path(cfg.engine.ref_audio) if cfg.engine.ref_audio else None
    explicit_pt = cfg.engine.prefix_pt if cfg.engine.prefix_pt and Path(cfg.engine.prefix_pt).is_file() else None

    try:
        client.acquire_lease(owner=owner, role="live", preempt=True, timeout_s=30.0)
    except BaseException:
        _clear_starting()
        raise
    try:
        # Load pre-configured live controls (e.g. set in Web Studio before pressing Start Live)
        init_ctrl = LiveControlParams()
        init_ctrl_path = out_dir / "live_controls_init.json"
        if init_ctrl_path.is_file():
            try:
                raw_ic = json.loads(init_ctrl_path.read_text(encoding="utf-8"))
                if isinstance(raw_ic, dict):
                    init_ctrl = init_ctrl.merge_patch(raw_ic)
            except Exception:
                pass
        active_ref2_path: Path | None = (
            Path(init_ctrl.ref2_path)
            if (init_ctrl.ref2_path and Path(init_ctrl.ref2_path).is_file())
            else None
        )
        if init_ctrl.ref2_path and active_ref2_path is None:
            init_ctrl = init_ctrl.merge_patch({"clear_ref2": True})
        active_ref2_se: int = int(init_ctrl.ref2_short_edge or 256)

        def _encode_live_prefix(
            pkg: HostPackage,
            w: int,
            h: int,
            img_ov: Path | None,
            aud_ov: Path | None,
            exp_pt: str | None = None,
            *,
            ref2_img: Path | None = None,
            ref2_short_edge: int = 256,
            controls: LiveControlParams | None = None,
        ) -> dict[str, Any]:
            ref_img, ref_aud, base_prompt = _resolve_live_host_assets(
                pkg, ref_image_override=img_ov, ref_audio_override=aud_ov, controls=controls
            )
            refs = [RefSpec(kind="image", path=str(ref_img), role="live_host", priority="hero", asset_id=pkg.host_id)]
            use_exp = exp_pt
            eff_base_prompt = base_prompt
            if ref2_img is not None and ref2_img.is_file():
                refs.append(
                    RefSpec(
                        kind="image",
                        path=str(ref2_img),
                        role="live_ref2",
                        priority="aux",
                        asset_id="live_ref2",
                        target_short_edge=int(ref2_short_edge or 256),
                    )
                )
                use_exp = None  # Explicit 1-ref `.pt` cannot satisfy 2-ref prefix!
                # Use the host's real Ref2 `subject_definitions:` prefix so Qwen LCP hits 100% (`Q ≈ 0.00s`)
                # while keeping uniform `(offset, target_t)` for 0ms canvas reuse across all Ref2 hot-swaps!
                r2_role = controls.inferred_ref2_role() if controls is not None else "general"
                r2_desc = controls.effective_ref2_desc_en() if controls is not None else ""
                eff_base_prompt = pkg.shared_prefix_speech(
                    ref2_role=r2_role or "general",
                    ref2_desc=r2_desc,
                    strip_outfit=(r2_role == "outfit"),
                )
            if ref_aud is not None:
                refs.append(
                    RefSpec(kind="audio", path=str(ref_aud), role="voice", priority="hero", asset_id=f"{pkg.host_id}_voice")
                )
            return client.encode_prefix(
                references=refs,
                width=w,
                height=h,
                target_t=cfg.engine.target_text_tokens,
                base_prompt=eff_base_prompt,
                owner=owner,
                cache_namespace="live",
                explicit_prefix_pt=use_exp,
            )

        allow_t22_speech = os.environ.get("H3_FAST_ONSET_T22", "0").strip().lower() in ("1", "true", "yes")

        brain = LiveAgentRuntime(
            host_pkg,
            mode=cfg.agent.mode,
            governance=cfg.agent.governance_preset,
            hyperparams=_build_agent_hyperparams(cfg),
            relay_url=cfg.agent.llm_base_url,
            api_key=cfg.agent.llm_api_key or "",
            model=cfg.agent.llm_model or "gpt-4o-mini",
            inbox_path=inbox_path,
            trace_path=out_dir / "agent_trace.jsonl",
            # Session-scoped clean audience memory by default (avoids cross-session/cross-host stale fan-fact hijacking)
            audience_persist_path=None,
            window_s=speech_spec["window_s"],
            idle_window_s=idle_spec["window_s"],
            onset_window_s=(idle_spec["window_s"] if allow_t22_speech else speech_spec["window_s"]),
        )
        if init_ctrl.has_ref2():
            init_ctrl = brain.ensure_ref2_caption(init_ctrl)
        brain.set_live_controls(init_ctrl, notify_agent=False)

        pfx_resp = _encode_live_prefix(
            host_pkg,
            live_width,
            live_height,
            ref_img_ov,
            ref_aud_ov,
            explicit_pt,
            ref2_img=active_ref2_path,
            ref2_short_edge=active_ref2_se,
            controls=init_ctrl,
        )
        active_prefix_id = pfx_resp["prefix_id"]

        active_sparse = cfg.sparse_attn.should_enable(live_width, live_height)
        existing_canvases = [str(k) for k in (health.get("active_canvases") or [])]
        sp_tag = "_sp" if active_sparse else "_dn"
        want_sp = f"{live_width}x{live_height}_T{speech_spec['latent_frames']}_"
        want_id = f"{live_width}x{live_height}_T{idle_spec['latent_frames']}_"
        has_warm_speech = any(
            k.startswith(want_sp) and k.endswith(sp_tag) and ("_a0_" not in k) for k in existing_canvases
        )
        has_warm_idle = any(
            k.startswith(want_id) and k.endswith(sp_tag) and ("_a0_" in k) for k in existing_canvases
        )
        already_warm = has_warm_speech and has_warm_idle
        if not already_warm:
            _write_starting("warming", host_id_s=host_pkg.host_id, host_name_s=host_pkg.persona.name)
            warm_say = host_pkg.default_opening_line()
            for use_aud, prompt_w in (
                (True, compile_warmup_h3_prompt(host_pkg, spoken_line=warm_say)),
                (False, compile_warmup_h3_prompt(host_pkg, is_silent=True)),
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

        audio_polish = make_audio_polish(host_pkg, cfg)
        sr_model = str(getattr(cfg.engine, "sr_model", "") or "").strip().lower()
        sr_quality = str(getattr(cfg.engine, "sr_quality", "HIGHBITRATE_ULTRA") or "HIGHBITRATE_ULTRA").strip().upper()
        out_width = int(getattr(cfg.engine, "output_width", 0) or 0) or live_width
        out_height = int(getattr(cfg.engine, "output_height", 0) or 0) or live_height
        sr_weights = str(cfg.paths.h3_span_file()) if sr_model in ("span_2x", "span") else ""
        if not sr_model:
            out_width, out_height = live_width, live_height
        egress = EgressManager(
            out_dir,
            width=out_width,
            height=out_height,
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
        egress.set_audio_polish_bypass(False)
    except BaseException:
        _clear_starting()
        try:
            client.release_handles(owner=owner)
            client.release_lease(owner=owner)
        except H3ModelServerError:
            pass
        client.close()
        raise

    session_version = 1
    brain.set_session_version(session_version)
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
            "width": out_width,
            "height": out_height,
            "render_width": live_width,
            "render_height": live_height,
            "sr_model": sr_model,
            "aspect": f"{out_width}:{out_height}",
            "host_id": host_pkg.host_id,
            "host_name": host_pkg.persona.name,
            "display_title": host_pkg.display_title,
            "language": host_pkg.persona.language,
            "gender": host_pkg.persona.gender,
            "style": host_pkg.visual.style,
            "role_summary": host_pkg.persona.role_summary,
            "background": host_pkg.persona.background,
            "scene": host_pkg.host_id,
            "presence_ui": pui.to_dict(),
            "quick_actions": list(host_pkg.quick_actions),
            "broadcast_mode": brain.mode.value,
            "governance": brain.governance_dict(),
            "agent_hyperparams": brain.hp.to_dict(),
            "live_controls": brain.live_controls_dict(),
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
    _clear_starting()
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
    media_f = 0
    media_epoch = egress.hub.epoch
    w_idx = 0
    seg_w_idx = 0
    stream_start = time.perf_counter()
    playback_origin_wall: float | None = None
    playback_origin_epoch: float | None = None
    playback_origin_f: int = 0
    last_win_wall: float | None = None
    vram_peak = 0.0
    ref2_prep_lock = threading.Lock()
    ref2_prep_seq = 0
    pending_ref2_commit: dict[str, Any] | None = None

    def _spawn_ref2_prep_async(patch: dict[str, Any]) -> None:
        """Prepare VLM caption + Ref2 prefix + continuous multi-window transition arc OFF the main render loop!

        Eliminates the ~6.3s synchronous freeze on `⚡ 触发` / `移除` and guarantees the VERY FIRST window
        rendered after swapping prefixes is Beat 0 of the continuous Cut-In / Cut-Out arc (zero silent pop!).
        """
        nonlocal ref2_prep_seq, pending_ref2_commit
        with ref2_prep_lock:
            ref2_prep_seq += 1
            my_seq = ref2_prep_seq
            host_snap = host_pkg
            w_snap, h_snap = live_width, live_height
            img_ov_snap, aud_ov_snap = ref_img_ov, ref_aud_ov
            prev_ctrl_snap = brain.live_controls()
            old_ref2_str = str(active_ref2_path) if active_ref2_path is not None else ""
            old_ref2_se = active_ref2_se

        def _worker() -> None:
            nonlocal pending_ref2_commit
            t_bg0 = time.perf_counter()
            try:
                staged_ctrl = prev_ctrl_snap.merge_patch(patch)
                want_reset = bool(patch.get("reset_all"))
                want_clear = bool(patch.get("clear_ref2"))
                want_revert = bool(patch.get("revert_to_origin")) or want_reset or (want_clear and prev_ctrl_snap.has_ref2())

                if want_revert:
                    # Cut-Out Arc: resolve cached 1-ref baseline prefix (<1ms!) + plan continuous spoken 2-beat push-in revert!
                    pfx_resp = _encode_live_prefix(
                        host_snap,
                        w_snap,
                        h_snap,
                        img_ov_snap,
                        aud_ov_snap,
                        None,
                        ref2_img=None,
                        ref2_short_edge=old_ref2_se,
                        controls=staged_ctrl,
                    )
                    reason = "clear_ref2" if (want_clear and not want_reset) else "reset_all"
                    beats = brain.plan_staged_revert_cut_out(reason=reason)
                    payload = {
                        "seq": my_seq,
                        "mode": "cut_out",
                        "prefix_id": pfx_resp["prefix_id"],
                        "ref2_path": None,
                        "ref2_se": old_ref2_se,
                        "controls": staged_ctrl,
                        "beats": beats,
                        "ctx": None,
                        "pfx_resp": pfx_resp,
                        "prep_s": round(time.perf_counter() - t_bg0, 2),
                    }
                else:
                    # Cut-In Arc: VLM caption -> off-thread prefix encode -> continuous 3-beat Cut-In arc!
                    new_ref2_str = str(staged_ctrl.ref2_path or "").strip()
                    new_ref2 = Path(new_ref2_str) if new_ref2_str else None
                    new_ref2_se = int(staged_ctrl.ref2_short_edge or 256)
                    if new_ref2 is not None and not new_ref2.is_file():
                        print(f"[H3-LiveDriver] ref2 not found: {new_ref2}, clearing ref2", flush=True)
                        new_ref2 = None
                        staged_ctrl = staged_ctrl.merge_patch({"clear_ref2": True})
                    elif new_ref2 is not None and not staged_ctrl.ref2_caption_en:
                        t_cap0 = time.perf_counter()
                        cap_ctrl = brain.ensure_ref2_caption(staged_ctrl)
                        if cap_ctrl.ref2_caption_en or cap_ctrl.ref2_caption_zh:
                            staged_ctrl = cap_ctrl
                            print(
                                f"[H3-LiveDriver] Auto-captioned ref2 async ({time.perf_counter()-t_cap0:.2f}s): "
                                f"role={staged_ctrl.inferred_ref2_role()} | en={staged_ctrl.ref2_caption_en!r} | zh={staged_ctrl.ref2_caption_zh!r}",
                                flush=True,
                            )
                    pfx_resp = None
                    need_pfx = (
                        (str(staged_ctrl.ref2_path or "").strip() != old_ref2_str)
                        or (new_ref2 is not None and new_ref2_se != old_ref2_se)
                        or (new_ref2 is not None and staged_ctrl.effective_ref2_desc_en() != prev_ctrl_snap.effective_ref2_desc_en())
                    )
                    if need_pfx:
                        pfx_resp = _encode_live_prefix(
                            host_snap,
                            w_snap,
                            h_snap,
                            img_ov_snap,
                            aud_ov_snap,
                            None,
                            ref2_img=new_ref2,
                            ref2_short_edge=new_ref2_se,
                            controls=staged_ctrl,
                        )
                    beats: list[Any] = []
                    ctx = None
                    if bool(patch.get("trigger_agent")) and staged_ctrl.has_ref2():
                        beats, ctx = brain.plan_staged_ref2_cut_in(staged_ctrl, patch)
                    payload = {
                        "seq": my_seq,
                        "mode": "cut_in",
                        "prefix_id": pfx_resp["prefix_id"] if pfx_resp is not None else None,
                        "ref2_path": new_ref2,
                        "ref2_se": new_ref2_se,
                        "controls": staged_ctrl,
                        "beats": beats,
                        "ctx": ctx,
                        "pfx_resp": pfx_resp,
                        "prep_s": round(time.perf_counter() - t_bg0, 2),
                    }

                with ref2_prep_lock:
                    if my_seq == ref2_prep_seq:
                        pending_ref2_commit = payload
            except Exception as exc:
                print(f"[H3-LiveDriver] async ref2 prep failed ({exc!r})", flush=True)

        threading.Thread(target=_worker, name=f"ref2-prep-{my_seq}", daemon=True).start()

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

            # Commit any background-prepared Ref2 Cut-In / Cut-Out transition atomically right on window boundary!
            staged_commit = None
            with ref2_prep_lock:
                if pending_ref2_commit is not None:
                    staged_commit = pending_ref2_commit
                    pending_ref2_commit = None
            if staged_commit is not None:
                c_ctrl = staged_commit["controls"]
                if staged_commit.get("prefix_id"):
                    active_prefix_id = str(staged_commit["prefix_id"])
                    active_ref2_path = staged_commit["ref2_path"]
                    active_ref2_se = int(staged_commit["ref2_se"])
                brain.commit_staged_transition(
                    c_ctrl,
                    staged_commit.get("beats") or None,
                    staged_commit.get("ctx"),
                    reset_scene_to_baseline=(staged_commit.get("mode") == "cut_out" and not staged_commit.get("beats")),
                )
                try:
                    tmp_ic = init_ctrl_path.with_suffix(".json.tmp")
                    tmp_ic.write_text(json.dumps(c_ctrl.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                    tmp_ic.replace(init_ctrl_path)
                except Exception:
                    pass
                session_version += 1
                brain.set_session_version(session_version)
                _write_ready()
                pr = staged_commit.get("pfx_resp") or {}
                print(
                    f"[H3-LiveDriver] Atomic Ref2 {staged_commit.get('mode')} committed (v{session_version}, bg_prep={staged_commit.get('prep_s')}s, "
                    f"ref2={active_ref2_path.name if active_ref2_path else 'NONE'}, pfx={active_prefix_id}, "
                    f"target_t={pr.get('target_t')}, cache_hit={pr.get('cache_hit')}, beats={len(staged_commit.get('beats') or [])})",
                    flush=True,
                )

            for cmd in ctrl_poller.poll_all():
                act = str(cmd.get("action", "")).strip().lower()
                if act == "reload_persona":
                    try:
                        host_pkg = host_pkg.with_persona_patch(cmd)
                        brain.reload_host(host_pkg, reset_timeline=False)
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                    except Exception as exc:
                        print(f"[H3-LiveDriver] reload_persona failed ({exc!r}), keeping current persona", flush=True)
                elif act == "set_governance":
                    try:
                        preset = cmd.get("preset")
                        patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else None
                        gov_d = brain.reload_governance(preset=preset, patch=patch)
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                        print(
                            f"[H3-LiveDriver] Governance updated -> preset={gov_d.get('preset_id')} (v{session_version})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[H3-LiveDriver] set_governance failed ({exc!r}), keeping current policy", flush=True)
                elif act == "set_agent_config":
                    try:
                        patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else {}
                        brain.reload_hyperparams(patch)
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                        print(f"[H3-LiveDriver] Agent hyperparams updated (v{session_version})", flush=True)
                    except Exception as exc:
                        print(f"[H3-LiveDriver] set_agent_config failed ({exc!r}), keeping current config", flush=True)
                elif act == "set_live_controls":
                    try:
                        patch = cmd.get("patch") if isinstance(cmd.get("patch"), dict) else cmd
                        want_ref2_async = bool(
                            patch.get("trigger_agent")
                            or patch.get("clear_ref2")
                            or patch.get("revert_to_origin")
                            or patch.get("reset_all")
                            or ("ref2_path" in patch)
                            or ("ref2_short_edge" in patch)
                        )
                        if want_ref2_async:
                            # Zero-stall background pipeline: live stream continues at 24fps while caption+prefix+arc prep!
                            _spawn_ref2_prep_async(patch)
                        else:
                            # Pure emotion-slider / metadata tweak: apply immediately (<1ms)
                            prev_ctrl = brain.live_controls()
                            brain.set_live_controls(patch, notify_agent=False)
                            brain.dispatch_live_control_event(patch, prev_controls=prev_ctrl)
                            session_version += 1
                            brain.set_session_version(session_version)
                            _write_ready()
                    except Exception as exc:
                        print(f"[H3-LiveDriver] set_live_controls failed ({exc!r})", flush=True)
                elif act == "switch_session":
                    try:
                        # Cancel any in-flight async Ref2 prep belonging to the previous host!
                        with ref2_prep_lock:
                            ref2_prep_seq += 1
                            pending_ref2_commit = None
                        req_host = str(cmd.get("host") or host_pkg.host_id)
                        new_host = load_host_package(req_host)
                        if isinstance(cmd.get("persona_patch"), dict):
                            new_host = new_host.with_persona_patch(cmd["persona_patch"])
                        new_w = int(cmd.get("width") or 0) or new_host.visual.width
                        new_h = int(cmd.get("height") or 0) or new_host.visual.height
                        if sr_model in ("nvvfx_vsr", "nvvfx"):
                            from rh_infinite.common.config import vfx_1080p_geometry

                            new_w, new_h, new_ow, new_oh = vfx_1080p_geometry(new_w, new_h)
                        else:
                            new_ow, new_oh = new_w, new_h
                        new_img = Path(cmd["ref_image"]) if cmd.get("ref_image") else None
                        new_aud = Path(cmd["ref_audio"]) if cmd.get("ref_audio") else None
                        req_ref2 = Path(cmd["ref2_image"]) if cmd.get("ref2_image") else active_ref2_path
                        if req_ref2 is not None and not req_ref2.is_file():
                            req_ref2 = None
                        prev_sparse_mode = cfg.sparse_attn.mode
                        if cmd.get("sparse_attn") in ("auto", "on", "off"):
                            cfg.sparse_attn.mode = str(cmd["sparse_attn"])
                        cur_ctrl = brain.live_controls()
                        if cmd.get("ref2_image") and req_ref2 is not None:
                            cur_ctrl = cur_ctrl.merge_patch(
                                {
                                    "ref2_path": str(req_ref2),
                                    "ref2_role": str(cmd.get("ref2_role") or cur_ctrl.ref2_role or "outfit"),
                                    "ref2_desc": str(cmd.get("ref2_desc") or cur_ctrl.ref2_desc or ""),
                                }
                            )
                        try:
                            pfx_resp = _encode_live_prefix(
                                new_host,
                                new_w,
                                new_h,
                                new_img,
                                new_aud,
                                None,
                                ref2_img=req_ref2,
                                ref2_short_edge=active_ref2_se,
                                controls=cur_ctrl,
                            )
                        except Exception:
                            cfg.sparse_attn.mode = prev_sparse_mode
                            raise
                        active_prefix_id = pfx_resp["prefix_id"]
                        active_ref2_path = req_ref2
                        ref_img_ov = new_img
                        ref_aud_ov = new_aud
                        host_pkg = new_host
                        live_width, live_height = new_w, new_h
                        if sr_model in ("nvvfx_vsr", "nvvfx"):
                            out_width, out_height = new_ow, new_oh
                        elif sr_model:
                            cfg_ow = int(getattr(cfg.engine, "output_width", 0) or 0) or live_width
                            cfg_oh = int(getattr(cfg.engine, "output_height", 0) or 0) or live_height
                            if (live_width < live_height) != (cfg_ow < cfg_oh):
                                out_width, out_height = cfg_oh, cfg_ow
                            else:
                                out_width, out_height = cfg_ow, cfg_oh
                        else:
                            out_width, out_height = live_width, live_height
                        active_sparse = cfg.sparse_attn.should_enable(live_width, live_height)
                        cfg.engine.host = host_pkg.host_id
                        cfg.engine.width = live_width
                        cfg.engine.height = live_height
                        cfg.engine.output_width = out_width
                        cfg.engine.output_height = out_height
                        egress.reconfigure(
                            width=out_width,
                            height=out_height,
                            host_id=host_pkg.host_id,
                            audio_polish=make_audio_polish(host_pkg, cfg),
                        )
                        egress.set_audio_polish_bypass(False)
                        brain.reload_host(host_pkg, reset_timeline=True)
                        # Zero stale emotion sliders on host switch without triggering a spurious mood stunt
                        clean_ctrl = cur_ctrl.merge_patch(
                            {"emotion_sliders": {k: 0 for k in ("gentle", "shy", "jealous", "dark", "cute")}}
                        )
                        brain.set_live_controls(clean_ctrl, notify_agent=False)
                        if prev_handle_id:
                            client.release_handles([prev_handle_id])
                            prev_handle_id = None
                        prev_last_rgb = None
                        cur_f = 0
                        if egress.hub.epoch != media_epoch:
                            media_f = 0
                            media_epoch = egress.hub.epoch
                        seg_w_idx = 0
                        playback_origin_wall = None
                        playback_origin_epoch = None
                        last_win_wall = None
                        session_version += 1
                        brain.set_session_version(session_version)
                        _write_ready()
                    except Exception as exc:
                        print(f"[H3-LiveDriver] switch_session failed ({exc!r}), keeping current session", flush=True)

            is_last = num_windows > 0 and w_idx == num_windows - 1
            is_seg_w0 = seg_w_idx == 0

            buf_rem_now = (
                ((cur_f - playback_origin_f) / 24.0) - (time.perf_counter() - playback_origin_wall)
                if playback_origin_wall is not None
                else 0.0
            )
            # Zero-stall live scheduling aligned to WindowBrain v5 + 2-slot CUDA Graph cache hygiene:
            # Using 2 resident shapes (`T=22 silent` = 1.94s + `T=27 speech` = 2.32s, RTF=0.82) avoids
            # 3-shape LRU thrashing (+1.35s/switch!) on 2-slot model servers; opt-in `H3_FAST_ONSET_T22=1`
            # uses `T=22` for Window 0 when the model server is booted with `max_cached_stacks>=3`.
            allow_t22_speech = os.environ.get("H3_FAST_ONSET_T22", "0").strip().lower() in ("1", "true", "yes")
            onset_e2e_est = min(speech_e2e_est, idle_e2e_est + 0.06) if allow_t22_speech else speech_e2e_est
            safe_plan_wait = (
                max(0.0, min(0.55, buf_rem_now - onset_e2e_est - 0.14))
                if playback_origin_wall is not None
                else 0.0
            )
            meta_w = brain.next_plan(max_wait_s=safe_plan_wait).to_engine_dict()
            plan_done_epoch = time.time()
            matched_ev = meta_w.get("event")
            use_speech_slot = bool(meta_w["uses_audio_ref"])
            use_fast_onset = bool(allow_t22_speech and use_speech_slot and meta_w.get("fast_onset", False))
            has_sfx = bool(meta_w.get("has_sfx", False))
            cur_lt = (
                idle_spec["latent_frames"]
                if (not use_speech_slot or use_fast_onset)
                else speech_spec["latent_frames"]
            )

            # Mathematically exact real-time buffer-checked idle preemption + Parallel Pre-Abort:
            # Since Window 0 fast onset runs on already-warm `T=22` (`onset_e2e_est ≈ 2.02s`), arm
            # watcher whenever `buf_rem_now >= onset_e2e_est + 0.14s` (~2.16s, matches pacer!).
            # Inside `_watch_urgent`, abort immediately on EITHER:
            #   1) Ready audience speech (`live_buf >= onset_e2e_est + 0.12s`, 0ms LLM wait), OR
            #   2) Parallel Pre-Abort on freshly arrived danmaku (`live_buf >= onset_e2e_est + 0.52s`,
            #      overlapping ~0.25s DiT step unwind with ~0.45s WindowBrain onset generation!).
            can_abort_idle = bool(
                cfg.engine.idle_abort
                and (not use_speech_slot)
                and (meta_w.get("broadcast_state") == "presence_idle")
                and (meta_w.get("prompt_state") != "STUNT_EXIT")
                and (not is_last)
                and (not is_seg_w0)
                and (buf_rem_now >= onset_e2e_est + 0.14)
            )
            abort_id = f"ab_{uuid.uuid4().hex[:10]}" if can_abort_idle else None
            stop_watch = threading.Event()
            idle_win_t0 = time.perf_counter()
            if can_abort_idle and abort_id:
                def _watch_urgent(
                    aid: str = abort_id,
                    buf_start: float = buf_rem_now,
                    t_start: float = idle_win_t0,
                    ready_need: float = onset_e2e_est + 0.12,
                    preabort_need: float = onset_e2e_est + 0.52,
                ) -> None:
                    while not stop_watch.is_set():
                        live_buf = buf_start - (time.perf_counter() - t_start)
                        if live_buf < ready_need:
                            # Past the stall-free abort horizon: let this idle window finish cleanly!
                            return
                        if brain.has_ready_audience_speech() or (
                            live_buf >= preabort_need and brain.peek_has_urgent_event()
                        ):
                            try:
                                client.abort_window(aid)
                            except H3ModelServerError:
                                pass
                            return
                        stop_watch.wait(0.03)

                threading.Thread(target=_watch_urgent, daemon=True).start()

            release_prev = [prev_handle_id] if ((not is_seg_w0) and prev_handle_id) else None
            eng_ex = meta_w.get("engine_extra") or {}
            stab_profile = str(eng_ex.get("stabilize_profile") or "baseline")
            egress.set_audio_polish_bypass(str(eng_ex.get("audio_mode") or "") == "asmr_raw")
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
                        "is_idle": (not use_speech_slot) and (not has_sfx),
                        "profile": stab_profile,
                        "apply_deflicker": False,
                    },
                    abort_id=abort_id,
                    release_handle_ids=release_prev,
                    engine_kwargs=(
                        {
                            "sr_model": sr_model,
                            "sr_quality": sr_quality,
                            "output_width": out_width,
                            "output_height": out_height,
                            "sr_weights": sr_weights,
                        }
                        if sr_model and (out_width != live_width or out_height != live_height)
                        else {}
                    ),
                    zero_copy_pooled=True,
                )
            except H3ModelServerError as exc:
                stop_watch.set()
                if exc.status_code == 409:
                    brain.rollback_preempted_plan()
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

            has_sfx = bool(meta_w.get("has_sfx", False))
            egress.submit_async(post_np, wave_t, cur_f, cut, is_silent=(not use_speech_slot) and (not has_sfx))
            now_win_wall = time.perf_counter()
            wall_dt_s = round(now_win_wall - last_win_wall, 3) if last_win_wall is not None else 0.0
            last_win_wall = now_win_wall
            gen_done_epoch = time.time()

            dt_qwen = float(res.timing.get("qwen_s", 0.0))
            dt_dit = float(res.timing.get("dit_s", 0.0))
            dt_vae = float(res.timing.get("vae_s", 0.0))
            dt_sr = float(res.timing.get("sr_s", 0.0))
            dt_ipc = float(res.timing.get("ipc_s", 0.0))
            dt_e2e = float(res.timing.get("total_s", dt_qwen + dt_dit + dt_vae + dt_sr + dt_ipc))
            vram_peak = max(vram_peak, float(res.vram_max_gb))
            if seg_w_idx >= 1:
                dit_times.append(dt_dit)
                vae_times.append(dt_vae)
                e2e_times.append(dt_e2e)
                if use_speech_slot and not use_fast_onset:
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
                "stream_epoch": int(egress.hub.epoch),
                "host_id": host_pkg.host_id,
                "host_name": host_pkg.persona.name,
                "width": out_width,
                "height": out_height,
                "render_width": live_width,
                "render_height": live_height,
                "sr_model": sr_model,
                "t_stream_s": round(cur_f / 24.0, 2),
                "media_t_start": round(media_f / 24.0, 3),
                "media_t_end": round((media_f + emit_len) / 24.0, 3),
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
                "sr_s": round(dt_sr, 3),
                "ipc_s": round(dt_ipc, 4),
                "e2e_s": round(dt_e2e, 3),
                "wall_dt_s": wall_dt_s,
                "rtf": round(rtf, 3),
                "seam": round(seam_j, 2),
                "seam_peak": round(seam_peak, 2),
                "pc_minor": round(float(sp.get("pc_tot", 0.0)), 2),
                "stab_profile": str(sp.get("stab_profile", stab_profile)),
                "luma": round(luma_m, 1),
                "audio_rms": round(aud_rms, 4),
            }
            aborted_just_before = False
            # Measure TRUE acoustic speech tail duration from rendered waveform `wave_t` (replaces fake predicted tail_s!)
            real_tail_s = float(meta_w.get("tail_s", 0.0))
            if meta_w["spoken_line"].strip() and wave_t is not None and len(wave_t) > 0:
                try:
                    w_mono = np.asarray(wave_t, dtype=np.float32)
                    if w_mono.ndim == 3:
                        w_mono = w_mono[0]
                    if w_mono.ndim == 2:
                        w_mono = w_mono.mean(axis=0 if w_mono.shape[0] <= 2 else 1)
                    hop = max(1, int(len(w_mono) / max(1, int(round(win_dur_s / 0.05)))))
                    n_blk = len(w_mono) // hop
                    if n_blk >= 4:
                        blk_rms = np.sqrt(np.mean(w_mono[: n_blk * hop].reshape(n_blk, hop) ** 2, axis=1) + 1e-12)
                        thr = max(0.015, float(blk_rms.max()) * 0.14)
                        active_idx = np.where(blk_rms >= thr)[0]
                        if active_idx.size > 0:
                            speech_end_s = float(active_idx[-1] + 1) * (win_dur_s / n_blk)
                            real_tail_s = round(max(0.0, win_dur_s - speech_end_s), 3)
                except Exception:
                    pass
            brain.report_feedback(
                window_id=w_idx,
                aired_text=meta_w["spoken_line"],
                audio_rms=aud_rms,
                seam_score=seam_peak,
                rtf=rtf,
                actual_tail_s=real_tail_s,
                window_s=win_dur_s,
            )
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

            sr_tag = f" SR={dt_sr:.2f}s" if dt_sr > 0.001 else ""
            print(
                f"  [W{w_idx:03d} {out_width}x{out_height} t={cur_f / 24:5.1f}s] "
                f"Q={dt_qwen:.2f}s DiT={dt_dit:.2f}s VAE={dt_vae:.2f}s{sr_tag} = {dt_e2e:.2f}s (RTF={rtf:.3f}) | "
                f"seam={seam_peak:.2f}",
                flush=True,
            )

            cur_f += emit_len
            media_f += emit_len
            w_idx += 1
            seg_w_idx += 1

            if res.lease_preempted:
                _yield_lease_and_wait()
                continue

            if cfg.engine.pace_realtime and playback_origin_wall is not None:
                next_est = (
                    speech_e2e_est
                    if brain.has_urgent_event()
                    else (idle_e2e_est if brain.mode.value == "passive" else speech_e2e_est)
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
        _clear_starting()
        brain.close()
        log_f.close()
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_mp4 = out_dir / f"{host_pkg.host_id}_{out_width}x{out_height}_{w_idx}w_{ts_str}.mp4"
        egress_err: Exception | None = None
        try:
            egress.close(out_mp4=out_mp4 if num_windows > 0 else None)
        except Exception as exc:
            egress_err = exc
        finally:
            try:
                client.release_handles(owner=owner)
                client.release_lease(owner=owner)
            except H3ModelServerError:
                pass
            client.close()
        if egress_err is not None:
            raise egress_err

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
