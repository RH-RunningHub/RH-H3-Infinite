#!/usr/bin/env python3
"""Bilingual Unified Dual-Engine Demo Web Studio (`rh_infinite/demo_web/app.py`).

Supports BOTH **RH-H3 Infinite** (`8/4/1 GPU`) and **SenseNova-Realita SM120** (`8/4/1 GPU`)
in one bilingual (ZH <-> EN) SPA with zero external CDN dependencies:
  - `/` & `/static/*`              : Unified Multi-Aspect SPA (fixed fullscreen `object-fit: contain`, local `hls.min.js`)
  - `/api/v1/health`               : Liveness + active engine & topology metadata
  - `/api/v1/engine`               : GET/POST top-bar Engine Switcher (`h3` <-> `realita`) & topology badge (`8-GPU`/`4-GPU`/`1-GPU`)
  - `/api/v1/stream.mp4`           : Ultra-low-latency chunked fMP4/MSE stream (also `/stream.mp4`)
  - `/api/v1/status`               : Merged engine, topology, host, presence_ui, telemetry, windows & egress status
  - `/api/v1/events`               : Server-Sent Events (SSE) incremental telemetry push
  - `/api/v1/hosts`                : Installed HostPackage cards (with `assets_installed` + download hint) & resolutions
  - `/api/v1/chat`                 : Inject viewer danmaku / gift / quiet / join (also `/api/send`)
  - `/api/v1/mode`                 : Hot-switch `passive <-> proactive` (also `/api/mode`)
  - `/api/v1/session/persona`      : <50ms hot-reload persona & UI labels
  - `/api/v1/session/switch`       : Zero-recompile hot-switch host / ref image / ref voice / resolution
  - `/api/v1/session/upload`       : Upload custom reference image or voice WAV
  - `/api/v1/egress/*`             : Multi-sink RTMP/RTMPS/SRT/HLS relay & zero-reencode MP4 recording
  - `/api/v1/cinema/*`             : RH-H3 Infinite One-Prompt `9+3` Cinema (`2+2`/`3+3`/`4+4` + MasterDirector v4.1)
  - `/api/v1/realita/*`            : SenseNova-Realita Single-GPU `5s-60s` (`544p`/`768p`, `Ref2VA`/`RefA2V`/`RefA2VA`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rh_infinite.agent.grounding import get_default_registry
from rh_infinite.agent.schema.config import AgentHyperparams
from rh_infinite.agent.schema.governance import list_governance_presets, load_governance_policy
from rh_infinite.agent.schema.window import LiveControlParams
from rh_infinite.common.config import BUCKET_SPECS, list_profiles, redact_url
from rh_infinite.common.egress.fmp4_hub import resolve_hub_sock_path, stream_fmp4_from_hub
from rh_infinite.common.kernel_loader import resolve_output_dir
from rh_infinite.serve.client import H3ModelServerError, H3ServerClient
from rh_infinite.serve.protocol import DEFAULT_MODEL_SERVER_HOST, DEFAULT_MODEL_SERVER_PORT

from .cinema_api import build_cinema_router
from .shared import TTLCache, atomic_write_json, read_upload_capped
from .models import (
    AddSinkReq,
    AgentConfigPatchReq,
    EngineSelectReq,
    GovernanceUpdateReq,
    HostCloneReq,
    HostPatchReq,
    HostValidateReq,
    LiveControlsReq,
    LiveStartReq,
    ModeReq,
    PersonaPatchReq,
    QuickCastReq,
    RecordReq,
    SendEventReq,
    SwitchSessionReq,
)
from .realita_api import build_realita_router

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

ENGINE_CATALOG: dict[str, dict[str, Any]] = {
    "h3": {
        "id": "h3",
        "name": "RH-H3 Infinite",
        "name_zh": "RH-H3 无限模型",
        "supported_gpus": [8, 4, 1],
        "live_modes": {"8": "8-GPU TP4xCP2 Real-Time", "4": "4-GPU TP4xCP1 Live", "1": "1-GPU Buffered Streaming"},
        "offline_label": "One-Prompt 9+3 Cinema (2+2 / 3+3 / 4+4)",
        "offline_label_zh": "一句话 9+3 长视频 (2+2 / 3+3 / 4+4)",
    },
    "realita": {
        "id": "realita",
        "name": "SenseNova-Realita",
        "name_zh": "SenseNova-Realita",
        "supported_gpus": [8, 4, 1],
        "live_modes": {"8": "8-GPU TP4xCP2 (33-35 fps)", "4": "4-GPU TP4xCP1 (25-26 fps)", "1": "1-GPU Output Only"},
        "offline_label": "Single-GPU 1-Pass (5s-60s · 544p/768p)",
        "offline_label_zh": "单卡高速直出 (5s-60s · 544p/768p)",
    },
}


class NoCacheStatic(StaticFiles):
    async def get_response(self, path: str, scope: Any):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store"
        return resp


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _tail_jsonl(path: Path, max_lines: int = 35, *, chunk_bytes: int = 65536) -> list[dict[str, Any]]:
    """Read only the last `max_lines` JSONL records via O(1) EOF backward seek (safe for 100MB+ logs)."""
    if max_lines <= 0 or not path.is_file():
        return []
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            file_size = f.tell()
            if file_size <= 0:
                return []
            pos = file_size
            buf = b""
            needed_newlines = max_lines + 1
            step = max(8192, int(chunk_bytes))
            while pos > 0 and buf.count(b"\n") < needed_newlines:
                read_sz = min(step, pos)
                pos -= read_sz
                f.seek(pos)
                buf = f.read(read_sz) + buf
                step = min(step * 2, 1024 * 1024)
            # If we started mid-file, drop the potentially truncated first line
            if pos > 0:
                nl = buf.find(b"\n")
                if nl != -1:
                    buf = buf[nl + 1 :]
        lines = [ln for ln in buf.decode("utf-8", errors="ignore").splitlines() if ln.strip()][-max_lines:]
    except OSError:
        return []

    out: list[dict[str, Any]] = []
    for ln in lines:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            pass
    return out


class _StatusPayloadCache:
    """Thread-safe mtime+size keyed cache so N concurrent SSE/status tabs share one O(1) snapshot."""

    def __init__(self, *, min_refresh_s: float = 0.2) -> None:
        self._min_refresh_s = float(min_refresh_s)
        self._lock = threading.Lock()
        self._last_check_at: float = 0.0
        self._last_sig: tuple[Any, ...] | None = None
        self._cached: dict[str, Any] | None = None

    @staticmethod
    def _stat_key(p: Path) -> tuple[int, int]:
        try:
            st = p.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def get(
        self,
        run_dir: Path,
        *,
        engine_state: dict[str, Any],
        live_state: dict[str, Any] | None = None,
        max_recent: int = 60,
    ) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            live_pid = None
            if live_state is not None:
                p = live_state.get("proc")
                live_pid = int(p.pid) if (p is not None and p.poll() is None) else None
            eng_key = (engine_state.get("engine"), engine_state.get("gpus"), live_pid)
            if self._cached is not None and (now - self._last_check_at) < self._min_refresh_s:
                if self._last_sig is not None and self._last_sig[0] == eng_key and self._last_sig[1] == max_recent:
                    return self._cached
            sock_p = resolve_hub_sock_path(run_dir)
            sig = (
                eng_key,
                max_recent,
                self._stat_key(run_dir / "ready.json"),
                self._stat_key(run_dir / "live_starting.json"),
                self._stat_key(run_dir / "live_controls_init.json"),
                self._stat_key(run_dir / "live_log.jsonl"),
                self._stat_key(run_dir / "egress_status.json"),
                self._stat_key(run_dir / "effective_config.json"),
                self._stat_key(sock_p),
            )
            self._last_check_at = now
            if self._cached is not None and sig == self._last_sig:
                # Re-verify socket liveness every ~1.5s if ready=True so dead sockets are caught promptly
                if not self._cached.get("ready") or (now - getattr(self, "_last_sock_at", 0.0)) < 1.5:
                    return self._cached
            self._last_sock_at = now
            payload = _build_status_payload(
                run_dir,
                engine_state=engine_state,
                live_state=live_state,
                max_recent=max_recent,
            )
            self._last_sig = sig
            self._cached = payload
            return payload

    def invalidate(self) -> None:
        with self._lock:
            self._last_sig = None
            self._cached = None
            self._last_check_at = 0.0


_JSONL_WRITE_LOCK = threading.Lock()


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _JSONL_WRITE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def _detect_default_gpus() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            cnt = torch.cuda.device_count()
            if cnt >= 8:
                return 8
            if cnt >= 4:
                return 4
            if cnt >= 1:
                return 1
    except Exception:
        pass
    return 1


def _topology_badge(engine: str, gpus: int) -> str:
    g = int(gpus)
    if g >= 8:
        return "8-GPU"
    if g >= 4:
        return "4-GPU"
    return "1-GPU"


_SECRET_KEY_RE = re.compile(r"(api_?key|secret|token|password|passwd)", re.IGNORECASE)


def _sanitize_config(obj: Any) -> Any:
    """Recursively redact sensitive keys before exposing config snapshots over HTTP."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _SECRET_KEY_RE.search(ks) and isinstance(v, str) and v.strip():
                out[k] = "***REDACTED***"
            else:
                out[k] = _sanitize_config(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_config(x) for x in obj]
    return obj


def _probe_stream_socket(run_dir: Path, timeout_s: float = 0.08) -> bool:
    """True only when the live fMP4 Unix domain socket is genuinely listening (never fooled by stale ready.json)."""
    sock_path = resolve_hub_sock_path(run_dir)
    if not sock_path.exists():
        return False
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(str(sock_path))
        return True
    except OSError:
        return False
    finally:
        try:
            s.close()
        except OSError:
            pass


def _aspect_label(w: int, h: int) -> str:
    if not w or not h:
        return "9:16"
    r = float(w) / float(h)
    if r >= 2.0:
        return "21:9"
    if r >= 1.4:
        return "16:9"
    if r >= 0.9:
        return "1:1"
    if r >= 0.68:
        return "3:4"
    return "9:16"


def _is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 1:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _build_status_payload(
    run_dir: Path,
    *,
    engine_state: dict[str, Any],
    live_state: dict[str, Any] | None = None,
    max_recent: int = 60,
) -> dict[str, Any]:
    ready_meta = _read_json_safe(run_dir / "ready.json")
    ready = bool(ready_meta.get("ready"))
    stream_alive = _probe_stream_socket(run_dir) if ready else False
    live_alive = bool(ready and stream_alive)

    managed_pid: int | None = None
    live_starting = False
    live_starting_host = ""
    live_starting_phase = ""
    live_error = ""
    if live_state is not None:
        with live_state["lock"]:
            proc = live_state.get("proc")
            if proc is not None:
                rc = proc.poll()
                if rc is None:
                    managed_pid = int(proc.pid)
                    live_starting = not live_alive
                    if live_starting:
                        live_starting_host = str(live_state.get("host_id") or "")
                else:
                    if rc != 0 and not live_state.get("last_error"):
                        tail_err = ""
                        log_p_drv = run_dir / "web_live_driver.log"
                        if log_p_drv.is_file():
                            try:
                                with log_p_drv.open("rb") as fh:
                                    fh.seek(0, os.SEEK_END)
                                    fsize = fh.tell()
                                    fh.seek(max(0, fsize - 65536))
                                    tail_raw = fh.read()
                                lines = [
                                    ln.strip()
                                    for ln in tail_raw.decode("utf-8", errors="ignore").splitlines()[-25:]
                                    if ln.strip()
                                ]
                                if lines:
                                    tail_err = lines[-1][:240]
                            except OSError:
                                pass
                        live_state["last_error"] = tail_err or f"直播进程异常退出 (exit={rc})"
                    live_state["proc"] = None
                    live_state["pid"] = None
            live_error = str(live_state.get("last_error") or "") if not live_alive else ""

    # Detect ANY live driver currently warming up (including CLI-launched drivers) via `live_starting.json`
    # so Web UI shows warmup status instead of "未开播" and NEVER spawns a colliding 409 duplicate!
    if not live_alive:
        st_meta = _read_json_safe(run_dir / "live_starting.json")
        st_pid = int(st_meta.get("pid") or 0) if st_meta else 0
        if st_pid > 1 and _is_pid_alive(st_pid):
            live_starting = True
            managed_pid = managed_pid or st_pid
            live_starting_host = str(st_meta.get("host_id") or live_starting_host or "")
            live_starting_phase = str(st_meta.get("phase") or "warming")
            live_error = ""

    log_p = run_dir / "live_log.jsonl"
    recent: list[dict[str, Any]] = _tail_jsonl(log_p, max_lines=max_recent) if live_alive or ready else []

    latest = recent[-1] if recent else None
    egress = _read_json_safe(run_dir / "egress_status.json")
    eff_cfg = _sanitize_config(_read_json_safe(run_dir / "effective_config.json"))

    active_engine = str(ready_meta.get("engine") or engine_state["engine"])
    active_gpus = int(ready_meta.get("gpus") or engine_state["gpus"])
    lang = str(ready_meta.get("language") or "zh")
    presence_ui = ready_meta.get("presence_ui") or {}
    return {
        "ok": True,
        "ready": ready,
        "stream_alive": stream_alive,
        "live_alive": live_alive,
        "live_starting": live_starting,
        "live_starting_phase": live_starting_phase,
        "live_error": live_error,
        "live_pid": managed_pid,
        "live_starting_host": live_starting_host if live_starting else "",
        "lease_paused": bool(ready_meta.get("lease_paused", False)),
        "lease_owner": str(ready_meta.get("lease_owner") or ""),
        "engine": active_engine,
        "gpus": active_gpus,
        "topology": _topology_badge(active_engine, active_gpus),
        "session_version": int(ready_meta.get("session_version", 1)),
        "stream_epoch": int(egress.get("hub", {}).get("epoch", ready_meta.get("stream_epoch", 0))),
        "width": int(ready_meta.get("width", 768)),
        "height": int(ready_meta.get("height", 1344)),
        "scene": ready_meta.get("scene", ""),
        "host_id": ready_meta.get("host_id", ""),
        "host_name": ready_meta.get("host_name", ""),
        "display_title": ready_meta.get("display_title", "RH Studio"),
        "language": lang,
        "gender": ready_meta.get("gender", ""),
        "style": ready_meta.get("style", ""),
        "role_summary": ready_meta.get("role_summary", ""),
        "background": ready_meta.get("background", ""),
        "presence_ui": presence_ui,
        "broadcast_mode": ready_meta.get("broadcast_mode", "passive"),
        "governance": ready_meta.get("governance") or load_governance_policy().to_dict(),
        "agent_hyperparams": ready_meta.get("agent_hyperparams") or AgentHyperparams().to_dict(),
        "live_controls": (
            ready_meta.get("live_controls")
            if live_alive and isinstance(ready_meta.get("live_controls"), dict)
            else (_read_json_safe(run_dir / "live_controls_init.json") or LiveControlParams().to_dict())
        ),
        "transport": ready_meta.get("transport", "fmp4"),
        "window_s": float(ready_meta.get("window_s", 4.25)),
        "sparse_attn": ready_meta.get("sparse_attn", {}),
        "quick_actions": ready_meta.get("quick_actions", []),
        "elapsed_s": float(latest["t_stream_s"]) if (latest and "t_stream_s" in latest) else 0.0,
        "latest": latest,
        "recent": recent,
        "egress": egress,
        "config": eff_cfg,
    }


def _clean_str_list(val: Any, fallback: list[str], *, limit: int = 5) -> list[str]:
    if isinstance(val, list):
        out = [str(x).strip() for x in val if str(x).strip()]
        if out:
            return out[:limit]
    elif isinstance(val, str) and val.strip():
        out = [s.strip() for s in re.split(r"[、，,;；\n]+", val) if s.strip()]
        if out:
            return out[:limit]
    return list(fallback[:limit])


def _infer_host_yaml_via_vlm(
    *,
    img_path: Path,
    clean_name: str,
    persona_raw: str,
    lang: str,
    gender: str,
) -> dict[str, Any] | None:
    """Use configured multimodal VLM (`H3_LLM_*`) to infer complete HostPackage v2 YAML fields."""
    import tempfile

    try:
        from PIL import Image, ImageOps
        from rh_infinite.h3_infinite.cinema.llm_client import CinemaLLMClient

        client = CinemaLLMClient(timeout_s=24.0)
    except Exception as exc:
        print(f"[QuickCast] VLM client unavailable, using fallback YAML: {exc}", flush=True)
        return None

    tmp_jpg: Path | None = None
    try:
        with Image.open(img_path) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            fd, tmp_name = tempfile.mkstemp(prefix="rh_qcast_", suffix=".jpg")
            os.close(fd)
            tmp_jpg = Path(tmp_name)
            im.save(tmp_jpg, format="JPEG", quality=88)

        lang_label = "Simplified Chinese" if lang == "zh" else "English"
        sys_prompt = (
            "You are a livestream character casting director creating a structured HostPackage v2 YAML profile "
            "from ONE reference portrait image and a short user persona note. "
            "Carefully observe the actual image: rendering style (live_action / 3d_cg / anime), framing, hair, face, "
            "glasses/accessories, outfit, pose, visible room/outdoor environment, lighting, and objects. "
            "Never hallucinate objects not visible in the image. "
            "Return ONLY a valid raw JSON object matching the requested schema, with no markdown fences or commentary."
        )
        user_prompt = (
            f"Host name: {clean_name}\n"
            f"Language for UI & persona fields: {lang_label} (code={lang})\n"
            f"Gender hint: {gender}\n"
            f"User persona note: {persona_raw or '(none provided — infer naturally from portrait)'}\n\n"
            "Return JSON with ALL keys:\n"
            "{\n"
            '  "style": "live_action" | "3d_cg" | "anime",\n'
            '  "style_prefix_en": "Live-action" | "3D CG" | "Anime",\n'
            '  "framing": "medium_close_up" | "close_up" | "medium_shot",\n'
            '  "time_of_day": "indoor_bright" | "indoor_warm_evening" | "day" | "night_neon" | "dusk",\n'
            '  "display_title": "short title in target language",\n'
            '  "role_summary": "1 concise sentence in target language",\n'
            '  "background": "2 concise sentences in target language grounded in persona + visible scene",\n'
            '  "traits": ["3-4 concise personality/speaking traits in target language"],\n'
            '  "topic_domains": ["3-5 natural chat topic domains in target language"],\n'
            '  "forbidden_tones": ["2-4 out-of-character tones/behaviors to avoid in target language"],\n'
            '  "opening_line": "1 lively natural livestream opening line in target language",\n'
            '  "affect_baseline": {"valence": 0.0-1.0, "arousal": 0.0-1.0, "warmth": 0.0-1.0, "playfulness": 0.0-1.0},\n'
            '  "subject_en": "detailed English description of the visible person/character (hair, face, glasses/accessories, expression, exact outfit) for video generation consistency",\n'
            '  "environment_en": "detailed English description of the visible background setting and props",\n'
            '  "ambient_light_en": "concise English description of the visible lighting",\n'
            '  "retention_env_en": "<Subject 2> ([Shot 1]): fully_preserved - [style] rendering style and [visible setting] kept consistent.",\n'
            '  "visible_world": ["3-5 concrete visible items/features in target language"],\n'
            '  "forbidden_world": ["3-5 off-camera things NOT in the image that the host must not claim to hold/see, in target language"],\n'
            '  "motion_style_guidance": "concise English natural idle/speaking motion style matching this character",\n'
            '  "timbre_en": "concise English voice timbre description matching age/gender/persona",\n'
            '  "scene_tag": "short <=8 char scene tag in target language",\n'
            '  "idle_chapter": "short <=8 char standby chapter label in target language",\n'
            '  "idle_feed_label": "short parenthetical standby status in target language",\n'
            '  "afterglow_feed_label": "short parenthetical post-speech status in target language",\n'
            '  "quiet_state_label": "short quiet label in target language",\n'
            '  "idle_thought": "1 short inner thought in target language",\n'
            '  "input_placeholder": "short danmaku placeholder in target language",\n'
            '  "quick_actions": [{"label": "short button label", "type": "gift" | "chat", "gift_name": "short gift name if gift", "note": "brief viewer prompt"}]\n'
            "}"
        )
        parsed, dt = client.vision_json(
            sys_prompt,
            user_prompt,
            [tmp_jpg],
            temperature=0.25,
            max_tokens=2200,
            timeout_s=22.0,
        )
        if isinstance(parsed, dict) and parsed.get("subject_en"):
            print(
                f"[QuickCast] VLM inferred HostPackage YAML for {clean_name!r} in {dt:.2f}s "
                f"(style={parsed.get('style')}, framing={parsed.get('framing')})",
                flush=True,
            )
            return parsed
        print(f"[QuickCast] VLM returned incomplete JSON in {dt:.2f}s, using fallback YAML", flush=True)
        return None
    except Exception as exc:
        print(f"[QuickCast] VLM inference failed, using fallback YAML: {exc}", flush=True)
        return None
    finally:
        if tmp_jpg is not None:
            try:
                tmp_jpg.unlink(missing_ok=True)
            except OSError:
                pass


def build_app(
    run_dir: Path | str | None = None,
    *,
    cinema_root: Path | str | None = None,
    realita_root: Path | str | None = None,
    model_server_url: str | None = None,
    default_engine: str = "h3",
    default_gpus: int | None = None,
) -> FastAPI:
    eff_run_dir = Path(run_dir) if run_dir is not None else (resolve_output_dir() / "live_studio")
    eff_run_dir.mkdir(parents=True, exist_ok=True)
    hls_dir = eff_run_dir / "hls"
    hls_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = eff_run_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    eff_cinema_root = Path(cinema_root) if cinema_root is not None else (eff_run_dir.parent / "cinema_projects")
    eff_realita_root = Path(realita_root) if realita_root is not None else (eff_run_dir.parent / "realita_outputs")

    norm_eng = "realita" if str(default_engine).strip().lower() == "realita" else "h3"
    engine_state: dict[str, Any] = {
        "engine": norm_eng,
        "gpus": int(default_gpus) if default_gpus in (1, 4, 8) else _detect_default_gpus(),
        "updated_at": time.time(),
    }
    ms_url = (
        model_server_url
        or os.environ.get("H3_SERVER_URL", "").strip()
        or f"http://{DEFAULT_MODEL_SERVER_HOST}:{DEFAULT_MODEL_SERVER_PORT}"
    )
    live_state: dict[str, Any] = {"proc": None, "pid": None, "host_id": "", "started_at": 0.0, "lock": threading.Lock()}

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            with live_state["lock"]:
                proc = live_state.get("proc")
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except Exception:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=4.0)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except Exception:
                            pass
                live_state["proc"] = None
                live_state["pid"] = None

    app = FastAPI(title="RH-H3 Infinite — Dual-Engine Demo Web Studio", version="1.0.0", lifespan=_lifespan)
    app.mount("/static", NoCacheStatic(directory=str(STATIC_DIR)), name="static")
    app.mount("/hls", NoCacheStatic(directory=str(hls_dir)), name="hls")
    app.include_router(build_cinema_router(eff_cinema_root, model_server_url=ms_url))
    app.include_router(build_realita_router(eff_realita_root))

    @app.get("/")
    def index():
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/v1/health")
    def web_health():
        return JSONResponse(
            {
                "ok": True,
                "version": "1.0.0",
                "engine": engine_state["engine"],
                "gpus": engine_state["gpus"],
                "topology": _topology_badge(engine_state["engine"], engine_state["gpus"]),
                "run_dir": str(eff_run_dir),
            }
        )

    @app.get("/api/v1/engine")
    def get_engine():
        eng = engine_state["engine"]
        gpus = engine_state["gpus"]
        return JSONResponse(
            {
                "ok": True,
                "engine": eng,
                "gpus": gpus,
                "topology": _topology_badge(eng, gpus),
                "engines": ENGINE_CATALOG,
            }
        )

    @app.post("/api/v1/engine")
    def select_engine(req: EngineSelectReq):
        engine_state["engine"] = req.engine
        if req.gpus is not None:
            engine_state["gpus"] = int(req.gpus)
        engine_state["updated_at"] = time.time()
        _append_jsonl(
            eff_run_dir / "session_control.jsonl",
            {
                "action": "switch_engine",
                "engine": engine_state["engine"],
                "gpus": engine_state["gpus"],
                "ts": engine_state["updated_at"],
            },
        )
        return JSONResponse(
            {
                "ok": True,
                "engine": engine_state["engine"],
                "gpus": engine_state["gpus"],
                "topology": _topology_badge(engine_state["engine"], engine_state["gpus"]),
                "engines": ENGINE_CATALOG,
            }
        )

    async def _serve_fmp4():
        sock_path = resolve_hub_sock_path(eff_run_dir)
        try:
            codec_mime, chunk_iter = await stream_fmp4_from_hub(sock_path, wait_connect_s=15.0)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)
        return StreamingResponse(
            chunk_iter,
            media_type="video/mp4",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "X-Accel-Buffering": "no",
                "X-Stream-Codec": codec_mime,
            },
        )

    @app.get("/stream.mp4")
    async def stream_fmp4_legacy():
        return await _serve_fmp4()

    @app.get("/api/v1/stream.mp4")
    async def stream_fmp4_v1():
        return await _serve_fmp4()

    # -- Status, Capabilities, Live Lifecycle & SSE Telemetry ---------------
    status_cache = _StatusPayloadCache(min_refresh_s=0.2)
    cap_serve_cache = TTLCache(ttl_s=2.0)
    cap_hosts_cache = TTLCache(ttl_s=3.0)

    def _probe_serve_health() -> dict[str, Any]:
        try:
            h = H3ServerClient(base_url=ms_url).health(timeout_s=1.5)
            return {
                "serve_online": True,
                "serve_ready": bool(h.get("ready")),
                "serve_lease": dict(h.get("lease") or {}),
                "serve_topology": str(h.get("topology") or ""),
                "vram_alloc": list(h.get("vram_allocated_gb") or []),
                "vram_total": list(h.get("vram_total_gb") or []),
                "serve_n_gpus": int(h["n_gpus"]) if h.get("n_gpus") else 0,
            }
        except H3ModelServerError:
            return {
                "serve_online": False,
                "serve_ready": False,
                "serve_lease": {},
                "serve_topology": "",
                "vram_alloc": [],
                "vram_total": [],
                "serve_n_gpus": 0,
            }

    def _load_hosts_summary() -> tuple[int, int]:
        reg = get_default_registry()
        hosts_meta = reg.list_metadata(include_invalid=True)
        installed_n = sum(1 for x in hosts_meta if x.get("assets_installed") and x.get("valid"))
        return len(hosts_meta), installed_n

    @app.get("/api/v1/capabilities")
    def get_capabilities():
        st = status_cache.get(eff_run_dir, engine_state=engine_state, live_state=live_state)
        sh = cap_serve_cache.get(_probe_serve_health)
        serve_online = sh["serve_online"]
        serve_ready = sh["serve_ready"]
        serve_lease = sh["serve_lease"]
        serve_topology = sh["serve_topology"]
        vram_alloc = sh["vram_alloc"]
        vram_total = sh["vram_total"]
        serve_n_gpus = sh["serve_n_gpus"] or int(engine_state["gpus"])
        hosts_count, installed_n = cap_hosts_cache.get(_load_hosts_summary)
        llm_key = bool(
            os.environ.get("H3_LLM_API_KEY", "").strip()
            or os.environ.get("LLM_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
            or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        )
        eff_cfg = _read_json_safe(eff_run_dir / "effective_config.json")
        hls_enabled = bool((eff_cfg.get("egress") or {}).get("hls_enabled", False))
        safe_backend = "serve" if serve_ready else "1gpu"
        return JSONResponse(
            {
                "ok": True,
                "engine": engine_state["engine"],
                "gpus": serve_n_gpus,
                "topology": _topology_badge(engine_state["engine"], serve_n_gpus),
                "serve_online": serve_online,
                "serve_ready": serve_ready,
                "serve_topology": serve_topology,
                "serve_lease": serve_lease,
                "vram_allocated_gb": vram_alloc,
                "vram_total_gb": vram_total,
                "live_alive": bool(st.get("live_alive")),
                "live_starting": bool(st.get("live_starting")),
                "live_host_id": str(st.get("host_id") or "") if st.get("live_alive") else "",
                "live_host_name": str(st.get("host_name") or "") if st.get("live_alive") else "",
                "lease_paused": bool(st.get("lease_paused")),
                "llm_configured": llm_key,
                "hls_enabled": hls_enabled,
                "safe_video_backend": safe_backend,
                "hosts_count": hosts_count,
                "installed_hosts_count": installed_n,
            }
        )

    def _spawn_live_locked(
        *,
        host_id: str,
        width: int = 0,
        height: int = 0,
        governance_preset: str | None = None,
    ) -> dict[str, Any]:
        """Must be called while holding `live_state['lock']`."""
        if _probe_stream_socket(eff_run_dir):
            return {"ok": True, "already_running": True, "live_alive": True}
        existing_proc = live_state.get("proc")
        if existing_proc is not None and existing_proc.poll() is None:
            return {
                "ok": True,
                "already_starting": True,
                "pid": int(existing_proc.pid),
                "host_id": live_state["host_id"],
            }
        # Guard against external CLI live driver currently warming up (prevents HTTP 409 lease collision!)
        ext_st = _read_json_safe(eff_run_dir / "live_starting.json")
        ext_pid = int(ext_st.get("pid") or 0) if ext_st else 0
        if ext_pid > 1 and _is_pid_alive(ext_pid):
            return {
                "ok": True,
                "already_starting": True,
                "pid": ext_pid,
                "host_id": str(ext_st.get("host_id") or host_id or ""),
                "phase": str(ext_st.get("phase") or "warming"),
            }

        reg = get_default_registry()
        eff_host = (host_id or "").strip()
        if not eff_host:
            installed = [h for h in reg.list_metadata(include_invalid=False) if h.get("assets_installed")]
            pref = next((h for h in installed if "linxi" in str(h.get("host_id", ""))), None)
            eff_host = str((pref or (installed[0] if installed else {})).get("host_id") or "linxi_glasses_zh_3dcg")

        for stale_name in ("ready.json",):
            sp = eff_run_dir / stale_name
            if sp.is_file():
                try:
                    sp.unlink()
                except OSError:
                    pass
        sock_p = resolve_hub_sock_path(eff_run_dir)
        if sock_p.exists() and not _probe_stream_socket(eff_run_dir):
            try:
                sock_p.unlink()
            except OSError:
                pass

        gpus = int(engine_state["gpus"])
        eff_profile = os.environ.get("H3_LIVE_PROFILE", "1080p_9x16_vfx").strip() or "1080p_9x16_vfx"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "rh_infinite.cli",
            "live",
            "--engine",
            engine_state["engine"],
            "--gpus",
            str(gpus),
            "--profile",
            eff_profile,
            "--host-id",
            eff_host,
            "--out-dir",
            str(eff_run_dir),
            "--server-url",
            ms_url,
        ]
        if width and height and width % 32 == 0 and height % 32 == 0:
            cmd += ["--width", str(int(width)), "--height", str(int(height))]
        if governance_preset and governance_preset.strip():
            cmd += ["--governance", governance_preset.strip()]

        log_path = eff_run_dir / "web_live_driver.log"
        log_fp = log_path.open("ab")
        env = os.environ.copy()
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception:
            log_fp.close()
            raise
        log_fp.close()

        live_state["proc"] = proc
        live_state["pid"] = int(proc.pid)
        live_state["host_id"] = eff_host
        live_state["started_at"] = time.time()
        live_state["last_error"] = ""
        return {"ok": True, "started": True, "pid": int(proc.pid), "host_id": eff_host}

    @app.post("/api/v1/live/start")
    def start_live_broadcast(req: LiveStartReq | None = None):
        eff_req = req or LiveStartReq()
        with live_state["lock"]:
            try:
                res = _spawn_live_locked(
                    host_id=eff_req.host or "",
                    width=int(eff_req.width or 0),
                    height=int(eff_req.height or 0),
                    governance_preset=eff_req.governance_preset,
                )
            except Exception as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
        # Invalidate strictly OUTSIDE `live_state["lock"]` to prevent AB-BA deadlock with `status_cache.get()`
        status_cache.invalidate()
        return JSONResponse(res)

    @app.post("/api/v1/live/stop")
    def stop_live_broadcast():
        stopped_pids: list[int] = []
        with live_state["lock"]:
            proc = live_state.get("proc")
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                stopped_pids.append(int(proc.pid))
                try:
                    proc.wait(timeout=6.0)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
            live_state["proc"] = None
            live_state["pid"] = None
            live_state["host_id"] = ""
            live_state["last_error"] = ""

            # Also stop externally launched live driver targeting this run_dir (whether live OR warming up!)
            ext_st = _read_json_safe(eff_run_dir / "live_starting.json")
            ext_pid = int(ext_st.get("pid") or 0) if ext_st else 0
            if ext_pid > 1 and ext_pid != os.getpid() and ext_pid not in stopped_pids and _is_pid_alive(ext_pid):
                try:
                    os.kill(ext_pid, signal.SIGTERM)
                    stopped_pids.append(ext_pid)
                except OSError:
                    pass
            if _probe_stream_socket(eff_run_dir) or stopped_pids:
                # Scope process discovery strictly to this `eff_run_dir` (never kill unrelated live processes).
                try:
                    rd_marker = str(eff_run_dir.resolve())
                    out = subprocess.run(
                        ["pgrep", "-af", "rh_infinite.cli live"],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                    ).stdout.splitlines()
                    for line in out:
                        parts = line.strip().split(None, 1)
                        if len(parts) < 2 or rd_marker not in parts[1]:
                            continue
                        p_int = int(parts[0])
                        if p_int != os.getpid() and p_int not in stopped_pids:
                            try:
                                os.kill(p_int, signal.SIGTERM)
                                stopped_pids.append(p_int)
                            except OSError:
                                pass
                except Exception:
                    pass
                time.sleep(1.5)

            for p_clean in (eff_run_dir / "ready.json", eff_run_dir / "live_starting.json", resolve_hub_sock_path(eff_run_dir)):
                if p_clean.exists():
                    try:
                        p_clean.unlink()
                    except OSError:
                        pass
        # Invalidate strictly OUTSIDE `live_state["lock"]` to prevent AB-BA deadlock with `status_cache.get()`
        status_cache.invalidate()
        return JSONResponse({"ok": True, "stopped_pids": stopped_pids, "live_alive": False})

    @app.get("/api/status")
    def status_legacy():
        return JSONResponse(status_cache.get(eff_run_dir, engine_state=engine_state, live_state=live_state))

    @app.get("/api/v1/status")
    def status_v1():
        return JSONResponse(status_cache.get(eff_run_dir, engine_state=engine_state, live_state=live_state))

    @app.get("/api/v1/events")
    async def sse_events(request: Request):
        async def _gen():
            last_sig = ""
            heartbeat_at = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                payload = await asyncio.to_thread(
                    status_cache.get, eff_run_dir, engine_state=engine_state, live_state=live_state
                )
                latest_w = payload["latest"]["window"] if payload["latest"] else -1
                eg_hub = payload.get("egress", {}).get("hub", {})
                sig = json.dumps(
                    {
                        "eng": payload["engine"],
                        "gpus": payload["gpus"],
                        "ready": payload["ready"],
                        "alive": payload["live_alive"],
                        "starting": payload["live_starting"],
                        "lerr": payload.get("live_error", ""),
                        "lp": payload["lease_paused"],
                        "sv": payload["session_version"],
                        "ep": payload["stream_epoch"],
                        "w": latest_w,
                        "mode": payload["latest"].get("broadcast_mode")
                        if payload["latest"]
                        else payload["broadcast_mode"],
                        "eg": payload.get("egress", {}).get("sinks", []),
                        "rec": payload.get("egress", {}).get("recording", {}),
                        "lc": payload.get("live_controls", {}),
                        "vw": eg_hub.get("web_viewers", 0),
                        "kb": eg_hub.get("bitrate_kbps", 0),
                    },
                    sort_keys=True,
                )
                now = time.monotonic()
                if sig != last_sig or (now - heartbeat_at) >= 2.0:
                    last_sig = sig
                    heartbeat_at = now
                    yield f"event: status\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.45)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # -- Viewer Interaction & Broadcast Mode --------------------------------

    def _enqueue_chat(req: SendEventReq) -> dict[str, Any]:
        raw_uid = (req.user_id or "").strip()
        raw_nick = (req.nickname or "").strip()
        eff_uid = raw_uid or (f"nick:{raw_nick}" if raw_nick else "anon")
        payload: dict[str, Any] = {
            "ts": time.time(),
            "type": req.type,
            "text": req.text,
            "nickname": raw_nick,
            "user_id": eff_uid,
            "gift_name": req.gift_name,
            "count": req.count,
            "note": req.note,
            "value_tier": req.value_tier,
            "is_returning_fan": req.is_returning_fan,
        }
        _append_jsonl(eff_run_dir / "live_inbox.jsonl", payload)
        return {"ok": True}

    @app.post("/api/send")
    def send_legacy(req: SendEventReq):
        return _enqueue_chat(req)

    @app.post("/api/v1/chat")
    def send_v1(req: SendEventReq):
        return _enqueue_chat(req)

    def _set_mode(req: ModeReq):
        mode = req.mode.strip().lower()
        if mode not in ("passive", "proactive"):
            return JSONResponse({"ok": False, "error": "invalid mode"}, status_code=400)
        _append_jsonl(
            eff_run_dir / "live_inbox.jsonl",
            {"ts": time.time(), "type": "stage_cmd", "kind": "mode", "text": mode},
        )
        return {"ok": True, "mode": mode}

    @app.post("/api/mode")
    def mode_legacy(req: ModeReq):
        return _set_mode(req)

    @app.post("/api/v1/mode")
    def mode_v1(req: ModeReq):
        return _set_mode(req)

    # -- Host Character Library Management Framework & Session Control ------

    @app.get("/api/v1/hosts")
    def list_available_hosts():
        reg = get_default_registry()
        is_realita = engine_state["engine"] == "realita"
        presets = [
            {"id": "768p_9x16", "label": "竖屏 9:16 高清 (768×1344)", "width": 768, "height": 1344, "sparse_hint": "on"},
            {"id": "640p_9x16", "label": "竖屏 9:16 流畅 (640×1152)", "width": 640, "height": 1152, "sparse_hint": "off"},
            {"id": "768p_16x9", "label": "横屏 16:9 高清 (1344×768)", "width": 1344, "height": 768, "sparse_hint": "on"},
            {"id": "768p_3x4", "label": "人像 3:4 (768×1024)", "width": 768, "height": 1024, "sparse_hint": "auto"},
            {"id": "768p_1x1", "label": "方形 1:1 (768×768)", "width": 768, "height": 768, "sparse_hint": "off"},
        ]
        if is_realita:
            presets.insert(2, {"id": "544p_9x16", "label": "竖屏 9:16 极速 (544×960)", "width": 544, "height": 960, "sparse_hint": "off"})

        raw_hosts = reg.list_metadata(include_invalid=True)
        enriched: list[dict[str, Any]] = []
        for h in raw_hosts:
            item = dict(h)
            hid = str(item.get("host_id") or "")
            pui = item.get("presence_ui") or {}
            if not item.get("scene_tag"):
                item["scene_tag"] = str(pui.get("scene_tag") or item.get("style") or "")
            if not item.get("aspect"):
                item["aspect"] = _aspect_label(int(item.get("width") or 768), int(item.get("height") or 1344))
            item["avatar_url"] = f"/api/v1/hosts/{hid}/media/image" if (hid and item.get("assets_installed")) else ""
            item["audio_url"] = (
                f"/api/v1/hosts/{hid}/media/audio"
                if (hid and item.get("assets_installed") and item.get("ref_audio_path"))
                else ""
            )
            enriched.append(item)
        return JSONResponse(
            {
                "ok": True,
                "hosts": enriched,
                "profiles": list_profiles(),
                "resolutions": presets,
                "buckets": BUCKET_SPECS,
            }
        )

    @app.get("/api/v1/hosts/{host_id}/media/{kind}")
    def get_host_media(host_id: str, kind: str):
        if kind not in ("image", "audio"):
            return JSONResponse({"ok": False, "error": "kind must be 'image' or 'audio'"}, status_code=400)
        reg = get_default_registry()
        try:
            pkg = reg.load(host_id)
        except FileNotFoundError:
            return JSONResponse({"ok": False, "error": f"host '{host_id}' not found"}, status_code=404)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        rel = pkg.visual.ref_image_path if kind == "image" else pkg.vocal.ref_audio_path
        if not rel:
            return JSONResponse({"ok": False, "error": f"host '{host_id}' has no {kind}"}, status_code=404)
        resolved = reg.resolve_asset(rel)
        if not resolved.is_file():
            return JSONResponse({"ok": False, "error": f"media file not installed: {rel}"}, status_code=404)
        return FileResponse(resolved, headers={"Cache-Control": "public, max-age=300"})

    @app.post("/api/v1/hosts/quick_cast")
    def quick_cast_host(req: QuickCastReq):
        """One-step Demo Quick-Cast: 1 portrait image + persona text (+ optional voice) -> valid HostPackage + optional instant live."""
        img_p = Path(req.ref_image).expanduser()
        if not img_p.is_file():
            return JSONResponse({"ok": False, "error": "请先上传一张有效的角色图片"}, status_code=400)
        img_abs = str(img_p.resolve())

        # Infer 32-aligned canvas bucket & normalize portrait (EXIF-transpose + aspect-preserving Lanczos fit)
        w, h = int(req.width or 0), int(req.height or 0)
        explicit_wh = bool(w and h and w % 32 == 0 and h % 32 == 0)
        if not explicit_wh:
            w, h = 768, 1344
        try:
            from PIL import Image, ImageOps

            with Image.open(img_p) as raw_im:
                im = ImageOps.exif_transpose(raw_im).convert("RGB")
                iw, ih = int(im.width), int(im.height)
                if not explicit_wh and iw > 0 and ih > 0:
                    ratio = iw / float(ih)
                    if ratio >= 1.25:
                        w, h = 1344, 768
                    elif ratio >= 0.88:
                        w, h = 768, 768
                    elif ratio >= 0.68:
                        w, h = 768, 1024
                    else:
                        w, h = 768, 1344
                if (iw, ih) != (w, h) or raw_im.getexif().get(274, 1) != 1:
                    fitted = ImageOps.fit(im, (w, h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.25))
                    norm_dst = uploads_dir / f"portrait_{uuid.uuid4().hex[:8]}_{w}x{h}.jpg"
                    fitted.save(norm_dst, format="JPEG", quality=95, subsampling=0)
                    img_abs = str(norm_dst.resolve())
        except Exception:
            if not explicit_wh:
                w, h = 768, 1344

        persona_raw = (req.persona_text or "").strip()
        raw_name = (req.name or "").strip()
        combined = f"{raw_name} {persona_raw}".strip()
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in combined)
        lang = "zh" if (has_cjk or not combined) else "en"

        if req.gender in ("female", "male", "neutral"):
            gender = req.gender
        else:
            male_cues = ("男", "少年", "大叔", "帅哥", "小哥", "男性", "男主", "boy", "man", "male", "guy")
            gender = "male" if any(c in combined.lower() for c in male_cues) else "female"

        clean_name = raw_name
        if not clean_name:
            if persona_raw:
                first_frag = re.split(r"[，,。.!！?？\n；;：:]", persona_raw)[0].strip()
                clean_name = first_frag[:8] if 1 <= len(first_frag) <= 8 else ("自定义主播" if lang == "zh" else "Custom Host")
            else:
                clean_name = "自定义主播" if lang == "zh" else "Custom Host"

        reg = get_default_registry()
        # Resolve voice audio: user uploaded -> matching installed host -> repo fallback wav
        aud_abs = ""
        if req.ref_audio and Path(req.ref_audio).expanduser().is_file():
            aud_abs = str(Path(req.ref_audio).expanduser().resolve())
        else:
            installed_hosts = [x for x in reg.list_metadata(include_invalid=False) if x.get("assets_installed")]
            preferred = [x for x in installed_hosts if x.get("language") == lang and x.get("gender") == gender]
            if not preferred:
                preferred = [x for x in installed_hosts if x.get("language") == lang]
            if not preferred:
                preferred = installed_hosts
            for cand_h in preferred:
                rp = str(cand_h.get("ref_audio_path") or "").strip()
                if rp:
                    resolved_a = reg.resolve_asset(rp)
                    if resolved_a.is_file():
                        aud_abs = str(resolved_a.resolve())
                        break
            if not aud_abs:
                for fb_rel in (
                    "assets/voices/linxi_yujie_zh.wav",
                    "examples/assets/xiaoman_zh.wav",
                    "examples/assets/chloe_en.wav",
                ):
                    cand_p = reg.resolve_asset(fb_rel)
                    if cand_p.is_file():
                        aud_abs = str(cand_p.resolve())
                        break
            if not aud_abs:
                aud_abs = "examples/assets/xiaoman_zh.wav" if lang == "zh" else "examples/assets/chloe_en.wav"

        role_summary = persona_raw or (
            f"{clean_name}，自然松弛、反应灵敏的互动主播，擅长轻松接梗与日常陪聊。"
            if lang == "zh"
            else f"{clean_name}, a warm, natural, witty interactive livestream host."
        )
        raw_traits = [t.strip() for t in re.split(r"[，,。.；;\n]+", persona_raw) if len(t.strip()) >= 2][:4]
        if not raw_traits:
            raw_traits = (
                ["自然亲切、反应快、像真人朋友一样聊天", "看到弹幕抓关键词直接回应，不套路不念稿"]
                if lang == "zh"
                else ["Natural, conversational, quick-witted", "Responds directly to viewers with warmth and charm"]
            )
        opening_line = (
            f"哈喽大家好，我是{clean_name}，刚进来的朋友打个招呼聊聊吧！"
            if lang == "zh"
            else f"Hey everyone, I'm {clean_name}! Drop a message in chat and let's hang out."
        )
        subj_en = (
            f"the {'young man' if gender == 'male' else 'person'} shown in the reference portrait, "
            "preserving exact facial identity, hairstyle, expression, and outfit"
        )
        env_en = "the natural room or studio background shown in the reference portrait with consistent balanced lighting"
        hid = f"custom_{uuid.uuid4().hex[:8]}"
        ai = _infer_host_yaml_via_vlm(
            img_path=Path(img_abs),
            clean_name=clean_name,
            persona_raw=persona_raw,
            lang=lang,
            gender=gender,
        )
        inferred_by = "vlm_llm" if ai is not None else "fallback"
        ai_d = ai or {}
        eff_style = str(ai_d.get("style") or "live_action").strip().lower()
        if eff_style not in ("live_action", "3d_cg", "anime"):
            eff_style = "live_action"
        style_prefix_map = {"live_action": "Live-action", "3d_cg": "3D CG", "anime": "Anime"}
        eff_prefix = str(ai_d.get("style_prefix_en") or style_prefix_map[eff_style]).strip()
        eff_framing = str(ai_d.get("framing") or "medium_close_up").strip()
        if eff_framing not in ("medium_close_up", "close_up", "medium_shot"):
            eff_framing = "medium_close_up"
        eff_tod = str(ai_d.get("time_of_day") or "indoor_bright").strip()
        eff_aff_raw = ai_d.get("affect_baseline") if isinstance(ai_d.get("affect_baseline"), dict) else {}
        eff_aff = {}
        for ak, adev in (("valence", 0.72), ("arousal", 0.50), ("warmth", 0.75), ("playfulness", 0.60)):
            try:
                eff_aff[ak] = max(0.0, min(1.0, float(eff_aff_raw.get(ak, adev))))
            except (TypeError, ValueError):
                eff_aff[ak] = adev

        eff_env_en = str(ai_d.get("environment_en") or env_en).strip()
        eff_ret_env = str(
            ai_d.get("retention_env_en")
            or f"<Subject 2> ([Shot 1]): fully_preserved - {eff_prefix} rendering style and {eff_env_en} kept consistent."
        ).strip()
        if eff_ret_env.startswith("Subject 2 "):
            eff_ret_env = "<Subject 2> " + eff_ret_env[len("Subject 2 ") :]
        eff_qa_raw = ai_d.get("quick_actions")
        eff_qa: list[dict[str, Any]] = []
        if isinstance(eff_qa_raw, list):
            for q in eff_qa_raw[:3]:
                if isinstance(q, dict) and str(q.get("label") or "").strip():
                    eff_qa.append(
                        {
                            "label": str(q.get("label")).strip()[:24],
                            "type": "gift" if str(q.get("type") or "gift") == "gift" else "chat",
                            "gift_name": str(q.get("gift_name") or q.get("label")).strip()[:20],
                            "count": 1,
                            "note": str(q.get("note") or q.get("label")).strip()[:120],
                        }
                    )

        persona_block: dict[str, Any] = {
            "name": clean_name,
            "language": lang,
            "gender": gender,
            "role_summary": str(ai_d.get("role_summary") or role_summary).strip(),
            "background": str(ai_d.get("background") or persona_raw or role_summary).strip(),
            "traits": _clean_str_list(ai_d.get("traits"), raw_traits, limit=4),
            "opening_line": str(ai_d.get("opening_line") or opening_line).strip(),
            "affect_baseline": eff_aff,
        }
        if ai_d.get("topic_domains"):
            persona_block["topic_domains"] = _clean_str_list(ai_d.get("topic_domains"), [], limit=5)
        if ai_d.get("forbidden_tones"):
            persona_block["forbidden_tones"] = _clean_str_list(ai_d.get("forbidden_tones"), [], limit=4)

        visual_block: dict[str, Any] = {
            "ref_image_path": img_abs,
            "width": w,
            "height": h,
            "style": eff_style,
            "style_prefix_en": eff_prefix,
            "framing": eff_framing,
            "time_of_day": eff_tod,
            "subject_en": str(ai_d.get("subject_en") or subj_en).strip(),
            "environment_en": eff_env_en,
            "ambient_light_en": str(
                ai_d.get("ambient_light_en") or "natural balanced studio lighting matching the reference portrait"
            ).strip(),
            "retention_env_en": eff_ret_env,
        }
        sep = "、" if lang == "zh" else ", "
        if ai_d.get("visible_world"):
            vis_list = _clean_str_list(ai_d.get("visible_world"), [], limit=6)
            if vis_list:
                visual_block["visible_world"] = sep.join(vis_list)
        if ai_d.get("forbidden_world"):
            forb_list = _clean_str_list(ai_d.get("forbidden_world"), [], limit=6)
            if forb_list:
                visual_block["forbidden_world"] = sep.join(forb_list)
        if ai_d.get("motion_style_guidance"):
            visual_block["motion_envelope"] = {
                "allow_head_turn_deg": 32,
                "allow_hand_near_face": True,
                "style_guidance": str(ai_d["motion_style_guidance"]).strip(),
                "forbidden_patterns": [],
            }

        pui_block: dict[str, Any] = {
            "locale": lang,
            "scene_tag": str(ai_d.get("scene_tag") or ("自定义直播间" if lang == "zh" else "Custom Studio")).strip()[:16],
            "idle_chapter": str(ai_d.get("idle_chapter") or ("在线陪聊" if lang == "zh" else "Live Presence")).strip()[:16],
            "idle_feed_label": str(
                ai_d.get("idle_feed_label") or (f"({clean_name}在线待机)" if lang == "zh" else f"({clean_name} on standby)")
            ).strip()[:60],
            "afterglow_feed_label": str(
                ai_d.get("afterglow_feed_label") or (f"({clean_name}微笑等待弹幕)" if lang == "zh" else f"({clean_name} smiling in afterglow)")
            ).strip()[:60],
            "quiet_state_label": str(ai_d.get("quiet_state_label") or ("安静放空" if lang == "zh" else "Quiet")).strip()[:16],
            "idle_thought": str(ai_d.get("idle_thought") or "").strip()[:80],
            "input_placeholder": str(
                ai_d.get("input_placeholder") or (f"给 {clean_name} 发一条弹幕..." if lang == "zh" else f"Send a message to {clean_name}...")
            ).strip()[:80],
        }

        body: dict[str, Any] = {
            "schema_version": 2,
            "host_id": hid,
            "display_title": str(
                ai_d.get("display_title") or (f"{clean_name} · 快速上播" if lang == "zh" else f"{clean_name} · Quick Cast")
            ).strip(),
            "persona": persona_block,
            "visual": visual_block,
            "vocal": {
                "ref_audio_path": aud_abs,
                "timbre_en": str(
                    ai_d.get("timbre_en")
                    or ("a clear, magnetic, natural male voice" if gender == "male" else "a warm, clear, expressive natural female voice")
                ).strip(),
                "speech_s_per_unit": 0.175 if lang == "zh" else 0.26,
            },
            "presence_ui": pui_block,
        }
        if eff_qa:
            body["quick_actions"] = eff_qa
        try:
            pkg = reg.create_from_dict(body, overwrite=True)
        except (ValueError, TypeError, FileExistsError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)

        rep = reg.validate(pkg)
        action_taken = "saved"
        live_resp: dict[str, Any] = {}
        if req.go_live:
            if _probe_stream_socket(eff_run_dir):
                _append_jsonl(
                    eff_run_dir / "session_control.jsonl",
                    {
                        "action": "switch_session",
                        "ts": time.time(),
                        "host": pkg.host_id,
                        "width": w,
                        "height": h,
                        "ref_image": img_abs,
                        "ref_audio": aud_abs if Path(aud_abs).is_file() else None,
                    },
                )
                action_taken = "hot_switched"
            else:
                with live_state["lock"]:
                    try:
                        live_resp = _spawn_live_locked(host_id=pkg.host_id, width=w, height=h)
                        action_taken = "started_live"
                    except Exception as exc:
                        return JSONResponse(
                            {
                                "ok": False,
                                "host_id": pkg.host_id,
                                "error": f"角色已保存，但开播启动失败: {exc}",
                            },
                            status_code=500,
                        )
                status_cache.invalidate()
        return JSONResponse(
            {
                "ok": True,
                "host_id": pkg.host_id,
                "name": clean_name,
                "width": w,
                "height": h,
                "aspect": _aspect_label(w, h),
                "avatar_url": f"/api/v1/hosts/{pkg.host_id}/media/image",
                "audio_url": f"/api/v1/hosts/{pkg.host_id}/media/audio",
                "action_taken": action_taken,
                "inferred_by": inferred_by,
                "live": live_resp,
                "validation": rep.to_dict(),
            },
            status_code=201,
        )

    @app.post("/api/v1/hosts/validate")
    def validate_hosts(req: HostValidateReq | None = None):
        reg = get_default_registry()
        hid = req.host_id.strip() if (req is not None and isinstance(req.host_id, str) and req.host_id.strip()) else None
        reports = [reg.validate(hid)] if hid else reg.validate_all()
        all_valid = all(r.valid for r in reports)
        return JSONResponse(
            {
                "ok": True,
                "all_valid": all_valid,
                "total": len(reports),
                "reports": [r.to_dict() for r in reports],
            }
        )

    @app.get("/api/v1/hosts/{host_id}")
    def get_host_detail(host_id: str):
        reg = get_default_registry()
        try:
            pkg = reg.load(host_id)
        except FileNotFoundError:
            return JSONResponse({"ok": False, "error": f"host '{host_id}' not found"}, status_code=404)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        rep = reg.validate(pkg)
        return JSONResponse(
            {
                "ok": True,
                "host_id": pkg.host_id,
                "host": pkg.to_yaml_dict(),
                "validation": rep.to_dict(),
            }
        )

    @app.post("/api/v1/hosts")
    def create_host(body: dict[str, Any], overwrite: bool = False):
        reg = get_default_registry()
        try:
            pkg = reg.create_from_dict(body, overwrite=overwrite)
        except FileExistsError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        rep = reg.validate(pkg)
        return JSONResponse(
            {
                "ok": True,
                "host_id": pkg.host_id,
                "host": pkg.to_yaml_dict(),
                "validation": rep.to_dict(),
            },
            status_code=201,
        )

    @app.patch("/api/v1/hosts/{host_id}")
    def patch_host(host_id: str, req: HostPatchReq):
        reg = get_default_registry()
        try:
            pkg = reg.patch(host_id, req.patch, persist=req.persist)
        except FileNotFoundError:
            return JSONResponse({"ok": False, "error": f"host '{host_id}' not found"}, status_code=404)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        rep = reg.validate(pkg)
        return JSONResponse(
            {
                "ok": True,
                "host_id": pkg.host_id,
                "persisted": bool(req.persist),
                "host": pkg.to_yaml_dict(),
                "validation": rep.to_dict(),
            }
        )

    @app.post("/api/v1/hosts/{host_id}/clone")
    def clone_host(host_id: str, req: HostCloneReq):
        reg = get_default_registry()
        try:
            pkg = reg.clone(host_id, req.new_host_id, overrides=req.overrides, persist=True)
        except FileNotFoundError:
            return JSONResponse({"ok": False, "error": f"source host '{host_id}' not found"}, status_code=404)
        except FileExistsError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
        rep = reg.validate(pkg)
        return JSONResponse(
            {
                "ok": True,
                "host_id": pkg.host_id,
                "host": pkg.to_yaml_dict(),
                "validation": rep.to_dict(),
            },
            status_code=201,
        )

    @app.delete("/api/v1/hosts/{host_id}")
    def delete_host(host_id: str):
        ready_meta = _read_json_safe(eff_run_dir / "ready.json")
        if ready_meta.get("ready") and str(ready_meta.get("host_id") or "") == host_id:
            return JSONResponse(
                {"ok": False, "error": f"cannot delete active live host '{host_id}'"},
                status_code=409,
            )
        st_meta = _read_json_safe(eff_run_dir / "live_starting.json")
        st_pid = int(st_meta.get("pid") or 0) if st_meta else 0
        if st_pid > 1 and _is_pid_alive(st_pid) and str(st_meta.get("host_id") or "") == host_id:
            return JSONResponse(
                {"ok": False, "error": f"cannot delete host '{host_id}' while warming up"},
                status_code=409,
            )
        with live_state["lock"]:
            if live_state.get("proc") is not None and live_state.get("proc").poll() is None and str(live_state.get("host_id") or "") == host_id:
                return JSONResponse(
                    {"ok": False, "error": f"cannot delete active live host '{host_id}'"},
                    status_code=409,
                )
        reg = get_default_registry()
        deleted = reg.delete(host_id)
        if not deleted:
            return JSONResponse({"ok": False, "error": f"host '{host_id}' not found"}, status_code=404)
        return JSONResponse({"ok": True, "deleted": host_id})

    @app.post("/api/v1/session/persona")
    def reload_persona(req: PersonaPatchReq):
        patch = {k: v for k, v in req.model_dump().items() if v is not None and str(v).strip() != ""}
        if not patch:
            return JSONResponse({"ok": False, "error": "empty persona patch"}, status_code=400)
        patch["action"] = "reload_persona"
        patch["ts"] = time.time()
        _append_jsonl(eff_run_dir / "session_control.jsonl", patch)
        return {"ok": True, "queued": "reload_persona"}

    @app.get("/api/v1/session/governance")
    def get_governance():
        ready_meta = _read_json_safe(eff_run_dir / "ready.json")
        active = ready_meta.get("governance") or load_governance_policy().to_dict()
        return JSONResponse(
            {
                "ok": True,
                "active": active,
                "presets": list_governance_presets(),
            }
        )

    @app.post("/api/v1/session/governance")
    def update_governance(req: GovernanceUpdateReq):
        preset = req.preset.strip() if isinstance(req.preset, str) and req.preset.strip() else None
        patch = req.patch if isinstance(req.patch, dict) and req.patch else None
        if preset is None and patch is None:
            return JSONResponse({"ok": False, "error": "preset or patch is required"}, status_code=400)
        available = list_governance_presets()
        if preset is not None and preset not in available and not Path(preset).expanduser().is_file():
            return JSONResponse(
                {"ok": False, "error": f"unknown governance preset '{preset}'", "presets": available},
                status_code=400,
            )
        # Strict upfront validation (catches invalid regex, bad ranges, wrong bool/enum types before queueing)
        try:
            ready_meta = _read_json_safe(eff_run_dir / "ready.json")
            base_preset = preset or (ready_meta.get("governance") or {}).get("preset_id")
            validated = load_governance_policy(base_preset, runtime_patch=patch)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid governance patch: {exc}"}, status_code=422)
        cmd: dict[str, Any] = {
            "action": "set_governance",
            "preset": preset,
            "patch": patch,
            "ts": time.time(),
        }
        _append_jsonl(eff_run_dir / "session_control.jsonl", cmd)
        return {"ok": True, "queued": "set_governance", "preset": validated.preset_id, "active": validated.to_dict()}

    @app.get("/api/v1/agent/config")
    def get_agent_config():
        ready_meta = _read_json_safe(eff_run_dir / "ready.json")
        defaults = AgentHyperparams().to_dict()
        active = ready_meta.get("agent_hyperparams") or defaults
        return JSONResponse({"ok": True, "active": active, "defaults": defaults})

    @app.post("/api/v1/agent/config")
    def update_agent_config(req: AgentConfigPatchReq):
        if not isinstance(req.patch, dict) or not req.patch:
            return JSONResponse({"ok": False, "error": "non-empty patch is required"}, status_code=400)
        ready_meta = _read_json_safe(eff_run_dir / "ready.json")
        try:
            cur_hp = AgentHyperparams.from_dict(ready_meta.get("agent_hyperparams"))
            merged = cur_hp.merge_patch(req.patch)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "error": f"invalid agent hyperparams patch: {exc}"}, status_code=422)
        _append_jsonl(
            eff_run_dir / "session_control.jsonl",
            {"action": "set_agent_config", "patch": req.patch, "ts": time.time()},
        )
        return JSONResponse({"ok": True, "queued": "set_agent_config", "active": merged.to_dict()})

    @app.get("/api/v1/agent/trace")
    def get_agent_trace(limit: int = 50):
        lim = max(1, min(500, int(limit)))
        rows = _tail_jsonl(eff_run_dir / "agent_trace.jsonl", max_lines=lim)
        return JSONResponse({"ok": True, "count": len(rows), "traces": rows})

    @app.post("/api/v1/session/switch")
    def switch_session(req: SwitchSessionReq):
        if req.width and req.width % 32 != 0:
            return JSONResponse({"ok": False, "error": "width must be divisible by 32"}, status_code=400)
        if req.height and req.height % 32 != 0:
            return JSONResponse({"ok": False, "error": "height must be divisible by 32"}, status_code=400)
        cmd: dict[str, Any] = {
            "action": "switch_session",
            "ts": time.time(),
            "host": req.host,
            "width": req.width,
            "height": req.height,
            "ref_image": req.ref_image,
            "ref_audio": req.ref_audio,
            "ref2_image": req.ref2_image,
            "ref2_role": req.ref2_role,
            "ref2_desc": req.ref2_desc,
            "sparse_attn": req.sparse_attn,
            "persona_patch": req.persona_patch,
        }
        _append_jsonl(eff_run_dir / "session_control.jsonl", cmd)
        return {"ok": True, "queued": "switch_session"}

    def _ref2_preset_catalog() -> list[dict[str, Any]]:
        """Ref2 quick presets cleared: never mix unrelated host portrait faces into Ref2 upload area."""
        return []

    @app.get("/api/v1/session/ref2_preset_thumb/{preset_id}")
    def get_ref2_preset_thumb(preset_id: str):
        for item in _ref2_preset_catalog():
            if item["id"] == preset_id:
                return FileResponse(item["path"], headers={"Cache-Control": "public, max-age=300"})
        return JSONResponse({"ok": False, "error": "preset not found"}, status_code=404)

    @app.get("/api/v1/session/live_controls")
    def get_live_controls():
        ready_meta = _read_json_safe(eff_run_dir / "ready.json")
        live_on = bool(ready_meta.get("ready") and _probe_stream_socket(eff_run_dir))
        raw_cur = (
            ready_meta.get("live_controls")
            if live_on and isinstance(ready_meta.get("live_controls"), dict)
            else _read_json_safe(eff_run_dir / "live_controls_init.json")
        )
        active = LiveControlParams().merge_patch(raw_cur if isinstance(raw_cur, dict) else None).to_dict()
        return JSONResponse({"ok": True, "live_alive": live_on, "active": active, "ref2_presets": _ref2_preset_catalog()})

    @app.post("/api/v1/session/live_controls")
    def update_live_controls(req: LiveControlsReq):
        patch = req.model_dump(exclude_none=True)
        if not patch:
            return JSONResponse({"ok": False, "error": "empty live controls patch"}, status_code=400)
        # Validate ref2_path if explicitly provided
        ref2_p = patch.get("ref2_path")
        if ref2_p and not patch.get("clear_ref2") and not patch.get("reset_all"):
            if not Path(str(ref2_p)).expanduser().is_file():
                return JSONResponse({"ok": False, "error": f"参考图 2 文件不存在: {ref2_p}"}, status_code=400)

        ready_meta = _read_json_safe(eff_run_dir / "ready.json")
        live_on = bool(ready_meta.get("ready") and _probe_stream_socket(eff_run_dir))
        base_raw = (
            ready_meta.get("live_controls")
            if live_on and isinstance(ready_meta.get("live_controls"), dict)
            else _read_json_safe(eff_run_dir / "live_controls_init.json")
        )
        cur = LiveControlParams().merge_patch(base_raw if isinstance(base_raw, dict) else None)
        merged = cur.merge_patch(patch)
        merged_dict = merged.to_dict()

        # Persist to live_controls_init.json atomically so pre-live edits carry seamlessly into next live start!
        init_path = eff_run_dir / "live_controls_init.json"
        atomic_write_json(init_path, merged_dict)

        if live_on:
            _append_jsonl(
                eff_run_dir / "session_control.jsonl",
                {"action": "set_live_controls", "patch": patch, "ts": time.time()},
            )
        status_cache.invalidate()
        return JSONResponse(
            {
                "ok": True,
                "live_applied": live_on,
                "queued": "set_live_controls" if live_on else "saved_for_next_live",
                "active": merged_dict,
            }
        )

    @app.post("/api/v1/session/ref2_upload")
    async def upload_ref2_asset(file: UploadFile = File(...)):
        """Upload & auto-pad Reference Image 2 to uniform 384x512 (zero crop, guaranteed canvas_hit=1.0 hot-swap!)."""
        orig = _SAFE_NAME_RE.sub("_", Path(file.filename or "ref2.jpg").name)
        suffix = Path(orig).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            return JSONResponse({"ok": False, "error": f"不支持的图片格式 {suffix}"}, status_code=400)
        content = await read_upload_capped(file, max_bytes=25 * 1024 * 1024)
        if content is None:
            return JSONResponse({"ok": False, "error": "图片过大（上限 25MB）"}, status_code=413)
        raw_dst = uploads_dir / f"ref2_raw_{uuid.uuid4().hex[:8]}_{orig}"
        raw_dst.write_bytes(content)
        out_path = raw_dst
        out_w, out_h = 0, 0
        try:
            from PIL import Image, ImageOps

            with Image.open(raw_dst) as raw_im:
                im = ImageOps.exif_transpose(raw_im).convert("RGB")
                padded = ImageOps.pad(im, (384, 512), method=Image.Resampling.LANCZOS, color=(20, 20, 24))
                norm_dst = uploads_dir / f"ref2_{uuid.uuid4().hex[:8]}_384x512.jpg"
                padded.save(norm_dst, format="JPEG", quality=94, subsampling=0)
                out_path = norm_dst
                out_w, out_h = 384, 512
            raw_dst.unlink(missing_ok=True)
        except Exception as exc:
            raw_dst.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error": f"图片解码失败: {exc}"}, status_code=400)
        return {
            "ok": True,
            "kind": "ref2",
            "path": str(out_path.resolve()),
            "filename": out_path.name,
            "url": f"/api/v1/session/uploads/{out_path.name}",
            "width": out_w,
            "height": out_h,
        }

    @app.post("/api/v1/session/upload")
    async def upload_asset(kind: str = "image", file: UploadFile = File(...)):
        if kind not in ("image", "audio"):
            return JSONResponse({"ok": False, "error": "kind must be 'image' or 'audio'"}, status_code=400)
        orig = _SAFE_NAME_RE.sub("_", Path(file.filename or f"upload.{kind}").name)
        suffix = Path(orig).suffix.lower()
        allowed = {".png", ".jpg", ".jpeg", ".webp"} if kind == "image" else {".wav", ".mp3", ".flac", ".m4a"}
        if suffix not in allowed:
            return JSONResponse({"ok": False, "error": f"unsupported file extension {suffix}"}, status_code=400)
        dst = uploads_dir / f"{kind}_{uuid.uuid4().hex[:8]}_{orig}"
        content = await read_upload_capped(file, max_bytes=25 * 1024 * 1024)
        if content is None:
            return JSONResponse({"ok": False, "error": "file too large (max 25MB)"}, status_code=413)
        dst.write_bytes(content)
        return {
            "ok": True,
            "kind": kind,
            "path": str(dst.resolve()),
            "filename": dst.name,
            "url": f"/api/v1/session/uploads/{dst.name}",
            "bytes": len(content),
        }

    @app.get("/api/v1/session/uploads/{filename}")
    def serve_session_upload(filename: str):
        safe = _SAFE_NAME_RE.sub("", filename)
        if not safe or safe != filename:
            return JSONResponse({"ok": False, "error": "invalid filename"}, status_code=400)
        uploads_root = uploads_dir.resolve()
        target = (uploads_root / safe).resolve()
        if not target.is_relative_to(uploads_root) or target == uploads_root or not target.is_file():
            return JSONResponse({"ok": False, "error": "upload not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "public, max-age=300"})

    # -- Video Egress Control API -------------------------------------------

    @app.get("/api/v1/egress")
    def get_egress(request: Request):
        base = str(request.base_url).rstrip("/")
        eg = _read_json_safe(eff_run_dir / "egress_status.json")
        eff_cfg = _read_json_safe(eff_run_dir / "effective_config.json")
        hls_on = bool((eff_cfg.get("egress") or {}).get("hls_enabled", False))
        return JSONResponse(
            {
                "ok": True,
                "status": eg,
                "hls_enabled": hls_on,
                "endpoints": {
                    "fmp4_url": f"{base}/api/v1/stream.mp4",
                    "hls_url": f"{base}/hls/live.m3u8" if hls_on else "",
                    "obs_media_source": f"{base}/api/v1/stream.mp4",
                },
            }
        )

    @app.post("/api/v1/egress/sinks")
    def add_egress_sink(req: AddSinkReq):
        proto = req.protocol.strip().lower()
        url = req.url.strip()
        if proto not in ("rtmp", "rtmps", "srt", "hls"):
            return JSONResponse({"ok": False, "error": f"unsupported protocol {proto}"}, status_code=400)
        if proto in ("rtmp", "rtmps") and not (url.startswith("rtmp://") or url.startswith("rtmps://")):
            return JSONResponse({"ok": False, "error": "RTMP target must start with rtmp:// or rtmps://"}, status_code=400)
        if proto == "srt" and not url.startswith("srt://"):
            return JSONResponse({"ok": False, "error": "SRT target must start with srt://"}, status_code=400)
        sid = (req.sink_id or f"{proto}_{uuid.uuid4().hex[:6]}").strip()
        _append_jsonl(
            eff_run_dir / "egress_control.jsonl",
            {"action": "add_sink", "protocol": proto, "target": url, "sink_id": sid, "ts": time.time()},
        )
        return {"ok": True, "sink_id": sid, "protocol": proto, "target": redact_url(url)}

    @app.delete("/api/v1/egress/sinks/{sink_id}")
    def remove_egress_sink(sink_id: str):
        _append_jsonl(
            eff_run_dir / "egress_control.jsonl",
            {"action": "remove_sink", "sink_id": sink_id, "ts": time.time()},
        )
        return {"ok": True, "sink_id": sink_id}

    @app.post("/api/v1/egress/record")
    def toggle_recording(req: RecordReq):
        act = req.action.strip().lower()
        if act not in ("start", "stop"):
            return JSONResponse({"ok": False, "error": "action must be 'start' or 'stop'"}, status_code=400)
        _append_jsonl(
            eff_run_dir / "egress_control.jsonl",
            {
                "action": "start_record" if act == "start" else "stop_record",
                "filename": req.filename,
                "ts": time.time(),
            },
        )
        return {"ok": True, "action": act}

    @app.get("/api/v1/config")
    def get_config():
        return JSONResponse(_sanitize_config(_read_json_safe(eff_run_dir / "effective_config.json")))

    return app


def run_web_server(
    *,
    engine: str = "h3",
    gpus: int | None = None,
    host: str = "0.0.0.0",
    port: int = 8000,
    run_dir: Path | str | None = None,
    cinema_root: Path | str | None = None,
    realita_root: Path | str | None = None,
    model_server_url: str | None = None,
) -> None:
    import uvicorn

    app = build_app(
        run_dir=run_dir,
        cinema_root=cinema_root,
        realita_root=realita_root,
        model_server_url=model_server_url,
        default_engine=engine,
        default_gpus=gpus,
    )
    uvicorn.run(app, host=host, port=int(port), log_level="warning")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RH-H3 Infinite Unified Bilingual Demo Web Studio")
    ap.add_argument("--engine", default="h3", choices=["h3", "realita"])
    ap.add_argument("--gpus", type=int, default=None, choices=[1, 4, 8])
    ap.add_argument("--run-dir", "--run_dir", dest="run_dir", type=Path, default=None)
    ap.add_argument("--model-server-url", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    run_web_server(
        engine=args.engine,
        gpus=args.gpus,
        host=args.host,
        port=args.port,
        run_dir=args.run_dir,
        model_server_url=args.model_server_url,
    )


if __name__ == "__main__":
    main()
