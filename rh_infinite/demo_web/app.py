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
import re
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rh_infinite.agent.grounding import list_hosts_metadata
from rh_infinite.common.config import BUCKET_SPECS, list_profiles, redact_url
from rh_infinite.common.egress.fmp4_hub import resolve_hub_sock_path, stream_fmp4_from_hub
from rh_infinite.common.kernel_loader import resolve_output_dir

from .cinema_api import build_cinema_router
from .models import (
    AddSinkReq,
    EngineSelectReq,
    ModeReq,
    PersonaPatchReq,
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
        "name_zh": "商汤 Realita SM120",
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


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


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


def _build_status_payload(
    run_dir: Path,
    *,
    engine_state: dict[str, Any],
    max_recent: int = 35,
) -> dict[str, Any]:
    ready_meta = _read_json_safe(run_dir / "ready.json")
    ready = bool(ready_meta.get("ready"))

    log_p = run_dir / "live_log.jsonl"
    recent: list[dict[str, Any]] = []
    if log_p.is_file():
        try:
            lines = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-max_recent:]
            for ln in lines:
                try:
                    recent.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass
        except OSError:
            pass

    latest = recent[-1] if recent else None
    egress = _read_json_safe(run_dir / "egress_status.json")
    eff_cfg = _read_json_safe(run_dir / "effective_config.json")

    active_engine = str(ready_meta.get("engine") or engine_state["engine"])
    active_gpus = int(ready_meta.get("gpus") or engine_state["gpus"])
    lang = str(ready_meta.get("language") or "en")
    presence_ui = ready_meta.get("presence_ui") or {}
    return {
        "ok": True,
        "ready": ready,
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
        "display_title": ready_meta.get("display_title", "RH-H3 Infinite Studio"),
        "language": lang,
        "gender": ready_meta.get("gender", ""),
        "style": ready_meta.get("style", ""),
        "role_summary": ready_meta.get("role_summary", ""),
        "background": ready_meta.get("background", ""),
        "presence_ui": presence_ui,
        "broadcast_mode": ready_meta.get("broadcast_mode", "passive"),
        "transport": ready_meta.get("transport", "fmp4"),
        "window_s": float(ready_meta.get("window_s", 4.25)),
        "sparse_attn": ready_meta.get("sparse_attn", {}),
        "quick_actions": ready_meta.get("quick_actions", []),
        "elapsed_s": float(latest["t_stream_s"]) if latest and "t_stream_s" in latest else 0.0,
        "latest": latest,
        "recent": recent,
        "egress": egress,
        "config": eff_cfg,
    }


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

    app = FastAPI(title="RH-H3 Infinite — Dual-Engine Demo Web Studio", version="1.0.0")
    app.mount("/static", NoCacheStatic(directory=str(STATIC_DIR)), name="static")
    app.mount("/hls", NoCacheStatic(directory=str(hls_dir)), name="hls")
    app.include_router(build_cinema_router(eff_cinema_root, model_server_url=model_server_url))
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

    # -- Status & SSE Telemetry ---------------------------------------------

    @app.get("/api/status")
    def status_legacy():
        return JSONResponse(_build_status_payload(eff_run_dir, engine_state=engine_state))

    @app.get("/api/v1/status")
    def status_v1():
        return JSONResponse(_build_status_payload(eff_run_dir, engine_state=engine_state))

    @app.get("/api/v1/events")
    async def sse_events(request: Request):
        async def _gen():
            last_sig = ""
            heartbeat_at = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                payload = _build_status_payload(eff_run_dir, engine_state=engine_state)
                latest_w = payload["latest"]["window"] if payload["latest"] else -1
                eg_hub = payload.get("egress", {}).get("hub", {})
                sig = json.dumps(
                    {
                        "eng": payload["engine"],
                        "gpus": payload["gpus"],
                        "ready": payload["ready"],
                        "sv": payload["session_version"],
                        "ep": payload["stream_epoch"],
                        "w": latest_w,
                        "mode": payload["latest"].get("broadcast_mode")
                        if payload["latest"]
                        else payload["broadcast_mode"],
                        "eg": payload.get("egress", {}).get("sinks", []),
                        "rec": payload.get("egress", {}).get("recording", {}),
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
        payload: dict[str, Any] = {
            "ts": time.time(),
            "type": req.type,
            "text": req.text,
            "nickname": req.nickname,
            "user_id": req.user_id,
            "gift_name": req.gift_name,
            "count": req.count,
            "note": req.note,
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

    # -- Zero-Recompile Dynamic Host / Persona / Image / Resolution Switching -

    @app.get("/api/v1/hosts")
    def list_available_hosts():
        presets = [
            {"id": "768p_9x16", "label": "9:16 True 768p (768×1344)", "width": 768, "height": 1344, "sparse_hint": "on"},
            {"id": "640p_9x16", "label": "9:16 Fast 640p (640×1152)", "width": 640, "height": 1152, "sparse_hint": "off"},
            {"id": "544p_9x16", "label": "9:16 Realita Fast (544×960)", "width": 544, "height": 960, "sparse_hint": "off"},
            {"id": "768p_16x9", "label": "16:9 True 768p (1344×768)", "width": 1344, "height": 768, "sparse_hint": "on"},
            {"id": "768p_3x4", "label": "3:4 Portrait (768×1024)", "width": 768, "height": 1024, "sparse_hint": "auto"},
            {"id": "768p_1x1", "label": "1:1 Square (768×768)", "width": 768, "height": 768, "sparse_hint": "off"},
        ]
        return JSONResponse(
            {
                "ok": True,
                "hosts": list_hosts_metadata(),
                "profiles": list_profiles(),
                "resolutions": presets,
                "buckets": BUCKET_SPECS,
            }
        )

    @app.post("/api/v1/session/persona")
    def reload_persona(req: PersonaPatchReq):
        patch = {k: v for k, v in req.model_dump().items() if v is not None and str(v).strip() != ""}
        if not patch:
            return JSONResponse({"ok": False, "error": "empty persona patch"}, status_code=400)
        patch["action"] = "reload_persona"
        patch["ts"] = time.time()
        _append_jsonl(eff_run_dir / "session_control.jsonl", patch)
        return {"ok": True, "queued": "reload_persona"}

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
            "sparse_attn": req.sparse_attn,
            "persona_patch": req.persona_patch,
        }
        _append_jsonl(eff_run_dir / "session_control.jsonl", cmd)
        return {"ok": True, "queued": "switch_session"}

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
        content = await file.read()
        if len(content) > 25 * 1024 * 1024:
            return JSONResponse({"ok": False, "error": "file too large (max 25MB)"}, status_code=413)
        dst.write_bytes(content)
        return {"ok": True, "kind": kind, "path": str(dst.resolve()), "filename": dst.name, "bytes": len(content)}

    # -- Video Egress Control API -------------------------------------------

    @app.get("/api/v1/egress")
    def get_egress(request: Request):
        base = str(request.base_url).rstrip("/")
        eg = _read_json_safe(eff_run_dir / "egress_status.json")
        return JSONResponse(
            {
                "ok": True,
                "status": eg,
                "endpoints": {
                    "fmp4_url": f"{base}/api/v1/stream.mp4",
                    "hls_url": f"{base}/hls/live.m3u8",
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
        return JSONResponse(_read_json_safe(eff_run_dir / "effective_config.json"))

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
