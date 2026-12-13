"""Cinema Long-Video Studio API Router (`rh_infinite/demo_web/cinema_api.py`).

Supports RH-H3 Infinite One-Prompt `9+3` Cinema (`MasterDirector v4.1`) with BOTH:
  - `--backend 1gpu` (`2+2` / `3+3` / `4+4` Seam-Zero Two-Pass + LBH-2D Upscaler)
  - `--backend serve` (Persistent 8/4-GPU Model Server with Cooperative Lease)

Endpoints:
  - `GET  /api/v1/model_server/status`                : Persistent Model Server health, engine, topology & Lease monitor
  - `GET  /api/v1/cinema/projects`                    : List Cinema film projects
  - `POST /api/v1/cinema/upload`                      : Upload 9+3 user refs (image/video/audio)
  - `POST /api/v1/cinema/plan`                        : One-Prompt Showrunner + Per-Window (Prompt + 9+3 Refs) Storyboard
  - `GET  /api/v1/cinema/projects/{pid}`              : Full storyboard, AssetRegistry, shots & status
  - `PUT  /api/v1/cinema/projects/{pid}/windows/{wid}`: Edit window Prompt, duration, transition, or 9+3 Refs
  - `POST /api/v1/cinema/projects/{pid}/render`       : Async render (`1gpu` tier `2+2/3+3/4+4` or `serve`) + mastering
  - `GET  /api/v1/cinema/projects/{pid}/events`       : SSE live per-shot render progress & preview URLs
  - `POST /api/v1/cinema/projects/{pid}/windows/{wid}/reroll` : Single-shot reroll + lossless re-assembly
  - `GET  /api/v1/cinema/projects/{pid}/media/{path}` : Serve shot MP4s, thumbnails, anchors & final master MP4
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rh_infinite.serve.client import H3ModelServerError, H3ServerClient
from rh_infinite.serve.protocol import DEFAULT_MODEL_SERVER_HOST, DEFAULT_MODEL_SERVER_PORT

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


class CinemaPlanReq(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=4000)
    aspect_bucket: str = "768p_16x9"
    target_duration_s: float = Field(default=30.0, ge=5.0, le=300.0)
    lang: str | None = None
    style_skill: str | None = None
    user_assets: list[dict[str, Any]] = Field(default_factory=list)
    enable_best_of_2: bool = True
    enable_vlm_guard: bool = True
    steps: int = 4
    quality_tier: Literal["2+2", "3+3", "4+4"] = "3+3"
    backend: Literal["1gpu", "serve"] = "1gpu"


class WindowPatchReq(BaseModel):
    visual_beat: str | None = None
    camera_motion: str | None = None
    lighting_style: str | None = None
    soundscape: str | None = None
    music: str | None = None
    latent_frames: int | None = None
    transition_in: str | None = None
    audio_mode: str | None = None
    custom_prompt_override: str | None = None
    dialogue_turns: list[dict[str, Any]] | None = None
    refs: dict[str, Any] | None = None


class RerollReq(BaseModel):
    seed: int | None = None


class RenderReq(BaseModel):
    bgm_path: str | None = None
    release_handles_on_finish: bool = False
    backend: Literal["1gpu", "serve"] = "1gpu"
    tier: Literal["2+2", "3+3", "4+4"] = "3+3"
    enable_vlm_guard: bool | None = None


class _ProjectJobState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running: bool = False
        self.stage: str = "idle"
        self.error: str = ""
        self.events: list[dict[str, Any]] = []
        self.updated_at: float = time.time()

    def push(self, ev: dict[str, Any]) -> None:
        with self.lock:
            ev = {**ev, "ts": time.time()}
            self.events.append(ev)
            if len(self.events) > 200:
                self.events = self.events[-200:]
            if ev.get("type") == "status":
                self.stage = str(ev.get("stage") or self.stage)
            elif ev.get("type") == "window_start":
                self.stage = f"rendering_w{ev.get('window_id', 0)}"
            elif ev.get("type") == "complete":
                self.stage = "complete"
            self.updated_at = time.time()


def _decorate_plan_urls(pid: str, plan_dict: dict[str, Any], proj_dir: Path) -> dict[str, Any]:
    out = dict(plan_dict)
    out["project_id"] = pid
    base = f"/api/v1/cinema/projects/{pid}/media"

    def _rel_url(abs_or_rel: str) -> str:
        if not abs_or_rel:
            return ""
        p = Path(abs_or_rel)
        try:
            rel = p.resolve().relative_to(proj_dir.resolve())
            return f"{base}/{rel.as_posix()}"
        except Exception:
            return ""

    out["final_mp4_url"] = _rel_url(str(out.get("final_mp4") or ""))
    assets = out.get("registry", {}).get("assets", {})
    for a in assets.values():
        a["media_url"] = _rel_url(str(a.get("path") or ""))
    for w in out.get("windows", []):
        w["preview_mp4_url"] = _rel_url(str(w.get("output_mp4") or ""))
        w["thumbnail_url"] = _rel_url(str(w.get("thumbnail_png") or ""))
    return out


def build_cinema_router(
    cinema_root: Path,
    *,
    model_server_url: str | None = None,
) -> APIRouter:
    cinema_root = Path(cinema_root)
    cinema_root.mkdir(parents=True, exist_ok=True)
    uploads_dir = cinema_root / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ms_url = (
        model_server_url
        or os.environ.get("H3_SERVER_URL", "").strip()
        or f"http://{DEFAULT_MODEL_SERVER_HOST}:{DEFAULT_MODEL_SERVER_PORT}"
    )

    router = APIRouter()
    jobs: dict[str, _ProjectJobState] = {}
    jobs_lock = threading.Lock()

    def _get_job(pid: str) -> _ProjectJobState:
        with jobs_lock:
            j = jobs.get(pid)
            if j is None:
                j = _ProjectJobState()
                jobs[pid] = j
            return j

    def _proj_dir(pid: str) -> Path:
        safe = _SAFE_RE.sub("", pid)
        if not safe or safe != pid:
            raise ValueError(f"Invalid project_id={pid!r}")
        return cinema_root / safe

    @router.get("/api/v1/model_server/status")
    def model_server_status():
        client = H3ServerClient(base_url=ms_url)
        try:
            h = client.health(timeout_s=2.0)
            return JSONResponse({"ok": True, "reachable": True, "url": ms_url, **h})
        except H3ModelServerError as exc:
            return JSONResponse({"ok": False, "reachable": False, "url": ms_url, "error": str(exc)})

    @router.get("/api/v1/cinema/projects")
    def list_projects():
        items: list[dict[str, Any]] = []
        for d in sorted(cinema_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            sb = d / "storyboard.json"
            if not sb.is_file():
                continue
            try:
                raw = json.loads(sb.read_text(encoding="utf-8"))
                spec = raw.get("spec") or {}
                wins = raw.get("windows") or []
                done_n = sum(1 for w in wins if w.get("status") == "done")
                j = _get_job(d.name)
                dec = _decorate_plan_urls(d.name, raw, d)
                items.append(
                    {
                        "project_id": d.name,
                        "title": spec.get("title") or d.name,
                        "prompt": spec.get("prompt") or "",
                        "genre": spec.get("genre") or "",
                        "style_skill": spec.get("style_skill") or "",
                        "quality_tier": spec.get("quality_tier") or "3+3",
                        "width": spec.get("width", 1344),
                        "height": spec.get("height", 768),
                        "total_windows": len(wins),
                        "done_windows": done_n,
                        "estimated_duration_s": raw.get("total_estimated_duration_s", 0.0),
                        "running": j.running,
                        "stage": j.stage,
                        "final_mp4_url": dec.get("final_mp4_url", ""),
                        "updated_at": d.stat().st_mtime,
                    }
                )
            except Exception:
                continue
        return JSONResponse({"ok": True, "projects": items})

    @router.post("/api/v1/cinema/upload")
    async def upload_cinema_ref(kind: str = "image", file: UploadFile = File(...)):
        if kind not in ("image", "video", "audio"):
            return JSONResponse({"ok": False, "error": "kind must be image, video, or audio"}, status_code=400)
        orig = _SAFE_RE.sub("_", Path(file.filename or f"ref.{kind}").name)
        suf = Path(orig).suffix.lower()
        allowed = {
            "image": {".png", ".jpg", ".jpeg", ".webp"},
            "video": {".mp4", ".mov", ".mkv", ".webm"},
            "audio": {".wav", ".mp3", ".flac", ".m4a"},
        }[kind]
        if suf not in allowed:
            return JSONResponse({"ok": False, "error": f"unsupported extension {suf} for {kind}"}, status_code=400)
        data = await file.read()
        if len(data) > 64 * 1024 * 1024:
            return JSONResponse({"ok": False, "error": "file too large (max 64MB)"}, status_code=413)
        dst = uploads_dir / f"{kind}_{uuid.uuid4().hex[:8]}_{orig}"
        dst.write_bytes(data)
        return JSONResponse(
            {"ok": True, "kind": kind, "path": str(dst.resolve()), "filename": dst.name, "bytes": len(data)}
        )

    @router.post("/api/v1/cinema/plan")
    def create_cinema_plan(req: CinemaPlanReq):
        try:
            from rh_infinite.h3_infinite.cinema.director import CinemaDirector, CinemaLLMClient

            director = CinemaDirector(llm=CinemaLLMClient())
            plan = director.plan_project(
                req.prompt,
                aspect_bucket=req.aspect_bucket,
                target_duration_s=req.target_duration_s,
                lang=req.lang,
                style_skill=req.style_skill,
                user_assets=req.user_assets,
                enable_best_of_2=req.enable_best_of_2,
                enable_vlm_guard=req.enable_vlm_guard,
                steps=req.steps,
            )
            if hasattr(plan.spec, "quality_tier"):
                plan.spec.quality_tier = req.quality_tier
            pdir = _proj_dir(plan.spec.project_id)
            pdir.mkdir(parents=True, exist_ok=True)
            plan.save(pdir / "storyboard.json")
            return JSONResponse(
                {"ok": True, "storyboard": _decorate_plan_urls(plan.spec.project_id, plan.to_dict(), pdir)}
            )
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

    @router.get("/api/v1/cinema/projects/{pid}")
    def get_project(pid: str):
        try:
            pdir = _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        sb = pdir / "storyboard.json"
        if not sb.is_file():
            return JSONResponse({"ok": False, "error": "project not found"}, status_code=404)
        from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

        plan = StoryboardPlan.load(sb)
        j = _get_job(pid)
        return JSONResponse(
            {
                "ok": True,
                "running": j.running,
                "stage": j.stage,
                "error": j.error,
                "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir),
            }
        )

    @router.put("/api/v1/cinema/projects/{pid}/windows/{wid}")
    def update_window(pid: str, wid: int, req: WindowPatchReq):
        try:
            pdir = _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        sb = pdir / "storyboard.json"
        if not sb.is_file():
            return JSONResponse({"ok": False, "error": "project not found"}, status_code=404)

        from rh_infinite.h3_infinite.cinema.compiler import compile_window_prompt_and_refs
        from rh_infinite.h3_infinite.cinema.schema import DialogueTurn, StoryboardPlan, WindowRefManifest

        plan = StoryboardPlan.load(sb)
        idx = next((i for i, w in enumerate(plan.windows) if w.window_id == int(wid)), -1)
        if idx < 0:
            return JSONResponse({"ok": False, "error": f"window {wid} not found"}, status_code=404)
        win = plan.windows[idx]

        if req.visual_beat is not None:
            win.visual_beat = req.visual_beat
        if req.camera_motion is not None:
            win.camera_motion = req.camera_motion
        if req.lighting_style is not None:
            win.lighting_style = req.lighting_style
        if req.soundscape is not None:
            win.soundscape = req.soundscape
        if req.music is not None:
            win.music = req.music
        if req.latent_frames is not None:
            win.latent_frames = int(req.latent_frames)
        if req.transition_in in ("CUT", "CONTINUE"):
            win.transition_in = req.transition_in  # type: ignore[assignment]
        if req.audio_mode in ("on_screen_speech", "off_screen_voiceover", "silent_or_foley", "bgm_vocals_only"):
            win.audio_mode = req.audio_mode  # type: ignore[assignment]
        if req.custom_prompt_override is not None:
            win.custom_prompt_override = req.custom_prompt_override
        if req.dialogue_turns is not None:
            win.dialogue_turns = [DialogueTurn.from_dict(x) for x in req.dialogue_turns]
        if req.refs is not None:
            win.refs = WindowRefManifest.from_dict(req.refs)
            win.refs.enforce_9plus3_limits()

        nxt = plan.windows[idx + 1].transition_in if (idx + 1) < len(plan.windows) else "CUT"
        cw = compile_window_prompt_and_refs(win, registry=plan.registry, spec=plan.spec, next_window_transition=nxt)
        if not cw.is_valid:
            return JSONResponse({"ok": False, "errors": cw.errors, "warnings": cw.warnings}, status_code=400)
        win.compiled_prompt = cw.prompt
        plan.save(sb)
        return JSONResponse(
            {
                "ok": True,
                "warnings": cw.warnings,
                "window": win.to_dict(),
                "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir),
            }
        )

    @router.post("/api/v1/cinema/projects/{pid}/render")
    def start_render(pid: str, req: RenderReq | None = None):
        try:
            pdir = _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        sb = pdir / "storyboard.json"
        if not sb.is_file():
            return JSONResponse({"ok": False, "error": "project not found"}, status_code=404)

        job = _get_job(pid)
        with job.lock:
            if job.running:
                return JSONResponse({"ok": False, "error": "render already running"}, status_code=409)
            job.running = True
            job.error = ""
            job.stage = "starting"
            job.events.clear()

        eff_req = req or RenderReq()

        def _worker() -> None:
            try:
                from rh_infinite.h3_infinite.cinema.director import CinemaLLMClient
                from rh_infinite.h3_infinite.cinema.runner import CinemaRunner
                from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

                plan = StoryboardPlan.load(sb)
                llm = None
                if eff_req.enable_vlm_guard is not False:
                    try:
                        llm = CinemaLLMClient()
                    except Exception:
                        llm = None
                runner = CinemaRunner(
                    backend=eff_req.backend,
                    tier=eff_req.tier,
                    model_server_url=ms_url,
                    llm_client=llm,
                    enable_vlm_guard=eff_req.enable_vlm_guard,
                )
                bgm_p = Path(eff_req.bgm_path) if eff_req.bgm_path else None
                runner.render_project(
                    plan,
                    pdir,
                    on_event=job.push,
                    bgm_path=bgm_p,
                    release_handles_on_finish=bool(eff_req.release_handles_on_finish),
                )
            except Exception as exc:
                job.error = str(exc)
                job.push({"type": "error", "error": str(exc)})
            finally:
                with job.lock:
                    job.running = False

        threading.Thread(target=_worker, daemon=True, name=f"cinema-render-{pid}").start()
        return JSONResponse(
            {"ok": True, "project_id": pid, "started": True, "backend": eff_req.backend, "tier": eff_req.tier}
        )

    @router.get("/api/v1/cinema/projects/{pid}/events")
    async def cinema_sse(pid: str, request: Request):
        job = _get_job(pid)

        async def _gen():
            cursor = 0
            hb = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                with job.lock:
                    batch = job.events[cursor:]
                    cursor = len(job.events)
                    running = job.running
                    stage = job.stage
                for ev in batch:
                    yield f"event: cinema\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    hb = time.monotonic()
                if (time.monotonic() - hb) >= 2.0:
                    hb = time.monotonic()
                    yield f"event: ping\ndata: {json.dumps({'running': running, 'stage': stage})}\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @router.post("/api/v1/cinema/projects/{pid}/windows/{wid}/reroll")
    def reroll_window(pid: str, wid: int, req: RerollReq | None = None):
        try:
            pdir = _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        sb = pdir / "storyboard.json"
        if not sb.is_file():
            return JSONResponse({"ok": False, "error": "project not found"}, status_code=404)
        job = _get_job(pid)
        if job.running:
            return JSONResponse({"ok": False, "error": "full render currently running"}, status_code=409)
        try:
            from rh_infinite.h3_infinite.cinema.director import CinemaLLMClient
            from rh_infinite.h3_infinite.cinema.runner import CinemaRunner
            from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

            plan = StoryboardPlan.load(sb)
            llm = None
            try:
                llm = CinemaLLMClient()
            except Exception:
                llm = None
            runner = CinemaRunner(backend="serve", model_server_url=ms_url, llm_client=llm)
            res = runner.reroll_single_window(
                plan,
                pdir,
                window_id=wid,
                new_seed=req.seed if req else None,
            )
            return JSONResponse({**res, "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir)})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)

    @router.get("/api/v1/cinema/projects/{pid}/media/{rel_path:path}")
    def serve_media(pid: str, rel_path: str):
        try:
            pdir = _proj_dir(pid).resolve()
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        target = (pdir / rel_path).resolve()
        if not str(target).startswith(str(pdir)) or not target.is_file():
            return JSONResponse({"ok": False, "error": "media not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "no-store"})

    return router
