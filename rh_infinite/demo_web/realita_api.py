"""SenseNova-Realita Single-GPU Output API Router (`rh_infinite/demo_web/realita_api.py`).

Powers the SenseNova-Realita Single-GPU `5s–60s` (`544p / 768p`, `Ref2VA / RefA2V / RefA2VA`)
workspace inside the unified Bilingual Demo Web Studio:
  - `GET  /api/v1/realita/presets`                  : Verified resolutions, durations, task modes & defaults
  - `GET  /api/v1/realita/jobs`                     : List recent/active Realita single-GPU render jobs
  - `POST /api/v1/realita/upload`                   : Upload reference images (1-6) or voice/drive audio
  - `POST /api/v1/realita/generate`                 : Launch async `RealitaSingleGPURunner` render job
  - `GET  /api/v1/realita/jobs/{job_id}`            : Poll job status, timing metrics & rendered MP4 URL
  - `GET  /api/v1/realita/jobs/{job_id}/events`     : SSE progress stream
  - `GET  /api/v1/realita/jobs/{job_id}/media/{fn}` : Serve rendered MP4 / WAV artifacts
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .shared import (
    MAX_CACHED_JOBS,
    MonotonicEventRing,
    atomic_write_json,
    read_json_safe,
    read_upload_capped,
    resolve_child_path,
    validate_safe_id,
)

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

REALITA_RESOLUTION_PRESETS: list[dict[str, Any]] = [
    {"id": "544p_9x16", "label": "544×960 (9:16 Fast 1-GPU)", "width": 544, "height": 960},
    {"id": "768p_9x16", "label": "768×1344 (9:16 True 768p)", "width": 768, "height": 1344},
    {"id": "768p_3x4", "label": "768×1024 (3:4 Portrait)", "width": 768, "height": 1024},
    {"id": "768p_16x9", "label": "1344×768 (16:9 Cinema)", "width": 1344, "height": 768},
]

REALITA_DURATION_PRESETS: tuple[int, ...] = (5, 15, 30, 60)
REALITA_TASK_MODES: dict[str, str] = {
    "ref2va": "Ref2VA",
    "refa2v": "RefA2V",
    "refa2va": "RefA2VA",
}


class RealitaGenerateReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=3000)
    global_prompt: str = Field(default="", max_length=3000)
    duration_s: float = Field(default=15.0, ge=2.0, le=120.0)
    width: int = Field(default=768, ge=256, le=1920)
    height: int = Field(default=1344, ge=256, le=1920)
    mode: Literal["ref2va", "refa2v", "refa2va"] = "ref2va"
    ref_images: list[str] = Field(default_factory=list, max_length=6)
    ref_audio: str | None = None
    drive_audio: str | None = None
    seed: int = 42
    step_mode: str = "b4_4fwd"
    attn_backend: str = "deco_compact"
    vae_precision: Literal["nvfp4", "fp8"] = "nvfp4"
    device: int = 0

    @field_validator("width", "height")
    @classmethod
    def _aligned_32(cls, v: int) -> int:
        if v % 32 != 0:
            raise ValueError(f"Resolution dimension {v} must be divisible by 32")
        return v


class _RealitaJob:
    def __init__(self, job_id: str, req: RealitaGenerateReq, job_dir: Path) -> None:
        self.job_id = job_id
        self.req = req
        self.job_dir = job_dir
        self.lock = threading.Lock()
        self.status: str = "queued"  # queued | running | done | error
        self.error: str = ""
        self.created_at: float = time.time()
        self.updated_at: float = self.created_at
        self.metrics: dict[str, Any] = {}
        self.mp4_name: str = ""
        self.wav_name: str = ""
        self.events = MonotonicEventRing()

    def push(self, ev: dict[str, Any]) -> None:
        with self.lock:
            self.events.push(ev)
            self.updated_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        with self.lock:
            base = f"/api/v1/realita/jobs/{self.job_id}/media"
            return {
                "job_id": self.job_id,
                "status": self.status,
                "error": self.error,
                "prompt": self.req.prompt,
                "global_prompt": self.req.global_prompt,
                "duration_s": self.req.duration_s,
                "width": self.req.width,
                "height": self.req.height,
                "mode": self.req.mode,
                "n_ref_images": len(self.req.ref_images),
                "metrics": dict(self.metrics),
                "mp4_url": f"{base}/{self.mp4_name}" if self.mp4_name else "",
                "wav_url": f"{base}/{self.wav_name}" if self.wav_name else "",
                "created_at": self.created_at,
                "updated_at": self.updated_at,
            }


def build_realita_router(realita_root: Path) -> APIRouter:
    realita_root = Path(realita_root)
    realita_root.mkdir(parents=True, exist_ok=True)
    uploads_dir = realita_root / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    router = APIRouter()
    jobs: OrderedDict[str, _RealitaJob] = OrderedDict()
    jobs_lock = threading.Lock()
    gpu_busy_lock = threading.Lock()

    def _safe_id(jid: str) -> str:
        return validate_safe_id(jid, label="job_id")

    @router.get("/api/v1/realita/presets")
    def get_presets():
        return JSONResponse(
            {
                "ok": True,
                "engine": "realita",
                "resolutions": REALITA_RESOLUTION_PRESETS,
                "durations_s": list(REALITA_DURATION_PRESETS),
                "modes": [
                    {"id": "ref2va", "label": "Ref2VA (Ref Image -> Audio+Video)"},
                    {"id": "refa2v", "label": "RefA2V (Ref Image + Drive Audio -> Video)"},
                    {"id": "refa2va", "label": "RefA2VA (Ref Image + Voice Ref -> Audio+Video)"},
                ],
                "max_ref_images": 6,
            }
        )

    @router.get("/api/v1/realita/jobs")
    def list_jobs():
        with jobs_lock:
            items = [j.to_dict() for j in sorted(jobs.values(), key=lambda x: x.created_at, reverse=True)]
        # Also include persisted completed jobs from disk
        known = {x["job_id"] for x in items}
        for d in sorted(realita_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name.startswith("_") or d.name in known:
                continue
            meta_p = d / "job.json"
            if meta_p.is_file():
                try:
                    items.append(json.loads(meta_p.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return JSONResponse({"ok": True, "jobs": items[:50]})

    @router.post("/api/v1/realita/upload")
    async def upload_realita_ref(kind: str = "image", file: UploadFile = File(...)):
        if kind not in ("image", "audio"):
            return JSONResponse({"ok": False, "error": "kind must be 'image' or 'audio'"}, status_code=400)
        orig = _SAFE_RE.sub("_", Path(file.filename or f"ref.{kind}").name)
        suf = Path(orig).suffix.lower()
        allowed = {".png", ".jpg", ".jpeg", ".webp"} if kind == "image" else {".wav", ".mp3", ".flac", ".m4a"}
        if suf not in allowed:
            return JSONResponse({"ok": False, "error": f"unsupported extension {suf} for {kind}"}, status_code=400)
        data = await read_upload_capped(file, max_bytes=32 * 1024 * 1024)
        if data is None:
            return JSONResponse({"ok": False, "error": "file too large (max 32MB)"}, status_code=413)
        dst = uploads_dir / f"{kind}_{uuid.uuid4().hex[:8]}_{orig}"
        dst.write_bytes(data)
        return JSONResponse(
            {"ok": True, "kind": kind, "path": str(dst.resolve()), "filename": dst.name, "bytes": len(data)}
        )

    @router.post("/api/v1/realita/generate")
    def generate_realita(req: RealitaGenerateReq):
        job_id = f"realita_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        jdir = realita_root / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        job = _RealitaJob(job_id, req, jdir)
        with jobs_lock:
            jobs[job_id] = job
            if len(jobs) > MAX_CACHED_JOBS:
                for old_jid in list(jobs.keys()):
                    if len(jobs) <= MAX_CACHED_JOBS:
                        break
                    if old_jid != job_id and jobs[old_jid].status in ("done", "error"):
                        jobs.pop(old_jid, None)

        def _worker() -> None:
            with gpu_busy_lock:
                with job.lock:
                    job.status = "running"
                job.push({"type": "status", "status": "running", "stage": "initializing_realita_1gpu"})
                try:
                    from rh_infinite.realita.single_gpu.runner import RealitaSingleGPUConfig, RealitaSingleGPURunner

                    out_mp4 = jdir / f"{job_id}.mp4"
                    task_mode = REALITA_TASK_MODES.get(req.mode.lower(), "Ref2VA")
                    rcfg = RealitaSingleGPUConfig(
                        duration_s=float(req.duration_s),
                        width=int(req.width),
                        height=int(req.height),
                        task_mode=task_mode,
                        prompt=req.prompt,
                        global_prompt=req.global_prompt or req.prompt,
                        ref_images=[Path(p) for p in req.ref_images if p],
                        ref_audio=Path(req.ref_audio) if req.ref_audio else None,
                        drive_audio=Path(req.drive_audio) if req.drive_audio else None,
                        out_path=out_mp4,
                        step_mode=req.step_mode,
                        attn_backend=req.attn_backend,
                        vae_precision=req.vae_precision,
                        device=int(req.device),
                        seed=int(req.seed),
                    )
                    job.push({"type": "status", "status": "running", "stage": "generating_1pass_nvfp4"})
                    runner = RealitaSingleGPURunner(rcfg)
                    res = runner.run()
                    mp4_p = Path(str(res.get("mp4_path") or out_mp4))
                    wav_p = Path(str(res.get("wav_path"))) if res.get("wav_path") else None
                    with job.lock:
                        job.status = "done"
                        job.metrics = {k: v for k, v in res.items() if k not in ("mp4_path", "wav_path")}
                        job.mp4_name = mp4_p.name if mp4_p.is_file() else ""
                        job.wav_name = wav_p.name if (wav_p and wav_p.is_file()) else ""
                    meta = job.to_dict()
                    atomic_write_json(jdir / "job.json", meta)
                    job.push({"type": "complete", "job": meta})
                except Exception as exc:
                    with job.lock:
                        job.status = "error"
                        job.error = str(exc)
                    meta = job.to_dict()
                    atomic_write_json(jdir / "job.json", meta)
                    job.push({"type": "error", "error": str(exc)})

        threading.Thread(target=_worker, daemon=True, name=f"realita-1gpu-{job_id}").start()
        return JSONResponse({"ok": True, "job": job.to_dict()})

    @router.get("/api/v1/realita/jobs/{job_id}")
    def get_job(job_id: str):
        try:
            jid = _safe_id(job_id)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        with jobs_lock:
            j = jobs.get(jid)
        if j is not None:
            return JSONResponse({"ok": True, "job": j.to_dict()})
        meta_p = resolve_child_path(realita_root, jid, "job.json")
        if meta_p is not None and meta_p.is_file():
            raw = read_json_safe(meta_p, default=None)
            if isinstance(raw, dict):
                return JSONResponse({"ok": True, "job": raw})
        return JSONResponse({"ok": False, "error": "job not found"}, status_code=404)

    @router.get("/api/v1/realita/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request):
        try:
            jid = _safe_id(job_id)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        with jobs_lock:
            j = jobs.get(jid)
        if j is None:
            return JSONResponse({"ok": False, "error": "job not found"}, status_code=404)

        async def _gen():
            cursor = 0
            hb = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                with j.lock:
                    gap_before, cursor, batch = j.events.read_since(cursor)
                    status = j.status
                if gap_before > 0:
                    yield f"event: gap\ndata: {json.dumps({'dropped_before': gap_before})}\n\n"
                    hb = time.monotonic()
                for ev in batch:
                    yield f"event: realita\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    hb = time.monotonic()
                if status in ("done", "error") and not batch:
                    break
                if (time.monotonic() - hb) >= 2.0:
                    hb = time.monotonic()
                    yield f"event: ping\ndata: {json.dumps({'status': status})}\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @router.get("/api/v1/realita/jobs/{job_id}/media/{filename}")
    def serve_realita_media(job_id: str, filename: str):
        try:
            jid = _safe_id(job_id)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        jdir = (realita_root / jid).resolve()
        target = (jdir / filename).resolve()
        if not target.is_relative_to(jdir) or target == jdir or not target.is_file():
            return JSONResponse({"ok": False, "error": "media not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "no-store"})

    return router
