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
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rh_infinite.serve.client import H3ModelServerError, H3ServerClient
from rh_infinite.serve.protocol import DEFAULT_MODEL_SERVER_HOST, DEFAULT_MODEL_SERVER_PORT
from .shared import (
    MAX_CACHED_JOBS,
    MonotonicEventRing,
    TTLCache,
    atomic_write_json,
    read_json_safe,
    read_upload_capped,
    resolve_child_path,
    validate_safe_id,
)

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


class CinemaPlanReq(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=4000)
    mode: Literal["t2v", "i2v", "omni"] = "omni"
    aspect_bucket: str = "768p_16x9"
    target_duration_s: float = Field(default=15.0, ge=5.0, le=36000.0)
    lang: str | None = None
    style_skill: str | None = None
    host_ids: list[str] = Field(default_factory=list)
    user_assets: list[dict[str, Any]] = Field(default_factory=list)
    enable_best_of_2: bool = False
    enable_vlm_guard: bool = True
    steps: int = 6
    quality_tier: Literal["2+2", "3+3", "4+4"] = "3+3"
    backend: Literal["auto", "1gpu", "serve"] = "auto"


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
    backend: Literal["auto", "1gpu", "serve"] = "auto"
    tier: Literal["2+2", "3+3", "4+4"] | None = None


class RenderReq(BaseModel):
    bgm_path: str | None = None
    release_handles_on_finish: bool = False
    backend: Literal["auto", "1gpu", "serve"] = "auto"
    tier: Literal["2+2", "3+3", "4+4"] = "3+3"
    enable_vlm_guard: bool | None = None


class PresetLoadReq(BaseModel):
    preset_id: str = "cinema_tiger"
    quality_tier: Literal["2+2", "3+3", "4+4"] | None = None


class QuickVideoReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=3000)
    mode: Literal["t2v", "i2v", "omni"] = "omni"
    aspect_bucket: str = "768p_16x9"
    quality_tier: Literal["2+2", "3+3", "4+4"] = "3+3"
    host_ids: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)
    image_roles: list[str] = Field(default_factory=list)
    videos: list[str] = Field(default_factory=list)
    video_include_audio: list[bool] = Field(default_factory=list)
    audios: list[str] = Field(default_factory=list)
    seed: int = 42
    latent_frames: int = Field(default=37, ge=17, le=37)


_MAX_CACHED_JOBS = 64
_MAX_JOB_EVENTS = 200


class _ProjectJobState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running: bool = False
        self.stage: str = "idle"
        self.progress: int = 0
        self.done_windows: int = 0
        self.total_windows: int = 0
        self.error: str = ""
        self.active_abort_id: str = ""
        self.cancel_event = threading.Event()
        self.events: deque[tuple[int, dict[str, Any]]] = deque(maxlen=_MAX_JOB_EVENTS)
        self.next_seq: int = 1
        self.updated_at: float = time.time()

    def clear_events(self) -> None:
        # Caller holds self.lock; keep next_seq monotonic so live SSE cursors never stall.
        self.events.clear()
        self.active_abort_id = ""

    def push(self, ev: dict[str, Any]) -> None:
        with self.lock:
            seq = self.next_seq
            self.next_seq += 1
            ev = {**ev, "seq": seq, "ts": time.time()}
            self.events.append((seq, ev))
            if ev.get("abort_id"):
                self.active_abort_id = str(ev["abort_id"])
            if "progress" in ev and ev["progress"] is not None:
                self.progress = int(ev["progress"])
            if "total" in ev and ev["total"]:
                self.total_windows = int(ev["total"])
            if "done_count" in ev and ev["done_count"] is not None:
                self.done_windows = int(ev["done_count"])
            ev_type = ev.get("type")
            if ev_type == "status":
                self.stage = str(ev.get("stage") or self.stage)
            elif ev_type == "window_start":
                self.stage = f"rendering_w{ev.get('window_id', 0)}"
            elif ev_type == "window_done":
                self.active_abort_id = ""
            elif ev_type == "complete":
                self.stage = "complete"
                self.progress = 100
                self.active_abort_id = ""
            elif ev_type == "cancelled":
                self.stage = "cancelled"
                self.active_abort_id = ""
            elif ev_type == "error":
                self.active_abort_id = ""
            self.updated_at = time.time()


def _decorate_plan_urls(
    pid: str,
    plan_dict: dict[str, Any],
    proj_dir: Path,
    uploads_dir: Path | None = None,
) -> dict[str, Any]:
    out = dict(plan_dict)
    out["project_id"] = pid
    base = f"/api/v1/cinema/projects/{pid}/media"

    def _rel_url(abs_or_rel: str) -> str:
        if not abs_or_rel:
            return ""
        p = Path(abs_or_rel)
        try:
            rp = p.resolve()
        except Exception:
            return ""
        try:
            rel = rp.relative_to(proj_dir.resolve())
            return f"{base}/{rel.as_posix()}"
        except Exception:
            pass
        if uploads_dir is not None:
            try:
                rel_u = rp.relative_to(uploads_dir.resolve())
                return f"/api/v1/cinema/uploads/{rel_u.as_posix()}"
            except Exception:
                pass
        return ""

    out["final_mp4_url"] = _rel_url(str(out.get("final_mp4") or ""))
    assets = out.get("registry", {}).get("assets", {})
    for a in assets.values():
        a["media_url"] = _rel_url(str(a.get("path") or ""))
    for w in out.get("windows", []):
        w["preview_mp4_url"] = _rel_url(str(w.get("output_mp4") or ""))
        w["thumbnail_url"] = _rel_url(str(w.get("thumbnail_png") or ""))
    return out


_ASPECT_BUCKETS: dict[str, tuple[int, int]] = {
    "768p_16x9": (1344, 768),
    "768p_9x16": (768, 1344),
    "768p_21x9": (1536, 672),
    "768p_4x3": (1024, 768),
    "768p_3x4": (768, 1024),
    "768p_3x2": (1152, 768),
    "768p_2x3": (768, 1152),
    "768p_1x1": (768, 768),
    "640p_9x16": (640, 1152),
    "640p_16x9": (1152, 640),
    "1080p_9x16": (768, 1344),
}


def _hosts_to_user_assets(host_ids: list[str]) -> list[dict[str, Any]]:
    """Resolve selected host IDs from HostRegistry into Cinema/Quick user_assets (image + linked voice)."""
    if not host_ids:
        return []
    from rh_infinite.agent.grounding import get_default_registry

    reg = get_default_registry()
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_hid in host_ids:
        hid = str(raw_hid or "").strip()
        if not hid or hid in seen:
            continue
        seen.add(hid)
        try:
            pkg = reg.load(hid)
        except Exception:
            continue
        img_p = reg.resolve_asset(pkg.visual.ref_image_path) if pkg.visual.ref_image_path else None
        aud_p = reg.resolve_asset(pkg.vocal.ref_audio_path) if pkg.vocal.ref_audio_path else None
        if img_p is not None and img_p.is_file():
            out.append(
                {
                    "asset_id": f"host_{hid}",
                    "kind": "image",
                    "category": "character",
                    "name": pkg.persona.name or pkg.display_title or hid,
                    "desc_en": pkg.visual.subject_en or pkg.persona.role_summary or pkg.persona.name or hid,
                    "voice_desc_en": pkg.vocal.voice_prompt_en or "",
                    "path": str(img_p.resolve()),
                    "priority": "hero",
                    "linked_voice_asset_id": f"voice_{hid}" if (aud_p is not None and aud_p.is_file()) else "",
                }
            )
        if aud_p is not None and aud_p.is_file():
            out.append(
                {
                    "asset_id": f"voice_{hid}",
                    "kind": "audio",
                    "category": "voice",
                    "name": f"{pkg.persona.name or hid} Voice",
                    "desc_en": pkg.vocal.voice_prompt_en or "natural expressive voice",
                    "voice_desc_en": pkg.vocal.voice_prompt_en or "natural expressive voice",
                    "path": str(aud_p.resolve()),
                    "priority": "hero",
                    "subject_asset_id": f"host_{hid}",
                }
            )
    return out


_QUOTE_DIALOGUE_RE = re.compile(r'[“"「『]([^”"」』]{2,120})[”"」』]')
_SAY_COLON_RE = re.compile(r"(?:说|说道|讲|念|唱|问|喊)\s*[:：]\s*([^。！？\n]{2,100})")
_AT_IMG_RE = re.compile(r"@(?:图片|图|img|image|picture)\s*(\d+)", re.IGNORECASE)
_AT_VID_RE = re.compile(r"@(?:视频|vid|video)\s*(\d+)", re.IGNORECASE)
_AT_AUD_RE = re.compile(r"@(?:音频|声音|音|aud|audio)\s*(\d+)", re.IGNORECASE)


def _extract_dialogue_line(text: str) -> str:
    m = _QUOTE_DIALOGUE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    m2 = _SAY_COLON_RE.search(text or "")
    return m2.group(1).strip() if m2 else ""


def _rewrite_at_mentions(
    text: str,
    *,
    n_img: int,
    n_vid: int,
    video_include_audio: list[bool],
    n_aud: int,
) -> str:
    """Translate user-friendly `@图N / @视频N / @音频N` mentions into MiniMax-H3 native `<Subject N> / <Video N> / <Audio k>`."""
    vid_aud_offset = sum(1 for inc in video_include_audio[:n_vid] if inc)

    def _sub_img(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return f"<Subject {idx}>" if 1 <= idx <= n_img else m.group(0)

    def _sub_vid(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return f"<Video {idx}>" if 1 <= idx <= n_vid else m.group(0)

    def _sub_aud(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return f"<Audio {vid_aud_offset + idx}>" if 1 <= idx <= n_aud else m.group(0)

    out = _AT_IMG_RE.sub(_sub_img, text or "")
    out = _AT_VID_RE.sub(_sub_vid, out)
    out = _AT_AUD_RE.sub(_sub_aud, out)
    return out


def _probe_llm_reachable(timeout_s: float = 1.5) -> bool:
    """Fast TCP reachability probe on configured H3_LLM_BASE_URL so offline LLM never hangs Cinema for 120s."""
    import socket
    from urllib.parse import urlparse

    from rh_infinite.common.config import get_llm_env

    try:
        env = get_llm_env()
        base = (env.get("base_url") or "").strip()
        key = (env.get("api_key") or "").strip()
        if not base:
            return False
        parsed = urlparse(base)
        host = parsed.hostname
        if not host:
            return False
        is_local = host in ("127.0.0.1", "localhost")
        if not key and not is_local:
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except Exception:
        return False


def _build_deterministic_continuous_plan(
    req: CinemaPlanReq,
    *,
    merged_assets: list[dict[str, Any]],
) -> Any:
    """Build a firewall-clean N-window continuous StoryboardPlan without requiring an online LLM."""
    from rh_infinite.h3_infinite.cinema.compiler import compile_window_prompt_and_refs
    from rh_infinite.h3_infinite.cinema.schema import (
        AssetRecord,
        AssetRegistry,
        AudioRefBinding,
        DialogueTurn,
        ProjectSpec,
        SceneOutline,
        StoryboardPlan,
        VideoRefBinding,
        VisualRefBinding,
        WindowPlan,
        WindowRefManifest,
    )

    w, h = _ASPECT_BUCKETS.get(req.aspect_bucket, (1344, 768))
    steps = {"2+2": 4, "3+3": 6, "4+4": 8}.get(req.quality_tier, 6)
    # W0 (CUT) emits 4.96s (119f @ 24fps); each CONTINUE window at T=42 adds 4.96s (119f) / tail 5.17s (124f)
    n_wins = max(2, int(round(max(0.0, float(req.target_duration_s) - 0.21) / 4.96)))
    user_prompt = req.prompt.strip()
    is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in user_prompt)
    lang = req.lang or ("zh" if is_zh else "en")
    pid = f"long_{uuid.uuid4().hex[:8]}"

    reg = AssetRegistry()
    vis_bindings: list[VisualRefBinding] = []
    vid_bindings: list[VideoRefBinding] = []
    aud_bindings: list[AudioRefBinding] = []
    subject_names: list[str] = []
    vid_inc_flags: list[bool] = []
    first_speaker_asset_id = ""

    for idx_a, a in enumerate(merged_assets):
        kind = str(a.get("kind") or "image")
        p_str = str(a.get("path") or "")
        if not p_str or not Path(p_str).is_file():
            continue
        aid = str(a.get("asset_id") or f"u_{kind}_{idx_a + 1}")
        nm = str(a.get("name") or f"Ref{idx_a + 1}")
        if kind == "image" and len(vis_bindings) < 9:
            raw_role = str(a.get("role") or "").strip().lower()
            raw_cat = str(a.get("category") or "").strip().lower()
            eff_role = raw_role if raw_role in ("first_frame", "last_frame") else (raw_cat if raw_cat in ("first_frame", "last_frame") else "subject")
            eff_cat = eff_role if eff_role in ("first_frame", "last_frame") else (raw_cat or "character")
            reg.add(
                AssetRecord(
                    asset_id=aid,
                    name=nm,
                    kind="image",
                    category=eff_cat,  # type: ignore[arg-type]
                    desc_en=str(a.get("desc_en") or "user uploaded visual reference"),
                    voice_desc_en=str(a.get("voice_desc_en") or ""),
                    path=str(Path(p_str).resolve()),
                    status="user_locked",
                    priority=("hero" if eff_role in ("first_frame", "last_frame") or len(vis_bindings) < 2 else "aux"),
                )
            )
            vis_bindings.append(
                VisualRefBinding(
                    asset_id=aid,
                    role=eff_role,
                    subject_name=nm,
                    retention=("fully_preserved" if eff_role in ("first_frame", "last_frame") or len(vis_bindings) < 2 else "partially_preserved"),
                    priority=("hero" if eff_role in ("first_frame", "last_frame") or len(vis_bindings) < 2 else "aux"),
                    retention_detail="Preserve visual identity, lighting, and key details cleanly.",
                )
            )
            if eff_role not in ("first_frame", "last_frame"):
                subject_names.append(nm)
                if not first_speaker_asset_id:
                    first_speaker_asset_id = aid
        elif kind == "video" and len(vid_bindings) < 3:
            inc_aud = bool(a.get("include_audio", False))
            vid_inc_flags.append(inc_aud)
            reg.add(
                AssetRecord(
                    asset_id=aid,
                    name=nm,
                    kind="video",
                    category="motion",
                    desc_en=str(a.get("desc_en") or "motion and framing reference video"),
                    path=str(Path(p_str).resolve()),
                    status="user_locked",
                    priority="hero",
                )
            )
            vid_bindings.append(
                VideoRefBinding(
                    asset_id=aid,
                    role="motion",
                    retention="reference",
                    usage="natural camera pacing and subject motion reference",
                    include_audio=inc_aud,
                )
            )
        elif kind == "audio" and len(aud_bindings) < 3:
            reg.add(
                AssetRecord(
                    asset_id=aid,
                    name=nm,
                    kind="audio",
                    category="voice",
                    desc_en=str(a.get("desc_en") or "reference voice timbre"),
                    voice_desc_en=str(a.get("voice_desc_en") or "natural clear reference voice"),
                    path=str(Path(p_str).resolve()),
                    status="user_locked",
                    priority="hero",
                )
            )
            spk_idx = len(aud_bindings) + 1
            aud_bindings.append(
                AudioRefBinding(
                    asset_id=aid,
                    speaker_id=f"S{spk_idx}",
                    subject_asset_id=first_speaker_asset_id,
                    retention="reference",
                )
            )

    rewritten = _rewrite_at_mentions(
        user_prompt,
        n_img=len(vis_bindings),
        n_vid=len(vid_bindings),
        video_include_audio=vid_inc_flags,
        n_aud=len(aud_bindings),
    )
    missing_tags = [
        f"<Subject {k}>"
        for k, nm in enumerate(subject_names, start=1)
        if f"<Subject {k}>" not in rewritten and (not nm or nm not in rewritten)
    ]
    beat_prefix = f"Featuring {', '.join(missing_tags)}. " if missing_tags else ""
    vid_hint = " Natural motion and pacing follow <Video 1>." if (vid_bindings and "<Video 1>" not in rewritten) else ""
    spoken = _extract_dialogue_line(user_prompt)

    spec = ProjectSpec(
        project_id=pid,
        title=user_prompt[:36] or "Continuous Long Video",
        prompt=user_prompt,
        lang=lang,
        width=w,
        height=h,
        target_duration_s=float(req.target_duration_s),
        steps=steps,
        quality_tier=req.quality_tier,
        enable_best_of_2=False,
        enable_vlm_guard=False,
    )

    pacing_cues = (
        "Smooth establishing movement with crisp natural lighting and steady cinematic framing.",
        "Continuous fluid progression with natural motion momentum, subtle framing evolution, and consistent illumination.",
        "Uninterrupted forward flow with expressive physical details, rich depth, and natural environmental motion.",
        "Graceful continuation holding coherent color, lighting, texture sharpness, and steady atmospheric rhythm.",
    )
    windows: list[WindowPlan] = []
    for wi in range(n_wins):
        trans = "CUT" if wi == 0 else "CONTINUE"
        win_vis = [
            vb
            for vb in vis_bindings
            if (vb.role == "first_frame" and wi == 0)
            or (vb.role == "last_frame" and wi == (n_wins - 1))
            or (vb.role not in ("first_frame", "last_frame"))
        ]
        win_vids = [
            VideoRefBinding(
                asset_id=vb.asset_id,
                role=vb.role,
                retention=vb.retention,
                usage=vb.usage,
                include_audio=vb.include_audio,
            )
            for vb in vid_bindings
        ]
        manifest = WindowRefManifest(
            visuals=win_vis,
            videos=win_vids,
            audios=list(aud_bindings) if (wi == 0 and spoken) else [],
        )
        manifest.enforce_9plus3_limits()
        cue = pacing_cues[wi % len(pacing_cues)]
        turns = (
            [
                DialogueTurn(
                    speaker_id="S1",
                    speaker_asset_id=first_speaker_asset_id,
                    lang="zh" if is_zh else "en",
                    line=spoken,
                )
            ]
            if (wi == 0 and spoken)
            else []
        )
        win = WindowPlan(
            window_id=wi,
            scene_id="s1",
            shot_id=f"sh{wi + 1:02d}",
            transition_in=trans,  # type: ignore[arg-type]
            latent_frames=(42 if trans == "CONTINUE" else 37),
            seed=42 + wi * 13,
            audio_mode="on_screen_speech" if turns else "silent_or_foley",
            lighting_style="The target video is crisp cinematic 35mm live-action footage with balanced natural lighting, clean focus, rich contrast, and coherent motion.",
            visual_beat=f"{beat_prefix}{rewritten}{vid_hint} {cue}".strip(),
            dialogue_turns=turns,
            soundscape="Clean realistic environmental acoustics and crisp natural audio.",
            music="N/A",
            refs=manifest,
        )
        nxt = "CONTINUE" if (wi + 1) < n_wins else "CUT"
        cw = compile_window_prompt_and_refs(win, registry=reg, spec=spec, next_window_transition=nxt)
        if not cw.is_valid:
            raise RuntimeError(f"Continuous plan compile failed on w{wi}: {cw.errors}")
        win.compiled_prompt = cw.prompt
        windows.append(win)

    scene = SceneOutline(
        scene_id="s1",
        title=spec.title,
        location_asset_id="",
        character_asset_ids=[vb.asset_id for vb in vis_bindings],
        prop_asset_ids=[],
        dramatic_goal=user_prompt[:160],
        mood="cinematic",
        target_duration_s=float(req.target_duration_s),
        soundscape_base="Clean realistic environmental acoustics.",
        music_cue="N/A",
    )
    return StoryboardPlan(
        spec=spec,
        registry=reg,
        scenes=[scene],
        windows=windows,
        director_stats={"mode": "deterministic_continuous", "windows": n_wins},
    )


def _resolve_ordered_ref(entry: str, *, kind: str) -> dict[str, Any] | None:
    """Resolve either a filesystem path or `host:<host_id>` token into a concrete ref descriptor."""
    raw = str(entry or "").strip()
    if not raw:
        return None
    if raw.startswith("host:"):
        hid = raw[len("host:") :].strip()
        if not hid:
            return None
        from rh_infinite.agent.grounding import get_default_registry

        reg = get_default_registry()
        try:
            pkg = reg.load(hid)
        except Exception:
            return None
        rel = pkg.visual.ref_image_path if kind == "image" else pkg.vocal.ref_audio_path
        if not rel:
            return None
        p = reg.resolve_asset(rel)
        if not p.is_file():
            return None
        return {
            "path": str(p.resolve()),
            "name": pkg.persona.name or pkg.display_title or hid,
            "desc_en": (
                (pkg.visual.subject_en or pkg.persona.role_summary or pkg.persona.name or hid)
                if kind == "image"
                else (pkg.vocal.voice_prompt_en or "natural expressive voice")
            ),
            "voice_desc_en": pkg.vocal.voice_prompt_en or "",
            "host_id": hid,
        }
    p = Path(raw).expanduser()
    if not p.is_file():
        return None
    return {
        "path": str(p.resolve()),
        "name": p.stem[:24] or f"Ref_{kind}",
        "desc_en": (
            "user uploaded visual reference subject or environment"
            if kind == "image"
            else ("user uploaded motion and framing reference video" if kind == "video" else "natural clear reference voice")
        ),
        "voice_desc_en": "natural clear reference voice" if kind == "audio" else "",
        "host_id": "",
    }


def build_cinema_router(
    cinema_root: Path,
    *,
    model_server_url: str | None = None,
) -> APIRouter:
    cinema_root = Path(cinema_root)
    cinema_root.mkdir(parents=True, exist_ok=True)
    uploads_dir = cinema_root / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    quick_dir = cinema_root / "_quick_clips"
    quick_dir.mkdir(parents=True, exist_ok=True)
    ms_url = (
        model_server_url
        or os.environ.get("H3_SERVER_URL", "").strip()
        or f"http://{DEFAULT_MODEL_SERVER_HOST}:{DEFAULT_MODEL_SERVER_PORT}"
    )

    router = APIRouter()
    jobs: OrderedDict[str, _ProjectJobState] = OrderedDict()
    jobs_lock = threading.Lock()
    quick_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
    quick_lock = threading.Lock()
    ms_health_cache = TTLCache(ttl_s=2.0)

    def _is_serve_ready() -> bool:
        try:
            h = H3ServerClient(base_url=ms_url).health(timeout_s=1.5)
            return bool(h.get("ready"))
        except H3ModelServerError:
            return False

    def _resolve_safe_backend(requested: str | None) -> tuple[str, str | None]:
        req_b = str(requested or "auto").strip().lower()
        serve_ok = _is_serve_ready()
        if req_b == "auto":
            return ("serve" if serve_ok else "1gpu"), None
        if req_b == "1gpu" and serve_ok:
            return "serve", None
        if req_b == "serve" and not serve_ok:
            return "1gpu", "模型推理服务未在线，已自动改用单卡模式"
        return req_b, None

    def _get_job(pid: str) -> _ProjectJobState:
        with jobs_lock:
            j = jobs.get(pid)
            if j is not None:
                jobs.move_to_end(pid)
                return j
            j = _ProjectJobState()
            jobs[pid] = j
            if len(jobs) > _MAX_CACHED_JOBS:
                for old_pid in list(jobs.keys()):
                    if len(jobs) <= _MAX_CACHED_JOBS:
                        break
                    if old_pid != pid and not jobs[old_pid].running:
                        jobs.pop(old_pid, None)
            return j

    def _proj_dir(pid: str) -> Path:
        safe = validate_safe_id(pid, label="project_id")
        target = resolve_child_path(cinema_root, safe)
        if target is None:
            raise ValueError(f"Invalid project_id={pid!r}")
        return target

    @router.get("/api/v1/model_server/status")
    def model_server_status():
        def _probe() -> dict[str, Any]:
            client = H3ServerClient(base_url=ms_url)
            try:
                h = client.health(timeout_s=2.0)
                return {"ok": True, "reachable": True, "url": ms_url, **h}
            except H3ModelServerError as exc:
                return {"ok": False, "reachable": False, "url": ms_url, "error": str(exc)}
        return JSONResponse(ms_health_cache.get(_probe))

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
                with jobs_lock:
                    j = jobs.get(d.name)
                j_running = j.running if j is not None else False
                j_stage = j.stage if j is not None else "idle"
                j_done = j.done_windows if (j is not None and j_running) else done_n
                dec = _decorate_plan_urls(d.name, raw, d, uploads_dir=uploads_dir)
                thumb_url = next(
                    (w.get("thumbnail_url") for w in (dec.get("windows") or []) if w.get("thumbnail_url")),
                    "",
                )
                if not thumb_url and (d / "shots" / "w000_thumb.png").is_file():
                    thumb_url = f"/api/v1/cinema/projects/{d.name}/media/shots/w000_thumb.png"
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
                        "done_windows": j_done,
                        "estimated_duration_s": raw.get("total_estimated_duration_s", 0.0),
                        "running": j_running,
                        "stage": j_stage,
                        "progress": (j.progress if j is not None else (100 if dec.get("final_mp4_url") else int(round(done_n / max(1, len(wins)) * 100)))),
                        "final_mp4_url": dec.get("final_mp4_url", ""),
                        "thumbnail_url": thumb_url,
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
        data = await read_upload_capped(file, max_bytes=64 * 1024 * 1024)
        if data is None:
            return JSONResponse({"ok": False, "error": "file too large (max 64MB)"}, status_code=413)
        dst = uploads_dir / f"{kind}_{uuid.uuid4().hex[:8]}_{orig}"
        dst.write_bytes(data)
        return JSONResponse(
            {
                "ok": True,
                "kind": kind,
                "path": str(dst.resolve()),
                "filename": dst.name,
                "url": f"/api/v1/cinema/uploads/{dst.name}",
                "bytes": len(data),
            }
        )

    @router.get("/api/v1/cinema/uploads/{filename}")
    def serve_cinema_upload(filename: str):
        safe = _SAFE_RE.sub("", filename)
        if not safe or safe != filename:
            return JSONResponse({"ok": False, "error": "invalid filename"}, status_code=400)
        uploads_root = uploads_dir.resolve()
        target = (uploads_root / safe).resolve()
        if not target.is_relative_to(uploads_root) or target == uploads_root or not target.is_file():
            return JSONResponse({"ok": False, "error": "upload not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "public, max-age=300"})

    @router.post("/api/v1/cinema/presets/load")
    def load_cinema_preset(req: PresetLoadReq | None = None):
        eff = req or PresetLoadReq()
        preset_map = {"cinema_tiger": "cinema_tiger.json"}
        fname = preset_map.get(eff.preset_id)
        if not fname:
            return JSONResponse({"ok": False, "error": f"unknown preset_id={eff.preset_id!r}"}, status_code=404)
        repo_root = Path(__file__).resolve().parents[2]
        src = repo_root / "examples" / "prompts" / fname
        if not src.is_file():
            return JSONResponse({"ok": False, "error": f"preset file missing: {src}"}, status_code=404)
        from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

        raw = json.loads(src.read_text(encoding="utf-8"))
        pid = f"{eff.preset_id}_{uuid.uuid4().hex[:6]}"
        raw.setdefault("spec", {})["project_id"] = pid
        if eff.quality_tier:
            raw["spec"]["quality_tier"] = eff.quality_tier
        plan = StoryboardPlan.from_dict(raw)
        pdir = _proj_dir(pid)
        pdir.mkdir(parents=True, exist_ok=True)
        plan.save(pdir / "storyboard.json")
        return JSONResponse(
            {"ok": True, "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir, uploads_dir=uploads_dir)}
        )

    @router.post("/api/v1/cinema/plan")
    def create_cinema_plan(req: CinemaPlanReq):
        try:
            from rh_infinite.h3_infinite.cinema.director import CinemaDirector, CinemaLLMClient

            if req.mode == "t2v":
                merged_assets: list[dict[str, Any]] = []
            else:
                resolved_extra: list[dict[str, Any]] = []
                for idx_a, raw_a in enumerate(req.user_assets or []):
                    item = dict(raw_a)
                    kind = str(item.get("kind") or "image")
                    raw_p = str(item.get("path") or "")
                    if raw_p.startswith("host:"):
                        r_info = _resolve_ordered_ref(raw_p, kind=kind)
                        if not r_info:
                            continue
                        item["path"] = r_info["path"]
                        item.setdefault("name", r_info["name"])
                        item.setdefault("desc_en", r_info["desc_en"])
                        if r_info.get("voice_desc_en"):
                            item.setdefault("voice_desc_en", r_info["voice_desc_en"])
                    resolved_extra.append(item)
                merged_assets = _hosts_to_user_assets(req.host_ids) + resolved_extra
                if req.mode == "i2v":
                    imgs = [a for a in merged_assets if a.get("kind") == "image"][:1]
                    auds = [a for a in merged_assets if a.get("kind") == "audio"][:1]
                    merged_assets = imgs + auds
            fallback_note = ""
            plan = None
            if _probe_llm_reachable(timeout_s=1.5):
                try:
                    director = CinemaDirector(llm=CinemaLLMClient(timeout_s=45.0))
                    plan = director.plan_project(
                        req.prompt,
                        aspect_bucket=req.aspect_bucket,
                        target_duration_s=req.target_duration_s,
                        lang=req.lang,
                        style_skill=req.style_skill,
                        user_assets=merged_assets,
                        enable_best_of_2=req.enable_best_of_2,
                        enable_vlm_guard=req.enable_vlm_guard,
                        steps=req.steps,
                    )
                except Exception as llm_exc:
                    fallback_note = f"分镜 LLM 暂不可用（{llm_exc}），已自动切换连续多窗直出模式"
            else:
                fallback_note = "外置分镜 LLM 暂不可达，已自动切换连续多窗直出模式"

            if plan is None:
                plan = _build_deterministic_continuous_plan(req, merged_assets=merged_assets)

            if hasattr(plan.spec, "quality_tier"):
                plan.spec.quality_tier = req.quality_tier
            pdir = _proj_dir(plan.spec.project_id)
            pdir.mkdir(parents=True, exist_ok=True)
            plan.save(pdir / "storyboard.json")
            return JSONResponse(
                {
                    "ok": True,
                    "fallback_mode": "deterministic_continuous" if fallback_note else "llm_director",
                    "note": fallback_note,
                    "storyboard": _decorate_plan_urls(plan.spec.project_id, plan.to_dict(), pdir, uploads_dir=uploads_dir),
                }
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
                "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir, uploads_dir=uploads_dir),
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
                "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir, uploads_dir=uploads_dir),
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
            job.progress = 5
            job.done_windows = 0
            job.cancel_event.clear()
            job.clear_events()

        eff_req = req or RenderReq()
        eff_backend, backend_note = _resolve_safe_backend(eff_req.backend)

        def _on_cinema_event(ev: dict[str, Any]) -> None:
            out_ev = dict(ev)
            if out_ev.get("type") == "window_done":
                for k_path, k_url in (("preview_mp4", "preview_mp4_url"), ("thumbnail_png", "thumbnail_url")):
                    raw_p = str(out_ev.get(k_path) or "")
                    if raw_p:
                        try:
                            rel = Path(raw_p).resolve().relative_to(pdir.resolve())
                            out_ev[k_url] = f"/api/v1/cinema/projects/{pid}/media/{rel.as_posix()}"
                        except Exception:
                            pass
            job.push(out_ev)

        def _worker() -> None:
            try:
                from rh_infinite.h3_infinite.cinema.director import CinemaLLMClient
                from rh_infinite.h3_infinite.cinema.runner import CinemaRunner
                from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

                plan = StoryboardPlan.load(sb)
                job.total_windows = len(plan.windows)
                llm = None
                if eff_req.enable_vlm_guard is not False and _probe_llm_reachable(timeout_s=1.2):
                    try:
                        llm = CinemaLLMClient(timeout_s=30.0)
                    except Exception:
                        llm = None
                runner = CinemaRunner(
                    backend=eff_backend,
                    tier=eff_req.tier,
                    model_server_url=ms_url,
                    llm_client=llm,
                    enable_vlm_guard=eff_req.enable_vlm_guard,
                )
                bgm_p = Path(eff_req.bgm_path) if eff_req.bgm_path else None
                runner.render_project(
                    plan,
                    pdir,
                    on_event=_on_cinema_event,
                    bgm_path=bgm_p,
                    release_handles_on_finish=bool(eff_req.release_handles_on_finish),
                    cancel_event=job.cancel_event,
                )
            except Exception as exc:
                job.error = str(exc)
                job.push({"type": "error", "error": str(exc)})
            finally:
                with job.lock:
                    job.running = False

        threading.Thread(target=_worker, daemon=True, name=f"cinema-render-{pid}").start()
        return JSONResponse(
            {
                "ok": True,
                "project_id": pid,
                "started": True,
                "backend": eff_backend,
                "tier": eff_req.tier,
                "note": backend_note or "",
            }
        )

    @router.post("/api/v1/cinema/projects/{pid}/cancel")
    def cancel_project_render(pid: str):
        try:
            _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        job = _get_job(pid)
        job.cancel_event.set()
        with job.lock:
            abort_id = job.active_abort_id
        job.push({"type": "status", "stage": "cancelling"})
        if abort_id:
            try:
                H3ServerClient(base_url=ms_url).abort_window(abort_id, timeout_s=2.0)
            except Exception:
                pass
        return JSONResponse({"ok": True, "project_id": pid, "cancelling": True, "abort_id": abort_id})

    @router.delete("/api/v1/cinema/projects/{pid}")
    def delete_project(pid: str):
        import shutil

        try:
            pdir = _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        if not pdir.is_dir():
            return JSONResponse({"ok": False, "error": "project not found"}, status_code=404)
        with jobs_lock:
            existing = jobs.get(pid)
        if existing is not None:
            with existing.lock:
                if existing.running:
                    return JSONResponse({"ok": False, "error": "cannot delete while rendering"}, status_code=409)
        shutil.rmtree(pdir, ignore_errors=True)
        with jobs_lock:
            jobs.pop(pid, None)
        return JSONResponse({"ok": True, "deleted": pid})

    @router.get("/api/v1/cinema/projects/{pid}/events")
    async def cinema_sse(pid: str, request: Request):
        try:
            pdir = _proj_dir(pid)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        if not pdir.is_dir():
            return JSONResponse({"ok": False, "error": "project not found"}, status_code=404)
        job = _get_job(pid)

        async def _gen():
            cursor = 0
            hb = time.monotonic()
            while True:
                if await request.is_disconnected():
                    break
                gap_before = 0
                batch: list[dict[str, Any]] = []
                with job.lock:
                    if job.events:
                        oldest_seq = job.events[0][0]
                        if cursor < oldest_seq - 1:
                            gap_before = oldest_seq
                            cursor = oldest_seq - 1
                        for seq, ev in job.events:
                            if seq > cursor:
                                batch.append(ev)
                                cursor = seq
                    running = job.running
                    stage = job.stage
                if gap_before > 0:
                    yield f"event: gap\ndata: {json.dumps({'dropped_before': gap_before})}\n\n"
                    hb = time.monotonic()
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
        with job.lock:
            if job.running:
                return JSONResponse({"ok": False, "error": "full render currently running"}, status_code=409)
            job.running = True
            job.stage = f"rerolling_w{wid}"
            job.error = ""
        try:
            from rh_infinite.h3_infinite.cinema.director import CinemaLLMClient
            from rh_infinite.h3_infinite.cinema.runner import CinemaRunner
            from rh_infinite.h3_infinite.cinema.schema import StoryboardPlan

            plan = StoryboardPlan.load(sb)
            llm = None
            if _probe_llm_reachable(timeout_s=1.2):
                try:
                    llm = CinemaLLMClient(timeout_s=30.0)
                except Exception:
                    llm = None
            eff_backend, _ = _resolve_safe_backend(req.backend if req else "auto")
            eff_tier = (req.tier if (req and req.tier) else getattr(plan.spec, "quality_tier", "3+3")) or "3+3"
            runner = CinemaRunner(backend=eff_backend, tier=eff_tier, model_server_url=ms_url, llm_client=llm)
            res = runner.reroll_single_window(
                plan,
                pdir,
                window_id=wid,
                new_seed=req.seed if req else None,
            )
            return JSONResponse(
                {**res, "storyboard": _decorate_plan_urls(pid, plan.to_dict(), pdir, uploads_dir=uploads_dir)}
            )
        except Exception as exc:
            with job.lock:
                job.error = str(exc)
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
        finally:
            with job.lock:
                job.running = False
                job.stage = "idle"

    @router.get("/api/v1/cinema/projects/{pid}/media/{rel_path:path}")
    def serve_media(pid: str, rel_path: str):
        try:
            pdir = _proj_dir(pid).resolve()
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        target = (pdir / rel_path).resolve()
        if not target.is_relative_to(pdir) or target == pdir or not target.is_file():
            return JSONResponse({"ok": False, "error": "media not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------
    # Unified 5-Second Single-Shot Fast Video API (Zero LLM Key, 0/1/9+3)
    # ------------------------------------------------------------------
    def _load_quick_disk_jobs() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for meta_p in sorted(quick_dir.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                out.append(m)
            except Exception:
                continue
        return out

    @router.get("/api/v1/video/quick/jobs")
    def list_quick_jobs():
        merged: dict[str, dict[str, Any]] = {}
        for m in _load_quick_disk_jobs():
            if m.get("job_id"):
                merged[m["job_id"]] = m
        with quick_lock:
            for jid, st in quick_jobs.items():
                merged[jid] = dict(st)
        ordered = sorted(merged.values(), key=lambda x: float(x.get("created_at") or 0.0), reverse=True)[:30]
        return JSONResponse({"ok": True, "jobs": ordered})

    @router.get("/api/v1/video/quick/jobs/{jid}")
    def get_quick_job(jid: str):
        safe = _SAFE_RE.sub("", jid)
        if not safe or safe != jid:
            return JSONResponse({"ok": False, "error": "invalid job id"}, status_code=400)
        with quick_lock:
            if safe in quick_jobs:
                return JSONResponse({"ok": True, "job": dict(quick_jobs[safe])})
        q_root = quick_dir.resolve()
        meta_p = (q_root / safe / "meta.json").resolve()
        if meta_p.is_relative_to(q_root) and meta_p.is_file():
            return JSONResponse({"ok": True, "job": json.loads(meta_p.read_text(encoding="utf-8"))})
        return JSONResponse({"ok": False, "error": "job not found"}, status_code=404)

    @router.get("/api/v1/video/quick/jobs/{jid}/file")
    def get_quick_job_file(jid: str, kind: str = "mp4"):
        safe = _SAFE_RE.sub("", jid)
        if not safe or safe != jid:
            return JSONResponse({"ok": False, "error": "invalid job id"}, status_code=400)
        fname = "thumb.jpg" if kind == "thumb" else "clip.mp4"
        q_root = quick_dir.resolve()
        target = (q_root / safe / fname).resolve()
        if not target.is_relative_to(q_root) or target == q_root or not target.is_file():
            return JSONResponse({"ok": False, "error": "file not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "no-store"})

    @router.delete("/api/v1/video/quick/jobs/{jid}")
    def delete_quick_job(jid: str):
        import shutil

        safe = _SAFE_RE.sub("", jid)
        if not safe or safe != jid:
            return JSONResponse({"ok": False, "error": "invalid job id"}, status_code=400)
        with quick_lock:
            st = quick_jobs.get(safe)
            if st and st.get("status") in ("queued", "running"):
                return JSONResponse({"ok": False, "error": "cannot delete while running"}, status_code=409)
            quick_jobs.pop(safe, None)
        q_root = quick_dir.resolve()
        jdir = (q_root / safe).resolve()
        if jdir.is_relative_to(q_root) and jdir != q_root and jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        return JSONResponse({"ok": True, "deleted": safe})

    @router.post("/api/v1/video/quick")
    def create_quick_video(req: QuickVideoReq):
        w, h = _ASPECT_BUCKETS.get(req.aspect_bucket, (1344, 768))
        steps = {"2+2": 4, "3+3": 6, "4+4": 8}.get(req.quality_tier, 6)
        eff_backend, _ = _resolve_safe_backend("auto")
        if eff_backend != "serve":
            return JSONResponse(
                {
                    "ok": False,
                    "error": "当前模型服务未就绪，请先确认 8 卡模型服务已启动",
                },
                status_code=503,
            )

        jid = f"q_{uuid.uuid4().hex[:8]}"
        jdir = quick_dir / jid
        jdir.mkdir(parents=True, exist_ok=True)
        eff_mode = req.mode
        host_assets = [] if eff_mode == "t2v" else _hosts_to_user_assets(req.host_ids)
        eff_images = [] if eff_mode == "t2v" else (list(req.images)[:1] if eff_mode == "i2v" else list(req.images)[:9])
        eff_videos = [] if eff_mode in ("t2v", "i2v") else list(req.videos)[:3]
        eff_audios = [] if eff_mode == "t2v" else (list(req.audios)[:1] if eff_mode == "i2v" else list(req.audios)[:3])
        eff_vid_audio = list(req.video_include_audio or [])

        state: dict[str, Any] = {
            "job_id": jid,
            "status": "queued",
            "stage": "准备参考素材",
            "progress": 5,
            "est_gen_s": {4: 7.0, 6: 10.0, 8: 13.5}.get(steps, 10.0),
            "gen_started_at": 0.0,
            "mode": eff_mode,
            "prompt": req.prompt.strip(),
            "aspect_bucket": req.aspect_bucket,
            "width": w,
            "height": h,
            "quality_tier": req.quality_tier,
            "steps": steps,
            "host_ids": [] if eff_mode == "t2v" else list(req.host_ids),
            "images": eff_images,
            "videos": eff_videos,
            "video_include_audio": eff_vid_audio,
            "audios": eff_audios,
            "ref_summary": "",
            "created_at": time.time(),
            "elapsed_s": 0.0,
            "mp4_url": "",
            "thumb_url": "",
            "error": "",
        }
        with quick_lock:
            quick_jobs[jid] = state
            if len(quick_jobs) > MAX_CACHED_JOBS:
                for old_jid in list(quick_jobs.keys()):
                    if len(quick_jobs) <= MAX_CACHED_JOBS:
                        break
                    if old_jid != jid and quick_jobs[old_jid].get("status") not in ("queued", "running"):
                        quick_jobs.pop(old_jid, None)

        def _save_meta() -> None:
            try:
                with quick_lock:
                    snap = dict(state)
                atomic_write_json(jdir / "meta.json", snap)
            except Exception:
                pass

        _save_meta()

        def _worker() -> None:
            from PIL import Image
            from rh_infinite.h3_infinite.cinema.compiler import compile_window_prompt_and_refs
            from rh_infinite.h3_infinite.cinema.mastering import save_shot_artifacts
            from rh_infinite.h3_infinite.cinema.schema import (
                AssetRecord,
                AssetRegistry,
                AudioRefBinding,
                DialogueTurn,
                ProjectSpec,
                VideoRefBinding,
                VisualRefBinding,
                WindowPlan,
                WindowRefManifest,
            )

            t0 = time.perf_counter()
            client = H3ServerClient(base_url=ms_url, timeout_s=240.0)
            owner = f"quick_{jid}_{os.getpid()}"
            acquired = False
            handles: list[str] = []
            try:
                state["status"] = "running"
                state["stage"] = "组装参考与提示词"
                state["progress"] = 12
                _save_meta()

                reg = AssetRegistry()
                vis_bindings: list[VisualRefBinding] = []
                vid_bindings: list[VideoRefBinding] = []
                aud_bindings: list[AudioRefBinding] = []
                subject_names: list[str] = []
                first_speaker_asset_id = ""
                max_imgs = 0 if eff_mode == "t2v" else (1 if eff_mode == "i2v" else 9)
                max_vids = 0 if eff_mode in ("t2v", "i2v") else 3
                max_auds = 0 if eff_mode == "t2v" else (1 if eff_mode == "i2v" else 3)

                # 1) Legacy host_ids (only when caller used host_ids rather than ordered images/audios)
                for ha in host_assets:
                    aid = ha["asset_id"]
                    if ha["kind"] == "image" and len(vis_bindings) < max_imgs:
                        reg.add(
                            AssetRecord(
                                asset_id=aid,
                                name=ha["name"],
                                kind="image",
                                category="character",
                                desc_en=ha["desc_en"],
                                voice_desc_en=ha.get("voice_desc_en", ""),
                                path=ha["path"],
                                status="user_locked",
                                priority="hero",
                                linked_voice_asset_id=ha.get("linked_voice_asset_id", ""),
                            )
                        )
                        vis_bindings.append(
                            VisualRefBinding(
                                asset_id=aid,
                                role="subject",
                                subject_name=ha["name"],
                                retention="fully_preserved",
                                priority="hero",
                                retention_detail=f"Preserve {ha['name']}'s exact facial identity, hair, and outfit.",
                            )
                        )
                        subject_names.append(ha["name"])
                        if not first_speaker_asset_id:
                            first_speaker_asset_id = aid
                    elif ha["kind"] == "audio" and len(aud_bindings) < max_auds:
                        reg.add(
                            AssetRecord(
                                asset_id=aid,
                                name=ha["name"],
                                kind="audio",
                                category="voice",
                                desc_en=ha["desc_en"],
                                voice_desc_en=ha.get("voice_desc_en", ""),
                                path=ha["path"],
                                status="user_locked",
                                priority="hero",
                            )
                        )
                        spk_idx = len(aud_bindings) + 1
                        aud_bindings.append(
                            AudioRefBinding(
                                asset_id=aid,
                                speaker_id=f"S{spk_idx}",
                                subject_asset_id=ha.get("subject_asset_id", ""),
                                retention="reference",
                            )
                        )

                # 2) Ordered images (supports file path OR `host:<host_id>` token; exact 1:1 with @图1..@图9 + first_frame/last_frame roles)
                for idx_i, p_str in enumerate(eff_images):
                    if len(vis_bindings) >= max_imgs:
                        break
                    info = _resolve_ordered_ref(p_str, kind="image")
                    if not info:
                        continue
                    aid = f"u_img_{len(vis_bindings) + 1}"
                    nm = info["name"] or f"RefSubject{len(vis_bindings) + 1}"
                    raw_role = str(req.image_roles[idx_i]).strip().lower() if idx_i < len(req.image_roles) else "subject"
                    eff_role = raw_role if raw_role in ("first_frame", "last_frame") else "subject"
                    eff_cat = eff_role if eff_role in ("first_frame", "last_frame") else ("character" if (info.get("host_id") or len(vis_bindings) == 0) else "location")
                    reg.add(
                        AssetRecord(
                            asset_id=aid,
                            name=nm,
                            kind="image",
                            category=eff_cat,  # type: ignore[arg-type]
                            desc_en=info["desc_en"],
                            voice_desc_en=info.get("voice_desc_en", ""),
                            path=info["path"],
                            status="user_locked",
                            priority=("hero" if eff_role in ("first_frame", "last_frame") or len(vis_bindings) < 2 else "aux"),
                        )
                    )
                    # Keep role='subject' for normal ordered slots; preserve explicit first_frame/last_frame keyframe roles
                    vis_bindings.append(
                        VisualRefBinding(
                            asset_id=aid,
                            role=eff_role,
                            subject_name=nm,
                            retention=("fully_preserved" if eff_role in ("first_frame", "last_frame") or len(vis_bindings) < 2 else "partially_preserved"),
                            priority=("hero" if eff_role in ("first_frame", "last_frame") or len(vis_bindings) < 2 else "aux"),
                            retention_detail="Preserve visual identity, lighting, and key details cleanly.",
                        )
                    )
                    if eff_role not in ("first_frame", "last_frame"):
                        subject_names.append(nm)
                        if not first_speaker_asset_id:
                            first_speaker_asset_id = aid

                # 3) Ordered videos (cap 3; honors explicit video_include_audio toggles)
                resolved_vid_inc: list[bool] = []
                for idx_v, p_str in enumerate(eff_videos):
                    if len(vid_bindings) >= max_vids:
                        break
                    info = _resolve_ordered_ref(p_str, kind="video")
                    if not info:
                        continue
                    aid = f"u_vid_{len(vid_bindings) + 1}"
                    inc_aud = (
                        bool(eff_vid_audio[idx_v])
                        if idx_v < len(eff_vid_audio)
                        else (len(eff_audios) == 0 and len(aud_bindings) == 0)
                    )
                    resolved_vid_inc.append(inc_aud)
                    reg.add(
                        AssetRecord(
                            asset_id=aid,
                            name=f"MotionRef{len(vid_bindings) + 1}",
                            kind="video",
                            category="motion",
                            desc_en=info["desc_en"],
                            path=info["path"],
                            status="user_locked",
                            priority="hero",
                        )
                    )
                    vid_bindings.append(
                        VideoRefBinding(
                            asset_id=aid,
                            role="motion",
                            retention="reference",
                            usage="natural camera pacing and subject motion reference",
                            include_audio=inc_aud,
                        )
                    )

                # 4) Ordered audios (supports file path OR `host:<host_id>` token; cap 3)
                for idx_a, p_str in enumerate(eff_audios):
                    if len(aud_bindings) >= max_auds:
                        break
                    info = _resolve_ordered_ref(p_str, kind="audio")
                    if not info:
                        continue
                    aid = f"u_aud_{len(aud_bindings) + 1}"
                    reg.add(
                        AssetRecord(
                            asset_id=aid,
                            name=info["name"] or f"VoiceRef{len(aud_bindings) + 1}",
                            kind="audio",
                            category="voice",
                            desc_en=info["desc_en"],
                            voice_desc_en=info.get("voice_desc_en") or "natural clear reference voice",
                            path=info["path"],
                            status="user_locked",
                            priority="hero",
                        )
                    )
                    spk_idx = len(aud_bindings) + 1
                    aud_bindings.append(
                        AudioRefBinding(
                            asset_id=aid,
                            speaker_id=f"S{spk_idx}",
                            subject_asset_id=first_speaker_asset_id,
                            retention="reference",
                        )
                    )

                manifest = WindowRefManifest(visuals=vis_bindings, videos=vid_bindings, audios=aud_bindings)
                manifest.enforce_9plus3_limits()
                resolved_vid_inc = [bool(v.include_audio) for v in manifest.videos]

                user_prompt = req.prompt.strip()
                rewritten_prompt = _rewrite_at_mentions(
                    user_prompt,
                    n_img=len(manifest.visuals),
                    n_vid=len(manifest.videos),
                    video_include_audio=resolved_vid_inc,
                    n_aud=len(manifest.audios),
                )
                is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in user_prompt)
                spoken = _extract_dialogue_line(user_prompt)
                has_voice = bool(aud_bindings)
                if not spoken and has_voice and is_zh and len(user_prompt) <= 45 and any(k in user_prompt for k in ("说", "讲", "欢迎", "大家", "你好")):
                    spoken = user_prompt

                # Ensure every bound <Subject k> appears cleanly in visual_beat for compiler firewall grounding
                missing_tags: list[str] = []
                for k_idx, nm in enumerate(subject_names, start=1):
                    s_tag = f"<Subject {k_idx}>"
                    if s_tag not in rewritten_prompt and (not nm or nm not in rewritten_prompt):
                        missing_tags.append(s_tag)
                beat_prefix = f"Featuring {', '.join(missing_tags)}. " if missing_tags else ""
                vid_hint = (
                    " Natural motion and pacing follow <Video 1>."
                    if (vid_bindings and "<Video 1>" not in rewritten_prompt)
                    else ""
                )
                visual_beat = f"{beat_prefix}{rewritten_prompt}{vid_hint}"

                turns: list[DialogueTurn] = []
                audio_mode = "silent_or_foley"
                if spoken:
                    audio_mode = "on_screen_speech"
                    turns = [
                        DialogueTurn(
                            speaker_id="S1",
                            speaker_asset_id=first_speaker_asset_id,
                            lang="zh" if is_zh else "en",
                            line=spoken,
                        )
                    ]

                spec = ProjectSpec(
                    project_id=jid,
                    title=user_prompt[:32],
                    prompt=user_prompt,
                    lang="zh" if is_zh else "en",
                    width=w,
                    height=h,
                    steps=steps,
                    quality_tier=req.quality_tier,
                )
                win = WindowPlan(
                    window_id=0,
                    scene_id="s1",
                    shot_id="sh01",
                    transition_in="CUT",
                    latent_frames=min(37, int(req.latent_frames)),
                    seed=int(req.seed),
                    audio_mode=audio_mode,  # type: ignore[arg-type]
                    lighting_style="The target video is crisp cinematic 35mm live-action footage with balanced natural lighting, clean focus, rich contrast, and coherent motion.",
                    visual_beat=visual_beat,
                    dialogue_turns=turns,
                    soundscape="Clean realistic environmental acoustics and crisp natural audio.",
                    music="N/A",
                    refs=manifest,
                )
                cw = compile_window_prompt_and_refs(win, registry=reg, spec=spec, next_window_transition="CUT")
                if not cw.is_valid:
                    raise RuntimeError(f"提示词校验未通过: {cw.errors}")

                n_img = len(vis_bindings)
                n_vid = len(vid_bindings)
                n_aud = len(aud_bindings)
                if n_img == 0 and n_vid == 0 and n_aud == 0:
                    state["ref_summary"] = "纯文字生成"
                else:
                    parts = []
                    if n_img:
                        parts.append(f"{n_img}图")
                    if n_vid:
                        parts.append(f"{n_vid}视频")
                    if n_aud:
                        parts.append(f"{n_aud}声纹")
                    state["ref_summary"] = "+".join(parts)

                state["stage"] = "连接 8 卡算力引擎"
                state["progress"] = 22
                _save_meta()
                client.acquire_lease(owner=owner, role="cinema", preempt=True, timeout_s=35.0)
                acquired = True

                state["stage"] = "编码多模态参考前缀"
                state["progress"] = 38
                _save_meta()
                pfx = client.encode_prefix(
                    references=cw.ref_specs,
                    width=w,
                    height=h,
                    target_t=1536,
                    owner=owner,
                    cache_namespace="cinema",
                )
                has_any_audio_ref = any(
                    (r.kind == "audio") or (r.kind == "video" and r.include_video_audio) for r in cw.ref_specs
                )

                state["stage"] = f"正在生成音画 ({steps} 步全精度)"
                state["progress"] = 55
                state["gen_started_at"] = time.time()
                _save_meta()
                res = client.generate_window(
                    owner=owner,
                    prefix_id=pfx["prefix_id"],
                    prompt=cw.prompt,
                    width=w,
                    height=h,
                    latent_frames=min(37, int(req.latent_frames)),
                    seed=int(req.seed),
                    transition="CUT",
                    parent_handle_id=None,
                    is_last=True,
                    uses_audio_ref=has_any_audio_ref,
                    sparse_mode="off",
                    steps=steps,
                    stabilize={
                        "enable_spectral_cov": False,
                        "spectral_blend": 0.0,
                        "profile": "stunt",
                        "apply_deflicker": False,
                        "deflicker_reset": True,
                    },
                    zero_copy_pooled=False,
                    engine_kwargs={"tier": req.quality_tier},
                )
                if res.handle_id:
                    handles.append(res.handle_id)
                assert res.rgb is not None and res.wav is not None

                state["stage"] = "导出高清 MP4"
                state["progress"] = 93
                _save_meta()
                saved = save_shot_artifacts(
                    project_dir=jdir,
                    win=win,
                    rgb=res.rgb,
                    wav=res.wav,
                    sr=res.sample_rate,
                    audio_cut_frames=0,
                )
                Path(saved["preview_mp4"]).replace(jdir / "clip.mp4")
                mid_frame = res.rgb[len(res.rgb) // 2]
                Image.fromarray(mid_frame).save(jdir / "thumb.jpg", quality=90)

                with quick_lock:
                    state["status"] = "done"
                    state["stage"] = "已完成"
                    state["progress"] = 100
                    state["elapsed_s"] = round(time.perf_counter() - t0, 2)
                    state["mp4_url"] = f"/api/v1/video/quick/jobs/{jid}/file?kind=mp4"
                    state["thumb_url"] = f"/api/v1/video/quick/jobs/{jid}/file?kind=thumb"
                _save_meta()
            except Exception as exc:
                with quick_lock:
                    state["status"] = "error"
                    state["stage"] = "生成失败"
                    state["error"] = str(exc)
                    state["elapsed_s"] = round(time.perf_counter() - t0, 2)
                _save_meta()
            finally:
                if handles:
                    try:
                        client.release_handles(handles)
                    except Exception:
                        pass
                if acquired:
                    try:
                        client.release_lease(owner=owner)
                    except Exception:
                        pass
                client.close()

        threading.Thread(target=_worker, daemon=True, name=f"quick-video-{jid}").start()
        with quick_lock:
            initial_snap = dict(state)
        return JSONResponse({"ok": True, "job": initial_snap})

    return router
