"""Low-Friction First-Principles Cinema Director v4.1 (`director.py`).

Takes a SINGLE natural-language prompt (plus optional user-uploaded 0..9 images / 0..3 videos / 0..3 audios)
and produces a complete, firewall-validated `StoryboardPlan`:
  1. Genre & Official MiniMax-H3 Style Skill Router (all 8 installed official H3 style skills).
  2. Single-Pass Atomic `MasterDirector` (`<= 30s` or `fixed_window_count <= 6`):
     ONE LLM call emitting `global_bible` (style, ref_contracts + banned_terms, non-uploaded assets,
     3D spatial staging & camera plan) IMMEDIATELY followed by coupled `windows[0..N-1]`.
  3. 2-Tier Fallback (`Showrunner` -> `ShotDirector`) for longform multi-scene films (`> 30s`).
  4. `<5ms` Deterministic Firewall (`compiler.py`) + AT MOST 1 surgical LLM repair call ONLY when
     a hard violation is detected (0 extra calls on clean plans!).

Configured strictly via `.env` / environment variables (`H3_LLM_BASE_URL`, `H3_LLM_API_KEY`, `H3_LLM_MODEL`)
using `rh_infinite.common.env_loader`. Zero hardcoded private endpoints or private model tags.
"""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rh_infinite.common.json_utils import extract_json_object
from .official_skill import OfficialSkillPack, load_official_h3_skills
from rh_infinite.common.config import BUCKET_SPECS
from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present

from ..core.omni_ref import VALID_LATENT_FRAMES
from .compiler import CompiledWindow, compile_window_prompt_and_refs
from .schema import (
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

from .llm_client import CinemaLLMClient, detect_prompt_language
from .prompts import (
    FIREWALL_REPAIR_SYSTEM,
    MASTER_DIRECTOR_SYSTEM,
    SHOT_DIRECTOR_SYSTEM,
    SHOWRUNNER_SYSTEM,
)
from .routing import STYLE_SKILL_RULES, route_genre_and_skill

def _safe_id(raw: str, prefix: str, idx: int) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    return cleaned or f"{prefix}_{idx:02d}"


def _clean_banned_terms(raw_terms: Any) -> list[str]:
    if not isinstance(raw_terms, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for t in raw_terms:
        s = str(t or "").strip()
        low = s.lower()
        if len(s) >= 4 and " " in s and low not in seen:
            seen.add(low)
            out.append(s)
        elif len(s) >= 6 and low not in seen and low not in {
            "white", "black", "silver", "yellow", "orange", "purple", "golden",
        }:
            seen.add(low)
            out.append(s)
    return out


class CinemaDirector:
    """Low-Friction First-Principles Cinema Director v4.1 (Atomic MasterDirector + <5ms Firewall)."""

    def __init__(
        self,
        llm: CinemaLLMClient | None = None,
        skill_pack: OfficialSkillPack | None = None,
    ) -> None:
        self.llm = llm or CinemaLLMClient()
        self.skill_pack = skill_pack or load_official_h3_skills()

    def _register_bible_assets(
        self,
        bible: dict[str, Any],
        registry: AssetRegistry,
    ) -> dict[str, list[str]]:
        ref_banned_map: dict[str, list[str]] = {}
        for rc in bible.get("ref_contracts") or []:
            if isinstance(rc, dict):
                aid = str(rc.get("asset_id") or "").strip()
                if aid:
                    ref_banned_map[aid] = _clean_banned_terms(rc.get("banned_terms"))

        for idx, ch in enumerate(bible.get("characters", [])[:6], start=1):
            cid = _safe_id(ch.get("asset_id"), "char", idx)
            vid = f"voice_{cid}"
            existing = registry.get(cid)
            if existing is None:
                registry.add(
                    AssetRecord(
                        asset_id=cid,
                        name=str(ch.get("name") or f"Character {idx}"),
                        kind="image",
                        category="character",
                        desc_en=str(ch.get("desc_en") or ""),
                        desc_zh=str(ch.get("desc_zh") or ""),
                        voice_desc_en=str(ch.get("voice_desc_en") or "clear, natural expressive voice"),
                        status="pending_bootstrap",
                        priority="hero",
                        linked_voice_asset_id=vid,
                    )
                )
            else:
                if not existing.linked_voice_asset_id:
                    existing.linked_voice_asset_id = vid
                if not existing.desc_en:
                    existing.desc_en = str(ch.get("desc_en") or "")
                if ch.get("voice_desc_en") and not existing.voice_desc_en:
                    existing.voice_desc_en = str(ch.get("voice_desc_en") or "")
            if registry.get(vid) is None:
                registry.add(
                    AssetRecord(
                        asset_id=vid,
                        name=f"{ch.get('name') or cid} Voice",
                        kind="audio",
                        category="voice",
                        desc_en=str(ch.get("voice_desc_en") or "clear natural voice timbre"),
                        voice_desc_en=str(ch.get("voice_desc_en") or "clear natural voice timbre"),
                        status="pending_bootstrap",
                        priority="hero",
                    )
                )

        for idx, loc in enumerate(bible.get("locations", [])[:4], start=1):
            lid = _safe_id(loc.get("asset_id"), "loc", idx)
            if registry.get(lid) is None:
                registry.add(
                    AssetRecord(
                        asset_id=lid,
                        name=str(loc.get("name") or f"Location {idx}"),
                        kind="image",
                        category="location",
                        desc_en=str(loc.get("desc_en") or ""),
                        desc_zh=str(loc.get("desc_zh") or ""),
                        status="pending_bootstrap",
                        priority="aux",
                        metadata={"soundscape_en": str(loc.get("soundscape_en") or "")},
                    )
                )

        for idx, pr in enumerate(bible.get("props", [])[:4], start=1):
            pid = _safe_id(pr.get("asset_id"), "prop", idx)
            if registry.get(pid) is None:
                registry.add(
                    AssetRecord(
                        asset_id=pid,
                        name=str(pr.get("name") or f"Prop {idx}"),
                        kind="image",
                        category="prop",
                        desc_en=str(pr.get("desc_en") or ""),
                        desc_zh=str(pr.get("desc_zh") or ""),
                        status="pending_bootstrap",
                        priority="hero",
                    )
                )
        return ref_banned_map

    def _parse_raw_windows(
        self,
        raw_wins: list[dict[str, Any]],
        *,
        scene_id: str,
        default_soundscape: str,
        default_music: str,
        registry: AssetRegistry,
        spec: ProjectSpec,
        ref_banned_map: dict[str, list[str]],
        first_seen_assets: set[str],
        win_counter_start: int,
    ) -> list[WindowPlan]:
        out: list[WindowPlan] = []
        win_counter = win_counter_start
        for local_i, rw in enumerate(raw_wins):
            refs_raw = rw.get("refs") or {}
            visuals: list[VisualRefBinding] = []
            seen_v: set[str] = set()
            for v in refs_raw.get("visuals") or []:
                aid = str(v.get("asset_id") or "")
                if aid in registry.assets and registry.assets[aid].kind == "image" and aid not in seen_v:
                    seen_v.add(aid)
                    ret = str(v.get("retention") or "fully_preserved")
                    if ret not in ("fully_preserved", "partially_preserved", "weak_reference"):
                        ret = "partially_preserved"
                    b_terms = _clean_banned_terms(v.get("banned_terms"))
                    if ret == "partially_preserved" and not b_terms and aid in ref_banned_map:
                        b_terms = list(ref_banned_map[aid])
                    elif ret == "fully_preserved":
                        b_terms = []
                    rec_cat = registry.assets[aid].category
                    raw_role = str(v.get("role") or "subject")
                    if rec_cat in ("first_frame", "last_frame"):
                        raw_role = rec_cat
                        ret = "fully_preserved"
                    visuals.append(
                        VisualRefBinding(
                            asset_id=aid,
                            role=raw_role,
                            subject_name=registry.assets[aid].name,
                            retention=ret,  # type: ignore[arg-type]
                            usage=str(v.get("usage") or registry.assets[aid].desc_en),
                            retention_detail=str(v.get("retention_detail") or ""),
                            banned_terms=b_terms,
                            priority=("hero" if raw_role in ("first_frame", "last_frame") else str(v.get("priority") or registry.assets[aid].priority)),  # type: ignore[arg-type]
                        )
                    )
            if not visuals:
                for ua_id, ua_rec in registry.assets.items():
                    if ua_rec.status == "user_locked" and ua_rec.kind == "image" and ua_rec.category not in ("first_frame", "last_frame"):
                        visuals.append(
                            VisualRefBinding(
                                asset_id=ua_id,
                                role="subject",
                                subject_name=ua_rec.name,
                                retention="partially_preserved" if ref_banned_map.get(ua_id) else "fully_preserved",
                                usage=ua_rec.desc_en,
                                banned_terms=list(ref_banned_map.get(ua_id, [])),
                                priority="hero",
                            )
                        )

            vb_low = (str(rw.get("visual_beat") or "") + " " + str(rw.get("window_summary") or "")).lower()
            is_depicted_media = bool(
                re.search(r"\b(?:polaroid|photograph|photo|instant\s+print|developing\s+print|mirror|reflection|selfie)\b", vb_low)
            )
            for aid, rec in registry.assets.items():
                if aid in seen_v or rec.kind != "image":
                    continue
                if is_depicted_media and rec.category == "character":
                    seen_v.add(aid)
                    visuals.append(
                        VisualRefBinding(
                            asset_id=aid,
                            role="subject",
                            subject_name=rec.name,
                            retention="fully_preserved",
                            usage=f"{rec.name} depicted inside the photograph/reflection",
                            retention_detail=f"{rec.name}'s exact facial identity and appearance are preserved inside the depicted image.",
                            priority="hero",
                        )
                    )
                    continue
                if (
                    rec.category in ("character", "prop")
                    and rec.status == "pending_bootstrap"
                    and rec.name
                    and len(rec.name) >= 3
                    and rec.name.lower() in vb_low
                ):
                    seen_v.add(aid)
                    visuals.append(
                        VisualRefBinding(
                            asset_id=aid,
                            role="prop" if rec.category == "prop" else "subject",
                            subject_name=rec.name,
                            retention="fully_preserved",
                            usage=rec.desc_en or rec.name,
                            priority=rec.priority,
                        )
                    )

            videos: list[VideoRefBinding] = []
            seen_vd: set[str] = set()
            for vd in refs_raw.get("videos") or []:
                aid = str(vd.get("asset_id") or "")
                if aid in registry.assets and registry.assets[aid].kind == "video" and aid not in seen_vd:
                    seen_vd.add(aid)
                    rec_vd = registry.assets[aid]
                    inc_raw = vd.get("include_audio")
                    inc_aud = bool(inc_raw) if inc_raw is not None else bool((rec_vd.metadata or {}).get("include_audio", False))
                    videos.append(
                        VideoRefBinding(
                            asset_id=aid,
                            role=str(vd.get("role") or "motion"),
                            retention="reference",
                            usage=str(vd.get("usage") or rec_vd.desc_en),
                            include_audio=inc_aud,
                        )
                    )
            # Fallback: never silently drop user-locked reference videos omitted by the LLM director.
            for ua_id, ua_rec in registry.assets.items():
                if ua_rec.status == "user_locked" and ua_rec.kind == "video" and ua_id not in seen_vd:
                    seen_vd.add(ua_id)
                    videos.append(
                        VideoRefBinding(
                            asset_id=ua_id,
                            role="motion",
                            retention="reference",
                            usage=ua_rec.desc_en or "natural camera pacing and subject motion reference",
                            include_audio=bool((ua_rec.metadata or {}).get("include_audio", False)),
                        )
                    )

            audios: list[AudioRefBinding] = []
            seen_au: set[str] = set()
            for a in refs_raw.get("audios") or []:
                aid = str(a.get("asset_id") or "")
                if aid in registry.assets and registry.assets[aid].kind == "audio" and aid not in seen_au:
                    seen_au.add(aid)
                    audios.append(
                        AudioRefBinding(
                            asset_id=aid,
                            speaker_id=str(a.get("speaker_id") or f"S{len(audios) + 1}"),
                            subject_asset_id=str(a.get("subject_asset_id") or ""),
                            retention="reference",
                            usage=str(a.get("usage") or registry.assets[aid].voice_desc_en),
                        )
                    )

            turns: list[DialogueTurn] = []
            for dt_raw in rw.get("dialogue_turns") or []:
                line = str(dt_raw.get("line") or "").strip()
                if not line:
                    continue
                sp_aid = str(dt_raw.get("speaker_asset_id") or "")
                turns.append(
                    DialogueTurn(
                        speaker_id=str(dt_raw.get("speaker_id") or f"S{len(turns) + 1}"),
                        speaker_asset_id=sp_aid,
                        lang=str(dt_raw.get("lang") or spec.lang),
                        line=line,
                        delivery=str(dt_raw.get("delivery") or "natural, clear"),
                        off_screen=bool(dt_raw.get("off_screen", False)),
                    )
                )
                ch_rec = registry.get(sp_aid)
                if ch_rec and ch_rec.linked_voice_asset_id and ch_rec.linked_voice_asset_id in registry.assets:
                    vaid = ch_rec.linked_voice_asset_id
                    if not any(x.asset_id == vaid for x in audios) and len(audios) < 3:
                        audios.append(
                            AudioRefBinding(
                                asset_id=vaid,
                                speaker_id=str(dt_raw.get("speaker_id") or f"S{len(audios) + 1}"),
                                subject_asset_id=sp_aid,
                                retention="reference",
                                usage=registry.assets[vaid].voice_desc_en or f"voice timbre for {ch_rec.name}",
                            )
                        )

            audio_mode = str(rw.get("audio_mode") or ("on_screen_speech" if turns else "silent_or_foley"))
            if audio_mode in ("silent_or_foley", "bgm_vocals_only"):
                turns = []
                audios = []
            elif not audios:
                # Fallback: bind user-locked reference audios omitted by LLM on speaking windows.
                for ua_id, ua_rec in registry.assets.items():
                    if ua_rec.status == "user_locked" and ua_rec.kind == "audio" and ua_id not in seen_au:
                        seen_au.add(ua_id)
                        audios.append(
                            AudioRefBinding(
                                asset_id=ua_id,
                                speaker_id=f"S{len(audios) + 1}",
                                subject_asset_id=turns[0].speaker_asset_id if turns else "",
                                retention="reference",
                                usage=ua_rec.voice_desc_en or ua_rec.desc_en or "natural clear reference voice",
                            )
                        )

            manifest = WindowRefManifest(visuals=visuals, videos=videos, audios=audios)
            manifest.enforce_9plus3_limits()

            lt = int(rw.get("latent_frames") or 37)
            lt = min(VALID_LATENT_FRAMES, key=lambda x: abs(x - lt))
            trans = "CUT" if local_i == 0 else (str(rw.get("transition_in") or "CUT").upper())
            if trans not in ("CUT", "CONTINUE"):
                trans = "CUT"
            if rw.get("sub_shots") or "[Shot 2]" in str(rw.get("visual_beat") or ""):
                trans = "CUT"
            # CONTINUE discards DECODE_CUT=17 overlap frames; promote default T=37 -> T=42 so every
            # CONTINUE window still emits a full ~5.0s (119f / 124f tail) without adding extra cuts!
            if trans == "CONTINUE" and lt == 37:
                lt = 42

            harvest_list: list[str] = []
            for vb in manifest.visuals:
                if vb.asset_id not in first_seen_assets:
                    harvest_list.append(vb.asset_id)
                    first_seen_assets.add(vb.asset_id)
            for ab in manifest.audios:
                if ab.asset_id not in first_seen_assets and turns:
                    harvest_list.append(ab.asset_id)
                    first_seen_assets.add(ab.asset_id)

            raw_sub = rw.get("sub_shots") or []
            clean_sub: list[dict[str, str]] = []
            for ss in raw_sub:
                if isinstance(ss, dict) and str(ss.get("description") or "").strip():
                    clean_sub.append(
                        {
                            "time_s": str(ss.get("time_s") or "00:02.500").strip(),
                            "description": str(ss.get("description") or "").strip(),
                        }
                    )

            raw_j = rw.get("j_cut_ms")
            eff_j_cut = max(0, min(250, int(raw_j))) if (raw_j is not None and local_i > 0 and trans == "CUT") else 0

            wplan = WindowPlan(
                window_id=win_counter,
                scene_id=scene_id,
                shot_id=str(rw.get("shot_id") or f"{scene_id}_sh{local_i + 1:02d}"),
                transition_in=trans,  # type: ignore[arg-type]
                latent_frames=lt,
                audio_mode=audio_mode,  # type: ignore[arg-type]
                framing=str(rw.get("framing") or "medium"),
                subject_facing=str(rw.get("subject_facing") or ""),
                window_summary=str(rw.get("window_summary") or ""),
                opening_state=str(rw.get("opening_state") or ""),
                visual_beat=str(rw.get("visual_beat") or ""),
                sub_shots=clean_sub,
                camera_motion=str(rw.get("camera_motion") or ""),
                lighting_style=str(rw.get("lighting_style") or spec.visual_style_en),
                continuity_handoff=str(rw.get("continuity_handoff") or ""),
                dialogue_turns=turns,
                soundscape=str(rw.get("soundscape") or default_soundscape),
                music=str(rw.get("music") or default_music or "N/A"),
                refs=manifest,
                bootstrap_harvest_assets=harvest_list,
                hero_shot=bool(rw.get("hero_shot", False)) or bool(harvest_list),
                j_cut_ms=eff_j_cut,
                seed=1000 + win_counter * 17,
            )
            out.append(wplan)
            win_counter += 1
        return out

    @staticmethod
    def _apply_keyframe_bindings(windows: list[WindowPlan], registry: AssetRegistry) -> None:
        """Pin user-locked `first_frame` strictly to window 0 and `last_frame` strictly to final window."""
        if not windows:
            return
        ff_recs = [r for r in registry.assets.values() if r.status == "user_locked" and r.kind == "image" and r.category == "first_frame"]
        lf_recs = [r for r in registry.assets.values() if r.status == "user_locked" and r.kind == "image" and r.category == "last_frame"]
        if not ff_recs and not lf_recs:
            return
        ff_ids = {r.asset_id for r in ff_recs}
        lf_ids = {r.asset_id for r in lf_recs}
        last_idx = len(windows) - 1
        for i, win in enumerate(windows):
            kept = [v for v in win.refs.visuals if v.asset_id not in ff_ids and v.asset_id not in lf_ids]
            if i == 0 and ff_recs:
                kept = [
                    VisualRefBinding(
                        asset_id=r.asset_id,
                        role="first_frame",
                        subject_name=r.name,
                        retention="fully_preserved",
                        usage=r.desc_en or "opening first frame reference",
                        priority="hero",
                    )
                    for r in ff_recs
                ] + kept
            if i == last_idx and lf_recs:
                kept = kept + [
                    VisualRefBinding(
                        asset_id=r.asset_id,
                        role="last_frame",
                        subject_name=r.name,
                        retention="fully_preserved",
                        usage=r.desc_en or "closing last frame reference",
                        priority="hero",
                    )
                    for r in lf_recs
                ]
            win.refs.visuals = kept
            win.refs.enforce_9plus3_limits()

    def _compile_all_windows(
        self,
        windows: list[WindowPlan],
        *,
        registry: AssetRegistry,
        spec: ProjectSpec,
    ) -> list[CompiledWindow]:
        compiled: list[CompiledWindow] = []
        active_chain_style = ""
        for i, w in enumerate(windows):
            if i == 0 or w.transition_in != "CONTINUE":
                active_chain_style = w.lighting_style or spec.visual_style_en
            else:
                if not w.opening_state.strip() and windows[i - 1].continuity_handoff.strip():
                    w.opening_state = windows[i - 1].continuity_handoff.strip()
            nxt = windows[i + 1].transition_in if i + 1 < len(windows) else "CUT"
            cw = compile_window_prompt_and_refs(
                w,
                registry=registry,
                spec=spec,
                next_window_transition=nxt,
                chain_style_header=active_chain_style if w.transition_in == "CONTINUE" else "",
            )
            w.compiled_prompt = cw.prompt
            compiled.append(cw)
        return compiled

    def _run_surgical_repair_if_needed(
        self,
        windows: list[WindowPlan],
        compiled: list[CompiledWindow],
        *,
        registry: AssetRegistry,
        spec: ProjectSpec,
        ref_contracts: list[dict[str, Any]],
    ) -> tuple[list[CompiledWindow], bool, float]:
        failing: list[dict[str, Any]] = []
        for w, cw in zip(windows, compiled):
            if cw.errors:
                failing.append(
                    {
                        "window_id": w.window_id,
                        "transition_in": w.transition_in,
                        "firewall_errors": list(cw.errors),
                        "window_summary": w.window_summary,
                        "opening_state": w.opening_state,
                        "lighting_style": w.lighting_style,
                        "visual_beat": w.visual_beat,
                        "sub_shots": w.sub_shots,
                        "camera_motion": w.camera_motion,
                        "continuity_handoff": w.continuity_handoff,
                    }
                )
        if not failing:
            return compiled, False, 0.0

        char_names = {
            aid: rec.name for aid, rec in registry.assets.items() if rec.kind == "image" and rec.category == "character"
        }
        repair_user = (
            f"Original Creative Prompt:\n{spec.prompt}\n\n"
            f"Locked Visual Style Bible:\n{spec.visual_style_en}\n\n"
            f"Active Character Names:\n{json.dumps(char_names, ensure_ascii=False, indent=2)}\n\n"
            f"Reference Contracts:\n{json.dumps(ref_contracts, ensure_ascii=False, indent=2)}\n\n"
            f"Failing Windows Requiring Surgical Repair:\n{json.dumps(failing, ensure_ascii=False, indent=2)}"
        )
        rep_json, rep_dt = self.llm.chat_json(
            FIREWALL_REPAIR_SYSTEM,
            repair_user,
            temperature=0.15,
            max_tokens=3200,
        )
        win_by_id = {w.window_id: w for w in windows}
        for item in rep_json.get("repairs") or []:
            if not isinstance(item, dict):
                continue
            try:
                wid = int(item.get("window_id"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if wid not in win_by_id:
                continue
            w = win_by_id[wid]
            for fld in ("subject_facing", "window_summary", "opening_state", "lighting_style", "visual_beat", "camera_motion", "continuity_handoff"):
                if fld in item and item[fld] is not None:
                    setattr(w, fld, str(item[fld]))
            if isinstance(item.get("sub_shots"), list):
                w.sub_shots = [
                    {
                        "time_s": str(ss.get("time_s") or "00:02.500").strip(),
                        "description": str(ss.get("description") or "").strip(),
                    }
                    for ss in item["sub_shots"]
                    if isinstance(ss, dict) and str(ss.get("description") or "").strip()
                ]
            for vu in item.get("visual_ref_updates") or []:
                if not isinstance(vu, dict):
                    continue
                aid = str(vu.get("asset_id") or "")
                for vb in w.refs.visuals:
                    if vb.asset_id == aid:
                        if vu.get("retention") in ("fully_preserved", "partially_preserved", "weak_reference"):
                            vb.retention = vu["retention"]
                        if vu.get("usage"):
                            vb.usage = str(vu["usage"])
                        if vu.get("retention_detail"):
                            vb.retention_detail = str(vu["retention_detail"])
                        if isinstance(vu.get("banned_terms"), list):
                            vb.banned_terms = _clean_banned_terms(vu["banned_terms"])
            for vb in w.refs.visuals:
                if vb.retention == "partially_preserved" and vb.banned_terms:
                    u_low = vb.usage.lower()
                    if any(bt.lower() in u_low for bt in vb.banned_terms):
                        vb.usage = f"{vb.subject_name} in target wardrobe"

        recompiled = self._compile_all_windows(windows, registry=registry, spec=spec)
        return recompiled, True, rep_dt

    def plan_project(
        self,
        prompt: str,
        *,
        project_id: str | None = None,
        aspect_bucket: str = "768p_16x9",
        width: int = 0,
        height: int = 0,
        target_duration_s: float = 48.0,
        fixed_window_count: int | None = None,
        lang: str | None = None,
        style_skill: str | None = None,
        user_assets: list[dict[str, Any]] | None = None,
        enable_best_of_2: bool = True,
        enable_vlm_guard: bool = True,
        steps: int = 8,
        quality_tier: str = "4+4",
    ) -> StoryboardPlan:
        """Turn 1 user prompt (+ optional user 9+3 assets) into a fully validated `StoryboardPlan`."""
        b = BUCKET_SPECS.get(aspect_bucket, BUCKET_SPECS["768p_16x9"])
        eff_w = int(width) if int(width) > 0 else int(b["width"])
        eff_h = int(height) if int(height) > 0 else int(b["height"])
        eff_lang = lang or detect_prompt_language(prompt)
        genre, auto_skill = route_genre_and_skill(prompt, self.skill_pack.available_skills)
        eff_skill = style_skill if style_skill is not None else auto_skill

        spec = ProjectSpec(
            project_id=project_id or f"film_{uuid.uuid4().hex[:10]}",
            prompt=prompt.strip(),
            lang=eff_lang,
            genre=genre,
            style_skill=eff_skill,
            width=eff_w,
            height=eff_h,
            target_duration_s=float(target_duration_s),
            enable_best_of_2=bool(enable_best_of_2),
            enable_vlm_guard=bool(enable_vlm_guard),
            steps=int(steps),
            quality_tier=quality_tier if quality_tier in ("2+2", "3+3", "4+4") else "4+4",  # type: ignore[arg-type]
        )

        registry = AssetRegistry()
        for idx, ua in enumerate(user_assets or [], start=1):
            aid = _safe_id(ua.get("asset_id") or ua.get("name") or f"user_{ua.get('kind', 'img')}_{idx}", "user", idx)
            kind = str(ua.get("kind", "image"))
            raw_role = str(ua.get("role") or "").strip().lower()
            raw_cat = str(ua.get("category") or "").strip().lower()
            if kind == "image" and (raw_role in ("first_frame", "last_frame") or raw_cat in ("first_frame", "last_frame")):
                cat = raw_role if raw_role in ("first_frame", "last_frame") else raw_cat
            else:
                cat = raw_cat or ("voice" if kind == "audio" else ("motion" if kind == "video" else "character"))
            path = str(ua.get("path") or "")
            meta: dict[str, Any] = {}
            if kind == "video" and "include_audio" in ua:
                meta["include_audio"] = bool(ua.get("include_audio"))
            registry.add(
                AssetRecord(
                    asset_id=aid,
                    name=str(ua.get("name") or aid),
                    kind=kind,  # type: ignore[arg-type]
                    category=cat,  # type: ignore[arg-type]
                    desc_en=str(ua.get("desc_en") or f"User-supplied {cat} reference"),
                    desc_zh=str(ua.get("desc_zh") or ""),
                    voice_desc_en=str(ua.get("voice_desc_en") or ""),
                    path=path,
                    status="user_locked" if (path and Path(path).is_file()) else "pending_bootstrap",
                    priority=("hero" if cat in ("first_frame", "last_frame") else str(ua.get("priority") or "hero")),  # type: ignore[arg-type]
                    linked_voice_asset_id=str(ua.get("linked_voice_asset_id") or ""),
                    metadata=meta,
                )
            )

        use_single_pass = (
            (fixed_window_count is not None and fixed_window_count <= 6)
            or (fixed_window_count is None and float(target_duration_s) <= 30.0)
        )
        if use_single_pass:
            return self._plan_single_pass_master(
                spec=spec,
                registry=registry,
                fixed_window_count=fixed_window_count,
                eff_skill=eff_skill,
            )
        return self._plan_two_tier_longform(
            spec=spec,
            registry=registry,
            fixed_window_count=fixed_window_count,
            eff_skill=eff_skill,
        )

    def _plan_single_pass_master(
        self,
        *,
        spec: ProjectSpec,
        registry: AssetRegistry,
        fixed_window_count: int | None,
        eff_skill: str,
    ) -> StoryboardPlan:
        t_start = time.perf_counter()
        n_win = (
            int(fixed_window_count)
            if (fixed_window_count and fixed_window_count > 0)
            else max(1, min(6, int(round(spec.target_duration_s / 5.0))))
        )

        sys_prompt = MASTER_DIRECTOR_SYSTEM + "\n\n" + self.skill_pack.get_core_prompt_rules_block(english_rewrite=True)
        if eff_skill:
            try:
                sys_prompt += "\n\n" + self.skill_pack.load_style_skill_excerpt(eff_skill, lang="en", max_chars=1600)
            except FileNotFoundError:
                pass

        user_asset_block = (
            f"User-provided locked reference assets (MUST reuse exact asset_id and preserve literal photo desc_en!):\n"
            f"{json.dumps(registry.summary_for_llm(), ensure_ascii=False, indent=2)}"
            if registry.assets
            else "No user reference files supplied — design a clean self-bootstrapping AssetBible."
        )
        user_prompt = (
            f"Creative Prompt:\n{spec.prompt}\n\n"
            f"Target Film Budget: ~{spec.target_duration_s:.0f} seconds across EXACTLY {n_win} windows (~5.0s each, latent_frames=37).\n"
            f"Aspect Resolution: {spec.width}x{spec.height} ({'vertical 9:16' if spec.height > spec.width else 'horizontal 16:9' if spec.width > spec.height else 'square'}).\n"
            f"Dialogue Language: {spec.lang}\n\n"
            f"{user_asset_block}"
        )

        max_tok = 5600 if n_win <= 4 else 6800
        raw_json, llm_dt = self.llm.chat_json(sys_prompt, user_prompt, temperature=0.3, max_tokens=max_tok)
        bible = raw_json.get("global_bible") or raw_json
        spec.title = str(bible.get("title") or spec.prompt[:40])
        spec.visual_style_en = str(bible.get("visual_style_en") or "Photorealistic 35mm cinema, natural lighting.")

        ref_banned_map = self._register_bible_assets(bible, registry)
        first_seen_assets: set[str] = {aid for aid, rec in registry.assets.items() if rec.is_ready()}

        raw_wins = raw_json.get("windows") or []
        if len(raw_wins) > n_win:
            raw_wins = raw_wins[:n_win]
        if not raw_wins:
            raise RuntimeError("MasterDirector returned 0 windows")

        locs = bible.get("locations") or []
        def_loc_id = _safe_id(locs[0].get("asset_id"), "loc", 1) if locs else "loc_01"
        def_snd = str(locs[0].get("soundscape_en") or "") if locs else ""
        scene_outline = SceneOutline(
            scene_id="scene_01",
            title=spec.title,
            location_asset_id=def_loc_id,
            character_asset_ids=[aid for aid, rec in registry.assets.items() if rec.category == "character"],
            prop_asset_ids=[aid for aid, rec in registry.assets.items() if rec.category == "prop"],
            dramatic_goal=str(bible.get("staging_and_camera_plan") or spec.prompt[:240]),
            mood="",
            target_duration_s=spec.target_duration_s,
            soundscape_base=def_snd,
            music_cue="N/A",
            bgm_style="none",
        )

        windows = self._parse_raw_windows(
            raw_wins,
            scene_id="scene_01",
            default_soundscape=def_snd,
            default_music="N/A",
            registry=registry,
            spec=spec,
            ref_banned_map=ref_banned_map,
            first_seen_assets=first_seen_assets,
            win_counter_start=0,
        )
        self._apply_keyframe_bindings(windows, registry)

        compiled = self._compile_all_windows(windows, registry=registry, spec=spec)
        initial_errors = {w.window_id: list(cw.errors) for w, cw in zip(windows, compiled) if cw.errors}

        compiled, repaired, repair_dt = self._run_surgical_repair_if_needed(
            windows,
            compiled,
            registry=registry,
            spec=spec,
            ref_contracts=list(bible.get("ref_contracts") or []),
        )
        final_errors = {w.window_id: list(cw.errors) for w, cw in zip(windows, compiled) if cw.errors}
        total_dt = time.perf_counter() - t_start

        print(
            f"[MasterDirector] '{spec.title}' ({len(windows)}w) planned in {total_dt:.2f}s "
            f"(calls={2 if repaired else 1}, init_err={len(initial_errors)}, final_err={len(final_errors)}, skill={eff_skill or 'core'})",
            flush=True,
        )

        return StoryboardPlan(
            spec=spec,
            registry=registry,
            scenes=[scene_outline],
            windows=windows,
            director_stats={
                "mode": "master_single_pass",
                "llm_calls": 2 if repaired else 1,
                "repair_triggered": repaired,
                "master_llm_s": round(llm_dt, 2),
                "repair_llm_s": round(repair_dt, 2),
                "total_plan_s": round(total_dt, 2),
                "staging_and_camera_plan": str(bible.get("staging_and_camera_plan") or ""),
                "ref_contracts": list(bible.get("ref_contracts") or []),
                "firewall_errors_initial": initial_errors,
                "firewall_errors_final": final_errors,
            },
        )

    def _plan_two_tier_longform(
        self,
        *,
        spec: ProjectSpec,
        registry: AssetRegistry,
        fixed_window_count: int | None,
        eff_skill: str,
    ) -> StoryboardPlan:
        t_start = time.perf_counter()
        llm_calls = 0

        sr_sys = SHOWRUNNER_SYSTEM
        if eff_skill:
            try:
                sr_sys += "\n\n" + self.skill_pack.load_style_skill_excerpt(eff_skill, lang="en", max_chars=1800)
            except FileNotFoundError:
                pass

        user_asset_block = (
            f"\nUser-provided locked reference assets (MUST reuse these exact asset_ids!):\n"
            f"{json.dumps(registry.summary_for_llm(), ensure_ascii=False, indent=2)}"
            if registry.assets
            else "\nNo user reference files supplied — design a clean self-bootstrapping AssetBible."
        )
        total_target_wins = max(1, int(round(spec.target_duration_s / 5.0)))
        min_scenes = 2 if total_target_wins <= 12 else max(3, min(12, (total_target_wins + 5) // 6))
        max_scenes = max(min_scenes + 2, min(20, (total_target_wins + 3) // 4))
        sr_user = (
            f"Creative Prompt: {spec.prompt}\n"
            f"Dialogue Language: {spec.lang}\n"
            f"Aspect Resolution: {spec.width}x{spec.height}\n"
            f"Target Total Duration: ~{spec.target_duration_s:.0f} seconds (~{total_target_wins} shots of ~5s each) across {min_scenes}-{max_scenes} scenes.\n"
            f"{user_asset_block}"
        )
        sr_json, sr_dt = self.llm.chat_json(sr_sys, sr_user, temperature=0.35, max_tokens=2600)
        llm_calls += 1
        print(f"[CinemaDirector] Showrunner planned '{sr_json.get('title', '')}' in {sr_dt:.2f}s", flush=True)

        spec.title = str(sr_json.get("title") or spec.prompt[:40])
        spec.visual_style_en = str(sr_json.get("visual_style_en") or "Photorealistic 35mm cinema, natural lighting.")
        ref_banned_map = self._register_bible_assets(sr_json, registry)

        scenes: list[SceneOutline] = []
        for idx, sc in enumerate(sr_json.get("scenes", []), start=1):
            scenes.append(
                SceneOutline(
                    scene_id=_safe_id(sc.get("scene_id"), "scene", idx),
                    title=str(sc.get("title") or f"Scene {idx}"),
                    location_asset_id=_safe_id(sc.get("location_asset_id"), "loc", 1),
                    character_asset_ids=[_safe_id(x, "char", 1) for x in (sc.get("character_asset_ids") or [])],
                    prop_asset_ids=[_safe_id(x, "prop", 1) for x in (sc.get("prop_asset_ids") or [])],
                    dramatic_goal=str(sc.get("dramatic_goal") or ""),
                    mood=str(sc.get("mood") or ""),
                    target_duration_s=float(
                        sc.get("target_duration_s") or (spec.target_duration_s / max(1, len(sr_json.get("scenes", []))))
                    ),
                    soundscape_base=str(sc.get("soundscape_base") or ""),
                    music_cue=str(sc.get("music_cue") or "N/A"),
                    bgm_style=str(sc.get("bgm_style") or "none"),
                )
            )
        if not scenes:
            raise RuntimeError("Showrunner returned 0 scenes")

        sd_sys = SHOT_DIRECTOR_SYSTEM + "\n\n" + self.skill_pack.get_core_prompt_rules_block(english_rewrite=True)
        if eff_skill:
            try:
                sd_sys += "\n\n" + self.skill_pack.load_style_skill_excerpt(eff_skill, lang="en", max_chars=1600)
            except FileNotFoundError:
                pass

        all_windows: list[WindowPlan] = []
        prior_scene_summary = "Opening of the film."
        first_seen_assets: set[str] = {aid for aid, rec in registry.assets.items() if rec.is_ready()}

        per_scene_counts: list[int] = []
        if fixed_window_count and fixed_window_count > 0:
            if len(scenes) > fixed_window_count:
                scenes = scenes[:fixed_window_count]
            tot_dur = sum(max(1.0, sc.target_duration_s) for sc in scenes)
            rem = int(fixed_window_count)
            for idx_s, sc in enumerate(scenes):
                if idx_s == len(scenes) - 1:
                    c = max(1, rem)
                else:
                    raw_c = max(1, int(round(fixed_window_count * max(1.0, sc.target_duration_s) / tot_dur)))
                    c = min(raw_c, rem - (len(scenes) - 1 - idx_s))
                per_scene_counts.append(c)
                rem -= c
        else:
            # Distribute target total windows faithfully across all scenes with NO artificial 30-window ceiling!
            tot_dur = sum(max(1.0, sc.target_duration_s) for sc in scenes)
            rem = total_target_wins
            for idx_s, sc in enumerate(scenes):
                if idx_s == len(scenes) - 1:
                    c = max(1, rem)
                else:
                    raw_c = max(1, int(round(total_target_wins * max(1.0, sc.target_duration_s) / tot_dur)))
                    c = min(raw_c, max(1, rem - (len(scenes) - 1 - idx_s)))
                per_scene_counts.append(c)
                rem = max(0, rem - c)

        if len(scenes) <= 1:
            for sc_idx, sc in enumerate(scenes):
                n_est = per_scene_counts[sc_idx]
                scene_wins: list[WindowPlan] = []
                remaining_in_scene = n_est
                chunk_idx = 0
                while remaining_in_scene > 0:
                    chunk_n = min(8, remaining_in_scene)
                    chunk_idx += 1
                    chunk_note = (
                        f" (Part {chunk_idx}: continue seamlessly from previous shot in this same scene)"
                        if chunk_idx > 1
                        else ""
                    )
                    sd_user = (
                        f"Original Creative Brief:\n{spec.prompt}\n\n"
                        f"Film Title: {spec.title}\n"
                        f"Visual Style Bible: {spec.visual_style_en}\n"
                        f"Reference Contracts: {json.dumps(sr_json.get('ref_contracts') or [], ensure_ascii=False)}\n"
                        f"Dialogue Language: {spec.lang}\n"
                        f"Scene {sc_idx + 1}/{len(scenes)}{chunk_note}: {json.dumps(sc.to_dict(), ensure_ascii=False)}\n"
                        f"Plan EXACTLY {chunk_n} windows (~5.0s each, latent_frames=37).\n"
                        f"Previous ending context: {prior_scene_summary}\n"
                        f"Available AssetRegistry:\n{json.dumps(registry.summary_for_llm(), ensure_ascii=False, indent=2)}"
                    )
                    sd_json, sd_dt = self.llm.chat_json(sd_sys, sd_user, temperature=0.35, max_tokens=4800)
                    llm_calls += 1
                    raw_wins = (sd_json.get("windows") or [])[:chunk_n]
                    print(
                        f"[CinemaDirector] ShotDirector scene {sc.scene_id} part {chunk_idx}: {len(raw_wins)}/{chunk_n}w in {sd_dt:.2f}s",
                        flush=True,
                    )
                    parsed_chunk = self._parse_raw_windows(
                        raw_wins,
                        scene_id=sc.scene_id,
                        default_soundscape=sc.soundscape_base,
                        default_music=sc.music_cue,
                        registry=registry,
                        spec=spec,
                        ref_banned_map=ref_banned_map,
                        first_seen_assets=first_seen_assets,
                        win_counter_start=len(all_windows) + len(scene_wins),
                    )
                    if not parsed_chunk:
                        break
                    scene_wins.extend(parsed_chunk)
                    prior_scene_summary = f"Scene {sc.scene_id} part {chunk_idx} ended with: {parsed_chunk[-1].continuity_handoff or parsed_chunk[-1].visual_beat}"
                    remaining_in_scene -= len(parsed_chunk)
                all_windows.extend(scene_wins)
                if scene_wins:
                    prior_scene_summary = f"Scene {sc.scene_id} ended with: {scene_wins[-1].continuity_handoff or scene_wins[-1].visual_beat}"
        else:
            ref_contracts_json = json.dumps(sr_json.get("ref_contracts") or [], ensure_ascii=False)
            registry_summary_json = json.dumps(registry.summary_for_llm(), ensure_ascii=False, indent=2)

            def _fetch_scene_chunks(sc_idx: int) -> tuple[list[list[dict[str, Any]]], int]:
                sc = scenes[sc_idx]
                local_prior = (
                    "Opening of the film."
                    if sc_idx == 0
                    else f"Following scene '{scenes[sc_idx - 1].title}' (goal: {scenes[sc_idx - 1].dramatic_goal}; mood: {scenes[sc_idx - 1].mood})."
                )
                chunks: list[list[dict[str, Any]]] = []
                calls = 0
                remaining_in_scene = per_scene_counts[sc_idx]
                chunk_idx = 0
                while remaining_in_scene > 0:
                    chunk_n = min(8, remaining_in_scene)
                    chunk_idx += 1
                    chunk_note = (
                        f" (Part {chunk_idx}: continue seamlessly from previous shot in this same scene)"
                        if chunk_idx > 1
                        else ""
                    )
                    sd_user = (
                        f"Original Creative Brief:\n{spec.prompt}\n\n"
                        f"Film Title: {spec.title}\n"
                        f"Visual Style Bible: {spec.visual_style_en}\n"
                        f"Reference Contracts: {ref_contracts_json}\n"
                        f"Dialogue Language: {spec.lang}\n"
                        f"Scene {sc_idx + 1}/{len(scenes)}{chunk_note}: {json.dumps(sc.to_dict(), ensure_ascii=False)}\n"
                        f"Plan EXACTLY {chunk_n} windows (~5.0s each, latent_frames=37).\n"
                        f"Previous ending context: {local_prior}\n"
                        f"Available AssetRegistry:\n{registry_summary_json}"
                    )
                    sd_json, sd_dt = self.llm.chat_json(sd_sys, sd_user, temperature=0.35, max_tokens=4800)
                    calls += 1
                    raw_wins = (sd_json.get("windows") or [])[:chunk_n]
                    print(
                        f"[CinemaDirector] ShotDirector scene {sc.scene_id} part {chunk_idx}: {len(raw_wins)}/{chunk_n}w in {sd_dt:.2f}s",
                        flush=True,
                    )
                    if not raw_wins:
                        break
                    chunks.append(raw_wins)
                    last_rw = raw_wins[-1]
                    local_prior = f"Scene {sc.scene_id} part {chunk_idx} ended with: {last_rw.get('continuity_handoff') or last_rw.get('visual_beat') or ''}"
                    remaining_in_scene -= len(raw_wins)
                return chunks, calls

            max_workers = min(4, len(scenes))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_fetch_scene_chunks, i) for i in range(len(scenes))]
                scene_results = [f.result() for f in futures]

            # Parse sequentially in deterministic scene order so `first_seen_assets` and `window_id` stay exact.
            for sc_idx, (chunks, calls) in enumerate(scene_results):
                sc = scenes[sc_idx]
                llm_calls += calls
                for raw_wins in chunks:
                    parsed_chunk = self._parse_raw_windows(
                        raw_wins,
                        scene_id=sc.scene_id,
                        default_soundscape=sc.soundscape_base,
                        default_music=sc.music_cue,
                        registry=registry,
                        spec=spec,
                        ref_banned_map=ref_banned_map,
                        first_seen_assets=first_seen_assets,
                        win_counter_start=len(all_windows),
                    )
                    all_windows.extend(parsed_chunk)

        self._apply_keyframe_bindings(all_windows, registry)
        compiled = self._compile_all_windows(all_windows, registry=registry, spec=spec)
        initial_errors = {w.window_id: list(cw.errors) for w, cw in zip(all_windows, compiled) if cw.errors}
        compiled, repaired, repair_dt = self._run_surgical_repair_if_needed(
            all_windows,
            compiled,
            registry=registry,
            spec=spec,
            ref_contracts=list(sr_json.get("ref_contracts") or []),
        )
        if repaired:
            llm_calls += 1
        final_errors = {w.window_id: list(cw.errors) for w, cw in zip(all_windows, compiled) if cw.errors}
        total_dt = time.perf_counter() - t_start

        return StoryboardPlan(
            spec=spec,
            registry=registry,
            scenes=scenes,
            windows=all_windows,
            director_stats={
                "mode": "two_tier_longform",
                "llm_calls": llm_calls,
                "repair_triggered": repaired,
                "repair_llm_s": round(repair_dt, 2),
                "total_plan_s": round(total_dt, 2),
                "ref_contracts": list(sr_json.get("ref_contracts") or []),
                "firewall_errors_initial": initial_errors,
                "firewall_errors_final": final_errors,
            },
        )
