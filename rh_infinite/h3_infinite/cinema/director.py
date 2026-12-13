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
from pathlib import Path
from typing import Any

from rh_infinite.agent.llm_client import extract_json_object
from rh_infinite.agent.official_skill import OfficialSkillPack, load_official_h3_skills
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

STYLE_SKILL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("papercraft-stop-motion-explainer", ("papercraft", "stop motion", "stop-motion", "折纸", "纸艺", "定格动画", "剪纸")),
    ("paper-collage-explainer-generator", ("collage", "拼贴", "纸片科普")),
    ("3d-animation-short-generator", ("3d animation", "pixar", "3d animated", "cgi short", "3d动画", "三维动画", "皮克斯", "粘土")),
    ("handdrawn-live-video-generator", ("handdrawn", "hand-drawn", "sketch", "手绘", "漫画风", "水彩动画")),
    ("minimalist-product-ad-generator", ("product ad", "commercial", "perfume", "watch", "sneaker", "earbuds", "产品广告", "极简广告", "商业广告", "发布会")),
    ("brand-promo-video-generator", ("brand promo", "brand film", "宣传片", "品牌片", "企业宣传")),
    ("co-op-game-intro-generator", ("co-op game", "game trailer", "游戏宣传", "联机游戏", "双人游戏")),
    ("music-video-subtitle-generator", ("music video", "mv", "音乐录影带", "歌曲mv")),
)


def route_genre_and_skill(prompt: str, available_skills: list[str]) -> tuple[str, str]:
    """Deterministically route user prompt to `(genre, official_style_skill)`."""
    low = prompt.lower()
    for skill_name, keywords in STYLE_SKILL_RULES:
        if any(kw in low for kw in keywords):
            genre = skill_name.replace("-generator", "").replace("-", "_")
            return genre, (skill_name if skill_name in available_skills else "")
    if any(w in low for w in ("sci-fi", "mars", "cyberpunk", "space", "astronaut", "科幻", "火星", "赛博", "太空", "宇航员")):
        return "scifi_cinema", ""
    if any(w in low for w in ("documentary", "nature", "纪录片", "科普")):
        return "documentary", ""
    return "cinematic_drama", ""


def detect_prompt_language(prompt: str) -> str:
    cjk = sum(1 for ch in prompt if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk >= 4 else "en"


class CinemaLLMClient:
    """Zero-dependency OpenAI-compatible text + multimodal VLM client configured via `H3_LLM_*`."""

    def __init__(
        self,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
        require_api_key: bool = True,
    ) -> None:
        load_dotenv_if_present()
        env = get_llm_env()
        base = (api_base or env["base_url"]).rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        self.api_base = base
        raw_key = (api_key if api_key is not None else env["api_key"]).strip()
        if raw_key == "your-openai-compatible-api-key":
            raw_key = ""
        self.api_key = raw_key
        self.model = (model or env["model"]).strip()
        self.timeout_s = float(timeout_s)

        is_local = self.api_base.startswith(("http://127.0.0.1", "http://localhost"))
        if require_api_key and not self.api_key and not is_local:
            raise ValueError(
                "H3_LLM_API_KEY is not set. Export H3_LLM_API_KEY in `.env` (or point H3_LLM_BASE_URL to a local "
                "OpenAI-compatible server), or run offline with `--storyboard <json> --no-vlm-guard`."
            )

    def _post(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.35,
        max_tokens: int = 2400,
        timeout_s: float | None = None,
    ) -> tuple[str, float]:
        url = f"{self.api_base}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        eff_timeout = float(timeout_s) if timeout_s is not None else self.timeout_s
        last_err: Exception | None = None
        for attempt in range(3):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"] or ""), time.perf_counter() - t0
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
                last_err = exc
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"CinemaLLMClient failed ({url}): {last_err}")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 4800,
    ) -> tuple[Any, float]:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        raw, dt = self._post(msgs, temperature=temperature, max_tokens=max_tokens)
        try:
            return extract_json_object(raw), dt
        except ValueError:
            msgs.extend(
                [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Return ONLY valid raw JSON matching the exact schema, with zero commentary."},
                ]
            )
            raw2, dt2 = self._post(msgs, temperature=0.05, max_tokens=max_tokens)
            return extract_json_object(raw2), dt + dt2

    def vision_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
        *,
        temperature: float = 0.15,
        max_tokens: int = 700,
        timeout_s: float | None = None,
    ) -> tuple[Any, float]:
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for p_raw in image_paths:
            p = Path(p_raw)
            if not p.is_file():
                continue
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": parts}]
        raw, dt = self._post(msgs, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s)
        return extract_json_object(raw), dt


# =============================================================================
# 1. SINGLE-PASS ATOMIC MASTER DIRECTOR (`<= 30s` / `<= 6` windows)
# =============================================================================
MASTER_DIRECTOR_SYSTEM = """You are an elite Film Director & MiniMax-H3 Prompt Architect (`h3-prompt-writing`: `base-en.txt` + `ref-en.txt` native expert) for sliding-window multi-shot video generation (`3x5s` / variable-window H3 engine with `9+3` Omni-References).

In ONE single coherent JSON response, you plan BOTH:
  (1) `global_bible`: Title, visual style strictly matched to the user prompt, exact reference contracts (`keep_traits`, `target_wardrobe`, `banned_terms`), all recurring characters/creatures/locations/props, AND the global 3D spatial staging & camera plan;
  (2) `windows[0..N-1]`: Tactile, real-time 24fps window prompts + exact per-window `refs` manifests (`retention`, `retention_detail`, `banned_terms`).

FIRST-PRINCIPLES LAWS (EVERY ONE IS MANDATORY):

1. **100% Style Fidelity — ZERO Unrequested Style Contamination**:
   - Derive `visual_style_en` and every window's `lighting_style` **STRICTLY from the user prompt's actual genre, medium, and mood**.
   - NEVER inject `UGC`, `UGC-style`, `iPhone`, `smartphone`, `selfie`, or `vlog` into a prompt that did not ask for them!

2. **Ironclad Reference Contract & ZERO Banned-Attribute Leak**:
   - If the user provides a locked reference image (`AssetRegistry`), NEVER rewrite its literal `desc_en` (the compiler needs the literal photo appearance for `subject_definitions`).
   - Whenever the user prompt specifies a DIFFERENT target outfit:
     * This ALWAYS means **REPLACE** the reference photo's clothing (`retention: "partially_preserved"`, NEVER `"fully_preserved"`!).
     * In `global_bible.ref_contracts`, list `keep_traits`, `target_wardrobe`, and `banned_terms`: specific multi-word garment phrases from the reference photo that MUST NOT appear in `window_summary` or `visual_beat` (NEVER put a single bare color word!).
     * On every window where that outfit is replaced, set `retention: "partially_preserved"`, copy those exact `banned_terms` onto the window's `refs.visuals[]` entry, state the replacement clearly inside `retention_detail`, and describe **ONLY the target wardrobe** in `window_summary` and `visual_beat`.
   - **Per-Subject Wardrobe & Color Attribution Lock (CRITICAL for 2+ subjects!)**: Whenever 2+ characters wear distinct outfits or colorways (e.g., one wears cream pajamas and the other wears dark charcoal pajamas), **explicitly assign AND repeat BOTH top AND bottom colors for EVERY character in EVERY window where they appear**!
   - **Depicted-Subject Reference Lock (Photos / Mirrors / Screens!)**: Whenever a close-up or insert shows a photograph, Polaroid print, mirror reflection, or phone screen depicting a character, **KEEP those depicted characters in `refs.visuals`** and explicitly reference their exact names inside `visual_beat` so `<Picture 1>` and harvested `<Picture 2>` anchor the exact faces inside the photograph!
   - **Non-Empty `[Shot 1]` Rule**: If a window uses an intra-window cut (`[Shot 2] At 00:02.500, ...` or `sub_shots`), `[Shot 1]` MUST contain a full, rich opening beat (at least 60 words).

3. **3D Spatial Staging, Explicit `subject_facing` & Reference-Pose Override**:
   - Commit to an explicit `subject_facing` enum on EVERY window: `"back_to_camera" | "rear_three_quarter" | "side_profile" | "front_three_quarter" | "facing_camera"`.
   - Whenever two subjects face each other in an opening establishing shot where a massive/looming subject faces toward the camera ahead, set `W0.subject_facing = "back_to_camera"` and describe the foreground person **seen from behind, back turned to the camera**!
   - Whenever 2+ subjects share the frame, **EXPLICITLY lock their screen-left / screen-right / foreground / background positions AND gaze direction** in every window!

4. **Continuous Camera Trajectory (`CONTINUE`) vs Multi-Shot Editing (`CUT` + `[Shot 2]`)**:
   - Unbroken continuous camera move: use `CUT -> CONTINUE -> CONTINUE`, pacing evenly so the climax/final turn lands in the FINAL window (`W_{N-1}`). Lock identical `lighting_style` across `CONTINUE` chains.
   - Multi-shot sequence, montage, costume change, or location switch: use inter-window `transition_in: "CUT"` AND official intra-window cuts (`[Shot 2] At 00:02.500, the camera cuts to ...`, or `sub_shots`).
   - **STRICT TIMESTAMP RULE (`base-en.txt` §4.2)**: `[Shot 1]` has NO timestamp. `At MM:SS.mmm` is used **ONLY** at `[Shot N]` (`N >= 2`) cut headers!

5. **Exact Asset Name Binding & Non-Uploaded Hero Assets (`AnchorHarvester` Wire)**:
   - Register EVERY prominent non-uploaded recurring creature, secondary character, or hero prop in `global_bible.characters` or `global_bible.props` AND include its `asset_id` in `windows[i].refs.visuals` for every window where it appears.
   - **MANDATORY NAME BINDING**: Refer to every active registered character by their **EXACT `name` from `AssetRegistry`**. Do NOT manually write `<Picture 1>` or `<Subject 1>`; the deterministic compiler maps exact `name` -> `<Subject N>` cleanly!

6. **5-Layer Density & Pure In-World Cinematic Prose (`170-230` words in `visual_beat`)**:
   - Weave framing, exact 3D orientation/positions, tactile materials/target wardrobe, continuous real-time 24fps physical kinematics (NO slow-motion filler unless requested!), lighting/atmosphere, and diegetic sound cues into natural English prose.
   - **ZERO META-TELEMETRY IN PROSE**: NEVER write internal tokens (`Matches W0`, `continuity_handoff`, `t=0.0s`, `t=end`, `3D facing:`, `medium_wide`, `24fps kinetics`, `video clip`, `window`).

7. **Verbatim Dialogue & Clean Foley**:
   - Preserve EVERY quoted spoken line verbatim in `dialogue_turns[].line` with `audio_mode: "on_screen_speech"` and exact `speaker_asset_id`.
   - For non-dialogue windows, set `audio_mode: "silent_or_foley"` and `dialogue_turns: []`.
   - ALWAYS set `"music": "N/A"` and write 1–3 crisp sentences of realistic physical foley/ambience in `soundscape`.

Output ONLY valid raw JSON matching this exact abstract schema:
{
  "global_bible": {
    "title": "<short evocative title>",
    "visual_style_en": "<2 rich English sentences starting with 'The target video is ...'>",
    "ref_contracts": [{"asset_id": "...", "keep_traits": "...", "target_wardrobe": "...", "banned_terms": []}],
    "characters": [{"asset_id": "...", "name": "...", "desc_en": "...", "desc_zh": "...", "voice_desc_en": "...", "has_dialogue": false}],
    "locations": [{"asset_id": "...", "name": "...", "desc_en": "...", "desc_zh": "...", "soundscape_en": "..."}],
    "props": [{"asset_id": "...", "name": "...", "desc_en": "...", "desc_zh": "..."}],
    "staging_and_camera_plan": "<3-4 concrete sentences locking cut/continue structure, 3D facing, and pacing>"
  },
  "windows": [
    {
      "shot_id": "sh01",
      "transition_in": "CUT" | "CONTINUE",
      "latent_frames": 37,
      "audio_mode": "on_screen_speech" | "off_screen_voiceover" | "silent_or_foley",
      "framing": "extreme_wide" | "wide" | "medium_wide" | "medium" | "two-shot" | "medium_closeup" | "closeup" | "extreme_closeup" | "insert",
      "subject_facing": "back_to_camera" | "rear_three_quarter" | "side_profile" | "front_three_quarter" | "facing_camera",
      "window_summary": "<1-2 crisp English sentences using exact character names>",
      "opening_state": "<CONTINUE windows ONLY: 1 fluent cinematic sentence; empty string for CUT>",
      "lighting_style": "<2 rich English sentences matching global_bible.visual_style_en>",
      "visual_beat": "<170-230 words of vivid, tactile, pure in-world English prose>",
      "sub_shots": [],
      "camera_motion": "<optional concise camera rig/trajectory note>",
      "continuity_handoff": "<1 fluent cinematic sentence describing exact mid-motion ending state>",
      "dialogue_turns": [],
      "soundscape": "<1-3 natural English sentences of realistic ambient sound and physical foley>",
      "music": "N/A",
      "hero_shot": true,
      "j_cut_ms": 0,
      "refs": {
        "visuals": [
          {
            "asset_id": "<exact asset_id>",
            "role": "subject" | "prop" | "location",
            "retention": "fully_preserved" | "partially_preserved",
            "priority": "hero" | "aux",
            "usage": "<brief role using ONLY target wardrobe>",
            "retention_detail": "<preserved traits + explicit replacement note if partially_preserved>",
            "banned_terms": []
          }
        ],
        "videos": [],
        "audios": []
      }
    }
  ]
}"""


FIREWALL_REPAIR_SYSTEM = """You are a surgical MiniMax-H3 Prompt Repair Editor.
The deterministic compiler firewall detected specific hard violations on one or more planned windows.
Fix ONLY the reported violations on the listed windows while preserving EVERY other creative detail, 3D staging/facing lock, camera continuity, verbatim dialogue, and word density (170-230 words in `visual_beat`).

Violation repair rules:
- `wrong_retention_outfit_override`: Set `visual_ref_updates` for that asset to `retention: "partially_preserved"`, write a clear `retention_detail`, populate `banned_terms`, AND rewrite prose to describe ONLY the target outfit.
- `banned_attr_leak:<term>`: Remove `<term>` and any reference to the replaced original garment from target prose and `refs.visuals[].usage`.
- `front_facing_confrontation_staging` / `missing_back_facing_prose`: Stage the foreground subject explicitly seen from behind (`subject_facing: "back_to_camera"`).
- `style_contamination:<term>`: Remove `<term>` and replace with the exact cinematic medium from `visual_style_en`.
- `slowmo_anti_pattern:<term>`: Rewrite into lively natural real-time physical motion.
- `stray_intra_shot_timestamp:<term>`: Remove mid-shot `At MM:SS.mmm` timestamps outside `[Shot N]` (`N >= 2`).
- `unbound_subject_in_body:<Subject N> (<Name>)`: Use exact character name `<Name>` inside `window_summary` and `visual_beat`.
- `meta_leak_in_prose:<term>`: Rewrite into clean in-world cinematic English prose with zero technical labels.
- `empty_shot1_before_shot2` / `missing_shot2_header`: Ensure `[Shot 1]` has >= 60 words before `[Shot 2] At 00:02.500, ...`.
- `missing_paired_wardrobe_color:<color>`: Explicitly attribute BOTH contrasting colors to their respective characters.

Output ONLY valid raw JSON:
{
  "repairs": [
    {
      "window_id": 0,
      "subject_facing": "...",
      "window_summary": "...",
      "opening_state": "...",
      "lighting_style": "...",
      "visual_beat": "...",
      "sub_shots": [],
      "camera_motion": "...",
      "continuity_handoff": "...",
      "visual_ref_updates": [
        {"asset_id": "...", "retention": "partially_preserved", "usage": "...", "retention_detail": "...", "banned_terms": []}
      ]
    }
  ]
}"""


SHOWRUNNER_SYSTEM = """You are an elite Film Showrunner & MiniMax-H3 Prompt Architect designing a multi-scene long-form AIGC film (`>30s`) for MiniMax-H3 (`9+3` Omni-References).

Given ONE user creative prompt (and optional user-locked reference assets), design:
1. `title`: evocative short title matching the user's language.
2. `visual_style_en`: rich 2-sentence English style bible derived STRICTLY from the user prompt.
3. `ref_contracts`: for each user-locked visual asset, specify `asset_id`, `keep_traits`, `target_wardrobe`, and `banned_terms`.
4. `characters`, `locations`, `props`: concrete visually lockable AssetBible entries.
5. `scenes`: 2–5 ordered scenes summing to `target_duration_s`.

Output ONLY valid raw JSON:
{
  "title": "<short evocative title>",
  "visual_style_en": "<2 sentences matching user prompt medium, lens/DOF, lighting, palette>",
  "ref_contracts": [{"asset_id": "...", "keep_traits": "...", "target_wardrobe": "...", "banned_terms": []}],
  "characters": [{"asset_id": "...", "name": "...", "desc_en": "...", "desc_zh": "...", "voice_desc_en": "...", "has_dialogue": false}],
  "locations": [{"asset_id": "...", "name": "...", "desc_en": "...", "desc_zh": "...", "soundscape_en": "..."}],
  "props": [{"asset_id": "...", "name": "...", "desc_en": "...", "desc_zh": "..."}],
  "scenes": [
    {
      "scene_id": "scene_01",
      "title": "...",
      "location_asset_id": "...",
      "character_asset_ids": ["..."],
      "prop_asset_ids": [],
      "dramatic_goal": "...",
      "mood": "...",
      "target_duration_s": 15.0,
      "soundscape_base": "...",
      "music_cue": "N/A",
      "bgm_style": "none"
    }
  ]
}"""


SHOT_DIRECTOR_SYSTEM = """You are an elite Cinema Director & MiniMax-H3 Prompt Architect (`h3-prompt-writing`: `base-en.txt` + `ref-en.txt`) expanding ONE scene of a long-form film into coupled `(WindowPrompt + 9+3 WindowRefManifest)` windows.

CRITICAL LAWS:
1. Match `Visual Style Bible` strictly; NEVER inject unrequested UGC/smartphone terms.
2. Zero Banned-Attribute Leak: describe ONLY target wardrobe in `window_summary`/`visual_beat`, list replaced multi-word phrases in `banned_terms`, explain replacement in `retention_detail`.
3. Explicitly lock 3D orientation (`subject_facing`) and screen-left/screen-right positions whenever 2+ subjects share the frame.
4. Use `CUT` + optional `[Shot 2] At 00:02.500, ...` for multi-shot coverage, and `CONTINUE` with identical `lighting_style` for unbroken camera moves.
5. Write 170–230 words of vivid real-time 24fps prose, preserve verbatim dialogue, set `"music": "N/A"`.

Output ONLY valid raw JSON:
{
  "windows": [
    {
      "shot_id": "s01_sh01",
      "transition_in": "CUT" | "CONTINUE",
      "latent_frames": 37,
      "audio_mode": "on_screen_speech" | "off_screen_voiceover" | "silent_or_foley",
      "framing": "extreme_wide" | "wide" | "medium_wide" | "medium" | "two-shot" | "medium_closeup" | "closeup" | "extreme_closeup" | "insert",
      "subject_facing": "back_to_camera" | "rear_three_quarter" | "side_profile" | "front_three_quarter" | "facing_camera",
      "window_summary": "...",
      "opening_state": "...",
      "lighting_style": "...",
      "visual_beat": "...",
      "sub_shots": [],
      "camera_motion": "...",
      "continuity_handoff": "...",
      "dialogue_turns": [],
      "soundscape": "...",
      "music": "N/A",
      "hero_shot": true,
      "j_cut_ms": 0,
      "refs": {"visuals": [], "videos": [], "audios": []}
    }
  ]
}"""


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
                    visuals.append(
                        VisualRefBinding(
                            asset_id=aid,
                            role=str(v.get("role") or "subject"),
                            subject_name=registry.assets[aid].name,
                            retention=ret,  # type: ignore[arg-type]
                            usage=str(v.get("usage") or registry.assets[aid].desc_en),
                            retention_detail=str(v.get("retention_detail") or ""),
                            banned_terms=b_terms,
                            priority=str(v.get("priority") or registry.assets[aid].priority),  # type: ignore[arg-type]
                        )
                    )
            if not visuals:
                for ua_id, ua_rec in registry.assets.items():
                    if ua_rec.status == "user_locked" and ua_rec.kind == "image":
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
            for vd in refs_raw.get("videos") or []:
                aid = str(vd.get("asset_id") or "")
                if aid in registry.assets and registry.assets[aid].kind == "video":
                    videos.append(
                        VideoRefBinding(
                            asset_id=aid,
                            role=str(vd.get("role") or "motion"),
                            retention="reference",
                            usage=str(vd.get("usage") or registry.assets[aid].desc_en),
                            include_audio=bool(vd.get("include_audio", False)),
                        )
                    )

            audios: list[AudioRefBinding] = []
            for a in refs_raw.get("audios") or []:
                aid = str(a.get("asset_id") or "")
                if aid in registry.assets and registry.assets[aid].kind == "audio":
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

            manifest = WindowRefManifest(visuals=visuals, videos=videos, audios=audios)
            manifest.enforce_9plus3_limits()

            lt = int(rw.get("latent_frames") or 37)
            lt = min(VALID_LATENT_FRAMES, key=lambda x: abs(x - lt))
            trans = "CUT" if local_i == 0 else (str(rw.get("transition_in") or "CUT").upper())
            if trans not in ("CUT", "CONTINUE"):
                trans = "CUT"
            if rw.get("sub_shots") or "[Shot 2]" in str(rw.get("visual_beat") or ""):
                trans = "CUT"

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
                j_cut_ms=int(rw.get("j_cut_ms") or (200 if (local_i > 0 and trans == "CUT") else 0)),
                seed=1000 + win_counter * 17,
            )
            out.append(wplan)
            win_counter += 1
        return out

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
            cat = str(ua.get("category") or ("voice" if kind == "audio" else ("motion" if kind == "video" else "character")))
            path = str(ua.get("path") or "")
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
                    priority=str(ua.get("priority") or "hero"),  # type: ignore[arg-type]
                    linked_voice_asset_id=str(ua.get("linked_voice_asset_id") or ""),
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
        sr_user = (
            f"Creative Prompt: {spec.prompt}\n"
            f"Dialogue Language: {spec.lang}\n"
            f"Aspect Resolution: {spec.width}x{spec.height}\n"
            f"Target Total Duration: ~{spec.target_duration_s:.0f} seconds across 2-5 scenes.\n"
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
            for sc in scenes:
                per_scene_counts.append(max(2, min(6, int(round(sc.target_duration_s / 5.0)))))

        for sc_idx, sc in enumerate(scenes):
            n_est = per_scene_counts[sc_idx]
            sd_user = (
                f"Original Creative Brief:\n{spec.prompt}\n\n"
                f"Film Title: {spec.title}\n"
                f"Visual Style Bible: {spec.visual_style_en}\n"
                f"Reference Contracts: {json.dumps(sr_json.get('ref_contracts') or [], ensure_ascii=False)}\n"
                f"Dialogue Language: {spec.lang}\n"
                f"Scene {sc_idx + 1}/{len(scenes)}: {json.dumps(sc.to_dict(), ensure_ascii=False)}\n"
                f"Plan EXACTLY {n_est} windows (~5.0s each, latent_frames=37).\n"
                f"Previous scene ending context: {prior_scene_summary}\n"
                f"Available AssetRegistry:\n{json.dumps(registry.summary_for_llm(), ensure_ascii=False, indent=2)}"
            )
            sd_json, sd_dt = self.llm.chat_json(sd_sys, sd_user, temperature=0.35, max_tokens=4800)
            llm_calls += 1
            raw_wins = (sd_json.get("windows") or [])[:n_est] if fixed_window_count else (sd_json.get("windows") or [])
            print(f"[CinemaDirector] ShotDirector scene {sc.scene_id}: {len(raw_wins)}w in {sd_dt:.2f}s", flush=True)

            scene_wins = self._parse_raw_windows(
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
            all_windows.extend(scene_wins)
            if scene_wins:
                prior_scene_summary = f"Scene {sc.scene_id} ended with: {scene_wins[-1].continuity_handoff or scene_wins[-1].visual_beat}"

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
