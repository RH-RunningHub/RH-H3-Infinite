"""Official MiniMax-H3 prose helpers & section extractor (`h3_prose.py`)."""

from __future__ import annotations

import re
from typing import Any

from ..schema.host import HostPackage
from ..schema.window import FRAMING_LABELS, PhysicalSceneState

_SECTION_SUM_RE = re.compile(r"summary:\s*\n?(.+?)\n+retention_analysis:", re.S)
_SECTION_DET_RE = re.compile(r"detailed_description:\s*\n(.+?)\n+overall_soundscape:", re.S)
_SECTION_SND_RE = re.compile(r"overall_soundscape:\s*\n?(.+?)(?:\n+non_diegetic_music:|$)", re.S)

_CAMERA_VERB_MAP: tuple[tuple[str, str], ...] = (
    ("push in", "pushes in"),
    ("pull out", "pulls out"),
    ("zoom in", "zooms in"),
    ("zoom out", "zooms out"),
    ("pan left", "pans left"),
    ("pan right", "pans right"),
    ("truck left", "trucks left"),
    ("truck right", "trucks right"),
    ("tilt up", "tilts up"),
    ("tilt down", "tilts down"),
    ("pedestal up", "pedestals up"),
    ("pedestal down", "pedestals down"),
    ("arc shot", "moves in an arc around <Subject 1>"),
    ("tracking shot", "tracks with <Subject 1>"),
    ("shake slightly", "shakes slightly"),
    ("shake strongly", "shakes strongly"),
    ("roll clockwise", "rolls clockwise"),
    ("roll counterclockwise", "rolls counterclockwise"),
)


def extract_prompt_sections(prompt: str) -> dict[str, str]:
    """Parse compiled H3 Ref2VA prompt into `{summary, detailed_description, overall_soundscape}`."""
    s = prompt or ""
    m_sum = _SECTION_SUM_RE.search(s)
    m_det = _SECTION_DET_RE.search(s)
    m_snd = _SECTION_SND_RE.search(s)
    return {
        "summary": m_sum.group(1).strip() if m_sum else "",
        "detailed_description": m_det.group(1).strip() if m_det else "",
        "overall_soundscape": m_snd.group(1).strip() if m_snd else "",
    }


def _camera_to_official_prose(cam_raw: str, framing_label: str, *, is_default_framing: bool = True) -> str:
    """Convert camera cue into natural Official H3 prose (`base-en.txt` §4.3 — pure positive phrasing, ZERO 'zoom'/'drift' pink-elephant words!)."""
    c = (cam_raw or "").strip().strip("[]").rstrip(".")
    fr = (framing_label or "medium close-up").strip()
    fr_shot = fr if fr.lower().endswith("shot") else f"{fr} shot"
    if not c or c.lower() in ("none", "n/a", "static", "static shot"):
        if is_default_framing:
            return f"The camera remains stationary in a {fr_shot} matching <Picture 1>."
        return f"The camera remains stationary in a steady {fr_shot}."
    lo = c.lower()
    if lo.startswith(("the camera ", "a camera ")):
        return c + "."
    if lo.startswith("camera "):
        return "The " + c + "."
    motion_phrase = ""
    for k, v in _CAMERA_VERB_MAP:
        if k in lo:
            motion_phrase = v
            break
    if not motion_phrase:
        return f"The camera executes a {c.lower()} move in a {fr_shot}."
    mods: list[str] = []
    if "large amplitude" in lo:
        mods.append("with large amplitude")
    elif "small amplitude" in lo:
        mods.append("with small amplitude")
    if "fast speed" in lo or "fast" in lo or "brisk" in lo:
        mods.append("at fast speed")
    elif "slow speed" in lo or "slow" in lo:
        mods.append("at slow speed")
    mod_s = (" " + " ".join(mods)) if mods else ""
    target = " toward <Subject 1>" if ("pushes" in motion_phrase or "zooms in" in motion_phrase) else ""
    return f"The camera {motion_phrase}{mod_s}{target}."


def _build_exit_clause(
    start_ss: PhysicalSceneState,
    default_framing: str,
    gender: str,
) -> str:
    """Deterministic physical return-to-baseline steps when exiting a stunt/close-up/prop/lighting shift."""
    poss = "his" if gender == "male" else "her"
    steps: list[str] = []
    if start_ss.held_prop.strip():
        steps.append(f"lowers {start_ss.held_prop.strip()} cleanly below the lower frame edge leaving empty relaxed hands")
    if start_ss.wearables.strip():
        steps.append(f"removes {start_ss.wearables.strip()} cleanly out of view")
    if start_ss.lighting_fx.strip():
        steps.append("lets the temporary lighting fade smoothly back to <Picture 1>'s baseline light")
    if start_ss.stage_bg.strip():
        steps.append("transitions smoothly back into <Picture 1>'s original <Subject 2> setting")
    if start_ss.skin_makeup.strip():
        steps.append(f"returns cleanly to {poss} exact natural face and lip tone from <Picture 1>")
    if start_ss.orientation != "front":
        steps.append("turns back smoothly to face straight ahead")
    if start_ss.framing != default_framing:
        steps.append(f"settles comfortably back into {poss} natural portrait framing")
    return ", then ".join(steps)


def _shared_continuity_anchor_en(
    start_ss: PhysicalSceneState,
    end_ss: PhysicalSceneState,
    def_fr: str,
    gender: str,
) -> str:
    """Anchor ONLY visual traits shared by BOTH start_ss and end_ss — NEVER re-inject discarded props/outfits/stages!"""
    shared = PhysicalSceneState(
        framing=start_ss.framing if start_ss.framing == end_ss.framing else def_fr,
        orientation=start_ss.orientation if start_ss.orientation == end_ss.orientation else "front",
        outfit=start_ss.outfit if (start_ss.outfit and start_ss.outfit == end_ss.outfit) else "",
        skin_makeup=start_ss.skin_makeup if (start_ss.skin_makeup and start_ss.skin_makeup == end_ss.skin_makeup) else "",
        wearables=start_ss.wearables if (start_ss.wearables and start_ss.wearables == end_ss.wearables) else "",
        held_prop=start_ss.held_prop if (start_ss.held_prop and start_ss.held_prop == end_ss.held_prop) else "",
        stage_bg=start_ss.stage_bg if (start_ss.stage_bg and start_ss.stage_bg == end_ss.stage_bg) else "",
        lighting_fx=start_ss.lighting_fx if (start_ss.lighting_fx and start_ss.lighting_fx == end_ss.lighting_fx) else "",
    )
    if not shared.is_non_default(def_fr) and not shared.outfit:
        return ""
    return shared.to_anchor_en(def_fr, gender=gender)


def _build_clean_restoration_clause(
    start_ss: PhysicalSceneState,
    end_ss: PhysicalSceneState,
    gender: str,
    *,
    full_origin_revert: bool = False,
    ref2_role: str = "",
) -> str:
    """Positively describe restored <Picture 1> baseline traits for elements cleared from start_ss -> end_ss.

    Concise (~14 words) so Qwen prompt tokens stay well below budget, NEVER names discarded props/outfits,
    and NEVER contradicts an active `<Picture 2>` `ref2_role`.
    """
    poss = "his" if gender == "male" else "her"
    if full_origin_revert:
        return f"back in {poss} exact original outfit from <Picture 1>, natural look, empty hands, and original <Subject 2> setting"
    parts: list[str] = []
    if start_ss.outfit.strip() and not end_ss.outfit.strip() and ref2_role != "outfit":
        parts.append(f"back in {poss} exact original outfit from <Picture 1>")
    if start_ss.skin_makeup.strip() and not end_ss.skin_makeup.strip() and ref2_role != "makeup":
        parts.append(f"with {poss} original natural complexion and lip tone")
    if start_ss.held_prop.strip() and not end_ss.held_prop.strip() and ref2_role != "prop":
        parts.append("empty-handed")
    if start_ss.wearables.strip() and not end_ss.wearables.strip():
        parts.append("without temporary accessories")
    if start_ss.stage_bg.strip() and not end_ss.stage_bg.strip() and ref2_role != "stage":
        parts.append("back in the original <Subject 2> setting")
    if start_ss.lighting_fx.strip() and not end_ss.lighting_fx.strip() and ref2_role != "stage":
        parts.append("under <Picture 1>'s baseline lighting")
    return ", ".join(parts)


_FRAMING_SCALE: dict[str, int] = {
    "macro_tabletop": 0,
    "extreme_close_up": 0,
    "tight_close_up": 1,
    "close_up": 2,
    "medium_close_up": 3,
    "half_body": 4,
    "medium_shot": 5,
    "stage_medium": 6,
}

_LEAD_CAM_MOVE_RE = re.compile(
    r"\b(?:camera|lens)\s+(?:(?:smoothly|slowly|gently|steadily|gradually|softly|briskly|quickly|and)\s+)*"
    r"(?:pulls?\s+(?:out|back)|pushes?\s+(?:in|back|closer)|widens?|tightens?|tracks?|arcs?|pans?|tilts?|trucks?)\b",
    re.I,
)
_LEAD_STATIC_CAM_RE = re.compile(
    r"^(?:\[Shot\s*1\]\s*)?(?:(?:The|A)\s+)?(?:camera\s+(?:holds?|remains?|stays?)\s+(?:a\s+)?(?:completely\s+)?(?:static|steady|stationary|still)|(?:static|steady|stationary)\s+(?:medium|half-body|close-up|tight|macro|stage))",
    re.I,
)
_ISOLATED_STATIC_CAM_SENT_RE = re.compile(
    r"^(?:The\s+)?camera\s+(?:holds?|remains?|stays?|keeps?)\s+(?:a\s+)?(?:completely\s+)?(?:static|steady|stationary|still)[^.<]*\.\s*",
    re.I,
)
_LEAD_CAM_PREFIX_RE = re.compile(
    r"^(?:(?:The\s+)?camera\s+(?:holds?|remains?|stays?|keeps?)\s+(?:a\s+)?(?:completely\s+)?(?:static|steady|stationary|still)\s+[a-z\s-]{3,40}?\s+(?:as|of|on|framing|capturing)\s+|"
    r"(?:Holding|Maintaining|Keeping)\s+(?:the\s+same\s+|a\s+)?(?:static|steady|stationary)\s+[a-z\s-]{3,40}?,\s*|"
    r"(?:In\s+)?(?:a\s+|an\s+|the\s+)?(?:static|steady|stationary)\s+[a-z\s-]{3,40}?\s+(?:shot\s+)?(?:of|on)\s+)(?=<Subject\b)",
    re.I,
)
_VERBLESS_SCENE_LEAD_RE = re.compile(
    r"^(<Subject\s*1>(?:\s*\(S1\))?)\s+((?:in|against|inside)\s+[^.<]+?)\.\s*(She|He)\s+",
    re.I,
)
_OLD_OUTFIT_REVERT_RE = re.compile(
    r"\b(?:blouse|pleated|skirt|ruffled|ribbon|bow|dissolv\w*|fading\s+away|melts?\s+into|<Subject\s*3>|<Picture\s*2>)\b",
    re.I,
)


def _normalize_shot_camera_prefix(
    pre_shot: str,
    *,
    cam_sentence: str,
    allow_llm_move: bool,
) -> str:
    """Guarantee EXACTLY ONE clean Official H3 camera sentence at the start of `[Shot 1]` (ZERO double camera or verbless fragments!)."""
    s = re.sub(r"^\[Shot\s*\d+\]\s*", "", (pre_shot or "").strip(), flags=re.I).strip()
    if allow_llm_move and _LEAD_CAM_MOVE_RE.search(s):
        return s
    # Strip ONLY `<`-free leading static camera sentences or framing preambles before `<Subject 1>`
    s = _ISOLATED_STATIC_CAM_SENT_RE.sub("", s, count=1).strip()
    s = _LEAD_CAM_PREFIX_RE.sub("", s, count=1).strip()
    # Fix verbless `<Subject 1> (S1) in the dim studio. She leans back...` -> `<Subject 1> (S1), in the dim studio, leans back...`
    s = _VERBLESS_SCENE_LEAD_RE.sub(r"\1, \2, ", s, count=1)
    if cam_sentence:
        return f"{cam_sentence} {s}".strip()
    return s


def _concise_ref2_garment_en(desc: str, max_words: int = 16) -> str:
    """Short, clause-clean factual garment hint for Ref2 steady/idle lock without clipping mid-phrase."""
    s = (desc or "").strip().rstrip(".")
    if not s or not s.isascii():
        return ""
    words = s.split()
    if len(words) <= max_words:
        return s
    # Keep first complete clause(s) up to `max_words` so we NEVER clip at "paired with black"
    clauses = [c.strip() for c in s.split(",") if c.strip()]
    kept: list[str] = []
    tot = 0
    for c in clauses:
        cw = len(c.split())
        if kept and tot + cw > max_words:
            break
        kept.append(c)
        tot += cw
    if kept:
        return ", ".join(kept).rstrip(",; ")
    win = words[:max_words]
    while len(win) > 5 and win[-1].rstrip(",;").lower() in ("with", "and", "or", "in", "on", "of", "the", "a", "an", "paired"):
        win.pop()
    return " ".join(win).rstrip(",; ")


def _framing_bridge_prose(start_fr: str, end_fr: str) -> str:
    """Return ONE crisp Official H3 camera-bridge sentence when `start_fr != end_fr` (ZERO negative 'jump cut'/'zoom' clutter!)."""
    if not start_fr or not end_fr or start_fr == end_fr:
        return ""
    e_lbl = FRAMING_LABELS.get(end_fr, "half-body shot").lower()
    e_shot = e_lbl if e_lbl.endswith("shot") else f"{e_lbl} shot"
    s_rank = _FRAMING_SCALE.get(start_fr, 3)
    e_rank = _FRAMING_SCALE.get(end_fr, 3)
    if e_rank > s_rank:
        return f"The camera smoothly pulls out at slow speed into a {e_shot}."
    return f"The camera smoothly pushes in at slow speed toward <Subject 1> into a {e_shot}."


def _clean_summary_action(raw: str, *, is_speech: bool) -> str:
    """Extract a clean, grammatical <=12-word verb phrase for `summary:` (idempotent, never leaves dangling prepositions!)."""
    default_s = "speaks naturally" if is_speech else "remains calmly present with closed lips"
    s = (raw or "").strip()
    if not s:
        return default_s
    # Strip `[Shot N]`, tags, and any leading camera/framing preamble before extracting subject action
    s = re.sub(r"\[Shot\s*\d+\]\s*", "", s, flags=re.I)
    s = re.sub(r"<d>.*?</d>", "", s, flags=re.S)
    s = re.sub(r"^(?:The\s+)?camera\s+[^.]*\.\s*", "", s, flags=re.I)
    s = re.sub(r"^(?:The\s+)?camera\s+[^,.;]*?\b(?:as|revealing|framing)\s+", "", s, flags=re.I)
    s = re.sub(r"^(?:Holding|Maintaining|Keeping)\s+(?:the\s+same\s+|a\s+)?(?:static|steady|stationary)\s+[a-z\s-]{3,40}?,\s*", "", s, flags=re.I)
    s = re.sub(r"^(?:In\s+)?(?:a\s+|an\s+|the\s+)?(?:static|steady|stationary)\s+[a-z\s-]{3,40}?\s+(?:shot\s+)?(?:of|on)\s+", "", s, flags=re.I)
    s = re.sub(r",?\s*(?:using\s+[^,.;]*|referencing\s*)?<Audio\s*\d+>[^,.;]*", "", s, flags=re.I)
    s = re.sub(r"<[^>]+>|\(S\d+\)", "", s)
    s = re.sub(r"^(?:in|against|inside)\s+(?:the\s+)?(?:dim|dark|minimal|minimalist)?\s*[^,.;]*studio[^,.;]*[.,;]?\s*", "", s, flags=re.I)
    s = re.sub(r"^(?:she|he)\s+", "", s, flags=re.I)
    s = re.sub(r"\b(?:says?|speaks?\s+with)\s*:?\s*(?:and\s*)?$", "", s, flags=re.I)
    s = re.sub(r"\s*,\s*,+", ",", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,.;:")
    words = s.split()
    bad_openers = ("of", "in", "to", "with", "referencing", "the", "a", "an", "her", "his", "silver", "thin-rimmed", "thin-frame", "cool", "static", "steady", "camera")
    if len(words) < 2 or words[0].lower().rstrip(",.;:") in bad_openers:
        return default_s
    _dangling = (
        "a", "an", "the", "to", "of", "in", "on", "with", "and", "from", "as", "her", "his",
        "into", "then", "before", "while", "after", "when", "that", "which", "for", "at",
        "nudges", "adjusts", "lifts", "gives", "takes", "shows", "looks", "reaches", "using",
        "black", "white", "red", "blue", "dark", "light",
    )
    if len(words) > 12:
        words = words[:12]
        cut_comma = -1
        for ci in range(len(words) - 1, 3, -1):
            if words[ci].endswith((",", ";", ".")):
                cut_comma = ci
                break
        if cut_comma >= 4:
            words = words[: cut_comma + 1]
    while len(words) > 2 and words[-1].rstrip(".,;:").lower() in _dangling:
        words.pop()
    return " ".join(words).rstrip(" ,.;:") or default_s


def _strip_outfit_anatomy_en(text: str) -> str:
    """Strip baseline `<Picture 1>` clothing/neckline cues (e.g. 'and bare shoulders') when an outfit swap is active."""
    s = (text or "").strip()
    if not s:
        return s
    s = re.sub(r",?\s*\band\s+bare\s+shoulders\b", "", s, flags=re.I)
    s = re.sub(r"\bbare\s+shoulders\b,?\s*", "", s, flags=re.I)
    s = re.sub(r"\boff-the-shoulder\s+\w+\b", "", s, flags=re.I)
    return re.sub(r"\s{2,}", " ", s).strip(" ,")


def _resolve_env_profile(host: HostPackage, active_stage_bg: str = "") -> dict[str, str]:
    """Classify the active scene (`outdoor` | `office_or_cafe` | `studio`) so prompts NEVER mislabel beaches/streets/offices as a studio booth."""
    src = (active_stage_bg or "").strip() or (host.visual.environment_en or "").strip()
    lo = src.lower()
    outdoor_kw = (
        "beach", "seaside", "sea ", "ocean", "coast", "coastal", "street", "lane", "paris", "tokyo",
        "night-market", "night market", "balcony", "terrace", "rooftop", "park", "outdoor", "rainy",
        "asphalt", "cobblestone", "sidewalk", "café table", "cafe table", "plaza", "garden", "mountain",
        "courtyard", "alley", "boardwalk", "harbor",
    )
    indoor_non_studio_kw = (
        "office", "editorial", "desk", "coffee shop", "cafe", "café", "room", "bedroom", "living room",
        "kitchen", "library", "bookshelf", "classroom", "bar ", "counter", "apartment", "window",
        "workshop", "maker",
    )
    if any(k in lo for k in outdoor_kw) and "indoor" not in lo:
        return {
            "kind": "outdoor",
            "scene_noun": "the scene",
            "speech_soundscape": "Crisp close-mic voice with subtle natural open-air ambience.",
            "idle_soundscape": "Quiet natural open-air ambience with zero speech.",
            "perf_soundscape": "Natural outdoor ambience with crisp movement foley and zero human speech.",
            "asmr_prefix": "Ultra-crisp close-mic binaural ASMR audio capturing soft whispering voice and delicate tactile cracking, squishing, and handling foley with zero background music.",
        }
    if any(k in lo for k in indoor_non_studio_kw) and "studio backdrop" not in lo and "matte studio" not in lo:
        return {
            "kind": "office_or_cafe",
            "scene_noun": "the scene",
            "speech_soundscape": "Crisp close-mic voice in a quiet indoor setting.",
            "idle_soundscape": "Quiet natural indoor room tone with zero speech.",
            "perf_soundscape": "Clean indoor ambience with crisp movement foley and zero human speech.",
            "asmr_prefix": "Ultra-crisp close-mic binaural ASMR audio capturing soft whispering voice and delicate tactile cracking, squishing, and handling foley with zero background music.",
        }
    return {
        "kind": "studio",
        "scene_noun": "the studio",
        "speech_soundscape": "Crisp close-mic voice in a quiet indoor studio booth.",
        "idle_soundscape": "Pure quiet indoor vocal booth room tone with zero speech.",
        "perf_soundscape": "Clean studio ambience with crisp movement foley and zero human speech.",
        "asmr_prefix": "Ultra-crisp close-mic binaural ASMR studio audio capturing soft whispering voice and delicate tactile cracking, squishing, and handling foley with zero background music.",
    }


def _default_style_opening(
    host: HostPackage,
    *,
    lighting_fx: str = "",
    has_outfit_override: bool = False,
    ref2_active: bool = False,
    active_stage_bg: str = "",
) -> str:
    """Official `ref-en.txt` §5.2 concise pre-`[Shot 1]` style & lighting establishing sentence (zero anatomy duplication!)."""
    style_pfx = (host.visual.style_prefix_en or "Live-action").strip().rstrip(",.")
    amb = (host.visual.ambient_light_en or "soft natural lighting").strip().rstrip(".")
    # Trim subject-specific clothing/anatomy enumeration already defined in `subject_definitions:`
    amb = re.sub(r"\s+outlining\s+.*?\s+(?=against|in|across)\b", " ", amb, flags=re.I)
    amb = _strip_outfit_anatomy_en(amb) if has_outfit_override else amb
    amb = re.sub(r"\s{2,}", " ", amb).strip(" ,.") or "crisp balanced lighting"
    env_p = _resolve_env_profile(host, active_stage_bg)
    if lighting_fx.strip():
        stage_tail = f" across {active_stage_bg.strip().rstrip('.')}" if active_stage_bg.strip() else f" illuminating {env_p['scene_noun']}"
        return (
            f"The target video uses a sleek {style_pfx} style matching <Picture 1>'s character fidelity, "
            f"with dynamic {lighting_fx.strip().rstrip('.')}{stage_tail}."
        )
    if active_stage_bg.strip():
        return (
            f"The target video uses a sleek {style_pfx} style matching <Picture 1>'s character fidelity "
            f"in {active_stage_bg.strip().rstrip('.')}."
        )
    if ref2_active and has_outfit_override:
        return f"The target video uses a sleek {style_pfx} style under {amb}."
    return f"The target video uses a sleek {style_pfx} style matching <Picture 1> under {amb}."


