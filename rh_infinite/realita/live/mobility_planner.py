"""Tiered Action, Scene, and Vocal Mobility Planner (`rh_infinite/realita/live/mobility_planner.py`).

Replaces hardcoded static/hands-out-of-frame deadlocks with a 100% host-agnostic,
3-axis configurable capability envelope grounded in SenseNova-Realita streaming physics:

  1. ActionTier (A0..A3):
     - A0: Micro facial & head cues only (hands out of frame; ideal for calm IDLE / strict lock)
     - A1: Conversational upper-body & single-hand cues (wave, hair tuck, thumbs-up, scenery glance)
     - A2: Expressive burst & two-hand cues (heart arch, applause, double wave, chorus sway)
     - A3: Full-stage posture shifts & declared visible-prop interaction

  2. SceneTier (S0..S3):
     - S0: Locked studio (strict Static Shot, static background)
     - S1: Living world (Static Shot + organic ambient motion: breeze, waves, bokeh, lanterns)
     - S2: Cinematic gentle camera (unlocks Static Shot in global_text -> gentle push-in / float / lighting)
     - S3: Free stage camera & atmosphere evolution

  3. VocalTier (V0..V2):
     - V0: Conversational speech & silence only
     - V1: Speech + melodic a cappella singing & gentle humming (default ON, zero global conflict)
     - V2: Speech + melodic singing with soft acoustic / musical accompaniment

Includes:
  - `TierGuard`: graceful downgrade chain (`A3 -> A2 -> A1 -> A0`) + undeclared prop firewall
  - `PoseStateTracker`: smooth recovery prefixes & pose-aware `SETTLE` beats (zero Residual/Blend artifacts)
  - `SongPlanner`: viewer singing detection, custom lyric splitting, host-world original song library,
    and musical pacing (`~1.8-2.2 zh chars/s`, 4-6 chunks/phrase)
  - `ActionScenePlanner`: dynamic budget (IDLE=A0, normal=base, gift/command=burst), viewer action parsing,
    anti-repeat cooldown, and S1/S2 scene choreography.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from rh_infinite.agent.compiler.choreographer import genderize_en
from rh_infinite.agent.schema.host import HostPackage

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")


class ActionTier(IntEnum):
    A0 = 0  # Micro facial / eye / nod only (hands out of frame)
    A1 = 1  # Conversational upper-body & single-hand cues
    A2 = 2  # Expressive burst & two-hand gestures
    A3 = 3  # Full-stage posture shifts & declared props


class SceneTier(IntEnum):
    S0 = 0  # Locked studio (strict Static Shot, static background)
    S1 = 1  # Living world (Static Shot + organic ambient motion)
    S2 = 2  # Cinematic gentle camera (unlocks Static Shot in global_text)
    S3 = 3  # Free stage camera & lighting / atmosphere evolution


class VocalTier(IntEnum):
    V0 = 0  # Conversational speech only
    V1 = 1  # Speech + melodic a cappella singing / humming
    V2 = 2  # Speech + melodic singing with soft acoustic accompaniment


def parse_action_tier(val: str | int | ActionTier | None, default: ActionTier = ActionTier.A1) -> ActionTier:
    if isinstance(val, ActionTier):
        return val
    if val is None or val == "":
        return default
    if isinstance(val, int):
        return ActionTier(max(0, min(3, val)))
    s = str(val).strip().upper()
    mapping = {
        "A0": ActionTier.A0, "0": ActionTier.A0, "MICRO": ActionTier.A0, "LOCKED": ActionTier.A0,
        "A1": ActionTier.A1, "1": ActionTier.A1, "CONVERSATIONAL": ActionTier.A1, "LIGHT": ActionTier.A1,
        "A2": ActionTier.A2, "2": ActionTier.A2, "EXPRESSIVE": ActionTier.A2, "BURST": ActionTier.A2,
        "A3": ActionTier.A3, "3": ActionTier.A3, "STAGE": ActionTier.A3, "FREE": ActionTier.A3,
    }
    if s in mapping:
        return mapping[s]
    raise ValueError(f"Unknown ActionTier: {val!r} (expected A0/A1/A2/A3)")


def parse_scene_tier(val: str | int | SceneTier | None, default: SceneTier = SceneTier.S1) -> SceneTier:
    if isinstance(val, SceneTier):
        return val
    if val is None or val == "":
        return default
    if isinstance(val, int):
        return SceneTier(max(0, min(3, val)))
    s = str(val).strip().upper()
    mapping = {
        "S0": SceneTier.S0, "0": SceneTier.S0, "LOCKED": SceneTier.S0, "STATIC": SceneTier.S0,
        "S1": SceneTier.S1, "1": SceneTier.S1, "LIVING": SceneTier.S1, "AMBIENT": SceneTier.S1,
        "S2": SceneTier.S2, "2": SceneTier.S2, "CINEMATIC": SceneTier.S2, "CAMERA": SceneTier.S2,
        "S3": SceneTier.S3, "3": SceneTier.S3, "STAGE": SceneTier.S3, "FREE": SceneTier.S3,
    }
    if s in mapping:
        return mapping[s]
    raise ValueError(f"Unknown SceneTier: {val!r} (expected S0/S1/S2/S3)")


def parse_vocal_tier(val: str | int | VocalTier | None, default: VocalTier = VocalTier.V1) -> VocalTier:
    if isinstance(val, VocalTier):
        return val
    if val is None or val == "":
        return default
    if isinstance(val, int):
        return VocalTier(max(0, min(2, val)))
    s = str(val).strip().upper()
    mapping = {
        "V0": VocalTier.V0, "0": VocalTier.V0, "SPEECH": VocalTier.V0, "TALK": VocalTier.V0,
        "V1": VocalTier.V1, "1": VocalTier.V1, "SING": VocalTier.V1, "ACAPPELLA": VocalTier.V1,
        "V2": VocalTier.V2, "2": VocalTier.V2, "ACOUSTIC": VocalTier.V2, "MUSIC": VocalTier.V2, "BAND": VocalTier.V2,
    }
    if s in mapping:
        return mapping[s]
    raise ValueError(f"Unknown VocalTier: {val!r} (expected V0/V1/V2)")


# Recognizable visible props that may appear in a host's reference image description
_PROP_KEYWORDS: dict[str, re.Pattern[str]] = {
    "microphone": re.compile(r"\b(microphone|condenser mic|podcast mic|mic stand)\b", re.I),
    "cup": re.compile(r"\b(cup|mug|coffee cup|teacup|glass of|drink)\b", re.I),
    "phone": re.compile(r"\b(phone|smartphone|cellphone)\b", re.I),
    "guitar": re.compile(r"\b(guitar|ukulele|violin|piano)\b", re.I),
    "book": re.compile(r"\b(holding a book|notebook|diary|script)\b", re.I),
    "bouquet": re.compile(r"\b(bouquet|flower|flowers)\b", re.I),
    "lamp": re.compile(r"\b(desk lamp|oil lamp|lantern|lanterns)\b", re.I),
    "railing": re.compile(r"\b(railing|balcony)\b", re.I),
    "necklace": re.compile(r"\b(necklace|pendant necklace)\b", re.I),
    "headphones": re.compile(r"\b(headphones|headset)\b", re.I),
}

# Prop nouns blocked by TierGuard if NOT present in `profile.visible_props`
_PROP_FIREWALL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("microphone", re.compile(r"\b(microphone|mic)\b", re.I)),
    ("cup", re.compile(r"\b(cup|mug|coffee cup|teacup|glass|bottle|drink)\b", re.I)),
    ("phone", re.compile(r"\b(phone|smartphone|cellphone)\b", re.I)),
    ("guitar", re.compile(r"\b(guitar|ukulele|violin|piano)\b", re.I)),
    ("book", re.compile(r"\b(book|notebook|pen|quill)\b", re.I)),
    ("bouquet", re.compile(r"\b(bouquet|flower|flowers)\b", re.I)),
    ("headphones", re.compile(r"\b(headphones|headset)\b", re.I)),
    ("sword", re.compile(r"\b(sword|wand|umbrella|fan)\b", re.I)),
)


def extract_visible_props(host_pkg: HostPackage) -> frozenset[str]:
    v = host_pkg.visual
    blob = f" {v.subject_en} {v.environment_en} "
    found: set[str] = set()
    for prop, pat in _PROP_KEYWORDS.items():
        if pat.search(blob):
            found.add(prop)
    return frozenset(found)


def infer_scene_theme(host_pkg: HostPackage) -> str:
    v = host_pkg.visual
    blob = f"{host_pkg.host_id} {v.environment_en} {v.ambient_light_en} {v.style}".lower()
    if any(k in blob for k in ("beach", "ocean", "seaside", "waves", "coastal")) and "market" not in blob:
        return "beach"
    if any(k in blob for k in ("night-market", "nightmarket", "lantern", "stalls")):
        return "nightmarket"
    if any(k in blob for k in ("neon", "rainy", "cyberpunk", "asphalt")):
        return "neon_city"
    if any(k in blob for k in ("coffee", "cafe", "espresso", "edison")):
        return "cafe"
    if any(k in blob for k in ("anime", "sunset window")):
        return "anime_sunset"
    if any(k in blob for k in ("studio", "bookshelves", "maker", "pegboard")):
        return "studio"
    return "generic"


def extract_env_beats(host_pkg: HostPackage) -> tuple[str, ...]:
    """Derive short, grounded S1 ambient micro-motion beats strictly from HostPackage visual fields."""
    v = host_pkg.visual
    blob = f"{v.environment_en} {v.ambient_light_en} {getattr(v, 'retention_env_en', '')}".lower()
    beats: list[str] = []
    if any(k in blob for k in ("wave", "ocean", "beach", "sea", "coastal")):
        beats.append("as a light sea breeze gently lifts strands of hair while gentle ocean waves roll behind")
        beats.append("under bright coastal sunlight with soft ocean waves shimmering in the background")
    if any(k in blob for k in ("lantern", "night-market", "stalls", "crowd")):
        beats.append("as warm golden lanterns glow softly and distant evening passersby drift past behind")
        beats.append("against the softly glowing night-market lights and gentle coastal dusk breeze")
    if any(k in blob for k in ("neon", "rainy", "wet")):
        beats.append("as soft cyan and magenta neon reflections shimmer gently on the rainy street behind")
        beats.append("with gentle city night bokeh glowing softly behind")
    if any(k in blob for k in ("coffee", "cafe", "edison", "pendant")):
        beats.append("under the warm glowing cafe pendant lights with cozy bokeh behind")
    if any(k in blob for k in ("sunset", "clouds", "window")):
        beats.append("as warm golden sunset light glows softly through the window behind")
    if any(k in blob for k in ("studio", "pegboard", "bookshelves", "sunlight")):
        beats.append("in soft steady studio lighting with crisp depth behind")
    if not beats:
        beats.append("with subtle natural ambient light and calm life in the background")
    return tuple(beats)


@dataclass
class MobilityProfile:
    """3-Axis Configurable Capability Envelope for a Realita Streaming Host."""

    base_action_tier: ActionTier = ActionTier.A1
    burst_action_tier: ActionTier = ActionTier.A2
    idle_action_tier: ActionTier = ActionTier.A0
    scene_tier: SceneTier = SceneTier.S1
    vocal_tier: VocalTier = VocalTier.V1
    visible_props: frozenset[str] = field(default_factory=frozenset)
    env_beats: tuple[str, ...] = field(default_factory=tuple)
    scene_theme: str = "generic"
    framing: str = "close_up"

    @classmethod
    def for_host(
        cls,
        host_pkg: HostPackage,
        *,
        action_tier: str | int | ActionTier | None = None,
        burst_action_tier: str | int | ActionTier | None = None,
        idle_action_tier: str | int | ActionTier | None = None,
        scene_tier: str | int | SceneTier | None = None,
        vocal_tier: str | int | VocalTier | None = None,
    ) -> "MobilityProfile":
        framing = str(host_pkg.visual.framing or "close_up").strip().lower()
        if framing in ("half_body", "full_body"):
            def_base = ActionTier.A2
            def_burst = ActionTier.A3
        else:
            # Close-up & medium close-up: natural A1 conversational gestures, A2 burst on gifts/commands/chorus!
            def_base = ActionTier.A1
            def_burst = ActionTier.A2

        base_t = parse_action_tier(action_tier, default=def_base)
        if burst_action_tier is not None and burst_action_tier != "":
            burst_t = parse_action_tier(burst_action_tier, default=def_burst)
        else:
            # Auto-set burst to max(base_t, min(A2/A3, base_t + 1)) unless base is explicitly A0 locked!
            if action_tier is not None and base_t == ActionTier.A0:
                burst_t = ActionTier.A0
            else:
                burst_t = ActionTier(min(int(ActionTier.A3), max(int(base_t), int(def_burst))))
        idle_t = parse_action_tier(idle_action_tier, default=ActionTier.A0)
        sc_t = parse_scene_tier(scene_tier, default=SceneTier.S1)
        voc_t = parse_vocal_tier(vocal_tier, default=VocalTier.V1)

        return cls(
            base_action_tier=base_t,
            burst_action_tier=burst_t,
            idle_action_tier=idle_t,
            scene_tier=sc_t,
            vocal_tier=voc_t,
            visible_props=extract_visible_props(host_pkg),
            env_beats=extract_env_beats(host_pkg),
            scene_theme=infer_scene_theme(host_pkg),
            framing=framing,
        )

    @property
    def unlocks_global_camera(self) -> bool:
        return self.scene_tier >= SceneTier.S2

    @property
    def allows_singing(self) -> bool:
        return self.vocal_tier >= VocalTier.V1

    @property
    def allows_music_accompaniment(self) -> bool:
        return self.vocal_tier >= VocalTier.V2

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_tier": self.base_action_tier.name,
            "burst_action_tier": self.burst_action_tier.name,
            "idle_action_tier": self.idle_action_tier.name,
            "scene_tier": self.scene_tier.name,
            "vocal_tier": self.vocal_tier.name,
            "visible_props": sorted(self.visible_props),
            "scene_theme": self.scene_theme,
            "framing": self.framing,
        }


@dataclass(frozen=True)
class ActionSpec:
    action_id: str
    tier: ActionTier
    cue_en: str
    end_hands: str = "out_of_frame"  # out_of_frame | chest | face_cheek | overhead | side_point | prop
    end_head: str = "camera"         # camera | side_glance | tilted
    end_lean: str = "neutral"        # neutral | forward | turned
    downgrade_to: str | None = None
    fast_switch_ok: bool = True
    needs_settle_after: bool = False
    required_prop: str | None = None
    for_singing: bool = False


# Certified SenseNova-Realita Action Catalog (gender-neutralized via `genderize_en` at compile time)
ACTION_CATALOG: dict[str, ActionSpec] = {
    # ---------------- A0: Micro Facial & Head (Hands Out of Frame) ----------------
    "warm_smile": ActionSpec(
        "warm_smile", ActionTier.A0,
        "smiles warmly with soft bright eyes and gives a light natural nod, looking at the camera",
        end_hands="out_of_frame", end_head="camera",
    ),
    "bright_smile": ActionSpec(
        "bright_smile", ActionTier.A0,
        "breaks into a bright cheerful smile with crinkled eyes, looking warmly at the camera",
        end_hands="out_of_frame", end_head="camera",
    ),
    "amused_chuckle": ActionSpec(
        "amused_chuckle", ActionTier.A0,
        "gives an amused playful grin with crinkled eyes and a subtle head tilt, looking at the camera",
        end_hands="out_of_frame", end_head="tilted",
    ),
    "curious_tilt": ActionSpec(
        "curious_tilt", ActionTier.A0,
        "tilts her head gently with warm curious eyes and raised eyebrows, facing the camera",
        end_hands="out_of_frame", end_head="tilted",
    ),
    "soft_nod": ActionSpec(
        "soft_nod", ActionTier.A0,
        "gives a gentle reassuring nod with soft warm eyes, looking sincerely at the camera",
        end_hands="out_of_frame", end_head="camera",
    ),
    "radiant_smile": ActionSpec(
        "radiant_smile", ActionTier.A0,
        "lights up with a radiant delighted smile and sparkling crinkled eyes, giving a happy nod toward the camera",
        end_hands="out_of_frame", end_head="camera",
    ),
    "sing_feel_micro": ActionSpec(
        "sing_feel_micro", ActionTier.A0,
        "sways her head gently in time with the melody, eyes warm and expressive toward the camera",
        end_hands="out_of_frame", end_head="tilted", for_singing=True,
    ),

    # ---------------- A1: Conversational Upper-Body & Single-Hand ----------------
    "wave_hello": ActionSpec(
        "wave_hello", ActionTier.A1,
        "raises her right hand to shoulder height and gives a cheerful friendly wave toward the camera with a bright smile",
        end_hands="chest", end_head="camera", downgrade_to="bright_smile",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "tuck_hair": ActionSpec(
        "tuck_hair", ActionTier.A1,
        "raises one hand lightly to tuck a strand of hair behind her ear with a relaxed warm smile, looking at the camera",
        end_hands="face_cheek", end_head="tilted", downgrade_to="warm_smile",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "thumbs_up": ActionSpec(
        "thumbs_up", ActionTier.A1,
        "lifts her right hand to chest height giving a crisp cheerful thumbs-up toward the camera with a lively grin",
        end_hands="chest", end_head="camera", downgrade_to="bright_smile",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "cheek_peace": ActionSpec(
        "cheek_peace", ActionTier.A1,
        "lifts her right hand beside her cheek forming a cute playful V-sign with a bright cheerful smile toward the camera",
        end_hands="face_cheek", end_head="tilted", downgrade_to="amused_chuckle",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "glance_scenery": ActionSpec(
        "glance_scenery", ActionTier.A1,
        "glances briefly toward the scenery beside her with a delighted smile, then turns her bright gaze back to the camera",
        end_hands="out_of_frame", end_head="camera", downgrade_to="curious_tilt",
        fast_switch_ok=True, needs_settle_after=False,
    ),
    "lean_in_curious": ActionSpec(
        "lean_in_curious", ActionTier.A1,
        "leans slightly forward toward the camera with bright attentive eyes and an engaged warm smile",
        end_hands="out_of_frame", end_head="camera", end_lean="forward", downgrade_to="curious_tilt",
        fast_switch_ok=True, needs_settle_after=False,
    ),
    "light_shrug": ActionSpec(
        "light_shrug", ActionTier.A1,
        "lifts her shoulders lightly in a relaxed playful shrug with a wry warm grin, facing the camera",
        end_hands="out_of_frame", end_head="tilted", downgrade_to="amused_chuckle",
        fast_switch_ok=True, needs_settle_after=False,
    ),
    "hand_on_chest": ActionSpec(
        "hand_on_chest", ActionTier.A1,
        "places her right hand gently over her chest with a sincere warm smile, looking softly at the camera",
        end_hands="chest", end_head="camera", downgrade_to="soft_nod",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "sing_sway_gentle": ActionSpec(
        "sing_sway_gentle", ActionTier.A1,
        "sways her head and shoulders smoothly to the melody with one hand lightly poised near her chest, looking warmly at the camera",
        end_hands="chest", end_head="tilted", downgrade_to="sing_feel_micro",
        fast_switch_ok=False, needs_settle_after=True, for_singing=True,
    ),

    # ---------------- A2: Expressive Burst & Two-Hand Gestures ----------------
    "heart_gesture": ActionSpec(
        "heart_gesture", ActionTier.A2,
        "raises both hands at upper-chest height curving her fingers together to form a clear heart shape toward the camera with a sweet radiant smile",
        end_hands="chest", end_head="tilted", downgrade_to="cheek_peace",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "overhead_heart": ActionSpec(
        "overhead_heart", ActionTier.A2,
        "raises both arms beside her cheeks curving both hands inward above her head to form a big joyful overhead heart arch with a sweet smile",
        end_hands="overhead", end_head="tilted", downgrade_to="heart_gesture",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "double_wave": ActionSpec(
        "double_wave", ActionTier.A2,
        "raises both hands to shoulder height waving enthusiastically toward the camera with a big bright smile",
        end_hands="chest", end_head="camera", downgrade_to="wave_hello",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "applause": ActionSpec(
        "applause", ActionTier.A2,
        "brings both hands together at chest height clapping cheerfully toward the camera with a delighted smile",
        end_hands="chest", end_head="camera", downgrade_to="thumbs_up",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "cheer_fists": ActionSpec(
        "cheer_fists", ActionTier.A2,
        "lifts both clenched fists near her shoulders giving an energetic cheerful pump with sparkling eyes toward the camera",
        end_hands="chest", end_head="camera", downgrade_to="thumbs_up",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "point_scenery": ActionSpec(
        "point_scenery", ActionTier.A2,
        "gestures lightly to the side with an open hand indicating the background scenery, then smiles brightly back at the camera",
        end_hands="side_point", end_head="camera", downgrade_to="glance_scenery",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "ok_rings": ActionSpec(
        "ok_rings", ActionTier.A2,
        "lifts both hands beside her cheeks forming two crisp cheerful OK signs toward the camera with an upbeat smile",
        end_hands="face_cheek", end_head="camera", downgrade_to="thumbs_up",
        fast_switch_ok=True, needs_settle_after=True,
    ),
    "sing_chorus_sway": ActionSpec(
        "sing_chorus_sway", ActionTier.A2,
        "sways expressively to the rhythm of the chorus, lifting an open hand in a graceful lyrical arc at chest height with radiant eyes toward the camera",
        end_hands="chest", end_head="tilted", downgrade_to="sing_sway_gentle",
        fast_switch_ok=False, needs_settle_after=True, for_singing=True,
    ),
    "sing_finger_heart": ActionSpec(
        "sing_finger_heart", ActionTier.A2,
        "sways softly to the melody while raising her hand in a sweet finger-heart gesture toward the camera with a glowing smile",
        end_hands="chest", end_head="tilted", downgrade_to="sing_sway_gentle",
        fast_switch_ok=False, needs_settle_after=True, for_singing=True,
    ),

    # ---------------- A3: Full-Stage Posture & Declared Props ----------------
    "posture_shift_turn": ActionSpec(
        "posture_shift_turn", ActionTier.A3,
        "pivots her upper torso smoothly to a relaxed three-quarter angle with an open expressive hand gesture, looking warmly back toward the camera",
        end_hands="chest", end_head="camera", end_lean="turned", downgrade_to="point_scenery",
        fast_switch_ok=False, needs_settle_after=True,
    ),
    "touch_mic": ActionSpec(
        "touch_mic", ActionTier.A3,
        "leans slightly closer to the microphone beside her, resting one hand lightly near the mic stand with a warm intimate smile",
        end_hands="prop", end_head="camera", end_lean="forward", downgrade_to="hand_on_chest",
        fast_switch_ok=False, needs_settle_after=True, required_prop="microphone",
    ),
    "stage_groove": ActionSpec(
        "stage_groove", ActionTier.A3,
        "grooves smoothly with her shoulders and upper torso in rhythm with the song, guiding the melody with fluid expressive hand motion before the camera",
        end_hands="chest", end_head="tilted", end_lean="turned", downgrade_to="sing_chorus_sway",
        fast_switch_ok=False, needs_settle_after=True, for_singing=True,
    ),
}


class TierGuard:
    """Enforces ActionTier bounds and blocks undeclared physical prop hallucinations."""

    @staticmethod
    def resolve_action(
        action_id: str,
        *,
        max_tier: ActionTier,
        visible_props: frozenset[str],
    ) -> tuple[ActionSpec, bool]:
        """Resolve `action_id` within `max_tier` and `visible_props`; returns `(spec, was_downgraded)`."""
        spec = ACTION_CATALOG.get(action_id) or ACTION_CATALOG["warm_smile"]
        downgraded = False
        visited: set[str] = set()
        while True:
            prop_ok = (spec.required_prop is None) or (spec.required_prop in visible_props)
            tier_ok = (spec.tier <= max_tier)
            if prop_ok and tier_ok:
                return spec, downgraded
            downgraded = True
            visited.add(spec.action_id)
            nxt_id = spec.downgrade_to
            if (not nxt_id) or (nxt_id in visited) or (nxt_id not in ACTION_CATALOG):
                return (ACTION_CATALOG["sing_feel_micro"] if spec.for_singing else ACTION_CATALOG["warm_smile"]), True
            spec = ACTION_CATALOG[nxt_id]

    @staticmethod
    def check_undeclared_props(text: str, visible_props: frozenset[str]) -> list[str]:
        """Return list of prop names referenced in `text` that are NOT declared in `visible_props`."""
        hits: list[str] = []
        for prop_name, pat in _PROP_FIREWALL_PATTERNS:
            if prop_name not in visible_props and pat.search(text):
                hits.append(prop_name)
        return hits

    @staticmethod
    def sanitize_cue(cue_en: str, visible_props: frozenset[str], fallback_en: str) -> str:
        if TierGuard.check_undeclared_props(cue_en, visible_props):
            return fallback_en
        return cue_en


@dataclass
class PoseState:
    hands_zone: str = "out_of_frame"  # out_of_frame | chest | face_cheek | overhead | side_point | prop
    head_yaw: str = "camera"          # camera | side_glance | tilted
    body_lean: str = "neutral"        # neutral | forward | turned


class PoseStateTracker:
    """Tracks physical pose across causal segments to eliminate Realita Residual/Blend artifacts."""

    def __init__(self) -> None:
        self.state = PoseState()

    def reset(self) -> None:
        self.state = PoseState()

    def transition_prefix(self, next_spec: ActionSpec, gender: str) -> str:
        """Compute smooth recovery clause from current `PoseState` -> `next_spec` (official prompt_switching.md)."""
        cur_h = self.state.hands_zone
        nxt_h = next_spec.end_hands
        parts: list[str] = []

        if cur_h == "overhead" and nxt_h == "out_of_frame":
            parts.append("smoothly lowers her arms from overhead back out of frame and")
        elif cur_h == "overhead" and nxt_h != "overhead":
            parts.append("smoothly lowers her arms from overhead to chest height and")
        elif cur_h in ("chest", "face_cheek", "side_point", "prop") and nxt_h == "out_of_frame":
            parts.append("eases her hands smoothly back out of frame and")

        if self.state.body_lean == "turned" and next_spec.end_lean == "neutral":
            parts.append("turns comfortably back toward center and")
        elif self.state.body_lean == "forward" and next_spec.end_lean == "neutral":
            parts.append("settles comfortably back to neutral posture and")

        if not parts:
            return ""
        return genderize_en(" ".join(parts), gender)

    def build_settle_cue(self, gender: str) -> str:
        """Build pose-aware closed-lip `SETTLE` recovery matching official `08/09/11_refa2va` transitions."""
        cur_h = self.state.hands_zone
        if cur_h == "overhead":
            raw = "eases out of the overhead gesture and smoothly lowers both arms back down to rest out of frame, closing her lips in a calm warm smile silently"
        elif cur_h in ("chest", "face_cheek", "side_point", "prop"):
            raw = "eases out of the previous gesture and relaxes her hands smoothly back down to rest, with her lips gently closed in a warm smile silently"
        elif self.state.body_lean in ("forward", "turned"):
            raw = "settles smoothly back to a relaxed centered posture with her lips gently closed in a warm smile silently"
        else:
            raw = "eases into a calm relaxed smile with her lips gently closed, blinking naturally while facing the camera silently"
        return genderize_en(raw, gender)

    def apply(self, spec: ActionSpec) -> PoseState:
        self.state = PoseState(
            hands_zone=spec.end_hands,
            head_yaw=spec.end_head,
            body_lean=spec.end_lean,
        )
        return self.state

    def apply_settle(self) -> PoseState:
        self.state = PoseState(hands_zone="out_of_frame", head_yaw="camera", body_lean="neutral")
        return self.state


# ---------------- Singing / Song Planning ----------------

@dataclass(frozen=True)
class SongPiece:
    song_id: str
    title: str
    lang: str         # "zh" | "en"
    style: str        # "acoustic_ballad" | "bright_pop" | "gentle_lullaby" | "humming"
    phrases: tuple[str, ...]
    themes: tuple[str, ...] = ("generic",)


# Original royalty-free lyric repertoire tuned specifically to official Realita melodic density
# (6-10 zh chars or 4-7 en words per 5-chunk 3.54s / 6-chunk 4.25s phrase -> sustained melodic notes!)
_ORIGINAL_SONGS: tuple[SongPiece, ...] = (
    SongPiece(
        "zh_sea_breeze", "海风小调", "zh", "acoustic_ballad",
        phrases=(
            "海风轻轻吹过耳边，",
            "浪花唱着夏天的歌，",
            "阳光洒满金色沙滩，",
            "陪你听见心跳回声。",
        ),
        themes=("beach", "generic"),
    ),
    SongPiece(
        "zh_starry_night", "晚风星光", "zh", "gentle_lullaby",
        phrases=(
            "晚风轻轻吹散疲惫，",
            "满天星光落在眼眸，",
            "今夜别怕路途遥远，",
            "有我陪你慢慢地走。",
        ),
        themes=("nightmarket", "cafe", "anime_sunset", "generic"),
    ),
    SongPiece(
        "zh_sunny_pop", "晴天心情", "zh", "bright_pop",
        phrases=(
            "蓝色天空云朵飘过，",
            "嘴角扬起快乐节拍，",
            "把所有烦恼全丢掉，",
            "一起迎接灿烂今天！",
        ),
        themes=("beach", "studio", "anime_sunset", "generic"),
    ),
    SongPiece(
        "zh_lantern_dusk", "灯火人间", "zh", "acoustic_ballad",
        phrases=(
            "橘色灯火点亮街角，",
            "微风带来温柔晚安，",
            "人海之中刚好遇见，",
            "这一刻就值得珍藏。",
        ),
        themes=("nightmarket", "cafe", "generic"),
    ),
    SongPiece(
        "en_neon_rain", "Neon Rain", "en", "acoustic_ballad",
        phrases=(
            "Soft neon lights glow in the rain,",
            "Midnight whispers call your name,",
            "Hold on to this quiet beat,",
            "Everything feels warm tonight.",
        ),
        themes=("neon_city", "cafe", "generic"),
    ),
    SongPiece(
        "en_golden_hour", "Golden Breeze", "en", "bright_pop",
        phrases=(
            "Golden sunlight fills the sky,",
            "Feel the gentle rhythm rise,",
            "Let your worries drift away,",
            "Sing along with me tonight.",
        ),
        themes=("studio", "beach", "generic"),
    ),
)

_SING_TRIGGER_RE = re.compile(
    r"(唱首歌|唱一首|唱个歌|清唱|来首歌|来一首|唱两句|唱几句|唱一段|哼一段|哼首歌|哼个歌|点歌|开嗓|唱起来|给我唱|唱吧|唱一下|唱给我听"
    r"|\bsing\s+(?:a\s+song|for|us|me|something|it|one|along)\b|\bhum\s+(?:a\s+tune|a\s+melody|something)\b|\ba\s*cappella\b)",
    re.I,
)
_STOP_SING_RE = re.compile(
    r"(别唱了|不要唱了|停一下|暂停唱歌|先别唱|停止唱歌|\bstop\s+singing\b|\bstop\s+the\s+song\b)",
    re.I,
)
_CUSTOM_LYRIC_RE = re.compile(
    r"(?:唱这句|唱歌词|唱[：:]|\bsing\s*[:：])\s*(.+)$",
    re.I,
)


@dataclass
class SingRequest:
    title: str
    phrases: tuple[str, ...]
    style: str = "acoustic_ballad"       # acoustic_ballad | bright_pop | gentle_lullaby | humming
    accompaniment: str = "acappella"     # acappella | soft_acoustic
    user_triggered: bool = True
    intro_ack_line: str = ""


def split_lyrics_for_realita(
    lyrics: str | list[str] | tuple[str, ...],
    *,
    is_en: bool = False,
    max_zh_chars: int = 10,
    max_en_words: int = 7,
) -> list[str]:
    """Split lyrics into melodic Realita phrases (6-10 zh chars / 4-7 en words per 3.5-4.2s segment)."""
    raw_lines: list[str] = []
    if isinstance(lyrics, str):
        for seg in re.split(r"[\n/｜|;；。！？!?]+", lyrics):
            s = seg.strip(" \"'“”《》~～")
            if s:
                raw_lines.append(s)
    else:
        for item in lyrics:
            s = str(item or "").strip(" \"'“”《》")
            if s:
                raw_lines.append(s)

    out: list[str] = []
    for line in raw_lines:
        if is_en:
            words = line.split()
            if len(words) <= max_en_words:
                out.append(line.rstrip(",") + ("." if line[-1] not in ".!?" else ""))
            else:
                for i in range(0, len(words), max_en_words):
                    chunk = " ".join(words[i : i + max_en_words]).strip()
                    if chunk:
                        out.append(chunk)
        else:
            # Split long Chinese lines on commas or soft midpoints into 6-10 char vocal bars
            sub = [x.strip() for x in re.split(r"[，,、]+", line) if x.strip()]
            buf = ""
            for s in sub:
                c_buf = len(CJK_RE.findall(buf))
                c_s = len(CJK_RE.findall(s))
                if buf and (c_buf + c_s <= max_zh_chars):
                    buf = f"{buf}，{s}"
                else:
                    if buf:
                        out.append(buf)
                    if c_s > max_zh_chars + 2:
                        # Hard-split long unpunctuated bar in half
                        mid = len(s) // 2
                        out.append(s[:mid])
                        buf = s[mid:]
                    else:
                        buf = s
            if buf:
                out.append(buf)

    return [p for p in out if p.strip()][:6]


def estimate_sing_chunks(
    lyric_line: str,
    *,
    is_en: bool = False,
    chunk_dur_s: float = 17.0 / 24.0,
) -> int:
    """Map one lyric bar to melodic chunk duration (~1.8-2.3 zh chars/s -> 4-6 chunks = 2.83-4.25s)."""
    s = (lyric_line or "").strip()
    if not s:
        return 4
    if is_en:
        w = len(WORD_RE.findall(s))
        target_s = 2.83 if w <= 4 else (3.54 if w <= 7 else 4.25)
    else:
        n_zh = len(CJK_RE.findall(s))
        n_en = len(WORD_RE.findall(s))
        units = n_zh + n_en * 1.4
        if units <= 5.0:
            target_s = 2.83
        elif units <= 9.0:
            target_s = 3.54
        else:
            target_s = 4.25
    return max(4, min(6, int(round(target_s / max(chunk_dur_s, 0.1)))))


# ---------------- Viewer Action Detection ----------------

_VIEWER_ACTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("overhead_heart", re.compile(r"(头顶比心|大比心|大爱心|\boverhead\s+heart\b|\bbig\s+heart\b)", re.I)),
    ("heart_gesture", re.compile(r"(比个心|比心|笔芯|比爱心|发爱心|来个心|\bheart\s+gesture\b|\bmake\s+a\s+heart\b|\bfinger\s+heart\b)", re.I)),
    ("double_wave", re.compile(r"(双手挥手|双手招手|\bwave\s+both\b|\bdouble\s+wave\b)", re.I)),
    ("wave_hello", re.compile(r"(挥挥手|挥个手|挥手|招招手|打个招呼|拜拜|\bwave\s+(?:hello|hi|to|at)\b|\bgive\s+a\s+wave\b)", re.I)),
    ("applause", re.compile(r"(鼓鼓掌|鼓掌|拍拍手|拍手|\bclap\b|\bapplaud\b|\bapplause\b)", re.I)),
    ("thumbs_up", re.compile(r"(点个赞|点赞|竖大拇指|竖起大拇指|比个赞|\bthumbs?\s+up\b)", re.I)),
    ("cheek_peace", re.compile(r"(比个耶|比耶|剪刀手|比个V|比个v|\bpeace\s+sign\b|\bv[\s-]sign\b)", re.I)),
    ("ok_rings", re.compile(r"(比个OK|比个ok|比OK|\bok\s+sign\b)", re.I)),
    ("cheer_fists", re.compile(r"(握拳|加油手势|打气|\bfist\s+pump\b|\bcheer\b)", re.I)),
    ("tuck_hair", re.compile(r"(撩头发|撩一下头发|理头发|捋头发|\btuck\s+(?:your\s+)?hair\b)", re.I)),
    ("point_scenery", re.compile(r"(指一下风景|指指后面|看看后面|指一下海|指一下外面|\bpoint\s+at\s+the\b)", re.I)),
    ("glance_scenery", re.compile(r"(看看海|看下海|看看风景|看看外面|看一眼后面|\blook\s+at\s+the\s+(?:view|ocean|sea|scenery|sky)\b)", re.I)),
    ("lean_in_curious", re.compile(r"(凑近点|凑近看看|靠镜头近点|\blean\s+in\b|\bcome\s+closer\b)", re.I)),
    ("posture_shift_turn", re.compile(r"(转个身|侧下身|换个姿势|\bturn\s+slightly\b|\bshift\s+posture\b)", re.I)),
    ("touch_mic", re.compile(r"(摸话筒|扶话筒|靠近麦|\btouch\s+the\s+mic\b)", re.I)),
)

# Speech semantic coupling rules (used naturally when no explicit viewer command)
_SPEECH_SEMANTIC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wave_hello", re.compile(r"(哈喽|嗨|大家好|欢迎来到|欢迎进|拜拜|回头见|\bhello\b|\bhey\s+everyone\b|\bwelcome\b|\bbye\b)", re.I)),
    ("glance_scenery", re.compile(r"(海边|海浪|海风|风景|夕阳|晚霞|灯笼|霓虹|街角|雨夜|窗外|\bocean\b|\bbeach\b|\bview\b|\bsunset\b|\bneon\b|\boutside\b)", re.I)),
    ("thumbs_up", re.compile(r"(太棒了|真厉害|没问题|必须的|超赞|好主意|\bawesome\b|\bgreat\s+idea\b|\btotally\b|\bnail\s+it\b)", re.I)),
    ("hand_on_chest", re.compile(r"(谢谢你|感谢|感动|放心|别担心|抱抱|\bthank\s+you\b|\bmeans\s+a\s+lot\b|\bdon't\s+worry\b)", re.I)),
    ("cheek_peace", re.compile(r"(哈哈|嘿嘿|好玩|开心|比心|耶|\bhaha\b|\bfun\b|\bcheers\b)", re.I)),
)


@dataclass
class PlannedMotion:
    """Resolved per-segment visual & scene plan emitted by `ActionScenePlanner`."""

    action_id: str
    effective_action_tier: ActionTier
    scene_tier: SceneTier
    cue_en: str                    # Full grammatical predicate after `<Subject 1>` (incl. pose transition!)
    camera_clause_en: str          # `[Shot 1] Static Shot.` (S0/S1) or gentle cinematic framing prefix (S2/S3)
    env_beat_en: str               # Optional S1+ ambient micro-motion clause
    hands_out_of_frame: bool       # True ONLY when hands remain cleanly out of frame (A0 / IDLE / SETTLE)
    needs_settle_after: bool       # True if arms/hands entered frame and should ease back cleanly
    was_downgraded: bool = False
    pose_after: PoseState = field(default_factory=PoseState)


_S2_CAMERA_CLAUSES: tuple[str, ...] = (
    "[Shot 1] Gentle subtle breathing camera float.",
    "[Shot 1] Very slow gentle push-in.",
    "[Shot 1] Soft candid handheld camera drift.",
    "[Shot 1] Smooth gentle ease-out framing.",
)

_S3_CAMERA_CLAUSES: tuple[str, ...] = (
    "[Shot 1] Dynamic gentle dolly push-in with subtle light shift.",
    "[Shot 1] Smooth slight lateral arc framing the subject and background.",
    "[Shot 1] Expressive gentle handheld sway following the rhythm.",
    "[Shot 1] Slow cinematic pull-back revealing the vibrant atmosphere.",
)


class ActionScenePlanner:
    """Plans per-segment Action + Scene + Song choreography within `MobilityProfile`."""

    def __init__(self, host_pkg: HostPackage, profile: MobilityProfile | None = None) -> None:
        self.host = host_pkg
        self.profile = profile or MobilityProfile.for_host(host_pkg)
        self.pose = PoseStateTracker()
        self._turn_idx: int = 0
        self._env_idx: int = 0
        self._cam_idx: int = 0
        self._song_idx: int = 0
        self._last_gesture_turn: int = -10
        self._recent_actions: list[str] = []

    def reload_host(self, host_pkg: HostPackage, profile: MobilityProfile | None = None) -> None:
        self.host = host_pkg
        self.profile = profile or MobilityProfile.for_host(host_pkg)
        self.pose.reset()
        self._turn_idx = 0
        self._env_idx = 0
        self._cam_idx = 0
        self._last_gesture_turn = -10
        self._recent_actions.clear()

    def set_tiers(
        self,
        *,
        action_tier: str | int | ActionTier | None = None,
        burst_action_tier: str | int | ActionTier | None = None,
        idle_action_tier: str | int | ActionTier | None = None,
        scene_tier: str | int | SceneTier | None = None,
        vocal_tier: str | int | VocalTier | None = None,
    ) -> tuple[MobilityProfile, bool]:
        """Update tiers live; returns `(new_profile, need_global_reanchor)`."""
        old_cam = self.profile.unlocks_global_camera
        old_music = self.profile.allows_music_accompaniment
        old_sing = self.profile.allows_singing

        if action_tier is not None:
            self.profile.base_action_tier = parse_action_tier(action_tier, default=self.profile.base_action_tier)
            if burst_action_tier is None:
                # Keep burst >= base (or lock burst to A0 if user explicitly requested A0 lock)
                if self.profile.base_action_tier == ActionTier.A0:
                    self.profile.burst_action_tier = ActionTier.A0
                elif self.profile.burst_action_tier < self.profile.base_action_tier:
                    self.profile.burst_action_tier = self.profile.base_action_tier
        if burst_action_tier is not None:
            self.profile.burst_action_tier = parse_action_tier(burst_action_tier, default=self.profile.burst_action_tier)
        if idle_action_tier is not None:
            self.profile.idle_action_tier = parse_action_tier(idle_action_tier, default=self.profile.idle_action_tier)
        if scene_tier is not None:
            self.profile.scene_tier = parse_scene_tier(scene_tier, default=self.profile.scene_tier)
        if vocal_tier is not None:
            self.profile.vocal_tier = parse_vocal_tier(vocal_tier, default=self.profile.vocal_tier)

        need_reanchor = (
            (self.profile.unlocks_global_camera != old_cam)
            or (self.profile.allows_music_accompaniment != old_music)
            or (self.profile.allows_singing != old_sing)
        )
        return self.profile, need_reanchor

    @staticmethod
    def detect_viewer_action_request(text: str) -> str | None:
        if not text:
            return None
        for action_id, pat in _VIEWER_ACTION_RULES:
            if pat.search(text):
                return action_id
        return None

    @staticmethod
    def detect_stop_sing_request(text: str) -> bool:
        return bool(text and _STOP_SING_RE.search(text))

    def detect_viewer_sing_request(
        self,
        event_text: str,
        *,
        spoken_line: str = "",
        force_title: str = "",
        custom_lyrics: str | list[str] | tuple[str, ...] | None = None,
        style: str = "",
        accompaniment: str = "",
    ) -> SingRequest | None:
        """Detect a singing request from viewer danmaku or direct command and build a clean `SingRequest`."""
        if not self.profile.allows_singing:
            return None

        is_en = str(self.host.persona.language).lower().startswith("en")
        explicit = bool(custom_lyrics or force_title)
        if not explicit:
            if not event_text or not _SING_TRIGGER_RE.search(event_text):
                return None

        # Choose accompaniment obeying VocalTier
        req_accomp = accompaniment.strip().lower() if accompaniment else ""
        if not req_accomp:
            if re.search(r"(清唱|\ba\s*cappella\b|\bacappella\b)", event_text or "", re.I):
                req_accomp = "acappella"
            elif re.search(r"(伴奏|吉他|钢琴|音乐|\bguitar\b|\bpiano\b|\bacoustic\b)", event_text or "", re.I):
                req_accomp = "soft_acoustic"
            else:
                req_accomp = "soft_acoustic" if self.profile.allows_music_accompaniment else "acappella"
        if req_accomp == "soft_acoustic" and not self.profile.allows_music_accompaniment:
            req_accomp = "acappella"

        # Choose musical style
        req_style = style.strip().lower() if style else ""
        if not req_style:
            if re.search(r"(哼|hum)", event_text or "", re.I):
                req_style = "humming"
            elif re.search(r"(欢快|开心|流行|活泼| upbeat|pop|happy)", event_text or "", re.I):
                req_style = "bright_pop"
            elif re.search(r"(温柔|晚安|摇篮|舒缓|lullaby|soft|slow)", event_text or "", re.I):
                req_style = "gentle_lullaby"
            else:
                req_style = "acoustic_ballad"

        # 1. Explicit custom lyrics (from command or "唱：..." pattern)
        lyrics_input = custom_lyrics
        if not lyrics_input and event_text:
            m = _CUSTOM_LYRIC_RE.search(event_text)
            if m and len(m.group(1).strip()) >= 4:
                lyrics_input = m.group(1).strip()

        if lyrics_input:
            phrases = tuple(split_lyrics_for_realita(lyrics_input, is_en=is_en))
            if phrases:
                return SingRequest(
                    title=force_title or ("Custom Song" if is_en else "点歌清唱"),
                    phrases=phrases,
                    style=req_style,
                    accompaniment=req_accomp,
                    user_triggered=True,
                )

        # 2. Pick a theme-matched original song from repertoire (non-repeating!)
        lang = "en" if is_en else "zh"
        candidates = [
            s for s in _ORIGINAL_SONGS
            if s.lang == lang and self.profile.scene_theme in s.themes
        ]
        if not candidates:
            candidates = [s for s in _ORIGINAL_SONGS if s.lang == lang] or list(_ORIGINAL_SONGS)
        song = candidates[self._song_idx % len(candidates)]
        self._song_idx += 1

        return SingRequest(
            title=force_title or song.title,
            phrases=song.phrases,
            style=req_style or song.style,
            accompaniment=req_accomp,
            user_triggered=True,
        )

    def _camera_clause(self, *, is_idle: bool = False, is_sing: bool = False) -> str:
        st = self.profile.scene_tier
        if st <= SceneTier.S1:
            return "[Shot 1] Static Shot."
        if is_idle:
            return "[Shot 1] Calm steady camera with subtle organic breathing motion."
        pool = _S3_CAMERA_CLAUSES if st >= SceneTier.S3 else _S2_CAMERA_CLAUSES
        clause = pool[self._cam_idx % len(pool)]
        self._cam_idx += 1
        return clause

    def _env_beat(self, *, force: bool = False) -> str:
        if self.profile.scene_tier <= SceneTier.S0 or not self.profile.env_beats:
            return ""
        # Inject subtle ambient life on every ~2nd turn or when forced (IDLE/SING)
        if not force and (self._env_idx % 2 == 1):
            self._env_idx += 1
            return ""
        beat = self.profile.env_beats[self._env_idx % len(self.profile.env_beats)]
        self._env_idx += 1
        return beat

    def _pick_default_a0(self, expr_state: str) -> str:
        mapping = {
            "bright_smile": "bright_smile",
            "amused_chuckle": "amused_chuckle",
            "curious_listen": "curious_tilt",
            "soft_empathy": "soft_nod",
            "grateful_beam": "radiant_smile",
        }
        return mapping.get(expr_state, "warm_smile")

    def _record_action(self, action_id: str, spec: ActionSpec) -> None:
        self._recent_actions.append(action_id)
        if len(self._recent_actions) > 4:
            self._recent_actions.pop(0)
        if spec.tier >= ActionTier.A1 and spec.end_hands != "out_of_frame":
            self._last_gesture_turn = self._turn_idx

    def _finalize_plan(
        self,
        spec: ActionSpec,
        was_downgraded: bool,
        *,
        is_idle: bool = False,
        is_sing: bool = False,
        include_env: bool = True,
    ) -> PlannedMotion:
        gender = self.host.persona.gender
        prefix = self.pose.transition_prefix(spec, gender)
        base_cue = genderize_en(spec.cue_en, gender)
        base_cue = TierGuard.sanitize_cue(
            base_cue,
            self.profile.visible_props,
            genderize_en(ACTION_CATALOG["warm_smile"].cue_en, gender),
        )
        full_cue = f"{prefix} {base_cue}".strip() if prefix else base_cue
        pose_after = self.pose.apply(spec)
        hands_out = (spec.end_hands == "out_of_frame") and (not prefix)
        env_beat = self._env_beat(force=is_sing) if include_env else ""
        self._record_action(spec.action_id, spec)
        self._turn_idx += 1
        return PlannedMotion(
            action_id=spec.action_id,
            effective_action_tier=spec.tier,
            scene_tier=self.profile.scene_tier,
            cue_en=full_cue,
            camera_clause_en=self._camera_clause(is_idle=is_idle, is_sing=is_sing),
            env_beat_en=env_beat,
            hands_out_of_frame=hands_out,
            needs_settle_after=bool(spec.needs_settle_after or spec.end_hands != "out_of_frame"),
            was_downgraded=was_downgraded,
            pose_after=pose_after,
        )

    def plan_speech(
        self,
        *,
        spoken_line: str,
        expr_state: str = "warm_chat",
        broadcast_state: str = "",
        event_text: str = "",
        is_first_piece: bool = True,
        requested_action: str | None = None,
    ) -> PlannedMotion:
        """Select a dynamic-budget action & scene cue for a `SPEECH` segment."""
        is_gift = (broadcast_state == "gift_thank")
        is_opening = (broadcast_state == "stream_opening")
        explicit_act = requested_action or (self.detect_viewer_action_request(event_text) if is_first_piece else None)

        # Dynamic envelope budget:
        #   - Explicit viewer command or gift thank -> burst_action_tier (e.g. A2)
        #   - Normal conversational turns -> base_action_tier (e.g. A1)
        budget = self.profile.burst_action_tier if (explicit_act or is_gift) else self.profile.base_action_tier

        chosen_id: str | None = None
        if explicit_act:
            chosen_id = explicit_act
        elif is_gift and is_first_piece:
            chosen_id = "heart_gesture" if "heart_gesture" not in self._recent_actions[-2:] else "applause"
        elif is_opening and is_first_piece:
            chosen_id = "wave_hello"
        elif budget >= ActionTier.A1:
            # Respect natural human cadence: wait at least 1 calm A0 beat between hand gestures unless first reply!
            cooldown_ok = (self._turn_idx - self._last_gesture_turn) >= 2
            if cooldown_ok:
                for act_id, pat in _SPEECH_SEMANTIC_RULES:
                    if pat.search(spoken_line) and act_id not in self._recent_actions[-2:]:
                        chosen_id = act_id
                        break
                if chosen_id is None and is_first_piece and (self._turn_idx % 2 == 0):
                    # Gentle conversational variety from A1 pool
                    conv_pool = ("glance_scenery", "lean_in_curious", "tuck_hair", "light_shrug", "hand_on_chest")
                    for cand in conv_pool:
                        if cand not in self._recent_actions[-2:]:
                            chosen_id = cand
                            break

        if chosen_id is None:
            chosen_id = self._pick_default_a0(expr_state)

        spec, downgraded = TierGuard.resolve_action(
            chosen_id,
            max_tier=budget,
            visible_props=self.profile.visible_props,
        )
        return self._finalize_plan(spec, downgraded, is_idle=False, is_sing=False, include_env=True)

    def plan_fast_action(self, action_id: str) -> PlannedMotion:
        """Plan a 1-2 chunk (0.71-1.42s) express action burst (uses `burst_action_tier`)."""
        spec, downgraded = TierGuard.resolve_action(
            action_id,
            max_tier=self.profile.burst_action_tier,
            visible_props=self.profile.visible_props,
        )
        return self._finalize_plan(spec, downgraded, is_idle=False, is_sing=False, include_env=False)

    def plan_sing_phrase(
        self,
        *,
        phrase_idx: int,
        total_phrases: int,
        style: str = "acoustic_ballad",
    ) -> PlannedMotion:
        """Choreograph one melodic `SING` phrase matching `ActionTier` (gentle sway -> chorus lift -> warm close)."""
        is_climax = (total_phrases >= 3 and phrase_idx == total_phrases - 2) or (total_phrases == 2 and phrase_idx == 1)
        budget = self.profile.burst_action_tier if is_climax else max(self.profile.base_action_tier, ActionTier.A1 if self.profile.base_action_tier >= ActionTier.A1 else ActionTier.A0)

        if is_climax:
            if style == "bright_pop":
                cand = "sing_finger_heart"
            elif budget >= ActionTier.A3 and "microphone" in self.profile.visible_props:
                cand = "touch_mic"
            elif budget >= ActionTier.A3:
                cand = "stage_groove"
            else:
                cand = "sing_chorus_sway"
        elif phrase_idx == 0:
            cand = "sing_sway_gentle"
        else:
            cand = "sing_feel_micro" if (phrase_idx % 2 == 1 and not is_climax) else "sing_sway_gentle"

        spec, downgraded = TierGuard.resolve_action(
            cand,
            max_tier=budget,
            visible_props=self.profile.visible_props,
        )
        return self._finalize_plan(spec, downgraded, is_idle=False, is_sing=True, include_env=True)

    def plan_settle(self) -> PlannedMotion:
        """Plan a 1-chunk (0.71s) pose-aware closed-lip `SETTLE` recovery beat."""
        gender = self.host.persona.gender
        had_hands = (self.pose.state.hands_zone != "out_of_frame")
        cue = self.pose.build_settle_cue(gender)
        pose_after = self.pose.apply_settle()
        return PlannedMotion(
            action_id="pose_settle",
            effective_action_tier=ActionTier.A0,
            scene_tier=self.profile.scene_tier,
            cue_en=cue,
            camera_clause_en=self._camera_clause(is_idle=True, is_sing=False),
            env_beat_en="",
            hands_out_of_frame=(not had_hands),
            needs_settle_after=False,
            was_downgraded=False,
            pose_after=pose_after,
        )

    def plan_idle(self, idle_cue_en: str) -> PlannedMotion:
        """Plan a calm closed-lip `IDLE` beat (always `idle_action_tier`, default A0!)."""
        gender = self.host.persona.gender
        prefix = ""
        if self.pose.state.hands_zone != "out_of_frame":
            prefix = genderize_en("relaxes her hands smoothly out of frame and", gender)
        self.pose.apply_settle()
        cue = f"{prefix} {idle_cue_en}".strip() if prefix else idle_cue_en
        return PlannedMotion(
            action_id="calm_presence",
            effective_action_tier=self.profile.idle_action_tier,
            scene_tier=self.profile.scene_tier,
            cue_en=cue,
            camera_clause_en=self._camera_clause(is_idle=True, is_sing=False),
            env_beat_en=self._env_beat(force=False),
            hands_out_of_frame=True,
            needs_settle_after=False,
            was_downgraded=False,
            pose_after=self.pose.state,
        )
