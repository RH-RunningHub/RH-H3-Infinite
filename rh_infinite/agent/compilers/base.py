"""EngineCompiler Protocol & Shared Driver/Language Utilities (`rh_infinite/agent/compilers/base.py`).

Eliminates duplicated `SessionControlPoller`, `_make_audio_polish`, and broken `genderize_en` /
`_FINITE_LIGHT_VERB_RE` across H3 & Realita drivers and compilers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..schema.governance import GovernancePolicy
from ..schema.host import HostPackage
from ..schema.window import PhysicalSceneState, WindowBeat

# Object-pronoun prepositions/verbs where English "her" -> "him" (NOT "his"!)
_OBJ_HER_RE = re.compile(
    r"\b(behind|around|near|beside|past|for|with|at|to|toward|towards|from|on|upon|over|under|by|"
    r"illuminates?|bathes?|frames?|highlights?|warms?|touches?|surrounds?|faces?)\s+her\b",
    re.I,
)

# Only match true finite verbs — NEVER bare singular nouns like "glow" ("golden sunset glow through...")!
_TRUE_FINITE_LIGHT_VERB_RE = re.compile(
    r"\b(?:softly\s+|gently\s+|warmly\s+|faintly\s+|lightly\s+)?(?:"
    r"shimmers|flickers|glows|plays|shifts|drifts|ripples|dances|casts|bathes|illuminates|"
    r"washes|sweeps|gleams|glints|streams|catches|reflects|pulses|stays|remains|is|are)\b",
    re.I,
)


def genderize_en(text: str, gender: str) -> str:
    """Convert feminine pronouns to masculine cleanly (handles BOTH possessive 'his' AND object 'him'!)."""
    if not text or str(gender).lower() != "male":
        return text
    s = _OBJ_HER_RE.sub(lambda m: f"{m.group(1)} him", text)
    s = re.sub(r"\bShe\b", "He", s)
    s = re.sub(r"\bshe\b", "he", s)
    s = re.sub(r"\bHer\b", "His", s)
    s = re.sub(r"\bher\b", "his", s)
    s = re.sub(r"\bherself\b", "himself", s)
    s = re.sub(r"\bHerself\b", "Himself", s)
    return s


def env_motion_clause(host: HostPackage) -> str:
    """Grammatically valid ambient-lighting/environment tail clause (no doubled 'Soft crisp...' or bare-shoulder leaks!)."""
    raw = (host.visual.ambient_light_en or "").strip().rstrip(".")
    if not raw:
        return "Ambient studio lighting remains steady."
    txt = genderize_en(raw, host.persona.gender)
    # Trim subject-specific clothing/anatomy clauses so lighting tail stays pure lighting
    txt = re.sub(r"\s+outlining\s+.*?\s+(?=against|in|across)\b", " ", txt, flags=re.I)
    txt = re.sub(r"\s{2,}", " ", txt).strip(" ,.")
    if not txt:
        return "Ambient studio lighting remains steady."
    if _TRUE_FINITE_LIGHT_VERB_RE.search(txt):
        return txt[0].upper() + txt[1:] + "."
    lead_w = txt.split()[0].lower()
    if lead_w in ("soft", "crisp", "warm", "cool", "gentle", "subtle", "bright", "dim", "natural", "clean", "golden", "neon"):
        return f"{txt[0].upper() + txt[1:]} remains steady."
    lead = txt[0].lower() + txt[1:] if len(txt) > 1 and not txt.split()[0].isupper() else txt
    return f"Soft {lead} remains steady."


@dataclass
class CompiledPrompt:
    """Engine-native compiled output returned by any `EngineCompiler` implementation."""

    prompt: str
    body_en: str
    camera_en: str
    sfx_en: str
    prompt_state: str
    route_tag: str
    has_sfx: bool
    uses_audio_ref: bool
    audio_mode: str
    end_scene_state: PhysicalSceneState
    engine_extra: dict[str, Any] = field(default_factory=dict)


class EngineCompiler(Protocol):
    """Unified engine-compiler protocol shared by `H3PromptCompiler` and `RealitaPromptCompiler`."""

    engine_name: str

    def reload_host(self, host: HostPackage) -> None: ...

    def compile(
        self,
        beat: WindowBeat,
        *,
        scene_state: PhysicalSceneState,
        voice_tone_en: str,
        governance: GovernancePolicy,
        window_id: int,
    ) -> CompiledPrompt: ...


class SessionControlPoller:
    """Shared truncation-safe JSONL control-plane poller (replaces 2 duplicated copies in drivers!)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = path.stat().st_size if path.exists() else 0

    def poll_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            sz = self.path.stat().st_size
            if sz < self.offset:
                self.offset = 0
            if sz == self.offset:
                return []
            cmds: list[dict[str, Any]] = []
            with self.path.open("rb") as f:
                f.seek(self.offset)
                while True:
                    raw = f.readline()
                    if not raw or not raw.endswith(b"\n"):
                        break
                    self.offset = f.tell()
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            cmds.append(obj)
                    except json.JSONDecodeError:
                        continue
            return cmds
        except OSError:
            return []


def make_audio_polish(host_pkg: HostPackage, cfg: Any, *, bypass: bool = False) -> Any:
    """Single SSOT audio bed polish constructor shared by H3 & Realita live drivers.

    When `bypass=True` (e.g. ASMR raw foley mode), returns `None` so native crisp/wet micro-sounds pass untouched.
    """
    if bypass:
        return None
    from ...common.physics import LiveAudioBedPolish

    bed_ov = getattr(getattr(cfg, "audio", None), "bed_db_override", None)
    if bed_ov is not None:
        bed_db = float(bed_ov)
    else:
        raw_bed = float(host_pkg.vocal.ambient_bed_db)
        bed_db = -62.0 if raw_bed <= -48.0 else max(-62.0, raw_bed - 6.0)
    floor_db = min(-68.0, float(host_pkg.vocal.ambient_floor_db))
    sr_in = int(getattr(getattr(cfg, "audio", None), "sample_rate_in", 32000))
    return LiveAudioBedPolish(sr=sr_in, bed_db=bed_db, floor_db=floor_db)
