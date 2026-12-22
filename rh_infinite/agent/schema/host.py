"""Canonical Host Character Library Schema — `HostPackage v2` (`rh_infinite/agent/schema/host.py`).

Clean, language-neutral, validated character package powering ALL engines (H3 & Realita) and the
`HostRegistry` management framework:
  - Eliminates all dead v4 fields (`prefix_pt_hint`, `scene_desc_en`, `shot_prefix_en`, dead
    `BroadcastStyle` knobs, `ambient_cues`, `fallback_lines`).
  - Eliminates `_zh`-suffix pollution on English hosts (canonical keys: `role_summary`, `background`,
    `traits`, `topic_domains`, `forbidden_tones`, `opening_line`, `visible_world`, `forbidden_world`)
    while preserving read-only compatibility properties so no external caller breaks.
  - Fixes `dynamic_header(held_prop=...)` so held props are actually rendered in H3 headers.
  - Fixes `visual_hash()` to include ref image, ref audio, framing, style, and retention_env.
  - Provides `with_persona_patch()` (single SSOT replacing duplicated driver helpers), `validate()`,
    and `to_yaml_dict()` for full Host Library CRUD.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Any

from .window import FRAMING_LABELS

VALID_LANGUAGES = ("zh", "en", "fr", "ja")
VALID_GENDERS = ("female", "male")
VALID_STYLES = ("live_action", "3d_cg", "anime_2d", "cyberpunk_photo")
VALID_FRAMINGS = ("close_up", "medium_close_up", "half_body", "medium_shot", "macro_tabletop", "stage_medium")
VALID_TIME_OF_DAY = (
    "daytime_sunny",
    "daytime_cloudy",
    "golden_hour",
    "dusk_evening",
    "night_indoor",
    "night_street",
    "indoor_bright",
    "indoor_studio",
)


@dataclass(frozen=True)
class MotionEnvelope:
    """Safe per-host physical motion bounds & style guidance."""

    allow_head_turn_deg: int = 32
    allow_hand_near_face: bool = True
    style_guidance: str = ""
    forbidden_patterns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_head_turn_deg": self.allow_head_turn_deg,
            "allow_hand_near_face": self.allow_hand_near_face,
            "style_guidance": self.style_guidance,
            "forbidden_patterns": list(self.forbidden_patterns),
        }


@dataclass(frozen=True)
class VisualAnchor:
    """Immutable physical & visual grounding contract for one livestream host."""

    ref_image_path: str
    width: int
    height: int
    style: str = "live_action"              # live_action | 3d_cg | anime_2d | cyberpunk_photo
    style_prefix_en: str = "Live-action"
    framing: str = "medium_close_up"        # close_up | medium_close_up | half_body
    time_of_day: str = "indoor_studio"
    subject_en: str = ""
    environment_en: str = ""
    ambient_light_en: str = ""
    retention_env_en: str = ""
    visible_world: str = ""
    forbidden_world: str = ""
    motion_envelope: MotionEnvelope = field(default_factory=MotionEnvelope)

    # Read-only legacy compatibility aliases
    @property
    def visible_world_zh(self) -> str:
        return self.visible_world

    @property
    def forbidden_world_zh(self) -> str:
        return self.forbidden_world

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_image_path": self.ref_image_path,
            "width": self.width,
            "height": self.height,
            "style": self.style,
            "style_prefix_en": self.style_prefix_en,
            "framing": self.framing,
            "time_of_day": self.time_of_day,
            "subject_en": self.subject_en,
            "environment_en": self.environment_en,
            "ambient_light_en": self.ambient_light_en,
            "retention_env_en": self.retention_env_en,
            "visible_world": self.visible_world,
            "forbidden_world": self.forbidden_world,
            "motion_envelope": self.motion_envelope.to_dict(),
        }


@dataclass(frozen=True)
class VocalProfile:
    """Calibrated voice physics & ambient audio polish parameters."""

    ref_audio_path: str
    timbre_en: str = "warm, crisp, and natural"
    # Mandarin: seconds per CJK speech char (~0.165); English: seconds per semantic word (~0.27)
    speech_s_per_unit: float = 0.168
    speech_overhead_s: float = 0.06
    ambient_bed_db: float = -60.0
    ambient_floor_db: float = -72.0
    tone_anchors: dict[str, str] = field(default_factory=dict)

    @property
    def speech_s_per_char(self) -> float:
        return self.speech_s_per_unit

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ref_audio_path": self.ref_audio_path,
            "timbre_en": self.timbre_en,
            "speech_s_per_unit": self.speech_s_per_unit,
            "speech_overhead_s": self.speech_overhead_s,
            "ambient_bed_db": self.ambient_bed_db,
            "ambient_floor_db": self.ambient_floor_db,
        }
        if self.tone_anchors:
            d["tone_anchors"] = dict(self.tone_anchors)
        return d


@dataclass(frozen=True)
class PresenceUISpec:
    """Host-specific localized UI & live-feed copy (zero hardcoded persona copy in Web Studio)."""

    locale: str = "zh"
    scene_tag: str = ""
    idle_chapter: str = ""
    idle_feed_label: str = ""
    afterglow_feed_label: str = ""
    quiet_state_label: str = ""
    idle_thought: str = ""
    default_viewer: str = ""
    input_placeholder: str = ""
    viewer_presets: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "locale": self.locale,
            "scene_tag": self.scene_tag,
            "idle_chapter": self.idle_chapter,
            "idle_feed_label": self.idle_feed_label,
            "afterglow_feed_label": self.afterglow_feed_label,
            "quiet_state_label": self.quiet_state_label,
            "idle_thought": self.idle_thought,
            "default_viewer": self.default_viewer,
            "input_placeholder": self.input_placeholder,
            "viewer_presets": list(self.viewer_presets),
        }


@dataclass(frozen=True)
class HostPersonaSpec:
    """Clean, language-neutral character identity & baseline affect."""

    name: str
    language: str = "zh"                    # "zh" | "en"
    gender: str = "female"                  # "female" | "male"
    role_summary: str = ""
    background: str = ""
    traits: tuple[str, ...] = ()
    topic_domains: tuple[str, ...] = ()
    forbidden_tones: tuple[str, ...] = ()
    opening_line: str = ""                  # Used ONLY for W0 boot warmup / offline fallback
    base_valence: float = 0.72
    base_arousal: float = 0.45
    base_warmth: float = 0.78
    base_playfulness: float = 0.65

    # Read-only legacy compatibility aliases
    @property
    def role_summary_zh(self) -> str:
        return self.role_summary

    @property
    def background_zh(self) -> str:
        return self.background

    @property
    def traits_zh(self) -> tuple[str, ...]:
        return self.traits

    @property
    def topic_domains_zh(self) -> tuple[str, ...]:
        return self.topic_domains

    @property
    def fallback_lines(self) -> tuple[str, ...]:
        return (self.opening_line,) if self.opening_line else ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "language": self.language,
            "gender": self.gender,
            "role_summary": self.role_summary,
            "background": self.background,
            "traits": list(self.traits),
            "topic_domains": list(self.topic_domains),
            "forbidden_tones": list(self.forbidden_tones),
            "opening_line": self.opening_line,
            "affect_baseline": {
                "valence": self.base_valence,
                "arousal": self.base_arousal,
                "warmth": self.base_warmth,
                "playfulness": self.base_playfulness,
            },
        }


@dataclass(frozen=True)
class HostPackage:
    """Unified, validated, self-contained Character Package (`schema_version = 2`)."""

    host_id: str
    display_title: str
    persona: HostPersonaSpec
    visual: VisualAnchor
    vocal: VocalProfile
    presence_ui: PresenceUISpec | None = None
    quick_actions: tuple[dict[str, Any], ...] = ()
    governance_override: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 2
    source_path: str = ""

    def effective_presence_ui(self) -> PresenceUISpec:
        is_en = self.persona.language == "en"
        ui = self.presence_ui
        default_tag = self.display_title.split("·")[-1].strip() if "·" in self.display_title else self.display_title
        return PresenceUISpec(
            locale=(ui.locale if ui and ui.locale else ("en" if is_en else "zh")),
            scene_tag=(ui.scene_tag if ui and ui.scene_tag else default_tag),
            idle_chapter=(ui.idle_chapter if ui and ui.idle_chapter else ("Live Presence" if is_en else "直播在场")),
            idle_feed_label=(ui.idle_feed_label if ui and ui.idle_feed_label else ("Live Presence" if is_en else "安静在场")),
            afterglow_feed_label=(ui.afterglow_feed_label if ui and ui.afterglow_feed_label else ("Afterglow" if is_en else "话尾余韵")),
            quiet_state_label=(ui.quiet_state_label if ui and ui.quiet_state_label else ("Quiet" if is_en else "安静陪播")),
            idle_thought=(
                ui.idle_thought
                if ui and ui.idle_thought
                else (
                    f"{self.persona.name} relaxes naturally on stream, watching for chat."
                    if is_en
                    else f"{self.persona.name}自然在场，放松看着镜头等待公屏互动。"
                )
            ),
            default_viewer=(ui.default_viewer if ui and ui.default_viewer else ("Alex" if is_en else "阿哲")),
            input_placeholder=(
                ui.input_placeholder
                if ui and ui.input_placeholder
                else (f"Send a chat message to {self.persona.name}..." if is_en else f"发条弹幕和{self.persona.name}聊聊…")
            ),
            viewer_presets=(
                ui.viewer_presets
                if ui and ui.viewer_presets
                else (("Alex", "Sam", "Mia", "Leo") if is_en else ("阿哲", "小琳", "老周", "阿强"))
            ),
        )

    def default_opening_line(self) -> str:
        if self.persona.opening_line.strip():
            return self.persona.opening_line.strip()
        if self.persona.language == "en":
            return f"Hey everyone, {self.persona.name} is live! Drop a note in chat."
        return f"哈喽大家好，我是{self.persona.name}，刚开播，随便聊聊呀。"

    # -- Official MiniMax-H3 Ref2VA Shared Prefix & Dynamic Header Builders --

    @staticmethod
    def _ref2_subject_line(ref2_role: str = "", ref2_desc: str = "") -> str:
        role = (ref2_role or "").strip().lower()
        if not role:
            return ""
        raw_desc = (ref2_desc or "").strip().rstrip(".")
        # Never leak raw Chinese/non-ASCII UI notes into English H3 Ref2VA headers!
        desc = raw_desc if (raw_desc and raw_desc.isascii()) else ""
        if role == "outfit":
            detail = f" ({desc})" if desc else ""
            return f"<Subject 3> is the outfit and wardrobe design shown in <Picture 2>{detail}.\n"
        if role == "prop":
            detail = f" ({desc})" if desc else ""
            return f"<Subject 3> is the foreground prop or tactile object shown in <Picture 2>{detail}.\n"
        if role == "stage":
            detail = f" ({desc})" if desc else ""
            return f"<Subject 3> is the stage scene, backdrop, and lighting atmosphere shown in <Picture 2>{detail}.\n"
        if role == "makeup":
            detail = f" ({desc})" if desc else ""
            return f"<Subject 3> is the cosmetic shade, lipstick/makeup look, or skin finish shown in <Picture 2>{detail}.\n"
        detail = f" ({desc})" if desc else ""
        return f"<Subject 3> is the visual reference element shown in <Picture 2>{detail}.\n"

    @staticmethod
    def _strip_baseline_garment_en(subj: str) -> str:
        """Remove baseline `<Picture 1>` outfit clauses when an outfit override or Ref2 outfit is active!

        Prevents MiniMax-H3 from seeing contradictory garments in `subject_definitions:` vs `retention_analysis:`
        (e.g. 'minimalist dark charcoal-gray draped off-the-shoulder top' fighting `<Subject 3>` from `<Picture 2>`!).
        """
        import re as _re

        s = (subj or "").strip().rstrip(".")
        if not s:
            return s
        # Strip trailing clothing clauses introduced by `, and a ... top/dress/shirt/jacket/suit/gown/sweater/collar/outfit`
        # or `, wearing ...`
        s = _re.sub(
            r",?\s*(?:and\s+)?(?:wearing\s+[^,.;]+|(?:a|an)\s+[^,.;]*?\b(?:top|dress|gown|shirt|blouse|jacket|coat|suit|blazer|sweater|hoodie|cardigan|t-?shirt|collar|outfit|uniform|kimono|hanfu|vest|skirt)\b[^,.;]*)$",
            "",
            s,
            flags=_re.I,
        ).strip(" ,;")
        return s or (subj or "").strip().rstrip(".")

    def shared_prefix_speech(
        self,
        *,
        ref2_role: str = "",
        ref2_desc: str = "",
        strip_outfit: bool = False,
    ) -> str:
        """Exact immutable `<Picture 1>` (+ optional `<Picture 2>`) / `<Audio 1>` prefix cached by Qwen LCP."""
        raw_subj = self.visual.subject_en.strip().rstrip(".")
        subj = self._strip_baseline_garment_en(raw_subj) if (strip_outfit or ref2_role == "outfit") else raw_subj
        env = self.visual.environment_en.strip().rstrip(".")
        timbre = (self.vocal.timbre_en or "warm, crisp, and natural").strip().rstrip(".")
        ref2_line = self._ref2_subject_line(ref2_role, ref2_desc)
        return (
            "subject_definitions:\n"
            f"<Subject 1> is the person in <Picture 1>, {subj}.\n"
            f"<Subject 2> is the environment in <Picture 1>, {env}.\n"
            f"{ref2_line}"
            f"<Audio 1> is the voice-timbre reference for <Subject 1> (S1), {timbre}.\n"
        )

    def shared_prefix_silent(
        self,
        *,
        ref2_role: str = "",
        ref2_desc: str = "",
        strip_outfit: bool = False,
    ) -> str:
        """Exact immutable silent `<Picture 1>` (+ optional `<Picture 2>`) prefix cached by Qwen LCP."""
        raw_subj = self.visual.subject_en.strip().rstrip(".")
        subj = self._strip_baseline_garment_en(raw_subj) if (strip_outfit or ref2_role == "outfit") else raw_subj
        env = self.visual.environment_en.strip().rstrip(".")
        ref2_line = self._ref2_subject_line(ref2_role, ref2_desc)
        return (
            "subject_definitions:\n"
            f"<Subject 1> is the person in <Picture 1>, {subj}.\n"
            f"<Subject 2> is the environment in <Picture 1>, {env}.\n"
            f"{ref2_line}"
        )

    def _retention_block(
        self,
        *,
        uses_audio_ref: bool,
        instrumental_only: bool = False,
        held_prop: str = "",
        wearables: str = "",
        lighting_fx: str = "",
        outfit: str = "",
        skin_makeup: str = "",
        stage_bg: str = "",
        env_retention_en: str = "",
        ref2_role: str = "",
        ref2_desc: str = "",
    ) -> str:
        role2 = (ref2_role or "").strip().lower()
        raw_d2 = (ref2_desc or "").strip().rstrip(".")
        desc2 = raw_d2 if (raw_d2 and raw_d2.isascii()) else ""
        has_outfit_change = bool(outfit.strip()) or role2 == "outfit"
        has_makeup_change = bool(skin_makeup.strip()) or role2 == "makeup"
        if has_outfit_change or has_makeup_change:
            mods: list[str] = []
            if role2 == "outfit":
                mods.append("replace outfit with <Subject 3> from <Picture 2>")
            elif outfit.strip():
                mods.append(f"outfit changes to {outfit.strip().rstrip('.')}")
            if role2 == "makeup":
                mods.append("apply <Subject 3> makeup from <Picture 2>")
            if skin_makeup.strip():
                mods.append(f"makeup displays {skin_makeup.strip().rstrip('.')}")
            lines = [
                f"<Subject 1> ([Shot 1]): partially_preserved - <Picture 1> face, hair, and style preserved; {'; '.join(mods)}."
            ]
        else:
            lines = [
                "<Subject 1> ([Shot 1]): fully_preserved - <Picture 1> identity, hair, styling, and outfit retained."
            ]
        if wearables.strip():
            lines.append(f"Temporary wearable accessory on <Subject 1>: {wearables.strip().rstrip('.')}.")
        if held_prop.strip():
            lines.append(f"Foreground prop held or manipulated by <Subject 1>: {held_prop.strip().rstrip('.')}.")
        if role2 == "stage":
            lines.append(
                "<Subject 2> ([Shot 1]): weak_reference - replaced smoothly by the stage backdrop and atmosphere from <Picture 2>."
            )
            lines.append(
                f"<Subject 3> ([Shot 1]): fully_preserved - stage environment, backdrop, and lighting from <Picture 2>"
                + (f" ({desc2})" if desc2 else "")
                + " surround <Subject 1>."
            )
        else:
            if env_retention_en.strip() and "partially_preserved" in env_retention_en.lower():
                note = env_retention_en.strip()
                if not note.startswith("<Subject 2>"):
                    note = f"<Subject 2> ([Shot 1]): {note}"
                lines.append(note.rstrip(".") + ".")
            elif stage_bg.strip():
                lines.append(
                    f"<Subject 2> ([Shot 1]): weak_reference - replaced smoothly by {stage_bg.strip().rstrip('.')}."
                )
            elif lighting_fx.strip():
                lines.append(
                    f"<Subject 2> ([Shot 1]): partially_preserved - the original <Subject 2> setting from <Picture 1> stays intact "
                    f"while dynamic {lighting_fx.strip().rstrip('.')} transforms the lighting and atmosphere."
                )
            elif self.visual.retention_env_en.strip():
                lines.append(self.visual.retention_env_en.strip())
            if role2 == "outfit":
                lines.append(
                    "<Subject 3> ([Shot 1]): attribute_transfer - exact outfit colors, collar, fabric, and cut from <Picture 2> onto <Subject 1>."
                )
            elif role2 == "prop":
                lines.append(
                    "<Subject 3> ([Shot 1]): fully_preserved - exact object from <Picture 2> in foreground interaction with <Subject 1>."
                )
            elif role2 == "makeup":
                lines.append(
                    "<Subject 3> ([Shot 1]): attribute_transfer - exact cosmetic shade and finish from <Picture 2> onto <Subject 1>."
                )
            elif role2:
                lines.append(
                    "<Subject 3> ([Shot 1]): attribute_transfer - visual elements from <Picture 2> integrated with <Subject 1>."
                )
        if uses_audio_ref:
            if instrumental_only:
                lines.append(
                    "<Audio 1>: weak_reference - zero human speech; studio music and foley only."
                )
            else:
                lines.append(
                    "<Audio 1>: reference - voice timbre guides <Subject 1>'s dialogue delivery."
                )
        return "\n".join(lines)

    def dynamic_header(
        self,
        *,
        uses_audio_ref: bool,
        instrumental_only: bool = False,
        framing: str = "",
        orientation: str = "front",
        held_prop: str = "",
        wearables: str = "",
        lighting_fx: str = "",
        outfit: str = "",
        skin_makeup: str = "",
        stage_bg: str = "",
        env_retention_en: str = "",
        camera_en: str = "",
        summary_action_en: str = "",
        ref2_role: str = "",
        ref2_desc: str = "",
    ) -> str:
        """Build official MiniMax-H3 Ref2VA header preserving immutable `<Subject 1/2(/3)>` Qwen LCP prefix."""
        strip_out = (ref2_role == "outfit") or bool(outfit.strip())
        prefix = (
            self.shared_prefix_speech(ref2_role=ref2_role, ref2_desc=ref2_desc, strip_outfit=strip_out)
            if uses_audio_ref
            else self.shared_prefix_silent(ref2_role=ref2_role, ref2_desc=ref2_desc, strip_outfit=strip_out)
        )
        fr_key = framing or self.visual.framing
        fr_label = FRAMING_LABELS.get(fr_key, "Medium close-up").lower()
        fr_shot = fr_label if fr_label.endswith("shot") else f"{fr_label} shot"
        mode_tag = (
            "[reference generation + audio reference]"
            if (uses_audio_ref and not instrumental_only)
            else "[reference generation]"
        )
        cam_c = camera_en.strip().rstrip(".")
        cam_lo = cam_c.lower()
        if cam_c:
            if "pull" in cam_lo:
                cam_lead = f"In a slow pull-out into a {fr_shot},"
            elif "push" in cam_lo:
                cam_lead = f"In a slow push-in into a {fr_shot},"
            elif cam_lo.startswith(("the camera ", "a camera ")):
                cam_lead = f"{cam_c} as"
            else:
                cam_lead = f"In a {cam_lo} {fr_shot},"
        else:
            cam_lead = f"In a static {fr_shot},"

        modifiers: list[str] = []
        if orientation == "profile_left":
            modifiers.append("turned in a left side profile")
        elif orientation == "profile_right":
            modifiers.append("turned in a right side profile")
        elif orientation == "three_quarter_left":
            modifiers.append("turned three-quarters left")
        elif orientation == "three_quarter_right":
            modifiers.append("turned three-quarters right")
        if ref2_role == "outfit":
            modifiers.append("wearing <Subject 3> transferred from <Picture 2>")
        elif outfit.strip():
            modifiers.append(f"wearing {outfit.strip().rstrip('.')}")
        if ref2_role == "makeup":
            modifiers.append("wearing <Subject 3> makeup from <Picture 2>")
        if skin_makeup.strip():
            modifiers.append(f"with {skin_makeup.strip().rstrip('.')}")
        if wearables.strip():
            modifiers.append(f"wearing {wearables.strip().rstrip('.')}")
        if ref2_role == "prop":
            modifiers.append("interacting with <Subject 3> from <Picture 2>")
        elif held_prop.strip():
            modifiers.append(f"holding {held_prop.strip().rstrip('.')}")
        if ref2_role == "stage":
            modifiers.append("inside <Subject 3> from <Picture 2>")
        elif stage_bg.strip():
            modifiers.append(f"in {stage_bg.strip().rstrip('.')}")
        if lighting_fx.strip():
            modifiers.append(f"under {lighting_fx.strip().rstrip('.')}")

        mod_str = (", " + ", ".join(modifiers) + ",") if modifiers else ""
        act_str = summary_action_en.strip().rstrip(".")
        if not act_str:
            act_str = (
                "speaks naturally"
                if (uses_audio_ref and not instrumental_only)
                else "remains calmly present with closed lips"
            )
        env_tail = " in <Subject 2>" if (not stage_bg.strip() and ref2_role != "stage" and "<Subject 2>" not in act_str) else ""
        audio_tail = (
            " using <Audio 1>"
            if (uses_audio_ref and not instrumental_only and "<Audio 1>" not in act_str)
            else ""
        )
        summary_line = f"{mode_tag} {cam_lead} <Subject 1>{mod_str} {act_str}{env_tail}{audio_tail}."
        summary_line = " ".join(summary_line.split())
        ret = self._retention_block(
            uses_audio_ref=uses_audio_ref,
            instrumental_only=instrumental_only,
            held_prop=held_prop,
            wearables=wearables,
            lighting_fx=lighting_fx,
            outfit=outfit,
            skin_makeup=skin_makeup,
            stage_bg=stage_bg,
            env_retention_en=env_retention_en,
            ref2_role=ref2_role,
            ref2_desc=ref2_desc,
        )
        return (
            f"{prefix}\n"
            f"summary:\n{summary_line}\n\n"
            f"retention_analysis:\n{ret}\n\n"
            f"detailed_description:\n"
        )

    def visual_hash(self) -> str:
        """Content fingerprint covering ref image, ref audio, framing, style, and visual prompt."""
        payload = "|".join([
            self.host_id,
            str(self.visual.width),
            str(self.visual.height),
            self.visual.ref_image_path,
            self.vocal.ref_audio_path,
            self.visual.framing,
            self.visual.style,
            self.visual.style_prefix_en,
            self.visual.retention_env_en,
            self.shared_prefix_speech(),
        ])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    # -- Single SSOT Hot Persona Patcher (replaces duplicate driver helpers!) --

    def with_persona_patch(self, patch: dict[str, Any] | None) -> "HostPackage":
        """Return a new validated `HostPackage` with runtime persona / UI overrides applied."""
        if not patch or not isinstance(patch, dict):
            return self
        p = self.persona
        ui = self.effective_presence_ui()

        def _s(k: str, cur: str) -> str:
            v = patch.get(k)
            if v is None:
                return cur
            s = str(v).strip()
            return s if s else cur

        def _t(k: str, cur: tuple[str, ...]) -> tuple[str, ...]:
            v = patch.get(k)
            if v is None:
                return cur
            if isinstance(v, str):
                items = [x.strip() for x in v.replace("；", ";").replace("、", ",").split(",") if x.strip()]
                return tuple(items) if items else cur
            if isinstance(v, (list, tuple)):
                items = [str(x).strip() for x in v if str(x).strip()]
                return tuple(items) if items else cur
            return cur

        lang = _s("language", p.language).lower()
        if lang not in VALID_LANGUAGES:
            lang = p.language
        gender = _s("gender", p.gender).lower()
        if gender not in VALID_GENDERS:
            gender = p.gender

        new_p = replace(
            p,
            name=_s("name", p.name),
            language=lang,
            gender=gender,
            role_summary=_s("role_summary", _s("role_summary_zh", p.role_summary)),
            background=_s("background", _s("background_zh", p.background)),
            traits=_t("traits", _t("traits_zh", p.traits)),
            topic_domains=_t("topic_domains", _t("topic_domains_zh", p.topic_domains)),
            forbidden_tones=_t("forbidden_tones", p.forbidden_tones),
            opening_line=_s("opening_line", p.opening_line),
        )
        new_ui = replace(
            ui,
            locale=_s("locale", lang),
            scene_tag=_s("scene_tag", ui.scene_tag),
            idle_chapter=_s("idle_chapter", ui.idle_chapter),
            idle_feed_label=_s("idle_feed_label", ui.idle_feed_label),
            afterglow_feed_label=_s("afterglow_feed_label", ui.afterglow_feed_label),
            quiet_state_label=_s("quiet_state_label", ui.quiet_state_label),
            idle_thought=_s("idle_thought", _s("init_thought", ui.idle_thought)),
            default_viewer=_s("default_viewer", ui.default_viewer),
            input_placeholder=_s("input_placeholder", ui.input_placeholder),
            viewer_presets=_t("viewer_presets", ui.viewer_presets),
        )
        new_title = _s("display_title", self.display_title)
        return replace(self, display_title=new_title, persona=new_p, presence_ui=new_ui)

    # -- Validation & Serialization for Host Library Management Framework ----

    def validate(self) -> tuple[list[str], list[str]]:
        """Return `(errors, warnings)` for schema hygiene & live readiness checks."""
        errs: list[str] = []
        warns: list[str] = []
        if not self.host_id or not self.host_id.replace("_", "").replace("-", "").isalnum():
            errs.append(f"Invalid host_id: {self.host_id!r}")
        if not self.persona.name:
            errs.append("persona.name is required")
        if self.persona.language not in VALID_LANGUAGES:
            errs.append(f"persona.language must be one of {VALID_LANGUAGES}, got {self.persona.language!r}")
        if self.persona.gender not in VALID_GENDERS:
            errs.append(f"persona.gender must be one of {VALID_GENDERS}, got {self.persona.gender!r}")
        for aname, aval in (
            ("base_valence", self.persona.base_valence),
            ("base_arousal", self.persona.base_arousal),
            ("base_warmth", self.persona.base_warmth),
            ("base_playfulness", self.persona.base_playfulness),
        ):
            if not (0.0 <= aval <= 1.0):
                errs.append(f"persona.{aname} must be in [0, 1], got {aval}")

        v = self.visual
        if not v.ref_image_path:
            errs.append("visual.ref_image_path is required")
        if v.width <= 0 or v.height <= 0 or (v.width % 32 != 0) or (v.height % 32 != 0):
            errs.append(f"visual dimensions must be positive multiples of 32, got {v.width}x{v.height}")
        if v.style not in VALID_STYLES:
            errs.append(f"visual.style must be one of {VALID_STYLES}, got {v.style!r}")
        if v.framing not in VALID_FRAMINGS:
            errs.append(f"visual.framing must be one of {VALID_FRAMINGS}, got {v.framing!r}")
        if v.time_of_day not in VALID_TIME_OF_DAY:
            errs.append(f"visual.time_of_day must be one of {VALID_TIME_OF_DAY}, got {v.time_of_day!r}")
        if not v.subject_en.strip():
            errs.append("visual.subject_en is required")
        if not v.environment_en.strip():
            errs.append("visual.environment_en is required")
        if "<Subject 1>" in v.retention_env_en:
            warns.append("visual.retention_env_en mentions <Subject 1>; keep subject traits out of <Subject 2>")
        if v.motion_envelope.allow_head_turn_deg > 45:
            warns.append(f"motion_envelope.allow_head_turn_deg={v.motion_envelope.allow_head_turn_deg} is unusually wide")

        voc = self.vocal
        if not voc.ref_audio_path:
            errs.append("vocal.ref_audio_path is required")
        if not (0.08 <= voc.speech_s_per_unit <= 0.60):
            errs.append(f"vocal.speech_s_per_unit={voc.speech_s_per_unit} out of [0.08, 0.60]")
        if self.persona.language == "en" and voc.speech_s_per_unit < 0.20:
            warns.append("English host has Mandarin-like speech_s_per_unit (<0.20); calibrate to ~0.25-0.30 s/word")
        return errs, warns

    def to_yaml_dict(self) -> dict[str, Any]:
        """Clean canonical v2 YAML representation for `HostRegistry.save()` & REST API."""
        d: dict[str, Any] = {
            "schema_version": 2,
            "host_id": self.host_id,
            "display_title": self.display_title,
            "persona": self.persona.to_dict(),
            "visual": self.visual.to_dict(),
            "vocal": self.vocal.to_dict(),
            "presence_ui": self.effective_presence_ui().to_dict(),
            "quick_actions": [dict(q) for q in self.quick_actions],
        }
        if self.governance_override:
            d["governance_override"] = dict(self.governance_override)
        return d
