"""Single-source-of-truth schemas for a Livestream Host Package (`HostPackage` v2).

Unifies persona, speaking/broadcast style, visual grounding (`VisualAnchor` derived from `<Picture 1>`),
vocal/acoustic calibration (`VocalProfile` derived from `<Audio 1>`), and scene-native UI/presence
metadata (`PresenceUISpec`, zero hardcoded beach/Chinese leaks across hosts!).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MotionEnvelope:
    """Framing-derived physical micro-expression limits preventing close-up seam jumps & mouth occlusion."""

    allow_head_turn_deg: int = 12
    allow_hand_near_face: bool = False
    allowed_cues: tuple[str, ...] = (
        "bright eye crinkles",
        "relaxed warm smile",
        "subtle head tilt",
        "light eyebrow lift",
        "gentle affirmative nod",
    )
    forbidden_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class VisualAnchor:
    """Exact grounded visual reality of `<Picture 1>` (drives both H3 prefix and cognitive reality fence)."""

    ref_image_path: str
    width: int
    height: int
    framing: str  # "close_up" | "medium_close_up" | "half_body"
    time_of_day: str  # "daytime_sunny" | "dusk_evening" | "night_indoor" | "night_street" | "golden_hour_indoor"
    subject_en: str
    environment_en: str
    retention_env_en: str
    scene_desc_en: str
    shot_prefix_en: str
    soundscape_en: str
    visible_world_zh: tuple[str, ...] = ()
    forbidden_world_zh: tuple[str, ...] = ()
    motion_envelope: MotionEnvelope = field(default_factory=MotionEnvelope)
    style: str = "live_action"            # "live_action" | "3d_cg" | "anime_2d" | "cyberpunk_photo"
    style_prefix_en: str = "Live-action"  # Official H3 base-en.txt style tag ("Live-action", "3D CG", "2D-animated")
    ambient_light_en: str = ""            # Purely visual scene lighting/backdrop phrase

    def aspect_label(self) -> str:
        ratio = self.width / max(1, self.height)
        if abs(ratio - 9 / 16) < 0.03:
            return "9:16"
        if abs(ratio - 3 / 4) < 0.03:
            return "3:4"
        if abs(ratio - 16 / 9) < 0.05:
            return "16:9"
        if abs(ratio - 1.0) < 0.03:
            return "1:1"
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class VocalProfile:
    """Calibrated `<Audio 1>` voice timbre, speaking rate, and ambient bed parameters."""

    ref_audio_path: str
    timbre_en: str
    speech_s_per_char: float = 0.174
    speech_overhead_s: float = 0.07
    safe_max_chars_finish: int = 20
    safe_max_chars_cutoff: int = 22
    ambient_bed_db: float = -45.0
    ambient_floor_db: float = -66.0


@dataclass(frozen=True)
class BroadcastStyle:
    """Host linguistic style & livestream interaction habits (NOT face-to-face friend chat!)."""

    viewer_group_terms: tuple[str, ...] = ("大家", "刚进来的小伙伴", "公屏上的宝")
    use_nicknames: bool = True
    short_sentence_bias: bool = True
    hook_interval_s: float = 34.0
    allowed_tone_particles: tuple[str, ...] = ("呀", "呢", "嘛", "哈哈", "哇", "哎哟", "诶")
    forbidden_tones_zh: tuple[str, ...] = (
        "散文诗与鸡汤抒情（禁止“像…似的”“仿佛”“揉碎”“渗进心里”“烟火气”“治愈”“小确幸”）",
        "把屏幕前的观众当成物理站在自己身旁的面对面路人（绝不对观众说“你外套没拉拉链”“咱俩去旁边摊位”）",
        "低质喊麦/推销腔/客服机械话术（禁止“家人们上链接”“点击下方小黄车”“感谢老铁双击666”）",
    )


@dataclass(frozen=True)
class PresenceUISpec:
    """Scene-native UI localization & idle/afterglow labels (100% host-grounded, zero beach defaults!)."""

    locale: str = "zh"  # "zh" | "en"
    scene_tag: str = "直播现场"
    idle_chapter: str = "在场等待"
    idle_thought: str = "保持自然微笑在场，留意公屏互动。"
    idle_feed_label: str = "(安静在场 · 微笑等待公屏互动)"
    afterglow_feed_label: str = "(余韵微笑 · 自然放松听现场)"
    idle_state_label: str = "在场空播"
    quiet_state_label: str = "安静陪播"
    input_placeholder: str = "发送公屏弹幕（主播按话题厚度自由长短回应，说完自然回归在场）..."
    viewer_presets: tuple[str, ...] = ("阿杰", "小琳", "大白", "摸鱼的猫")
    default_viewer: str = "阿杰"

    @classmethod
    def default_for_language(cls, lang: str, *, host_name: str = "") -> "PresenceUISpec":
        if str(lang).strip().lower() == "en":
            who = host_name or "the host"
            return cls(
                locale="en",
                scene_tag="Live Studio",
                idle_chapter="Live Presence",
                idle_thought="Relaxed on camera, watching live chat.",
                idle_feed_label="(Relaxed on camera · watching live chat)",
                afterglow_feed_label="(Warm lingering smile · listening quietly)",
                idle_state_label="Live Presence",
                quiet_state_label="Quiet Pause",
                input_placeholder=f"Send a chat message ({who} responds organically, then relaxes back on camera)...",
                viewer_presets=("Alex", "Maya", "Sam", "NightOwl"),
                default_viewer="Alex",
            )
        who = host_name or "主播"
        return cls(
            locale="zh",
            scene_tag="直播现场",
            idle_chapter="在场等待",
            idle_thought="保持自然放松微笑，留意直播间公屏互动。",
            idle_feed_label="(自然在场 · 放松等待公屏互动)",
            afterglow_feed_label="(余韵微笑 · 放松留意公屏)",
            idle_state_label="在场空播",
            quiet_state_label="安静陪播",
            input_placeholder=f"发送公屏弹幕（{who}按话题厚度自由长短回应，说完自然回归在场）...",
            viewer_presets=("阿杰", "小琳", "大白", "摸鱼的猫"),
            default_viewer="阿杰",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "locale": self.locale,
            "scene_tag": self.scene_tag,
            "idle_chapter": self.idle_chapter,
            "idle_thought": self.idle_thought,
            "idle_feed_label": self.idle_feed_label,
            "afterglow_feed_label": self.afterglow_feed_label,
            "idle_state_label": self.idle_state_label,
            "quiet_state_label": self.quiet_state_label,
            "input_placeholder": self.input_placeholder,
            "viewer_presets": list(self.viewer_presets),
            "default_viewer": self.default_viewer,
        }


@dataclass(frozen=True)
class HostPersonaSpec:
    """Core host identity, personality dimensions, base affect, and open-world topic repertoire."""

    name: str
    role_summary_zh: str
    background_zh: str
    traits_zh: tuple[str, ...]
    base_valence: float = 0.75
    base_arousal: float = 0.58
    base_warmth: float = 0.80
    base_playfulness: float = 0.72
    broadcast_style: BroadcastStyle = field(default_factory=BroadcastStyle)
    topic_domains_zh: tuple[str, ...] = ()
    ambient_cues: tuple[tuple[str, str], ...] = ()
    fallback_lines: tuple[tuple[str, str], ...] = ()
    init_thought_zh: str = ""
    init_log_zh: str = ""
    gender: str = "female"     # "female" | "male"
    language: str = "zh"       # "zh" | "en"


@dataclass(frozen=True)
class HostPackage:
    """Immutable single-source-of-truth character & livestream world bundle."""

    host_id: str
    display_title: str
    persona: HostPersonaSpec
    visual: VisualAnchor
    vocal: VocalProfile
    prefix_pt_hint: str = ""
    quick_actions: tuple[dict[str, Any], ...] = ()
    presence_ui: PresenceUISpec | None = None

    def effective_presence_ui(self) -> PresenceUISpec:
        if self.presence_ui is not None:
            return self.presence_ui
        return PresenceUISpec.default_for_language(self.persona.language, host_name=self.persona.name)

    def shared_prefix_speech(self) -> str:
        return (
            "subject_definitions:\n"
            f"<Subject 1> is the person in <Picture 1>, {self.visual.subject_en}.\n"
            f"<Subject 2> is the environment in <Picture 1>, {self.visual.environment_en}.\n"
            f"<Audio 1> is the voice-timbre reference for <Subject 1> (S1), {self.vocal.timbre_en}.\n"
        )

    def shared_prefix_silent(self) -> str:
        return (
            "subject_definitions:\n"
            f"<Subject 1> is the person in <Picture 1>, {self.visual.subject_en}.\n"
            f"<Subject 2> is the environment in <Picture 1>, {self.visual.environment_en}.\n"
        )

    def visual_hash(self) -> str:
        payload = json.dumps(
            {
                "host_id": self.host_id,
                "width": self.visual.width,
                "height": self.visual.height,
                "prefix_speech": self.shared_prefix_speech(),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]
