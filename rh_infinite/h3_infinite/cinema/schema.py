"""Core Data Structures for RH-H3 Infinite MasterDirector v4.1 Cinema Engine (`schema.py`).

Unifies:
  - `AssetRegistry`: persistent multimodal asset pool (characters, locations, props, styles, voices,
    motion videos) with explicit `pending_bootstrap` -> `ready` / `user_locked` lifecycle.
  - `WindowRefManifest`: Agent-planned per-window `9+3` reference manifest (`<=9` img, `<=3` vid,
    `<=3` aud, `<=12` total).
  - `WindowPlan`: coupled `(Prompt semantics, WindowRefManifest, T in {17,22,27,32,37,42}, CUT|CONTINUE)`.
  - `WorldState`: real observed visual/narrative state fed back from L2 VLM observer between shots.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..core.omni_ref import MAX_AUDIO_REFS, MAX_IMAGE_REFS, MAX_TOTAL_REFS, MAX_VIDEO_REFS, VALID_LATENT_FRAMES

AssetKind = Literal["image", "video", "audio"]
AssetCategory = Literal[
    "character", "location", "prop", "style", "continuity", "first_frame", "last_frame", "voice", "motion", "music"
]
AssetStatus = Literal["pending_bootstrap", "ready", "user_locked"]
RetentionMode = Literal["fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference", "reference"]
TransitionType = Literal["CUT", "CONTINUE"]
AudioMode = Literal["on_screen_speech", "off_screen_voiceover", "silent_or_foley", "bgm_vocals_only"]


@dataclass
class AssetRecord:
    asset_id: str
    name: str
    kind: AssetKind
    category: AssetCategory
    desc_en: str
    desc_zh: str = ""
    voice_desc_en: str = ""
    path: str = ""
    status: AssetStatus = "pending_bootstrap"
    priority: Literal["hero", "aux"] = "hero"
    linked_voice_asset_id: str = ""
    first_seen_window: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_ready(self) -> bool:
        return self.status in ("ready", "user_locked") and bool(self.path) and Path(self.path).is_file()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AssetRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class AssetRegistry:
    assets: dict[str, AssetRecord] = field(default_factory=dict)

    def add(self, record: AssetRecord) -> None:
        self.assets[record.asset_id] = record

    def get(self, asset_id: str) -> AssetRecord | None:
        return self.assets.get(asset_id)

    def mark_ready(
        self,
        asset_id: str,
        path: str | Path,
        *,
        window_id: int | None = None,
        locked: bool = False,
    ) -> None:
        rec = self.assets.get(asset_id)
        if rec is None:
            raise KeyError(f"Unknown asset_id={asset_id!r}")
        rec.path = str(path)
        rec.status = "user_locked" if locked else "ready"
        if rec.first_seen_window is None and window_id is not None:
            rec.first_seen_window = int(window_id)

    def list_by_category(self, category: AssetCategory) -> list[AssetRecord]:
        return [a for a in self.assets.values() if a.category == category]

    def summary_for_llm(self) -> list[dict[str, Any]]:
        return [
            {
                "asset_id": a.asset_id,
                "name": a.name,
                "kind": a.kind,
                "category": a.category,
                "desc_en": a.desc_en,
                "voice_desc_en": a.voice_desc_en,
                "linked_voice_asset_id": a.linked_voice_asset_id,
                "status": a.status,
            }
            for a in self.assets.values()
        ]

    def to_dict(self) -> dict[str, Any]:
        return {"assets": {k: v.to_dict() for k, v in self.assets.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AssetRegistry":
        raw = d.get("assets", d) if isinstance(d, dict) else {}
        return cls(assets={k: AssetRecord.from_dict(v) for k, v in raw.items()})


@dataclass
class VisualRefBinding:
    asset_id: str
    role: str = "subject"  # subject | prop | location | style | continuity
    subject_name: str = ""
    retention: RetentionMode = "fully_preserved"
    usage: str = ""
    retention_detail: str = ""
    banned_terms: list[str] = field(default_factory=list)
    priority: Literal["hero", "aux"] = "hero"
    slot: str = ""
    subject_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VisualRefBinding":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class VideoRefBinding:
    asset_id: str
    role: str = "motion"  # motion | camera | style
    retention: RetentionMode = "reference"
    usage: str = ""
    include_audio: bool = False
    slot: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VideoRefBinding":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class AudioRefBinding:
    asset_id: str
    speaker_id: str = "S1"  # S1 | S2 | S3
    subject_asset_id: str = ""
    retention: RetentionMode = "reference"
    usage: str = ""
    slot: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AudioRefBinding":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class WindowRefManifest:
    """Agent-planned per-window official 9+3 reference manifest (<=9 img, <=3 vid, <=3 aud, <=12 total)."""

    visuals: list[VisualRefBinding] = field(default_factory=list)
    videos: list[VideoRefBinding] = field(default_factory=list)
    audios: list[AudioRefBinding] = field(default_factory=list)

    def enforce_9plus3_limits(self) -> None:
        # Preserve explicit first_frame/last_frame keyframes while trimming visual refs <= 9
        if len(self.visuals) > MAX_IMAGE_REFS:
            keyframes = [v for v in self.visuals if v.role in ("first_frame", "last_frame")]
            normal = [v for v in self.visuals if v.role not in ("first_frame", "last_frame")]
            keep_normal = max(0, MAX_IMAGE_REFS - len(keyframes))
            self.visuals = (normal[:keep_normal] + keyframes)[:MAX_IMAGE_REFS]
        self.videos = self.videos[:MAX_VIDEO_REFS]
        self.audios = self.audios[:MAX_AUDIO_REFS]
        # Official MiniMax-H3 caps COMBINED audio-bearing refs (standalone audio + video soundtracks) <= 3!
        for v in reversed(self.videos):
            if (len(self.audios) + sum(1 for x in self.videos if x.include_audio)) <= MAX_AUDIO_REFS:
                break
            if v.include_audio:
                v.include_audio = False
        while len(self.audios) > MAX_AUDIO_REFS:
            self.audios.pop()
        while (len(self.visuals) + len(self.videos) + len(self.audios)) > MAX_TOTAL_REFS:
            non_kf_aux = [
                i
                for i, v in enumerate(self.visuals)
                if v.role not in ("first_frame", "last_frame")
                and (v.priority == "aux" or v.retention == "weak_reference")
            ]
            non_kf = [i for i, v in enumerate(self.visuals) if v.role not in ("first_frame", "last_frame")]
            if non_kf_aux:
                self.visuals.pop(non_kf_aux[-1])
            elif non_kf:
                self.visuals.pop(non_kf[-1])
            elif self.videos:
                self.videos.pop()
            elif self.audios:
                self.audios.pop()
            else:
                self.visuals.pop()

    def total_count(self) -> int:
        return len(self.visuals) + len(self.videos) + len(self.audios)

    def to_dict(self) -> dict[str, Any]:
        return {
            "visuals": [v.to_dict() for v in self.visuals],
            "videos": [v.to_dict() for v in self.videos],
            "audios": [a.to_dict() for a in self.audios],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WindowRefManifest":
        return cls(
            visuals=[VisualRefBinding.from_dict(x) for x in d.get("visuals", [])],
            videos=[VideoRefBinding.from_dict(x) for x in d.get("videos", [])],
            audios=[AudioRefBinding.from_dict(x) for x in d.get("audios", [])],
        )


@dataclass
class DialogueTurn:
    speaker_id: str  # "S1" | "S2" | "S3" | "VO"
    speaker_asset_id: str = ""
    lang: str = "en"
    line: str = ""
    delivery: str = "natural, clear"
    off_screen: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DialogueTurn":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class SceneOutline:
    scene_id: str
    title: str
    location_asset_id: str
    character_asset_ids: list[str]
    prop_asset_ids: list[str] = field(default_factory=list)
    dramatic_goal: str = ""
    mood: str = ""
    target_duration_s: float = 15.0
    soundscape_base: str = ""
    music_cue: str = "N/A"
    bgm_style: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneOutline":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class WindowPlan:
    window_id: int
    scene_id: str
    shot_id: str
    transition_in: TransitionType = "CUT"
    latent_frames: int = 37
    audio_mode: AudioMode = "on_screen_speech"
    framing: str = "medium"
    subject_facing: str = ""
    window_summary: str = ""
    opening_state: str = ""
    visual_beat: str = ""
    sub_shots: list[dict[str, str]] = field(default_factory=list)
    camera_motion: str = ""
    lighting_style: str = ""
    continuity_handoff: str = ""
    dialogue_turns: list[DialogueTurn] = field(default_factory=list)
    soundscape: str = ""
    music: str = "N/A"
    refs: WindowRefManifest = field(default_factory=WindowRefManifest)
    bootstrap_harvest_assets: list[str] = field(default_factory=list)
    hero_shot: bool = False
    j_cut_ms: int = 0
    l_cut_ms: int = 0
    seed: int = 1000
    compiled_prompt: str = ""
    custom_prompt_override: str = ""
    status: str = "planned"
    handle_id: str | None = None
    output_mp4: str = ""
    output_wav: str = ""
    thumbnail_png: str = ""
    qa_report: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.latent_frames not in VALID_LATENT_FRAMES:
            self.latent_frames = min(VALID_LATENT_FRAMES, key=lambda x: abs(x - int(self.latent_frames)))

    def duration_s(self) -> float:
        emit_f = (
            ((self.latent_frames - 7) // 5) * 17
            if self.transition_in == "CONTINUE"
            else (((self.latent_frames - 2) // 5) * 17)
        )
        return round(emit_f / 24.0, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["refs"] = self.refs.to_dict()
        d["dialogue_turns"] = [t.to_dict() for t in self.dialogue_turns]
        d["duration_s"] = self.duration_s()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WindowPlan":
        dd = dict(d)
        dd.pop("duration_s", None)
        dd["refs"] = WindowRefManifest.from_dict(dd.get("refs") or {})
        dd["dialogue_turns"] = [DialogueTurn.from_dict(x) for x in dd.get("dialogue_turns") or []]
        return cls(**{k: v for k, v in dd.items() if k in cls.__dataclass_fields__})


@dataclass
class WorldState:
    """Real observed continuity state carried forward across shots."""

    last_scene_id: str = ""
    last_end_frame_path: str = ""
    last_visual_summary: str = ""
    character_positions: dict[str, str] = field(default_factory=dict)
    held_props: dict[str, str] = field(default_factory=dict)
    lighting_notes: str = ""
    completed_windows: int = 0

    def to_prompt_block(self) -> str:
        if not self.last_visual_summary and not self.character_positions:
            return "Opening shot of the film (no prior frame)."
        return json.dumps(
            {
                "last_scene_id": self.last_scene_id,
                "last_visual_summary": self.last_visual_summary,
                "character_positions": self.character_positions,
                "held_props": self.held_props,
                "lighting_notes": self.lighting_notes,
            },
            ensure_ascii=False,
        )


@dataclass
class ProjectSpec:
    project_id: str
    prompt: str
    title: str = ""
    lang: str = "zh"
    genre: str = "cinematic_drama"
    style_skill: str = ""
    width: int = 1344
    height: int = 768
    target_duration_s: float = 48.0
    visual_style_en: str = ""
    bgm_policy: str = "auto"
    enable_best_of_2: bool = True
    enable_vlm_guard: bool = True
    steps: int = 8
    quality_tier: Literal["2+2", "3+3", "4+4"] = "4+4"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProjectSpec":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class StoryboardPlan:
    spec: ProjectSpec
    registry: AssetRegistry
    scenes: list[SceneOutline]
    windows: list[WindowPlan]
    final_mp4: str = ""
    director_stats: dict[str, Any] = field(default_factory=dict)

    def total_estimated_duration_s(self) -> float:
        return round(sum(w.duration_s() for w in self.windows), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "registry": self.registry.to_dict(),
            "scenes": [s.to_dict() for s in self.scenes],
            "windows": [w.to_dict() for w in self.windows],
            "total_estimated_duration_s": self.total_estimated_duration_s(),
            "final_mp4": self.final_mp4,
            "director_stats": self.director_stats,
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "StoryboardPlan":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            spec=ProjectSpec.from_dict(raw["spec"]),
            registry=AssetRegistry.from_dict(raw["registry"]),
            scenes=[SceneOutline.from_dict(s) for s in raw.get("scenes", [])],
            windows=[WindowPlan.from_dict(w) for w in raw.get("windows", [])],
            final_mp4=str(raw.get("final_mp4", "")),
            director_stats=dict(raw.get("director_stats") or {}),
        )
