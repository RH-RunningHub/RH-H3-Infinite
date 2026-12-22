"""First-Class Host Character Library Management Framework (`rh_infinite/agent/grounding/registry.py`).

Provides full lifecycle management for livestream host character packages (`configs/hosts/<id>/host.yaml`):
  - Discovery & strict schema validation (never silently hides broken YAMLs)
  - Canonical `HostPackage v2` parsing + backward-compatible v1 `_zh` alias ingestion
  - Deterministic asset resolution (`examples/assets/`, `assets/`, `H3_ASSETS_ROOT`) & on-disk inspection
  - Full CRUD & cloning (`create_from_dict`, `save`, `patch`, `clone`, `delete`) with atomic writes
  - Geometry-invariant `verify_prefix_parity()` covering ref image, ref audio, framing, style & retention
"""

from __future__ import annotations

import copy
import logging
import os
import shutil
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from ...common.kernel_loader import CONFIGS_DIR, REPO_ROOT
from ..schema.config import _parse_bool
from ..schema.host import (
    VALID_FRAMINGS,
    VALID_GENDERS,
    VALID_LANGUAGES,
    VALID_STYLES,
    VALID_TIME_OF_DAY,
    HostPackage,
    HostPersonaSpec,
    MotionEnvelope,
    PresenceUISpec,
    VisualAnchor,
    VocalProfile,
)

logger = logging.getLogger(__name__)

HOSTS_DIR = CONFIGS_DIR / "hosts"
ASSETS_INSTALL_HINT = "Run `python scripts/download_assets.py` or place ref image/audio under `examples/assets/`."

HOST_ALIASES: dict[str, str] = {
    "beach": "xiaoman_beach_9x16",
    "xiaoman": "xiaoman_beach_9x16",
    "nightmarket": "xiaoman_nightmarket_3x4",
    "chloe": "chloe_neon_en_female",
    "mika": "mika_anime_zh_female",
    "kai": "kai_cafe_zh_3x4",
    "leo": "leo_3dcg_en_1x1",
    "marcus": "marcus_podcast_en_16x9",
    "linxi": "linxi_glasses_zh_3dcg",
    "shuangli": "shuangli_frost_zh_3dcg",
    "celeste": "celeste_gothic_en_9x16",
}

_TIME_OF_DAY_ALIASES: dict[str, str] = {
    "golden_hour_indoor": "golden_hour",
    "night_outdoor": "night_street",
    "indoor_warm": "indoor_bright",
    "daytime": "daytime_sunny",
    "night": "night_indoor",
}

_STYLE_PREFIX_DEFAULTS: dict[str, str] = {
    "live_action": "Live-action",
    "3d_cg": "3D CG",
    "anime_2d": "2D-animated",
    "cyberpunk_photo": "Live-action",
}


def _safe_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def _safe_tuple(val: Any) -> tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        return (val.strip(),) if val.strip() else ()
    return tuple(str(x).strip() for x in val if x is not None and str(x).strip())


def _safe_dict(val: Any) -> dict[str, Any]:
    return dict(val) if isinstance(val, dict) else {}


def _parse_host_dict(raw: dict[str, Any], *, default_id: str = "", source_path: str = "") -> HostPackage:
    """Parse canonical `HostPackage v2` dict (with transparent backward-compat fallback for v1 `_zh` keys)."""
    if not isinstance(raw, dict):
        raise ValueError("Host YAML root must be a mapping")

    host_id = _safe_str(raw.get("host_id"), default_id)
    display_title = _safe_str(raw.get("display_title"), host_id)

    p = _safe_dict(raw.get("persona"))
    v = _safe_dict(raw.get("visual"))
    voc = _safe_dict(raw.get("vocal"))
    ui = _safe_dict(raw.get("presence_ui"))
    bs = _safe_dict(p.get("broadcast_style"))
    me = _safe_dict(v.get("motion_envelope"))
    aff = _safe_dict(p.get("affect_baseline"))

    lang = _safe_str(p.get("language"), "zh").lower()
    if lang not in VALID_LANGUAGES:
        lang = "zh"
    gender = _safe_str(p.get("gender"), "female").lower()
    if gender not in VALID_GENDERS:
        gender = "female"

    # Support v2 canonical keys AND v1 `_zh` / `fallback_lines` aliases transparently
    role_summary = _safe_str(p.get("role_summary") or p.get("role_summary_zh"))
    background = _safe_str(p.get("background") or p.get("background_zh"))
    traits = _safe_tuple(p.get("traits") if p.get("traits") is not None else p.get("traits_zh"))
    topic_domains = _safe_tuple(p.get("topic_domains") if p.get("topic_domains") is not None else p.get("topic_domains_zh"))
    forbidden_tones = _safe_tuple(
        p.get("forbidden_tones")
        if p.get("forbidden_tones") is not None
        else bs.get("forbidden_tones_zh")
    )
    opening_line = _safe_str(p.get("opening_line"))
    if not opening_line:
        fb = _safe_tuple(p.get("fallback_lines"))
        opening_line = fb[0] if fb else ""

    persona = HostPersonaSpec(
        name=_safe_str(p.get("name"), host_id),
        language=lang,
        gender=gender,
        role_summary=role_summary,
        background=background,
        traits=traits,
        topic_domains=topic_domains,
        forbidden_tones=forbidden_tones,
        opening_line=opening_line,
        base_valence=float(aff.get("valence", p.get("base_valence", 0.72))),
        base_arousal=float(aff.get("arousal", p.get("base_arousal", 0.45))),
        base_warmth=float(aff.get("warmth", p.get("base_warmth", 0.78))),
        base_playfulness=float(aff.get("playfulness", p.get("base_playfulness", 0.65))),
    )

    style = _safe_str(v.get("style"), "live_action").lower()
    if style not in VALID_STYLES:
        style = "live_action"
    style_prefix = _safe_str(v.get("style_prefix_en"), _STYLE_PREFIX_DEFAULTS.get(style, "Live-action")).rstrip(",.")
    framing = _safe_str(v.get("framing"), "medium_close_up").lower()
    if framing not in VALID_FRAMINGS:
        framing = "medium_close_up"
    raw_tod = _safe_str(v.get("time_of_day"), "indoor_studio").lower()
    time_of_day = _TIME_OF_DAY_ALIASES.get(raw_tod, raw_tod)
    if time_of_day not in VALID_TIME_OF_DAY:
        time_of_day = "indoor_studio"

    motion_env = MotionEnvelope(
        allow_head_turn_deg=max(10, min(60, int(me.get("allow_head_turn_deg", 32)))),
        allow_hand_near_face=_parse_bool(me.get("allow_hand_near_face"), True),
        style_guidance=_safe_str(me.get("style_guidance")),
        forbidden_patterns=_safe_tuple(me.get("forbidden_patterns")),
    )

    visual = VisualAnchor(
        ref_image_path=_safe_str(v.get("ref_image_path")),
        width=int(v.get("width", 768)),
        height=int(v.get("height", 1344)),
        style=style,
        style_prefix_en=style_prefix,
        framing=framing,
        time_of_day=time_of_day,
        subject_en=_safe_str(v.get("subject_en")),
        environment_en=_safe_str(v.get("environment_en")),
        ambient_light_en=_safe_str(v.get("ambient_light_en")),
        retention_env_en=_safe_str(v.get("retention_env_en")),
        visible_world=_safe_str(v.get("visible_world") or v.get("visible_world_zh")),
        forbidden_world=_safe_str(v.get("forbidden_world") or v.get("forbidden_world_zh")),
        motion_envelope=motion_env,
    )

    default_spu = 0.27 if lang == "en" else 0.168
    raw_spu = voc.get("speech_s_per_unit", voc.get("speech_s_per_char"))
    raw_anchors = _safe_dict(voc.get("tone_anchors"))
    vocal = VocalProfile(
        ref_audio_path=_safe_str(voc.get("ref_audio_path")),
        timbre_en=_safe_str(voc.get("timbre_en"), "warm, crisp, and natural"),
        speech_s_per_unit=float(raw_spu) if raw_spu is not None else default_spu,
        speech_overhead_s=float(voc.get("speech_overhead_s", 0.06)),
        ambient_bed_db=float(voc.get("ambient_bed_db", -60.0)),
        ambient_floor_db=float(voc.get("ambient_floor_db", -72.0)),
        tone_anchors={str(k).strip(): str(val).strip() for k, val in raw_anchors.items() if str(val).strip()},
    )

    presence_ui: PresenceUISpec | None = None
    if ui:
        presence_ui = PresenceUISpec(
            locale=_safe_str(ui.get("locale"), lang),
            scene_tag=_safe_str(ui.get("scene_tag")),
            idle_chapter=_safe_str(ui.get("idle_chapter")),
            idle_feed_label=_safe_str(ui.get("idle_feed_label")),
            afterglow_feed_label=_safe_str(ui.get("afterglow_feed_label")),
            quiet_state_label=_safe_str(ui.get("quiet_state_label")),
            idle_thought=_safe_str(ui.get("idle_thought") or p.get("init_thought_zh")),
            default_viewer=_safe_str(ui.get("default_viewer")),
            input_placeholder=_safe_str(ui.get("input_placeholder")),
            viewer_presets=_safe_tuple(ui.get("viewer_presets")),
        )

    raw_qa = raw.get("quick_actions")
    quick_actions: tuple[dict[str, Any], ...] = ()
    if isinstance(raw_qa, list):
        quick_actions = tuple(dict(item) for item in raw_qa if isinstance(item, dict))

    gov_override = _safe_dict(raw.get("governance_override") or raw.get("governance"))
    return HostPackage(
        host_id=host_id,
        display_title=display_title,
        persona=persona,
        visual=visual,
        vocal=vocal,
        presence_ui=presence_ui,
        quick_actions=quick_actions,
        governance_override=gov_override,
        schema_version=int(raw.get("schema_version", 2)),
        source_path=source_path,
    )


@dataclass
class HostValidationReport:
    """Structured health report returned by `HostRegistry.validate()`."""

    host_id: str
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    image_exists: bool = False
    audio_exists: bool = False
    image_size: tuple[int, int] | None = None
    audio_channels: int = 0
    audio_sample_rate: int = 0
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "image_exists": self.image_exists,
            "audio_exists": self.audio_exists,
            "assets_installed": bool(self.image_exists and self.audio_exists),
            "image_size": list(self.image_size) if self.image_size else None,
            "audio_channels": self.audio_channels,
            "audio_sample_rate": self.audio_sample_rate,
            "source_path": self.source_path,
        }


class HostRegistry:
    """First-class Host Character Library Management Framework (Discover, Validate, CRUD, Clone, Parity)."""

    def __init__(self, hosts_dir: Path | None = None, repo_root: Path | None = None) -> None:
        self.hosts_dir = Path(hosts_dir) if hosts_dir is not None else HOSTS_DIR
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT

    def list_ids(self) -> list[str]:
        if not self.hosts_dir.is_dir():
            return []
        ids: list[str] = []
        for child in sorted(self.hosts_dir.iterdir()):
            if child.is_dir() and (child / "host.yaml").is_file():
                ids.append(child.name)
        return ids

    def resolve_host_yaml(self, host_or_path: str | Path) -> Path:
        raw = str(host_or_path).strip()
        cand = Path(raw)
        if cand.is_file():
            return cand
        if cand.is_dir() and (cand / "host.yaml").is_file():
            return cand / "host.yaml"
        hid = HOST_ALIASES.get(raw.lower(), raw)
        p = self.hosts_dir / hid / "host.yaml"
        if p.is_file():
            return p
        raise FileNotFoundError(
            f"Host package {host_or_path!r} not found under {self.hosts_dir} (available: {self.list_ids()})"
        )

    def resolve_asset(self, rel_or_abs: str) -> Path:
        raw = str(rel_or_abs or "").strip()
        if not raw:
            return self.repo_root
        p = Path(raw).expanduser()
        if p.is_absolute():
            return p

        candidates: list[Path] = []
        env_root = os.environ.get("H3_ASSETS_ROOT", "").strip()
        if env_root:
            er = Path(env_root).expanduser()
            candidates.append(er / raw)
            if raw.startswith("assets/"):
                candidates.append(er / raw[len("assets/") :])
            if raw.startswith("assets/voices/"):
                candidates.append(er / raw[len("assets/voices/") :])
            candidates.append(er / p.name)

        candidates.append(self.repo_root / raw)
        if raw.startswith("assets/"):
            rel_no_assets = raw[len("assets/") :]
            candidates.append(self.repo_root / "examples" / "assets" / rel_no_assets)
            if rel_no_assets.startswith("voices/"):
                candidates.append(self.repo_root / "examples" / "assets" / rel_no_assets[len("voices/") :])
        candidates.append(self.repo_root / "examples" / "assets" / p.name)

        for c in candidates:
            if c.is_file():
                return c.resolve()
        return (self.repo_root / raw).resolve()

    def load(self, host_or_path: str | Path | HostPackage, *, strict: bool = False) -> HostPackage:
        if isinstance(host_or_path, HostPackage):
            pkg = host_or_path
        else:
            ypath = self.resolve_host_yaml(host_or_path)
            raw = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
            pkg = _parse_host_dict(raw, default_id=ypath.parent.name, source_path=str(ypath))
        if strict:
            errs, _ = pkg.validate()
            if errs:
                raise ValueError(f"HostPackage {pkg.host_id!r} validation failed: {errs}")
        return pkg

    def check_assets(self, pkg: HostPackage) -> dict[str, Any]:
        img_p = self.resolve_asset(pkg.visual.ref_image_path)
        aud_p = self.resolve_asset(pkg.vocal.ref_audio_path)
        img_exists = img_p.is_file()
        aud_exists = aud_p.is_file()
        img_size: tuple[int, int] | None = None
        if img_exists:
            try:
                from PIL import Image

                with Image.open(img_p) as im:
                    img_size = (int(im.width), int(im.height))
            except Exception:
                pass
        aud_ch = 0
        aud_sr = 0
        if aud_exists and aud_p.suffix.lower() == ".wav":
            try:
                with wave.open(str(aud_p), "rb") as wf:
                    aud_ch = int(wf.getnchannels())
                    aud_sr = int(wf.getframerate())
            except Exception:
                pass
        return {
            "image_path": str(img_p),
            "audio_path": str(aud_p),
            "image_exists": img_exists,
            "audio_exists": aud_exists,
            "assets_installed": bool(img_exists and aud_exists),
            "image_size": img_size,
            "audio_channels": aud_ch,
            "audio_sample_rate": aud_sr,
        }

    def validate(self, host_or_pkg: str | Path | HostPackage) -> HostValidationReport:
        hid = host_or_pkg.host_id if isinstance(host_or_pkg, HostPackage) else str(host_or_pkg)
        try:
            pkg = self.load(host_or_pkg, strict=False)
        except Exception as exc:
            return HostValidationReport(host_id=hid, valid=False, errors=[f"Load failed: {exc}"])

        errs, warns = pkg.validate()
        if pkg.source_path:
            parent_name = Path(pkg.source_path).parent.name
            if parent_name != pkg.host_id:
                errs.append(f"Directory name {parent_name!r} != host_id {pkg.host_id!r}")

        assets = self.check_assets(pkg)
        if not assets["image_exists"]:
            warns.append(f"Missing ref_image asset on disk: {pkg.visual.ref_image_path}")
        elif assets["image_size"] is not None:
            aw, ah = assets["image_size"]
            if (aw, ah) != (pkg.visual.width, pkg.visual.height):
                warns.append(
                    f"ref_image on-disk size {aw}x{ah} differs from YAML declared {pkg.visual.width}x{pkg.visual.height}"
                )
        if not assets["audio_exists"]:
            warns.append(f"Missing ref_audio asset on disk: {pkg.vocal.ref_audio_path}")
        elif assets["audio_channels"] > 1:
            warns.append(f"ref_audio has {assets['audio_channels']} channels (mono recommended for ref voice)")

        return HostValidationReport(
            host_id=pkg.host_id,
            valid=(len(errs) == 0),
            errors=errs,
            warnings=warns,
            image_exists=bool(assets["image_exists"]),
            audio_exists=bool(assets["audio_exists"]),
            image_size=assets["image_size"],
            audio_channels=int(assets["audio_channels"]),
            audio_sample_rate=int(assets["audio_sample_rate"]),
            source_path=pkg.source_path,
        )

    def validate_all(self) -> list[HostValidationReport]:
        return [self.validate(hid) for hid in self.list_ids()]

    def list_metadata(self, *, include_invalid: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for hid in self.list_ids():
            try:
                pkg = self.load(hid)
                rep = self.validate(pkg)
                if (not rep.valid) and (not include_invalid):
                    logger.warning("Skipping invalid host %s: %s", hid, rep.errors)
                    continue
                ui = pkg.effective_presence_ui()
                out.append({
                    "host_id": pkg.host_id,
                    "display_title": pkg.display_title,
                    "name": pkg.persona.name,
                    "language": pkg.persona.language,
                    "gender": pkg.persona.gender,
                    "style": pkg.visual.style,
                    "framing": pkg.visual.framing,
                    "time_of_day": pkg.visual.time_of_day,
                    "width": pkg.visual.width,
                    "height": pkg.visual.height,
                    "role_summary": pkg.persona.role_summary,
                    "background": pkg.persona.background,
                    "traits": list(pkg.persona.traits),
                    "topic_domains": list(pkg.persona.topic_domains),
                    "ref_image_path": pkg.visual.ref_image_path,
                    "ref_audio_path": pkg.vocal.ref_audio_path,
                    "assets_installed": bool(rep.image_exists and rep.audio_exists),
                    "image_exists": rep.image_exists,
                    "audio_exists": rep.audio_exists,
                    "valid": rep.valid,
                    "errors": rep.errors,
                    "warnings": rep.warnings,
                    "presence_ui": ui.to_dict(),
                    "quick_actions": [dict(q) for q in pkg.quick_actions],
                    "schema_version": pkg.schema_version,
                })
            except Exception as exc:
                logger.warning("Failed to load host %s: %s", hid, exc)
                if include_invalid:
                    out.append({"host_id": hid, "valid": False, "errors": [str(exc)], "assets_installed": False})
        return out

    # -- Full Character Library CRUD (Atomic YAML Persistence) ---------------

    def save(self, pkg: HostPackage, *, overwrite: bool = False) -> Path:
        errs, _ = pkg.validate()
        if errs:
            raise ValueError(f"Cannot save invalid HostPackage {pkg.host_id!r}: {errs}")
        target_dir = self.hosts_dir / pkg.host_id
        target_yaml = target_dir / "host.yaml"
        if target_yaml.exists() and not overwrite:
            raise FileExistsError(f"Host {pkg.host_id!r} already exists at {target_yaml}; pass overwrite=True")
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp = target_yaml.with_suffix(".yaml.tmp")
        text = yaml.safe_dump(pkg.to_yaml_dict(), allow_unicode=True, sort_keys=False, width=120)
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target_yaml)
        return target_yaml

    def create_from_dict(self, raw: dict[str, Any], *, overwrite: bool = False) -> HostPackage:
        pkg = _parse_host_dict(raw)
        saved_path = self.save(pkg, overwrite=overwrite)
        return replace(pkg, source_path=str(saved_path))

    def patch(self, host_id: str, patch_dict: dict[str, Any], *, persist: bool = False) -> HostPackage:
        """Apply a validated partial update to persona/visual/vocal/presence_ui/quick_actions/governance."""
        cur = self.load(host_id)
        data = copy.deepcopy(cur.to_yaml_dict())

        # Support BOTH nested HostPackage v2 patches AND flat persona patches
        top_sections = {"persona", "visual", "vocal", "presence_ui", "quick_actions", "governance_override", "display_title"}
        if any(k in top_sections for k in patch_dict):
            for k, v in patch_dict.items():
                if k == "host_id":
                    continue
                if k in ("persona", "visual", "vocal", "presence_ui", "governance_override") and isinstance(v, dict):
                    base_sub = data.get(k) if isinstance(data.get(k), dict) else {}
                    for sk, sv in v.items():
                        if isinstance(sv, dict) and isinstance(base_sub.get(sk), dict):
                            base_sub[sk].update(sv)
                        else:
                            base_sub[sk] = sv
                    data[k] = base_sub
                elif k in ("display_title", "quick_actions"):
                    data[k] = v
            updated = _parse_host_dict(data, default_id=cur.host_id, source_path=cur.source_path)
        else:
            updated = cur.with_persona_patch(patch_dict)

        errs, _ = updated.validate()
        if errs:
            raise ValueError(f"Patched HostPackage {host_id!r} failed validation: {errs}")
        if persist:
            saved = self.save(updated, overwrite=True)
            updated = replace(updated, source_path=str(saved))
        return updated

    def clone(
        self,
        src_host_id: str,
        new_host_id: str,
        *,
        overrides: dict[str, Any] | None = None,
        persist: bool = True,
    ) -> HostPackage:
        src = self.load(src_host_id)
        data = copy.deepcopy(src.to_yaml_dict())
        data["host_id"] = new_host_id.strip()
        if overrides:
            pkg_base = _parse_host_dict(data, default_id=data["host_id"])
            tmp_reg = HostRegistry(self.hosts_dir, self.repo_root)
            # Apply overrides in memory via patch logic
            merged = copy.deepcopy(pkg_base.to_yaml_dict())
            for k, v in overrides.items():
                if k == "host_id":
                    continue
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k].update(v)
                else:
                    merged[k] = v
            cloned = _parse_host_dict(merged, default_id=data["host_id"])
            del tmp_reg
        else:
            cloned = _parse_host_dict(data, default_id=data["host_id"])
        errs, _ = cloned.validate()
        if errs:
            raise ValueError(f"Cloned HostPackage {new_host_id!r} failed validation: {errs}")
        if persist:
            saved = self.save(cloned, overwrite=False)
            cloned = replace(cloned, source_path=str(saved))
        return cloned

    def delete(self, host_id: str) -> bool:
        hid = host_id.strip()
        target_dir = self.hosts_dir / hid
        if not target_dir.is_dir() or not (target_dir / "host.yaml").is_file():
            return False
        shutil.rmtree(target_dir)
        return True

    def verify_prefix_parity(
        self,
        host: HostPackage,
        stored_meta: dict[str, Any],
        *,
        expected_geometry: tuple[int, int] | None = None,
    ) -> tuple[bool, str]:
        """Verify cached OnlinePrefixEngine `.pt` matches geometry AND host visual identity hash."""
        exp_w, exp_h = expected_geometry or (host.visual.width, host.visual.height)
        sw = int(stored_meta.get("width", 0) or 0)
        sh = int(stored_meta.get("height", 0) or 0)
        if sw and sh and (sw != exp_w or sh != exp_h):
            return False, f"geometry_mismatch: stored={sw}x{sh} expected={exp_w}x{exp_h}"

        stored_hash = str(stored_meta.get("visual_hash") or "").strip()
        if stored_hash and stored_hash != host.visual_hash():
            return False, f"visual_hash_mismatch: stored={stored_hash} expected={host.visual_hash()}"

        stored_prompt = str(stored_meta.get("base_prompt") or "").strip()
        if stored_prompt and (host.visual.subject_en.strip()[:36] not in stored_prompt):
            return False, "base_prompt_subject_mismatch"
        return True, "ok"


_DEFAULT_REGISTRY: HostRegistry | None = None


def get_default_registry() -> HostRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = HostRegistry()
    return _DEFAULT_REGISTRY
