"""Single-source-of-truth `HostPackage` loader, asset resolver, and `prefix_pt` parity verifier."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from rh_infinite.common.config import HOSTS_ROOT as CONFIG_HOSTS_ROOT
from rh_infinite.common.env_loader import resolve_repo_root
from rh_infinite.common.kernel_loader import resolve_assets_root

from ..schema.host import (
    BroadcastStyle,
    HostPackage,
    HostPersonaSpec,
    MotionEnvelope,
    PresenceUISpec,
    VisualAnchor,
    VocalProfile,
)

REPO_ROOT = resolve_repo_root()
HOSTS_ROOT = CONFIG_HOSTS_ROOT
ASSETS_INSTALL_HINT = "rh-infinite download --target assets"

HOST_ALIASES: dict[str, str] = {
    "beach": "xiaoman_beach_9x16",
    "xiaoman": "xiaoman_beach_9x16",
    "9x16": "xiaoman_beach_9x16",
    "nightmarket": "xiaoman_nightmarket_3x4",
    "3x4": "xiaoman_nightmarket_3x4",
    "kai": "kai_cafe_zh_3x4",
    "kai_3x4": "kai_cafe_zh_3x4",
    "kai_cafe_zh_male": "kai_cafe_zh_3x4",
    "marcus": "marcus_podcast_en_16x9",
    "marcus_16x9": "marcus_podcast_en_16x9",
    "marcus_podcast_en_male": "marcus_podcast_en_16x9",
    "chloe": "chloe_neon_en_female",
    "leo": "leo_3dcg_en_1x1",
    "leo_1x1": "leo_3dcg_en_1x1",
    "leo_3dcg_en_male": "leo_3dcg_en_1x1",
    "mika": "mika_anime_zh_female",
}


def _hosts_root() -> Path:
    if CONFIG_HOSTS_ROOT.is_dir():
        return CONFIG_HOSTS_ROOT
    fallback = resolve_repo_root() / "configs" / "hosts"
    if fallback.is_dir():
        return fallback
    return CONFIG_HOSTS_ROOT


def list_hosts() -> list[str]:
    root = _hosts_root()
    if not root.exists():
        return []
    return sorted(p.parent.name for p in root.glob("*/host.yaml"))


def resolve_host_asset(raw_path: str | Path, *, strict: bool = False) -> Path:
    """Resolve a host image/audio asset path cleanly against repo root, `examples/assets`, or `H3_ASSETS_ROOT`.

    When `strict=True` and the asset file is missing (for example one of the 5 externalized host
    packs not bundled in `examples/assets/`), raises `FileNotFoundError` with an actionable download hint.
    """
    p = Path(str(raw_path)).expanduser()
    if p.is_absolute() and p.is_file():
        return p

    repo = resolve_repo_root()
    assets_root = resolve_assets_root()

    # Normalize relative variants (e.g. "assets/..." -> "examples/assets/..." or "<assets_root>/...")
    rel_variants: list[Path] = [p]
    if len(p.parts) > 1 and p.parts[0] == "assets":
        stripped = Path(*p.parts[1:])
        rel_variants.append(stripped)
        rel_variants.append(Path("examples") / p)
    elif len(p.parts) > 2 and p.parts[0] == "examples" and p.parts[1] == "assets":
        rel_variants.append(Path(*p.parts[2:]))

    candidates: list[Path] = []
    for rel in rel_variants:
        candidates.append((repo / rel).resolve())
        candidates.append((assets_root / rel).resolve())

    assets_env = os.environ.get("H3_ASSETS_ROOT", "").strip()
    if assets_env:
        base = Path(assets_env).expanduser().resolve()
        for rel in rel_variants:
            candidates.append((base / rel).resolve())

    # Also check common image extension swap (.png <-> .jpg/.webp) for compressed starter assets
    for cand in list(candidates):
        if cand.is_file():
            return cand
        if cand.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            for alt_ext in (".jpg", ".jpeg", ".webp", ".png"):
                alt = cand.with_suffix(alt_ext)
                if alt.is_file():
                    return alt

    primary = candidates[0] if candidates else (repo / p).resolve()
    if strict:
        raise FileNotFoundError(
            f"Host asset not found: {raw_path} (searched {primary} and {assets_root}). "
            f"Run `{ASSETS_INSTALL_HINT}` to install optional host asset packs."
        )
    return primary


def check_host_assets(host: HostPackage) -> dict[str, Any]:
    """Inspect whether a `HostPackage`'s portrait image and voice reference WAV are installed locally."""
    img_path = resolve_host_asset(host.visual.ref_image_path, strict=False)
    aud_path = resolve_host_asset(host.vocal.ref_audio_path, strict=False)
    img_ok = img_path.is_file()
    aud_ok = aud_path.is_file()
    missing: list[str] = []
    if not img_ok:
        missing.append(host.visual.ref_image_path)
    if not aud_ok:
        missing.append(host.vocal.ref_audio_path)
    installed = img_ok and aud_ok
    return {
        "assets_installed": installed,
        "image_exists": img_ok,
        "audio_exists": aud_ok,
        "resolved_image_path": str(img_path) if img_ok else "",
        "resolved_audio_path": str(aud_path) if aud_ok else "",
        "missing_assets": missing,
        "install_hint": "" if installed else ASSETS_INSTALL_HINT,
    }


def _resolve_host_yaml(spec: str | Path) -> Path:
    p = Path(spec)
    if p.is_file():
        return p
    if p.is_dir() and (p / "host.yaml").is_file():
        return p / "host.yaml"
    key = HOST_ALIASES.get(str(spec).strip().lower(), str(spec).strip())
    cand = _hosts_root() / key / "host.yaml"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Unknown host package {spec!r}. Available: {list_hosts()}")


def load_host_package(spec: str | Path = "beach") -> HostPackage:
    """Load & validate an immutable `HostPackage` from `configs/hosts/<id>/host.yaml` or explicit YAML path."""
    yaml_path = _resolve_host_yaml(spec)
    raw: dict[str, Any] = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    v = raw["visual"]
    me_raw = v.get("motion_envelope", {})
    motion_env = MotionEnvelope(
        allow_head_turn_deg=int(me_raw.get("allow_head_turn_deg", 35)),
        allow_hand_near_face=bool(me_raw.get("allow_hand_near_face", True)),
        style_guidance=str(me_raw.get("style_guidance", "")).strip(),
        allowed_cues=tuple(str(x) for x in me_raw.get("allowed_cues", ())),
        forbidden_patterns=tuple(str(x) for x in me_raw.get("forbidden_patterns", ())),
    )
    visual = VisualAnchor(
        ref_image_path=str(v["ref_image_path"]),
        width=int(v["width"]),
        height=int(v["height"]),
        framing=str(v.get("framing", "close_up")),
        time_of_day=str(v.get("time_of_day", "daytime_sunny")),
        subject_en=str(v["subject_en"]).strip().rstrip("."),
        environment_en=str(v["environment_en"]).strip().rstrip("."),
        retention_env_en=str(v["retention_env_en"]).strip(),
        scene_desc_en=str(v["scene_desc_en"]).strip(),
        shot_prefix_en=str(v["shot_prefix_en"]).strip(),
        soundscape_en=str(v["soundscape_en"]).strip(),
        visible_world_zh=tuple(str(x) for x in v.get("visible_world_zh", ())),
        forbidden_world_zh=tuple(str(x) for x in v.get("forbidden_world_zh", ())),
        motion_envelope=motion_env,
        style=str(v.get("style", "live_action")),
        style_prefix_en=str(v.get("style_prefix_en", "Live-action")).strip().rstrip(","),
        ambient_light_en=str(v.get("ambient_light_en", "")).strip(),
    )

    au = raw["vocal"]
    vocal = VocalProfile(
        ref_audio_path=str(au["ref_audio_path"]),
        timbre_en=str(au["timbre_en"]).strip().rstrip("."),
        speech_s_per_char=float(au.get("speech_s_per_char", 0.174)),
        speech_overhead_s=float(au.get("speech_overhead_s", 0.07)),
        safe_max_chars_finish=int(au.get("safe_max_chars_finish", 20)),
        safe_max_chars_cutoff=int(au.get("safe_max_chars_cutoff", 22)),
        ambient_bed_db=float(au.get("ambient_bed_db", -45.0)),
        ambient_floor_db=float(au.get("ambient_floor_db", -66.0)),
    )

    pe = raw["persona"]
    lang = str(pe.get("language", "zh")).strip().lower()
    ba = pe.get("base_affect", {})
    bs = pe.get("broadcast_style", {})
    default_terms = ("everyone", "chat") if lang == "en" else ("大家", "小伙伴")
    bstyle = BroadcastStyle(
        viewer_group_terms=tuple(str(x) for x in bs.get("viewer_group_terms", default_terms)),
        use_nicknames=bool(bs.get("use_nicknames", True)),
        short_sentence_bias=bool(bs.get("short_sentence_bias", True)),
        hook_interval_s=float(bs.get("hook_interval_s", 34.0)),
        allowed_tone_particles=tuple(str(x) for x in bs.get("allowed_tone_particles", ())),
        forbidden_tones_zh=tuple(str(x) for x in bs.get("forbidden_tones_zh", ())),
    )
    persona = HostPersonaSpec(
        name=str(pe["name"]),
        role_summary_zh=str(pe["role_summary_zh"]),
        background_zh=str(pe["background_zh"]),
        traits_zh=tuple(str(x) for x in pe.get("traits_zh", ())),
        base_valence=float(ba.get("valence", 0.75)),
        base_arousal=float(ba.get("arousal", 0.58)),
        base_warmth=float(ba.get("warmth", 0.80)),
        base_playfulness=float(ba.get("playfulness", 0.72)),
        broadcast_style=bstyle,
        topic_domains_zh=tuple(str(x) for x in pe.get("topic_domains_zh", ())),
        ambient_cues=tuple((str(a), str(b)) for a, b in pe.get("ambient_cues", ())),
        fallback_lines=tuple((str(a), str(b)) for a, b in pe.get("fallback_lines", ())),
        init_thought_zh=str(pe.get("init_thought_zh", "")),
        init_log_zh=str(pe.get("init_log_zh", "")),
        gender=str(pe.get("gender", "female")).strip().lower(),
        language=lang,
    )

    pui_default = PresenceUISpec.default_for_language(lang, host_name=persona.name)
    pui_raw = raw.get("presence_ui") or {}
    presets = tuple(str(x) for x in pui_raw.get("viewer_presets", pui_default.viewer_presets)) or pui_default.viewer_presets
    presence_ui = PresenceUISpec(
        locale=str(pui_raw.get("locale", pui_default.locale)).strip().lower(),
        scene_tag=str(pui_raw.get("scene_tag", pui_default.scene_tag)),
        idle_chapter=str(pui_raw.get("idle_chapter", pui_default.idle_chapter)),
        idle_thought=str(pui_raw.get("idle_thought", pui_default.idle_thought)),
        idle_feed_label=str(pui_raw.get("idle_feed_label", pui_default.idle_feed_label)),
        afterglow_feed_label=str(pui_raw.get("afterglow_feed_label", pui_default.afterglow_feed_label)),
        idle_state_label=str(pui_raw.get("idle_state_label", pui_default.idle_state_label)),
        quiet_state_label=str(pui_raw.get("quiet_state_label", pui_default.quiet_state_label)),
        input_placeholder=str(pui_raw.get("input_placeholder", pui_default.input_placeholder)),
        viewer_presets=presets,
        default_viewer=str(pui_raw.get("default_viewer", presets[0])),
    )

    return HostPackage(
        host_id=str(raw["host_id"]),
        display_title=str(raw.get("display_title", raw["host_id"])),
        persona=persona,
        visual=visual,
        vocal=vocal,
        prefix_pt_hint=str(raw.get("prefix_pt_hint", "")),
        quick_actions=tuple(dict(x) for x in raw.get("quick_actions", ())),
        presence_ui=presence_ui,
    )


def list_hosts_metadata() -> list[dict[str, Any]]:
    """Return UI-friendly metadata cards for every configured HostPackage.

    Gracefully marks hosts whose external portrait/voice assets are not yet downloaded
    with `assets_installed=False` and `install_hint='rh-infinite download --target assets'`.
    """
    out: list[dict[str, Any]] = []
    for hid in list_hosts():
        try:
            hp = load_host_package(hid)
            asset_status = check_host_assets(hp)
            out.append(
                {
                    "host_id": hp.host_id,
                    "name": hp.persona.name,
                    "display_title": hp.display_title,
                    "language": hp.persona.language,
                    "gender": hp.persona.gender,
                    "style": hp.visual.style,
                    "width": hp.visual.width,
                    "height": hp.visual.height,
                    "aspect": hp.visual.aspect_label(),
                    "scene_tag": hp.effective_presence_ui().scene_tag,
                    "ref_image_path": hp.visual.ref_image_path,
                    "ref_audio_path": hp.vocal.ref_audio_path,
                    "role_summary": hp.persona.role_summary_zh,
                    "background": hp.persona.background_zh,
                    "assets_installed": asset_status["assets_installed"],
                    "missing_assets": asset_status["missing_assets"],
                    "install_hint": asset_status["install_hint"],
                }
            )
        except Exception:
            continue
    return out


def verify_prefix_parity(
    host: HostPackage,
    prefix_meta: dict[str, Any],
    *,
    expected_geometry: tuple[int, int] | None = None,
) -> tuple[bool, str]:
    """Verify a loaded `prefix_pt` matches target geometry & visual prefix hash."""
    exp_w, exp_h = expected_geometry if expected_geometry is not None else (host.visual.width, host.visual.height)
    pw = int(prefix_meta.get("width", exp_w))
    ph = int(prefix_meta.get("height", exp_h))
    if (pw, ph) != (int(exp_w), int(exp_h)):
        return False, f"Prefix geometry {pw}x{ph} != target {exp_w}x{exp_h}"
    stored_hash = str(prefix_meta.get("visual_hash", ""))
    if stored_hash and stored_hash != host.visual_hash() and (exp_w, exp_h) == (host.visual.width, host.visual.height):
        return False, f"Prefix visual_hash {stored_hash} != HostPackage {host.visual_hash()}"
    base_p = str(prefix_meta.get("base_prompt", ""))
    if base_p and host.shared_prefix_speech().strip() not in base_p:
        return False, "Prefix base_prompt does not share exact subject_definitions prefix with HostPackage!"
    return True, f"OK ({pw}x{ph}, hash={host.visual_hash()})"
