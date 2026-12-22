"""Unified 3-Tier Configuration & Official Bucket Registry (`rh_infinite/common/config.py`).

Override precedence (highest -> lowest):
  CLI overrides > Environment variables (`.env` / shell) > Profile YAML (`configs/profiles/*.yaml`)
  > Base YAML (`configs/runtime.default.yaml`) > Dataclass defaults.

Zero machine-specific paths: all paths resolve dynamically via environment variables or repo root.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .env_loader import get_llm_env, resolve_repo_root
from .kernel_loader import (
    CONFIGS_DIR,
    DEFAULT_H3_NVFP4_FILENAME,
    DEFAULT_REALITA_NVFP4_FILENAME,
    REPO_ROOT,
    SKILLS_DIR,
    resolve_adapter_dir,
    resolve_h3_nvfp4_path,
    resolve_model_root,
    resolve_realita_nvfp4_path,
    resolve_realita_qwen_nvfp4_dir,
)

BUCKET_SPECS: dict[str, dict[str, int]] = {
    "768p_16x9": {"width": 1344, "height": 768, "lh": 48, "lw": 84, "short_edge": 768, "max_pixels": 1032192},
    "768p_9x16": {"width": 768, "height": 1344, "lh": 84, "lw": 48, "short_edge": 768, "max_pixels": 1032192},
    "640p_9x16": {"width": 640, "height": 1152, "lh": 72, "lw": 40, "short_edge": 640, "max_pixels": 737280},
    "640p_16x9": {"width": 1152, "height": 640, "lh": 40, "lw": 72, "short_edge": 640, "max_pixels": 737280},
    "544p_9x16": {"width": 544, "height": 960, "lh": 60, "lw": 34, "short_edge": 544, "max_pixels": 522240},
    "544p_16x9": {"width": 960, "height": 544, "lh": 34, "lw": 60, "short_edge": 544, "max_pixels": 522240},
    "768p_3x4":  {"width": 768, "height": 1024, "lh": 64, "lw": 48, "short_edge": 768, "max_pixels": 1032192},
    "768p_4x3":  {"width": 1024, "height": 768, "lh": 48, "lw": 64, "short_edge": 768, "max_pixels": 1032192},
    "768p_3x2":  {"width": 1152, "height": 768, "lh": 48, "lw": 72, "short_edge": 768, "max_pixels": 1032192},
    "768p_2x3":  {"width": 768, "height": 1152, "lh": 72, "lw": 48, "short_edge": 768, "max_pixels": 1032192},
    "768p_1x1":  {"width": 768, "height": 768,  "lh": 48, "lw": 48, "short_edge": 768, "max_pixels": 1032192},
    "768p_21x9": {"width": 1536, "height": 672, "lh": 42, "lw": 96, "short_edge": 768, "max_pixels": 1032192},
    "1080p_9x16": {"width": 1056, "height": 1920, "lh": 120, "lw": 66, "short_edge": 1056, "max_pixels": 2027520},
    "1080p_16x9": {"width": 1920, "height": 1056, "lh": 66, "lw": 120, "short_edge": 1056, "max_pixels": 2027520},
}


def vfx_1080p_geometry(width: int, height: int) -> tuple[int, int, int, int]:
    """Map any requested aspect ratio `(width, height)` to fast `640`-class render -> `1080`-class VFX SR output.

    Returns `(render_w, render_h, out_w, out_h)` where render dims are divisible by 32 (~<=737k px)
    so `T=27/T=22` sparse live stays realtime across 9:16, 2:3, 3:4, 1:1, 4:3, 3:2, 16:9, and 21:9.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    r = w / h
    if r < 0.63:
        return (640, 1152, 1080, 1920)   # 9:16
    if r < 0.71:
        return (640, 960, 1080, 1620)    # 2:3
    if r < 0.88:
        return (640, 864, 1080, 1440)    # 3:4
    if r <= 1.14:
        return (768, 768, 1080, 1080)    # 1:1
    if r <= 1.42:
        return (864, 640, 1440, 1080)    # 4:3
    if r <= 1.62:
        return (960, 640, 1620, 1080)    # 3:2
    if r <= 2.00:
        return (1152, 640, 1920, 1080)   # 16:9
    return (1280, 544, 2520, 1080)       # 21:9

DEFAULT_REPO_ROOT = REPO_ROOT
DEFAULT_RELEASE_CKPT = resolve_adapter_dir()
DEFAULT_H3_MODEL_ROOT = resolve_model_root()
CONFIGS_ROOT = CONFIGS_DIR
PROFILES_ROOT = CONFIGS_ROOT / "profiles"
HOSTS_ROOT = CONFIGS_ROOT / "hosts"
SKILLS_ROOT = SKILLS_DIR

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SENSITIVE_URL_RE = re.compile(r"(rtmps?://[^/\s]+/[^/\s]+/)([^\s?]+)")
_SENSITIVE_QUERY_RE = re.compile(r"([?&](?:passphrase|key|token|secret)=)([^&\s]+)", re.I)


def expand_env_str(val: str) -> str:
    """Expand `${VAR:-default}` syntax cleanly."""

    def _sub(m: re.Match[str]) -> str:
        key, default = m.group(1), m.group(2) or ""
        return os.environ.get(key) or default

    return _ENV_VAR_RE.sub(_sub, val)


def _expand_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return expand_env_str(obj)
    if isinstance(obj, list):
        return [_expand_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _expand_obj(v) for k, v in obj.items()}
    return obj


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def redact_url(url: str) -> str:
    """Mask RTMP stream keys and SRT passphrases for safe logging & API telemetry."""
    if not url:
        return ""
    masked = _SENSITIVE_URL_RE.sub(lambda m: m.group(1) + "***", url)
    masked = _SENSITIVE_QUERY_RE.sub(lambda m: m.group(1) + "***", masked)
    return masked


def _resolve_repo_path(raw: str | Path) -> Path:
    p = Path(expand_env_str(str(raw))).expanduser()
    if p.is_absolute():
        return p
    return (resolve_repo_root() / p).resolve()


@dataclass
class PathsConfig:
    h3_nvfp4_path: str = f"./models/{DEFAULT_H3_NVFP4_FILENAME}"
    realita_nvfp4_path: str = f"./models/{DEFAULT_REALITA_NVFP4_FILENAME}"
    realita_qwen_nvfp4_dir: str = ""
    h3_model_dir: str = "./models/MiniMax-H3"
    h3_int8c_dir: str = ""
    h3_lora_path: str = "./checkpoints/release_v1"
    h3_upscaler_path: str = "./models/lbh_upscaler_2d.safetensors"
    h3_span_path: str = "./models/span_2x_nomosuni.safetensors"
    realita_model_dir: str = "./models/SenseNova-Realita"
    realita_nvfp4_dir: str = "./models/SenseNova-Realita-NVFP4"
    kernel_build_dir: str = "./build"
    assets_root: str = "./examples/assets"
    output_dir: str = "./outputs"
    cache_dir: str = "~/.cache/rh_h3_infinite"
    server_url: str = "http://127.0.0.1:7870"

    # Backward-compatible attribute aliases
    @property
    def h3_model_root(self) -> str:
        return self.h3_model_dir

    @property
    def dit_base_path(self) -> str:
        return self.h3_int8c_dir

    @property
    def adapter_dir(self) -> str:
        return self.h3_lora_path

    @property
    def outputs_root(self) -> str:
        return self.output_dir

    def h3_nvfp4_file(self) -> Path:
        return resolve_h3_nvfp4_path(self.h3_nvfp4_path or None)

    def realita_nvfp4_file(self) -> Path:
        return resolve_realita_nvfp4_path(self.realita_nvfp4_path or None)

    def realita_qwen_nvfp4_path(self) -> Path | None:
        return resolve_realita_qwen_nvfp4_dir(self.realita_qwen_nvfp4_dir or None)

    def model_root_path(self) -> Path:
        return _resolve_repo_path(self.h3_model_dir)

    def dit_base_file(self) -> Path | None:
        return _resolve_repo_path(self.h3_int8c_dir) if self.h3_int8c_dir.strip() else None

    def adapter_path(self) -> Path:
        return _resolve_repo_path(self.h3_lora_path)

    def upscaler_path(self) -> Path:
        return _resolve_repo_path(self.h3_upscaler_path)

    def h3_span_file(self) -> Path:
        from .upscale_span import resolve_span_weights_path

        return resolve_span_weights_path(self.h3_span_path or None)

    def realita_model_path(self) -> Path:
        return _resolve_repo_path(self.realita_model_dir)

    def realita_nvfp4_dir_path(self) -> Path:
        return _resolve_repo_path(self.realita_nvfp4_dir)

    def kernel_build_path(self) -> Path:
        return _resolve_repo_path(self.kernel_build_dir)

    def assets_path(self) -> Path:
        return _resolve_repo_path(self.assets_root)

    def outputs_path(self) -> Path:
        return _resolve_repo_path(self.output_dir)

    def cache_path(self) -> Path:
        return _resolve_repo_path(self.cache_dir)


@dataclass
class EngineConfig:
    backend: str = "h3"  # "h3" | "realita"
    gpus: int = 8
    host: str = "chloe_neon_en_female"
    profile: str = "1080p_9x16_vfx"
    width: int = 640
    height: int = 1152
    output_width: int = 1080
    output_height: int = 1920
    sr_model: str = "nvvfx_vsr"  # "" | "span_2x" | "nvvfx_vsr"
    sr_quality: str = "HIGHBITRATE_ULTRA"
    ref_image: str = ""
    ref_audio: str = ""
    prefix_pt: str = ""
    target_text_tokens: int = 1408
    latent_frames: int = 27
    idle_latent_frames: int = 22
    num_windows: int = 0
    pace_realtime: bool = True
    lead_s: float = 0.68
    idle_abort: bool = True
    seed: int = 88000


@dataclass
class SparseAttnConfig:
    mode: str = "auto"  # "auto" | "on" | "off"
    dense_layers: list[int] = field(default_factory=lambda: [0, 49])
    win_frames: int = 4
    halo_frames: int = 4
    anchor_frames: int = 1
    sink_video_stride: int = 2

    def should_enable(self, width: int, height: int) -> bool:
        m = self.mode.strip().lower()
        if m == "on":
            return True
        if m == "off":
            return False
        return (int(width) * int(height)) >= 900_000


@dataclass
class AudioConfig:
    sample_rate_in: int = 32000
    sample_rate_out: int = 48000
    limiter_target: float = 0.58
    xfade_ms: int = 15
    bed_db_override: float | None = None
    indoor_max_rms: float = 0.0022


@dataclass
class AgentConfig:
    enabled: bool = True
    mode: str = "passive"
    governance_preset: str = "douyin_live"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_thinking: str = "off"
    llm_timeout_s: float = 8.5
    max_retries: int = 2
    hyperparams: dict[str, Any] = field(default_factory=dict)

    @property
    def llm_chat_completions_url(self) -> str:
        base = self.llm_base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"


@dataclass
class EncoderConfig:
    video_codec: str = "h264_nvenc"
    gpu_index: int = 0
    preset: str = "p4"
    tune: str = "hq"
    cq: int = 13
    maxrate_kbps: int = 0
    bufsize_kbps: int = 0
    gop_frames: int = 48
    rc_lookahead: int = 8
    temporal_aq: bool = True
    aq_strength: int = 6
    audio_bitrate: str = "192k"
    deband: bool = False
    target_fps: int = 24
    ofa_grid: int = 2
    ofa_perf_level: int = 1


@dataclass
class EgressTargetConfig:
    id: str
    url: str
    enabled: bool = True
    protocol: str = "rtmp"  # "rtmp" | "srt"


@dataclass
class EgressConfig:
    fmp4_web: bool = True
    hls_enabled: bool = False
    record_mp4: bool = False
    rtmp_targets: list[dict[str, Any]] = field(default_factory=list)
    srt_targets: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    enable_host_switcher: bool = True
    enable_egress_controls: bool = True
    enable_config_panel: bool = True


@dataclass
class StudioConfig:
    """Single source of truth for RH-H3-Infinite (Dual-Engine + Agent + Egress + Web)."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    sparse_attn: SparseAttnConfig = field(default_factory=SparseAttnConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    egress: EgressConfig = field(default_factory=EgressConfig)
    web: WebConfig = field(default_factory=WebConfig)

    def to_redacted_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("agent", {}).get("llm_api_key"):
            d["agent"]["llm_api_key"] = "***"
        for key in ("rtmp_targets", "srt_targets"):
            clean_list = []
            for item in d["egress"].get(key, []):
                c = dict(item)
                if "url" in c:
                    c["url"] = redact_url(str(c["url"]))
                clean_list.append(c)
            d["egress"][key] = clean_list
        qwen_nvfp4 = self.paths.realita_qwen_nvfp4_path()
        d["resolved_paths"] = {
            "h3_nvfp4_path": str(self.paths.h3_nvfp4_file()),
            "realita_nvfp4_path": str(self.paths.realita_nvfp4_file()),
            "realita_qwen_nvfp4_dir": str(qwen_nvfp4) if qwen_nvfp4 is not None else "",
            "h3_model_dir": str(self.paths.model_root_path()),
            "h3_int8c_dir": str(self.paths.dit_base_file()) if self.paths.dit_base_file() else "",
            "h3_lora_path": str(self.paths.adapter_path()),
            "h3_upscaler_path": str(self.paths.upscaler_path()),
            "realita_model_dir": str(self.paths.realita_model_path()),
            "realita_nvfp4_dir": str(self.paths.realita_nvfp4_dir_path()),
            "kernel_build_dir": str(self.paths.kernel_build_path()),
            "assets_root": str(self.paths.assets_path()),
            "output_dir": str(self.paths.outputs_path()),
            "cache_dir": str(self.paths.cache_path()),
            "server_url": self.paths.server_url,
        }
        d["sparse_attn"]["active_for_resolution"] = self.sparse_attn.should_enable(
            self.engine.width, self.engine.height
        )
        return d

    def save_effective_config(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / "effective_config.json"
        dst.write_text(json.dumps(self.to_redacted_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return dst


def list_profiles() -> list[str]:
    if not PROFILES_ROOT.exists():
        return []
    return sorted(p.stem for p in PROFILES_ROOT.glob("*.yaml"))


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _expand_obj(data) if isinstance(data, dict) else {}


def _env_overrides() -> dict[str, Any]:
    """Read standard `.env.example` environment variable overrides (1:1 contract)."""
    ov: dict[str, Any] = {}
    env_map: list[tuple[str, str, str, Any]] = [
        # Canonical `.env.example` keys (higher priority listed after legacy aliases)
        ("H3_NVFP4_PATH", "paths", "h3_nvfp4_path", str),
        ("REALITA_NVFP4_PATH", "paths", "realita_nvfp4_path", str),
        ("REALITA_QWEN_NVFP4_DIR", "paths", "realita_qwen_nvfp4_dir", str),
        ("H3_MODEL_ROOT", "paths", "h3_model_dir", str),
        ("H3_MODEL_DIR", "paths", "h3_model_dir", str),
        ("H3_DIT_BASE_PATH", "paths", "h3_int8c_dir", str),
        ("H3_INT8C_DIR", "paths", "h3_int8c_dir", str),
        ("H3_ADAPTER_DIR", "paths", "h3_lora_path", str),
        ("H3_LORA_PATH", "paths", "h3_lora_path", str),
        ("H3_UPSCALER_PATH", "paths", "h3_upscaler_path", str),
        ("REALITA_MODEL_DIR", "paths", "realita_model_dir", str),
        ("REALITA_NVFP4_DIR", "paths", "realita_nvfp4_dir", str),
        ("H3_KERNEL_BUILD_DIR", "paths", "kernel_build_dir", str),
        ("RH_KERNEL_BUILD_DIR", "paths", "kernel_build_dir", str),
        ("H3_ASSETS_ROOT", "paths", "assets_root", str),
        ("H3_OUTPUTS_ROOT", "paths", "output_dir", str),
        ("H3_OUTPUT_DIR", "paths", "output_dir", str),
        ("H3_CACHE_DIR", "paths", "cache_dir", str),
        ("H3_SERVER_URL", "paths", "server_url", str),
        ("H3_HOST", "engine", "host", str),
        ("H3_WIDTH", "engine", "width", int),
        ("H3_HEIGHT", "engine", "height", int),
        ("H3_SPARSE_ATTN", "sparse_attn", "mode", str),
        ("H3_AGENT_MODE", "agent", "mode", str),
        ("H3_WEB_HOST", "web", "host", str),
        ("H3_WEB_PORT", "web", "port", int),
    ]
    for env_key, sec, field_name, caster in env_map:
        val = os.environ.get(env_key, "").strip()
        if val:
            ov.setdefault(sec, {})[field_name] = caster(val)

    llm = get_llm_env()
    if os.environ.get("H3_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        ov.setdefault("agent", {})["llm_api_key"] = llm["api_key"]
    if os.environ.get("H3_LLM_BASE_URL") or os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"):
        ov.setdefault("agent", {})["llm_base_url"] = llm["base_url"]
    if os.environ.get("H3_LLM_MODEL") or os.environ.get("LLM_MODEL"):
        ov.setdefault("agent", {})["llm_model"] = llm["model"]
    return ov


def _normalize_legacy_paths(sec: dict[str, Any]) -> dict[str, Any]:
    out = dict(sec)
    aliases = {
        "h3_model_root": "h3_model_dir",
        "dit_base_path": "h3_int8c_dir",
        "adapter_dir": "h3_lora_path",
        "outputs_root": "output_dir",
    }
    for old, new in aliases.items():
        if old in out and new not in out:
            out[new] = out.pop(old)
    return out


def load_studio_config(
    *,
    config_path: str | Path | None = None,
    profile: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> StudioConfig:
    """Load merged 3-tier `StudioConfig`: defaults < base YAML < profile YAML < ENV < CLI overrides."""
    merged: dict[str, Any] = _read_yaml(CONFIGS_ROOT / "runtime.default.yaml")
    if config_path is not None:
        cp = Path(config_path)
        if not cp.is_file():
            raise FileNotFoundError(f"Config YAML not found: {cp}")
        merged = _deep_merge(merged, _read_yaml(cp))

    prof_name = profile or (overrides or {}).get("engine", {}).get("profile") or merged.get("engine", {}).get("profile")
    if prof_name:
        prof_path = Path(prof_name) if str(prof_name).endswith(".yaml") else (PROFILES_ROOT / f"{prof_name}.yaml")
        if prof_path.is_file():
            merged = _deep_merge(merged, _read_yaml(prof_path))
        elif profile is not None:
            raise FileNotFoundError(f"Unknown profile {profile!r}. Available: {list_profiles()}")

    merged = _deep_merge(merged, _env_overrides())
    if overrides:
        merged = _deep_merge(merged, overrides)

    if "paths" in merged and isinstance(merged["paths"], dict):
        merged["paths"] = _normalize_legacy_paths(merged["paths"])

    def _build(cls: type[Any], sec_name: str) -> Any:
        sec = merged.get(sec_name, {}) or {}
        valid = {k: v for k, v in sec.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    return StudioConfig(
        paths=_build(PathsConfig, "paths"),
        engine=_build(EngineConfig, "engine"),
        sparse_attn=_build(SparseAttnConfig, "sparse_attn"),
        audio=_build(AudioConfig, "audio"),
        agent=_build(AgentConfig, "agent"),
        encoder=_build(EncoderConfig, "encoder"),
        egress=_build(EgressConfig, "egress"),
        web=_build(WebConfig, "web"),
    )


@dataclass
class RuntimeConfig:
    """Inference and flow-matching physics parameters shared across H3 Live & Single-GPU engines."""

    checkpoint_dir: Path = field(default_factory=resolve_adapter_dir)
    h3_model_root: Path = field(default_factory=resolve_model_root)
    num_steps: int = 4
    video_shift: float = 12.0
    audio_shift: float = 3.0
    use_nvfp4: bool = True
    window_video_latents: int = 37
    window_audio_latents: int = 207
    history_video: int = 7
    history_audio: int = 37
    hsig_audio: float = 0.15
    grad_base: tuple[float, ...] = (0.50, 0.45, 0.38, 0.30, 0.24, 0.18, 0.15)
    h2_actual_sig: float = 0.28
    h2_label_sig: float = 0.35
    h2_step_mask: str = "0110"
    enable_overlap_pin: bool = True
    enable_spectral_guard: bool = True
    spectral_out_strength: float = 0.50
    spectral_hist_strength: float = 1.00
    pc_minor_cap: float = 16.5
    pc_minor_from: int = 8
    fft_min_radius: float = 0.09
    ch_std_cap: float = 1.05
    mean_deadzone: float = 0.06
    mean_pull: float = 0.65
    enable_causal_17f_deflicker: bool = True
    vae_tile_size: int = 256
    vae_tile_overlap: int = 64
    fps: int = 24
    audio_sr: int = 32000
    audio_target_rms: float = 0.707
    decode_cut_frames: int = 17
    w0_emit_frames: int = 119
    cont_emit_frames: int = 102
    last_emit_frames: int = 107
    base_seed: int = 88000

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": str(self.checkpoint_dir),
            "h3_model_root": str(self.h3_model_root),
            "num_steps": self.num_steps,
            "use_nvfp4": self.use_nvfp4,
            "enable_overlap_pin": self.enable_overlap_pin,
            "enable_spectral_guard": self.enable_spectral_guard,
            "spectral_out_strength": self.spectral_out_strength,
            "spectral_hist_strength": self.spectral_hist_strength,
            "pc_minor_cap": self.pc_minor_cap,
            "enable_causal_17f_deflicker": self.enable_causal_17f_deflicker,
            "vae_tile_size": self.vae_tile_size,
            "vae_tile_overlap": self.vae_tile_overlap,
        }


__all__ = [
    "AgentConfig",
    "AudioConfig",
    "BUCKET_SPECS",
    "CONFIGS_ROOT",
    "DEFAULT_H3_MODEL_ROOT",
    "DEFAULT_RELEASE_CKPT",
    "DEFAULT_REPO_ROOT",
    "EgressConfig",
    "EgressTargetConfig",
    "EncoderConfig",
    "EngineConfig",
    "HOSTS_ROOT",
    "PROFILES_ROOT",
    "PathsConfig",
    "RuntimeConfig",
    "SKILLS_ROOT",
    "SparseAttnConfig",
    "StudioConfig",
    "WebConfig",
    "expand_env_str",
    "list_profiles",
    "load_studio_config",
    "redact_url",
]
