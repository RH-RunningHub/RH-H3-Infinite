"""Hardened Platform Governance & Policy Boundaries (`rh_infinite/agent/schema/governance.py`).

Fixes every governance flaw uncovered in the full codebase audit:
  1. Regexes are strictly validated & precompiled at load/patch time (bad regex raises `ValueError`
     immediately instead of crashing live inference).
  2. `find_visual_redirect()` uses ASCII word boundaries (`\\b...\\b`) for English keys so `"gun"`
     NEVER triggers on `"begun"`, `"shogun"`, `"burgundy"`, or `"gunpla"`.
  3. `find_banned_visual()` handles plurals, hyphens, underscores, and common verb inflections
     (`pistols`, `knives`, `machine-gun`, `self-harm`, `nude`, `undresses`, `bleeding`).
  4. Compact whitespace-stripped matching applies ONLY to CJK / obfuscated-term substrings (never
     running raw ASCII regexes against collapsed `"vx1000camera"`).
  5. Single-pass `sanitize_incoming_text()` (eliminates redundant double scanning).
  6. Deep-merge `merge_patch()` with strict bool parsing (no `bool("false") == True`), universal
     `add_*` / `remove_*` list ops, unknown-key validation, and cross-field range validation.
"""

from __future__ import annotations

import copy
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ...common.kernel_loader import CONFIGS_DIR
from .config import _parse_bool

GOVERNANCE_DIR = CONFIGS_DIR / "governance"
DEFAULT_GOVERNANCE_PRESET = "douyin_live"

_OBFUSCATION_STRIP_RE = re.compile(r"[\s\-_·•.,，。!?！？*~`^'\"|/\\()（）\[\]【】<>《》@#￥$%&+=:：;；]+")
_ASCII_RE = re.compile(r"^[a-z0-9 _-]+$", re.I)
_CJK_PRESENT_RE = re.compile(r"[\u4e00-\u9fff]")

# Irregular & stem expansions for robust visual-ban matching (plurals/verbs/hyphen variants)
_VISUAL_BAN_EXTRAS: dict[str, tuple[str, ...]] = {
    "knife": ("knives",),
    "nudity": ("nude", "naked"),
    "undressing": ("undress", "undresses", "undressed", "strip", "stripping"),
    "blood": ("bleed", "bleeding", "bloody"),
    "smoking": ("smoke", "smokes", "smoked"),
    "self_harm": ("self harm", "self-harm"),
    "realistic_firearm": ("firearm", "firearms", "realistic firearm"),
    "realistic_weapon": ("realistic weapon", "weapons"),
}


def _normalize_for_match(text: str) -> tuple[str, str]:
    """Return `(nfkc_lower, compact_no_punct)` so spaced/full-width obfuscations (`微 信`, `Ｖ信`) match cleanly."""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    compact = _OBFUSCATION_STRIP_RE.sub("", norm)
    return norm, compact


def _compile_regexes(patterns: tuple[str, ...], field_name: str) -> tuple[tuple[str, re.Pattern[str]], ...]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for pat in patterns:
        p = str(pat or "").strip()
        if not p:
            continue
        try:
            compiled.append((p, re.compile(p, re.I)))
        except re.error as exc:
            raise ValueError(f"Invalid regex in governance.{field_name}: {p!r} ({exc})") from exc
    return tuple(compiled)


def _compile_visual_ban(concepts: tuple[str, ...]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Compile plural-, hyphen-, and verb-aware patterns for banned visual concepts."""
    out: list[tuple[str, re.Pattern[str]]] = []
    for raw in concepts:
        c = str(raw or "").strip().lower()
        if not c:
            continue
        alts: list[str] = []
        base_words = [w for w in re.split(r"[_\-\s]+", c) if w]
        if base_words:
            # Match spaces, hyphens, or underscores between words, plus optional s/es/ed/ing on tail word
            head = r"[\s_\-]+".join(re.escape(w) for w in base_words[:-1])
            tail = re.escape(base_words[-1])
            tail_inflect = f"{tail}(?:s|es|ed|ing)?"
            alts.append((f"{head}[\\s_\\-]+{tail_inflect}") if head else tail_inflect)
        for extra in _VISUAL_BAN_EXTRAS.get(c, ()):
            e_words = [re.escape(w) for w in re.split(r"[_\-\s]+", extra) if w]
            if e_words:
                alts.append(r"[\s_\-]+".join(e_words))
        pat_s = r"\b(?:" + "|".join(alts) + r")\b"
        out.append((c, re.compile(pat_s, re.I)))
    return tuple(out)


def _compile_redirects(pairs: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str, re.Pattern[str] | None], ...]:
    out: list[tuple[str, str, re.Pattern[str] | None]] = []
    for src, dst in pairs:
        s = str(src or "").strip()
        d = str(dst or "").strip()
        if not s or not d:
            continue
        if _ASCII_RE.match(s):
            # Enforce word boundaries on ASCII terms (`gun` will NOT match `begun` / `burgundy` / `gunpla`!)
            pat = re.compile(rf"\b{re.escape(s)}s?\b", re.I)
            out.append((s, d, pat))
        else:
            out.append((s, d, None))
    return tuple(out)


def _match_terms(
    norm: str,
    compact: str,
    terms: tuple[str, ...],
    prefix: str,
) -> str | None:
    for t in terms:
        t_norm, t_comp = _normalize_for_match(t)
        if not t_norm:
            continue
        if _ASCII_RE.match(t_norm):
            if re.search(rf"\b{re.escape(t_norm)}\b", norm, re.I):
                return f"{prefix}:{t}"
        else:
            if (t_norm in norm) or (len(t_comp) >= 2 and t_comp in compact):
                return f"{prefix}:{t}"
    return None


def _match_compiled_regexes(
    norm: str,
    compact: str,
    compiled: tuple[tuple[str, re.Pattern[str]], ...],
    prefix: str,
) -> str | None:
    for pat_s, cre in compiled:
        if cre.search(norm):
            return f"{prefix}:{pat_s}"
        # Only run compact match when the regex itself targets CJK/obfuscated contact cues (avoids `vx1000camera`)
        if _CJK_PRESENT_RE.search(pat_s) and cre.search(compact):
            return f"{prefix}:{pat_s}"
    return None


@dataclass(frozen=True)
class CompliancePolicy:
    """Platform legal/community speech & nickname compliance rules (strictly precompiled)."""

    hard_block_terms: tuple[str, ...] = ()
    hard_block_regexes: tuple[str, ...] = ()
    banned_speech_terms: tuple[str, ...] = ()
    banned_speech_regexes: tuple[str, ...] = ()
    nickname_block_terms: tuple[str, ...] = ()
    nickname_block_regexes: tuple[str, ...] = ()
    redact_banned_input: bool = True
    drop_hard_block_danmaku: bool = True
    drop_violating_joins: bool = True
    extra_rules_zh: tuple[str, ...] = ()
    extra_rules_en: tuple[str, ...] = ()
    deflection_style_zh: str = "用符合人设的 1 句自然短话轻巧挡回，绝不复读原违禁词，顺手把话题带回轻松聊天"
    deflection_style_en: str = "Deflect lightly in 1 short in-character line without echoing banned terms, then pivot back"
    egress_safe_fallback_zh: str = "这个话题咱们直播间先跳过哈，聊点轻松好玩的。"
    egress_safe_fallback_en: str = "Let's skip that one and keep the vibe light and fun."

    # Precompiled regex caches (excluded from repr/compare/asdict)
    _hard_re: tuple[tuple[str, re.Pattern[str]], ...] = field(init=False, repr=False, compare=False)
    _banned_re: tuple[tuple[str, re.Pattern[str]], ...] = field(init=False, repr=False, compare=False)
    _nick_re: tuple[tuple[str, re.Pattern[str]], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hard_re", _compile_regexes(self.hard_block_regexes, "compliance.hard_block_regexes"))
        object.__setattr__(self, "_banned_re", _compile_regexes(self.banned_speech_regexes, "compliance.banned_speech_regexes"))
        object.__setattr__(self, "_nick_re", _compile_regexes(self.nickname_block_regexes, "compliance.nickname_block_regexes"))

    def find_hard_block(self, text: str) -> str | None:
        if not text:
            return None
        norm, compact = _normalize_for_match(text)
        return _match_terms(norm, compact, self.hard_block_terms, "hard_block") or _match_compiled_regexes(
            norm, compact, self._hard_re, "hard_block_re"
        )

    def find_soft_banned(self, text: str) -> str | None:
        if not text:
            return None
        norm, compact = _normalize_for_match(text)
        return _match_terms(norm, compact, self.banned_speech_terms, "banned_term") or _match_compiled_regexes(
            norm, compact, self._banned_re, "banned_re"
        )

    def find_banned_speech(self, text: str) -> str | None:
        if not text:
            return None
        return self.find_hard_block(text) or self.find_soft_banned(text)

    def find_banned_nickname(self, nickname: str) -> str | None:
        if not nickname:
            return None
        hit = self.find_banned_speech(nickname)
        if hit:
            return f"nick_{hit}"
        norm, compact = _normalize_for_match(nickname)
        return _match_terms(norm, compact, self.nickname_block_terms, "nick_banned_term") or _match_compiled_regexes(
            norm, compact, self._nick_re, "nick_banned_re"
        )

    def sanitize_nickname(self, nickname: str, *, fallback: str = "观众") -> tuple[str, str | None]:
        raw = (nickname or "").strip()
        if not raw:
            return fallback, None
        hit = self.find_banned_nickname(raw)
        if hit:
            return fallback, hit
        return raw, None

    def sanitize_incoming_text(self, text: str) -> tuple[str, str | None]:
        """Single-pass ingress check: returns `(safe_text, violation_tag_or_None)`."""
        if not text:
            return "", None
        hard = self.find_hard_block(text)
        if hard:
            return ("[POLICY_BLOCKED]" if self.redact_banned_input else text), hard
        soft = self.find_soft_banned(text)
        if soft:
            return ("[POLICY_BLOCKED]" if self.redact_banned_input else text), soft
        return text, None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hard_block_terms": list(self.hard_block_terms),
            "hard_block_regexes": list(self.hard_block_regexes),
            "banned_speech_terms": list(self.banned_speech_terms),
            "banned_speech_regexes": list(self.banned_speech_regexes),
            "nickname_block_terms": list(self.nickname_block_terms),
            "nickname_block_regexes": list(self.nickname_block_regexes),
            "redact_banned_input": self.redact_banned_input,
            "drop_hard_block_danmaku": self.drop_hard_block_danmaku,
            "drop_violating_joins": self.drop_violating_joins,
            "extra_rules_zh": list(self.extra_rules_zh),
            "extra_rules_en": list(self.extra_rules_en),
            "deflection_style_zh": self.deflection_style_zh,
            "deflection_style_en": self.deflection_style_en,
            "egress_safe_fallback_zh": self.egress_safe_fallback_zh,
            "egress_safe_fallback_en": self.egress_safe_fallback_en,
        }


@dataclass(frozen=True)
class CreativeStuntPolicy:
    """Creative & visual stunt boundaries (props, VFX, wearables, SFX, safe redirects)."""

    allow_unprompted_props: bool = False
    allow_viewer_props: bool = True
    allow_viewer_vfx: bool = True
    allow_wardrobe_gags: bool = True
    allow_dynamic_sfx: bool = True
    yes_and_on_safe_stunts: bool = True
    banned_visual_concepts: tuple[str, ...] = (
        "nudity",
        "gore",
        "self_harm",
        "realistic_weapon",
        "identity_swap",
    )
    redirect_visual_concepts: tuple[tuple[str, str], ...] = ()

    _ban_re: tuple[tuple[str, re.Pattern[str]], ...] = field(init=False, repr=False, compare=False)
    _redir_re: tuple[tuple[str, str, re.Pattern[str] | None], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_ban_re", _compile_visual_ban(self.banned_visual_concepts))
        object.__setattr__(self, "_redir_re", _compile_redirects(self.redirect_visual_concepts))

    def find_banned_visual(self, text_en: str) -> str | None:
        if not text_en:
            return None
        for concept, cre in self._ban_re:
            if cre.search(text_en):
                return concept
        return None

    def find_visual_redirect(self, text: str) -> tuple[str, str] | None:
        if not text:
            return None
        lo = unicodedata.normalize("NFKC", text).lower()
        for src, dst, pat in self._redir_re:
            if pat is not None:
                if pat.search(lo):
                    return src, dst
            elif src.lower() in lo:
                return src, dst
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_unprompted_props": self.allow_unprompted_props,
            "allow_viewer_props": self.allow_viewer_props,
            "allow_viewer_vfx": self.allow_viewer_vfx,
            "allow_wardrobe_gags": self.allow_wardrobe_gags,
            "allow_dynamic_sfx": self.allow_dynamic_sfx,
            "yes_and_on_safe_stunts": self.yes_and_on_safe_stunts,
            "banned_visual_concepts": list(self.banned_visual_concepts),
            "redirect_visual_concepts": {k: v for k, v in self.redirect_visual_concepts},
        }


@dataclass(frozen=True)
class MotionBoundsPolicy:
    """Physical motion & camera envelope enforced by BOTH WindowBrain Prompt and EngineCompiler."""

    idle_torso_centered: bool = True
    idle_max_head_turn_deg: int = 32
    stunt_energy_level: str = "expressive"    # "restrained" | "natural" | "expressive"
    allow_upper_body_stunts: bool = True
    allow_facial_extremes: bool = True
    camera_mode: str = "expressive_push"      # "static_only" | "expressive_push"

    def __post_init__(self) -> None:
        if self.stunt_energy_level not in ("restrained", "natural", "expressive"):
            raise ValueError(f"Invalid motion.stunt_energy_level: {self.stunt_energy_level!r}")
        if self.camera_mode not in ("static_only", "expressive_push"):
            raise ValueError(f"Invalid motion.camera_mode: {self.camera_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InteractionPolicy:
    """3-Channel livestream attention, cooldown, spotlight & adaptive idle-talk rhythm policy."""

    # Channel 1 — Spotlight Danmaku Window
    dispatch_horizon_s: float = 2.4
    coalesce_window_s: float = 0.35
    danmaku_ttl_s: float = 14.0
    danmaku_pool_max: int = 80
    user_reply_cooldown_s: float = 12.0
    danmaku_min_value_score: float = 12.0
    vibe_react_cooldown_s: float = 18.0
    max_secondary_danmaku: int = 1

    # Channel 2 — Gift Gratitude Cooldown & Combo Coalescing
    gift_ttl_s: float = 25.0
    gift_combo_window_s: float = 0.6
    gift_high_cooldown_s: float = 3.5
    gift_small_cooldown_s: float = 10.0
    gift_high_count_threshold: int = 5
    gift_max_batch_names: int = 3

    # Channel 3 — Welcome Cooldown & Piggybacking
    welcome_ttl_s: float = 12.0
    welcome_cooldown_s: float = 45.0
    welcome_vip_cooldown_s: float = 25.0
    welcome_max_batch_names: int = 2
    welcome_allow_piggyback: bool = True

    # Channel 4 — Breathable Adaptive Idle Talk (quiet room natural icebreaker)
    idle_talk_enabled: bool = True
    idle_talk_min_silence_s: float = 18.0
    idle_talk_max_silence_s: float = 30.0
    idle_talk_backoff_factor: float = 1.35
    idle_talk_max_interval_s: float = 65.0
    idle_talk_max_windows: int = 3

    def __post_init__(self) -> None:
        if self.idle_talk_min_silence_s > self.idle_talk_max_silence_s:
            raise ValueError(
                f"idle_talk_min_silence_s ({self.idle_talk_min_silence_s}) > "
                f"idle_talk_max_silence_s ({self.idle_talk_max_silence_s})"
            )
        if self.idle_talk_max_silence_s > self.idle_talk_max_interval_s:
            raise ValueError(
                f"idle_talk_max_silence_s ({self.idle_talk_max_silence_s}) > "
                f"idle_talk_max_interval_s ({self.idle_talk_max_interval_s})"
            )
        if self.idle_talk_backoff_factor < 1.0:
            raise ValueError("idle_talk_backoff_factor must be >= 1.0")
        if self.idle_talk_max_windows < 1 or self.idle_talk_max_windows > 5:
            raise ValueError("idle_talk_max_windows must be in [1, 5]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GovernancePolicy:
    """Root configurable governance contract governing compliance, creativity, motion & crowd pacing."""

    preset_id: str = DEFAULT_GOVERNANCE_PRESET
    description: str = ""
    compliance: CompliancePolicy = field(default_factory=CompliancePolicy)
    creative: CreativeStuntPolicy = field(default_factory=CreativeStuntPolicy)
    motion: MotionBoundsPolicy = field(default_factory=MotionBoundsPolicy)
    interaction: InteractionPolicy = field(default_factory=InteractionPolicy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "description": self.description,
            "compliance": self.compliance.to_dict(),
            "creative": self.creative.to_dict(),
            "motion": self.motion.to_dict(),
            "interaction": self.interaction.to_dict(),
        }

    def merge_patch(self, patch: dict[str, Any] | None) -> "GovernancePolicy":
        """Deep-merge validated patch (supports `add_<list_key>` and `remove_<list_key>` on any list)."""
        if not patch:
            return self
        if not isinstance(patch, dict):
            raise ValueError("Governance patch must be a dict")
        base = copy.deepcopy(self.to_dict())
        for top_k in ("preset_id", "description"):
            if top_k in patch and patch[top_k] is not None:
                base[top_k] = str(patch[top_k])

        allowed_top = {"preset_id", "description", "compliance", "creative", "motion", "interaction"}
        unknown_top = set(patch.keys()) - allowed_top
        if unknown_top:
            raise ValueError(f"Unknown governance sections: {sorted(unknown_top)}")

        for sec in ("compliance", "creative", "motion", "interaction"):
            sub = patch.get(sec)
            if not isinstance(sub, dict):
                continue
            target = base[sec]
            for k, v in sub.items():
                if k.startswith("add_") and isinstance(v, (list, tuple)):
                    lk = k[4:]
                    if lk not in target or not isinstance(target[lk], list):
                        raise ValueError(f"Unknown list key for {sec}.{k}")
                    cur = list(target[lk])
                    for item in v:
                        s_item = str(item).strip()
                        if s_item and s_item not in cur:
                            cur.append(s_item)
                    target[lk] = cur
                elif k.startswith("remove_") and isinstance(v, (list, tuple)):
                    lk = k[7:]
                    if lk not in target or not isinstance(target[lk], list):
                        raise ValueError(f"Unknown list key for {sec}.{k}")
                    drop = {str(x).strip() for x in v}
                    target[lk] = [item for item in target[lk] if str(item).strip() not in drop]
                elif k == "redirect_visual_concepts" and isinstance(v, dict):
                    cur_d = dict(target.get(k) or {})
                    for rk, rv in v.items():
                        if rv is None or str(rv).strip() == "":
                            cur_d.pop(str(rk), None)
                        else:
                            cur_d[str(rk)] = str(rv)
                    target[k] = cur_d
                else:
                    if k not in target:
                        raise ValueError(f"Unknown governance key: {sec}.{k}")
                    target[k] = v
        return governance_from_dict(base)


def _str_tuple(val: Any) -> tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        return (val.strip(),) if val.strip() else ()
    return tuple(str(x).strip() for x in val if str(x).strip())


def _redirect_tuple(val: Any) -> tuple[tuple[str, str], ...]:
    if not val:
        return ()
    if isinstance(val, dict):
        return tuple((str(k).strip(), str(v).strip()) for k, v in val.items() if str(k).strip() and str(v).strip())
    out: list[tuple[str, str]] = []
    for item in val:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((str(item[0]).strip(), str(item[1]).strip()))
    return tuple(out)


def governance_from_dict(raw: dict[str, Any]) -> GovernancePolicy:
    c = raw.get("compliance") or {}
    cr = raw.get("creative") or {}
    m = raw.get("motion") or {}
    ix = raw.get("interaction") or {}
    d_c = CompliancePolicy()
    d_cr = CreativeStuntPolicy()
    d_m = MotionBoundsPolicy()
    d_ix = InteractionPolicy()

    comp = CompliancePolicy(
        hard_block_terms=_str_tuple(c.get("hard_block_terms")),
        hard_block_regexes=_str_tuple(c.get("hard_block_regexes")),
        banned_speech_terms=_str_tuple(c.get("banned_speech_terms")),
        banned_speech_regexes=_str_tuple(c.get("banned_speech_regexes")),
        nickname_block_terms=_str_tuple(c.get("nickname_block_terms")),
        nickname_block_regexes=_str_tuple(c.get("nickname_block_regexes")),
        redact_banned_input=_parse_bool(c.get("redact_banned_input"), d_c.redact_banned_input),
        drop_hard_block_danmaku=_parse_bool(c.get("drop_hard_block_danmaku"), d_c.drop_hard_block_danmaku),
        drop_violating_joins=_parse_bool(c.get("drop_violating_joins"), d_c.drop_violating_joins),
        extra_rules_zh=_str_tuple(c.get("extra_rules_zh")),
        extra_rules_en=_str_tuple(c.get("extra_rules_en")),
        deflection_style_zh=str(c.get("deflection_style_zh") or d_c.deflection_style_zh),
        deflection_style_en=str(c.get("deflection_style_en") or d_c.deflection_style_en),
        egress_safe_fallback_zh=str(c.get("egress_safe_fallback_zh") or d_c.egress_safe_fallback_zh),
        egress_safe_fallback_en=str(c.get("egress_safe_fallback_en") or d_c.egress_safe_fallback_en),
    )
    crea = CreativeStuntPolicy(
        allow_unprompted_props=_parse_bool(cr.get("allow_unprompted_props"), d_cr.allow_unprompted_props),
        allow_viewer_props=_parse_bool(cr.get("allow_viewer_props"), d_cr.allow_viewer_props),
        allow_viewer_vfx=_parse_bool(cr.get("allow_viewer_vfx"), d_cr.allow_viewer_vfx),
        allow_wardrobe_gags=_parse_bool(cr.get("allow_wardrobe_gags"), d_cr.allow_wardrobe_gags),
        allow_dynamic_sfx=_parse_bool(cr.get("allow_dynamic_sfx"), d_cr.allow_dynamic_sfx),
        yes_and_on_safe_stunts=_parse_bool(cr.get("yes_and_on_safe_stunts"), d_cr.yes_and_on_safe_stunts),
        banned_visual_concepts=(
            _str_tuple(cr.get("banned_visual_concepts"))
            if "banned_visual_concepts" in cr
            else d_cr.banned_visual_concepts
        ),
        redirect_visual_concepts=_redirect_tuple(cr.get("redirect_visual_concepts")),
    )
    mot = MotionBoundsPolicy(
        idle_torso_centered=_parse_bool(m.get("idle_torso_centered"), d_m.idle_torso_centered),
        idle_max_head_turn_deg=max(10, min(65, int(m.get("idle_max_head_turn_deg", d_m.idle_max_head_turn_deg)))),
        stunt_energy_level=str(m.get("stunt_energy_level") or d_m.stunt_energy_level).strip().lower(),
        allow_upper_body_stunts=_parse_bool(m.get("allow_upper_body_stunts"), d_m.allow_upper_body_stunts),
        allow_facial_extremes=_parse_bool(m.get("allow_facial_extremes"), d_m.allow_facial_extremes),
        camera_mode=str(m.get("camera_mode") or d_m.camera_mode).strip().lower(),
    )
    inter = InteractionPolicy(
        dispatch_horizon_s=max(0.5, min(8.0, float(ix.get("dispatch_horizon_s", d_ix.dispatch_horizon_s)))),
        coalesce_window_s=max(0.05, min(2.5, float(ix.get("coalesce_window_s", d_ix.coalesce_window_s)))),
        danmaku_ttl_s=max(4.0, min(60.0, float(ix.get("danmaku_ttl_s", d_ix.danmaku_ttl_s)))),
        danmaku_pool_max=max(10, min(400, int(ix.get("danmaku_pool_max", d_ix.danmaku_pool_max)))),
        user_reply_cooldown_s=max(0.0, min(120.0, float(ix.get("user_reply_cooldown_s", d_ix.user_reply_cooldown_s)))),
        danmaku_min_value_score=float(ix.get("danmaku_min_value_score", d_ix.danmaku_min_value_score)),
        vibe_react_cooldown_s=max(3.0, min(120.0, float(ix.get("vibe_react_cooldown_s", d_ix.vibe_react_cooldown_s)))),
        max_secondary_danmaku=max(0, min(3, int(ix.get("max_secondary_danmaku", d_ix.max_secondary_danmaku)))),
        gift_ttl_s=max(6.0, min(120.0, float(ix.get("gift_ttl_s", d_ix.gift_ttl_s)))),
        gift_combo_window_s=max(0.0, min(3.0, float(ix.get("gift_combo_window_s", d_ix.gift_combo_window_s)))),
        gift_high_cooldown_s=max(0.0, min(30.0, float(ix.get("gift_high_cooldown_s", d_ix.gift_high_cooldown_s)))),
        gift_small_cooldown_s=max(0.0, min(60.0, float(ix.get("gift_small_cooldown_s", d_ix.gift_small_cooldown_s)))),
        gift_high_count_threshold=max(1, min(999, int(ix.get("gift_high_count_threshold", d_ix.gift_high_count_threshold)))),
        gift_max_batch_names=max(1, min(6, int(ix.get("gift_max_batch_names", d_ix.gift_max_batch_names)))),
        welcome_ttl_s=max(3.0, min(60.0, float(ix.get("welcome_ttl_s", d_ix.welcome_ttl_s)))),
        welcome_cooldown_s=max(0.0, min(180.0, float(ix.get("welcome_cooldown_s", d_ix.welcome_cooldown_s)))),
        welcome_vip_cooldown_s=max(0.0, min(120.0, float(ix.get("welcome_vip_cooldown_s", d_ix.welcome_vip_cooldown_s)))),
        welcome_max_batch_names=max(1, min(5, int(ix.get("welcome_max_batch_names", d_ix.welcome_max_batch_names)))),
        welcome_allow_piggyback=_parse_bool(ix.get("welcome_allow_piggyback"), d_ix.welcome_allow_piggyback),
        idle_talk_enabled=_parse_bool(ix.get("idle_talk_enabled"), d_ix.idle_talk_enabled),
        idle_talk_min_silence_s=max(6.0, min(180.0, float(ix.get("idle_talk_min_silence_s", d_ix.idle_talk_min_silence_s)))),
        idle_talk_max_silence_s=max(8.0, min(240.0, float(ix.get("idle_talk_max_silence_s", d_ix.idle_talk_max_silence_s)))),
        idle_talk_backoff_factor=max(1.0, min(2.5, float(ix.get("idle_talk_backoff_factor", d_ix.idle_talk_backoff_factor)))),
        idle_talk_max_interval_s=max(15.0, min(300.0, float(ix.get("idle_talk_max_interval_s", d_ix.idle_talk_max_interval_s)))),
        idle_talk_max_windows=max(1, min(5, int(ix.get("idle_talk_max_windows", d_ix.idle_talk_max_windows)))),
    )
    return GovernancePolicy(
        preset_id=str(raw.get("preset_id") or DEFAULT_GOVERNANCE_PRESET),
        description=str(raw.get("description") or ""),
        compliance=comp,
        creative=crea,
        motion=mot,
        interaction=inter,
    )


def list_governance_presets() -> list[str]:
    if not GOVERNANCE_DIR.is_dir():
        return []
    return sorted(p.stem for p in GOVERNANCE_DIR.glob("*.yaml") if p.is_file())


def list_governance_presets_metadata() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not GOVERNANCE_DIR.is_dir():
        return out
    for p in sorted(GOVERNANCE_DIR.glob("*.yaml")):
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            out.append({"preset_id": str(raw.get("preset_id") or p.stem), "description": str(raw.get("description") or "")})
        except Exception:
            out.append({"preset_id": p.stem, "description": ""})
    return out


def load_governance_policy(
    preset_or_path: str | Path | GovernancePolicy | None = None,
    *,
    host_override: dict[str, Any] | None = None,
    runtime_patch: dict[str, Any] | None = None,
) -> GovernancePolicy:
    if isinstance(preset_or_path, GovernancePolicy):
        pol = preset_or_path
    else:
        key = str(preset_or_path or os.environ.get("H3_GOVERNANCE_PRESET") or DEFAULT_GOVERNANCE_PRESET).strip()
        cand = Path(key)
        if cand.is_file():
            path = cand
        else:
            path = GOVERNANCE_DIR / (key if key.endswith(".yaml") else f"{key}.yaml")
        if path.is_file():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if not raw.get("preset_id"):
                raw["preset_id"] = path.stem
            pol = governance_from_dict(raw)
        else:
            pol = GovernancePolicy(preset_id=key or DEFAULT_GOVERNANCE_PRESET)

    if host_override:
        pol = pol.merge_patch(host_override)
    if runtime_patch:
        pol = pol.merge_patch(runtime_patch)
    return pol
