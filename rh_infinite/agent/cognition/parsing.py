"""JSON/KV parsing, truncation salvage, and beat normalization helpers (`parsing.py`)."""

from __future__ import annotations

import json
import re
from typing import Any

from ..schema.window import FRAMING_LABELS

_STATE_KEY_RE = re.compile(
    r"\b(framing|orientation|outfit|prop|wearables|lighting|hold)\s*=\s*([^,;|]+?)"
    r"(?=\s+(?:framing|orientation|outfit|prop|wearables|lighting|hold)\s*=|[,;|]|$)",
    re.I,
)

_S4_KEYS = frozenset({
    "MODE", "SAY", "STYLE", "ENV_RET", "SHOT", "ACT", "CAM",
    "SFX", "SOUNDSCAPE", "BGM", "MUSIC", "STATE", "POSE", "NEXT",
    "BEAT1", "BEAT2", "BEAT3", "BEAT4", "BEAT5",
})


def _parse_storyboard_beat(val: str) -> dict[str, str]:
    """Parse one `BEATk: SAY=... | FRAMING=... | SHOT=...` line into `{say, framing, shot}`."""
    s = (val or "").strip()
    if not s:
        return {"say": "", "framing": "", "shot": ""}
    m_shot = re.search(r"\bSHOT\s*[:=]\s*(.+)$", s, re.I)
    shot = m_shot.group(1).strip() if m_shot else ""
    head = s[: m_shot.start()].strip() if m_shot else s
    m_say = re.search(r"\bSAY\s*[:=]\s*([^|]+)", head, re.I)
    m_fr = re.search(r"\bFRAMING\s*[:=]\s*([a-z_]+)", head, re.I)
    say_raw = m_say.group(1).strip().strip('"').strip("'") if m_say else ""
    if say_raw.lower() in ("none", "n/a", "no", "null", "silent", "无", "无台词", "-"):
        say_raw = ""
    fr_raw = m_fr.group(1).strip().lower() if m_fr else ""
    return {"say": say_raw, "framing": fr_raw, "shot": shot}


def _salvage_truncated_json(s: str) -> dict[str, Any] | None:
    """Best-effort salvage when LLM JSON hits max_tokens mid-beat (prevents empty_say_fallback!)."""
    if not s or "{" not in s:
        return None
    dec = json.JSONDecoder()
    out: dict[str, Any] = {}
    for k in ("mode", "style_en", "env_ret_en", "sfx_en", "bgm_en"):
        m = re.search(rf'"{k}"\s*:\s*', s)
        if m:
            try:
                val, _ = dec.raw_decode(s, m.end())
                if isinstance(val, str):
                    out[k] = val
            except Exception:
                pass
    m_st = re.search(r'"state"\s*:\s*\{', s)
    if m_st:
        try:
            st_val, _ = dec.raw_decode(s, m_st.end() - 1)
            if isinstance(st_val, dict):
                out["state"] = st_val
        except Exception:
            pass
    m_b = re.search(r'"beats"\s*:\s*\[', s)
    if m_b:
        beats: list[dict[str, Any]] = []
        pos = m_b.end()
        n = len(s)
        while pos < n:
            while pos < n and s[pos] in " \t\r\n,":
                pos += 1
            if pos >= n or s[pos] != "{":
                break
            try:
                b_obj, end_pos = dec.raw_decode(s, pos)
                if isinstance(b_obj, dict):
                    beats.append(b_obj)
                pos = end_pos
            except Exception:
                break
        if beats:
            out["beats"] = beats
    m_id = re.search(r'"idle"\s*:\s*\[', s)
    if m_id and "beats" not in out:
        idles: list[str] = []
        pos = m_id.end()
        n = len(s)
        while pos < n:
            while pos < n and s[pos] in " \t\r\n,":
                pos += 1
            if pos >= n or s[pos] != '"':
                break
            try:
                val, end_pos = dec.raw_decode(s, pos)
                if isinstance(val, str) and val.strip():
                    idles.append(val.strip())
                pos = end_pos
            except Exception:
                break
        if idles:
            out["idle"] = idles
    return out if ("beats" in out or "idle" in out) else None


def _extract_json_object(raw: str | None) -> dict[str, Any] | None:
    """Extract the outermost JSON object from LLM output (tolerates markdown fences, trailing commas & truncation)."""
    if not raw:
        return None
    s = raw.strip()
    if "{" not in s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```\s*$", "", s)
    lo = s.find("{")
    hi = s.rfind("}")
    if lo >= 0 and hi > lo:
        cand = s[lo : hi + 1]
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return _salvage_truncated_json(s[lo:] if lo >= 0 else s)


def _clean_opt_str(val: Any) -> str:
    s = str(val or "").strip()
    return "" if s.lower() in ("none", "n/a", "null", "no", "empty", "clear", "off", "default", "original", "baseline", "fx", "-") else s


def _truncate_at_word(text: str, max_chars: int) -> str:
    """Truncate English state descriptors cleanly on word boundaries (never `matching cro` or `tail-sha`!)."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    sp = cut.rfind(" ")
    if sp >= max(4, max_chars // 3):
        cut = cut[:sp]
    return cut.rstrip(" ,;-")


_SUBBEAT_CAM_TRANS_RE = re.compile(
    r"(?:The\s+)?camera\s+(?:smoothly\s+|slowly\s+|gently\s+|steadily\s+)*(?:pulls?\s+(?:out|back)|pushes?\s+(?:in|back|closer)|widens?|tightens?|zooms?\s+(?:in|out))[^.<]*\.\s*",
    re.I,
)


_SUBBEAT_CONT_ACTIONS: tuple[str, ...] = (
    "gives a small relaxed nod with steady eye contact",
    "holds a warm attentive half-smile as shoulders ease naturally",
    "glances briefly to the side and returns softly to the lens",
    "breathes lightly with an engaged, conversational expression",
)


def _steady_subbeat_shot(shot_clean: str, framing: str, *, sub_idx: int = 1) -> str:
    """Convert a Beat-0 shot into a steady, non-repetitive continuation shot for sub-beats 1..k."""
    if not shot_clean:
        return ""
    s = re.sub(r"^\[Shot\s*\d+\]\s*", "", shot_clean.strip(), flags=re.I).strip()
    stripped = _SUBBEAT_CAM_TRANS_RE.sub("", s, count=1).strip()
    fr_lbl = FRAMING_LABELS.get(framing, "half-body shot").lower()
    fr_shot = fr_lbl if fr_lbl.endswith("shot") else f"{fr_lbl} shot"
    has_speech = ("<SPEAK>" in stripped) or ("<d>" in stripped)
    if has_speech and sub_idx >= 1:
        cont_act = _SUBBEAT_CONT_ACTIONS[(sub_idx - 1) % len(_SUBBEAT_CONT_ACTIONS)]
        return (
            f"[Shot 1] The camera remains stationary in a steady {fr_shot}. "
            f"<Subject 1> (S1) {cont_act}, using the voice referenced from <Audio 1>, says: <SPEAK>"
        )
    if stripped != s and stripped:
        return f"[Shot 1] The camera remains stationary in a steady {fr_shot}. {stripped}"
    return shot_clean


def _is_noop_lighting_fx(val: str) -> bool:
    """True when an LLM lighting/env note merely restates the default studio (should NEVER pollute `lighting_fx`!)."""
    lo = (val or "").strip().lower()
    if not lo:
        return True
    noop_phrases = (
        "same dark",
        "same studio",
        "same lighting",
        "same cool",
        "dark studio",
        "dark minimalist studio",
        "minimal dark studio",
        "cool light",
        "cool neutral key",
        "cool key light",
        "no colored gel",
        "neutral key light",
        "default look",
        "default lighting",
        "baseline lighting",
        "original studio",
        "original lighting",
        "framing widened",
        "framing pulled",
        "framing stays",
        "camera pull",
        "full-body",
        "half-body",
        "unchanged",
        "kept consistent",
        "preserved",
    )
    return any(p in lo for p in noop_phrases)


def _is_ref2_placeholder_outfit(val: str) -> bool:
    """True when LLM echoed `<Subject 3>`/`<Picture 2>` into `state.outfit` while Ref2 outfit already owns it."""
    lo = (val or "").strip().lower()
    return bool(lo) and any(k in lo for k in ("<subject 3>", "<picture 2>", "picture 2", "subject 3", "exact outfit"))


def _parse_kv_block(raw: str | None) -> dict[str, str]:
    """Parse multi-line `KEY: value` plain-text protocol cleanly (tolerating full-width colons & continuations)."""
    out: dict[str, str] = {}
    if not raw:
        return out
    cur_k = ""
    for ln in raw.replace("\r\n", "\n").splitlines():
        s = ln.strip()
        if not s:
            continue
        m = re.match(r"^([A-Z0-9_]+)\s*[:：]\s*(.*)$", s)
        if m and m.group(1).upper() in _S4_KEYS:
            cur_k = m.group(1).upper()
            out[cur_k] = m.group(2).strip()
        elif cur_k:
            out[cur_k] = (out[cur_k] + " " + s).strip()
    return out


