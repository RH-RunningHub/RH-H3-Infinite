"""Dual-track firewall (`rh_infinite/agent/compiler/firewall.py`).

CRITICAL FIRST-PRINCIPLES SEPARATION:
  - Track A (`sanitize_visual_intent`, ENGLISH visual prompt sent to MiniMax-H3):
      STRICTLY strips phones, screens, chat overlays, livestream UI, virtual gift boxes, tripods,
      foreground props (cups/woks/vendors), mouth-covering hands, and extreme close-up head turns
      so the rendered video stays 100% pure cinema-grade photography with ZERO UI artifacts!
  - Track B (`sanitize_spoken_zh`, CHINESE dialogue inside `<d>[Chinese] ...</d>`):
      PRESERVES 100% genuine livestream host phrasing (viewer nicknames, 直播间, 弹幕, 礼物, 公屏)!
      Strips ONLY accidental internal engineering tokens (`cutoff`, `4.25s`, `token`).
"""

from __future__ import annotations

import re

from ..schema.host import MotionEnvelope

# English visual-prompt UI/camera/engineering scrubber (Track A ONLY!)
VISUAL_UI_LEAKAGE: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(live\s*stream(ing|er)?|broadcast(ing)?|vlog(ging)?)\b", re.I), "candid moment"),
    (re.compile(r"\b(smart\s*phone|cell\s*phone|mobile\s*phone|phone\s*screen|phone|screen|tripod|ring\s*light)\b", re.I), "forward"),
    (re.compile(r"\b(scrolling\s+)?(viewer\s+|live\s+)?(chat|comments?|danmaku|messages?|audience|viewers?|overlay|subtitles?)\b", re.I), "forward warmly"),
    (re.compile(r"\b(virtual\s+)?(gift\s*box|gifts?)\b", re.I), "warm appreciation"),
    (re.compile(r"\b(camera\s*lens|into\s+(the\s+)?camera|at\s+(the\s+)?camera|to\s+(the\s+)?lens|to\s+(the\s+)?camera)\b", re.I), "forward warmly"),
    (re.compile(r"\b(slowly|gently\s+swaying|softly\s+drifting|delicately|in\s+slow\s+motion)\b", re.I), "naturally"),
    (re.compile(r"\b(4\.25s|window|clip|segment|frame|1x\s+speed|real-?time\s+speed)\b", re.I), ""),
]

# Foreground prop, mouth-occlusion, and extreme close-up pose-jump blockers (Track A ONLY!)
VISUAL_INTRUDER_RE = re.compile(
    r"\b(vendor|chef|boss|man\s+beside|wok|iron\s+pan|frying\s+pan|table|chair|menu|sit\s+down|sits?\s+down|seated|"
    r"cup|mug|glass|straw|bottle|drink(ing)?|sips?|sipping|tapping\s+the|skewer|plate|bowl|box|bag|phone|"
    r"imaginary|covers?\s+(her\s+)?mouth|hand\s+over\s+(her\s+)?mouth|clapping|claps?\s+(her\s+)?hands?|"
    r"looks?\s+(way\s+)?down|looking\s+down|gazes?\s+down|glances?\s+(down|sideways|away)|looks?\s+up\s+at|"
    r"tilts?\s+head\s+back|turns?\s+(her\s+head\s+)?away|scans?\s+around|shaking\s+(her\s+)?head|shakes?\s+(her\s+)?head|"
    r"mimicking|gesturing|touching|brushing|straps?|pulling\s+up|adjusts?\s+(her\s+)?(top|strap|sleeve|clothes)|"
    r"bursts?\s+into|mock\s+(horror|shock)|"
    r"leans?\s+against\s+a\s+pillar|crosses?\s+her\s+arms|hands?\s+on\s+her\s+hips?)\b",
    re.I,
)

# Spoken track ONLY strips accidental engineering artifacts — NEVER censors genuine host terms!
SPOKEN_ENG_STRIP_RE = re.compile(r"(<cutoff>|</?d>|\[Chinese\]|\[English\]|4\.25秒|token|提示词)", re.I)


def sanitize_visual_intent(
    expr: str,
    *,
    envelope: MotionEnvelope | None = None,
    is_silent: bool = False,
) -> str:
    """Clean an English micro-expression for H3 visual rendering (zero UI/prop/pose-jump risk)."""
    s = (expr or "").strip().replace('"', "'")
    if re.search(r"[\u4e00-\u9fff]", s):
        s = ""
    for pat, repl in VISUAL_UI_LEAKAGE:
        s = pat.sub(repl, s)
    if VISUAL_INTRUDER_RE.search(s):
        s = ""
    if envelope is not None:
        if not envelope.allow_hand_near_face and re.search(r"\b(hand|fingers|touches?\s+(her\s+)?face|temple|cheek|mouth)\b", s, re.I):
            s = ""
        for pat_s in envelope.forbidden_patterns:
            if pat_s and re.search(pat_s, s, re.I):
                s = ""
    s = re.sub(r"\s{2,}", " ", s).strip(" .,;")
    words = s.split()
    if len(words) > 15:
        s = " ".join(words[:15])
    s = re.sub(r"^(<Subject\s*1>|she)\s+", "", s, flags=re.I).strip()
    if is_silent and not s:
        s = "relaxes with her lips gently closed in a warm natural smile"
    return s


def sanitize_spoken_zh(text: str, *, language: str = "zh") -> str:
    """Keep 100% genuine livestream host speech (ZH or EN) while normalizing H3-hostile decorative punctuation."""
    s = SPOKEN_ENG_STRIP_RE.sub("", (text or "").strip())
    if language == "en":
        s = s.replace("’", "'").replace("‘", "'").replace("“", "").replace("”", "").replace('"', "")
        s = re.sub(r"[～~]+", "", s)
        return re.sub(r"\s{2,}", " ", s).strip()
    # Official H3 rule: no decorative tildes `～`/`~` or stray quote wrappers inside `<d>`
    s = re.sub(r"[～~]+(?=$|[。！？!?])", "", s)
    s = re.sub(r"[～~]+", "，", s)
    s = s.replace("‘", "").replace("’", "").replace("“", "").replace("”", "")
    return re.sub(r"\s{2,}", " ", s).strip()
