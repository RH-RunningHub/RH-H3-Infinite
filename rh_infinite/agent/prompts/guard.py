"""Unified Ingress + 1-Shot Fail-Closed Egress Guard & Visual Normalizer (`rh_infinite/agent/prompts/guard.py`).

Consolidates the old scattered `compiler/firewall.py`, `cognition/critique.py`, and duplicated
ingress compliance loops into ONE single-pass, bug-free firewall:
  - Fixes `VoiceInputEvent.transcript` & `GiftEvent.gift_name` ingress compliance bypasses.
  - Fixes `VISUAL_UI_LEAKAGE`: NEVER strips physical `"window"` / `"clip"`, NEVER corrupts `"phone chime"` SFX.
  - Fixes `_MAGIC_TELEPORT_SUBS`: uses `"briskly raises from below the lower frame edge"` (NEVER injects banned `"smoothly"`!).
  - Fixes `allow_hand_near_face=False`: blocks ONLY face/mouth touching, NOT `"waves her hand"`.
  - Fixes `SPOKEN_ENG_STRIP_RE`: uses word-bounded `\\btoken\\b` + covers `2.125`/`2.833`/`大模型`/`渲染窗口`.
  - Enforces BOTH ZH & EN phantom idle-reply guards, English-host CJK leak guard, and `camera_mode == "static_only"`.
"""

from __future__ import annotations

import re

from ..perception.nlu import CJK_RE
from ..schema.events import PerceivedBundle, default_viewer_label
from ..schema.governance import GovernancePolicy
from ..schema.host import MotionEnvelope

# -- Track A: English Visual Action Sanitizer (Context-Aware, Zero Grammar Breakage) --

_VISUAL_UI_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(live\s*stream(ing|er)?|broadcast(ing)?|vlog(ging)?)\b", re.I), "candid moment"),
    (
        re.compile(
            r"\b(?:at|toward|towards|to)\s+(?:the\s+)?(?:viewer|audience)'?s?\s+(?:name|comment|message)s?\s+"
            r"(?:on|in)\s+(?:the\s+)?(?:phone|screen)\b",
            re.I,
        ),
        "directly into the lens",
    ),
    (re.compile(r"\b(?:her|his|their)\s+(?:smart\s*phone|cell\s*phone|mobile\s*phone|phone\s*screen|phone|screen)\b", re.I), "the lens"),
    (re.compile(r"\b(?:the\s+)?(?:smart\s*phone|cell\s*phone|mobile\s*phone|phone\s*screen|phone|screen|tripod|ring\s*light)\b", re.I), "the lens"),
    (re.compile(r"\b(?:at|to|toward|towards)\s+(?:the\s+)?(?:scrolling\s+)?(?:viewer\s+|live\s+)?(?:chat|comments?|danmaku|messages?|audience|viewers?)\b", re.I), "toward the lens"),
    (re.compile(r"\b(?:the\s+)?(?:scrolling\s+)?(?:viewer\s+|live\s+)?(?:chat|comments?|danmaku|messages?|audience|viewers?|overlay|subtitles?)\b", re.I), "forward"),
    (re.compile(r"\b(?:a\s+|the\s+)?(?:virtual\s+)?(?:gift\s*box|gifts?)\b", re.I), "the kind gesture"),
    (re.compile(r"\boff-?frame\b", re.I), "from below the lower frame edge"),
    # Strip ONLY engineering duration/clip phrases — NEVER physical nouns "window" or "hair clip"!
    (re.compile(r"\b(?:4\.25s|2\.833s|2\.125s|video\s+window|video\s+clip|render\s+window|1x\s+real-?time\s+speed|1x\s+speed|1x\s+pace)\b", re.I), ""),
)

# Direct-author Official H3 `[Shot 1]` sanitizer (keeps official camera prose like `The camera pushes in at slow speed`!)
_DIRECT_SHOT_UI_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(live\s*stream(ing|er)?|broadcast(ing)?|vlog(ging)?)\b", re.I), "candid moment"),
    (re.compile(r"\b(?:at|to|toward|towards)\s+(?:the\s+)?(?:scrolling\s+)?(?:viewer\s+|live\s+)?(?:chat|comments?|danmaku|messages?|audience|viewers?)\b", re.I), "toward the lens"),
    (re.compile(r"\b(?:the\s+)?(?:scrolling\s+)?(?:viewer\s+|live\s+)?(?:danmaku|chat\s+box|overlay|subtitles?|phone\s*screen|ring\s*light|tripod)\b", re.I), "the lens"),
    (re.compile(r"\boff-?frame\b", re.I), "off to the side"),
    (re.compile(r"\b(?:4\.25s|2\.833s|2\.125s|video\s+window|render\s+window)\b", re.I), ""),
)

_MAGIC_TELEPORT_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:conjures?|summons?|materializes?)\s+(?:up\s+)?", re.I), "briskly lifts "),
    (re.compile(r"\b(?:dissolves?|vanishes?|disappears?)\s+(?:into\s+(?:thin|calm)\s+air|away)\b", re.I), "lowers out of view"),
)

_DUP_SPATIAL_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:the|a|her|his)\s+(ahead|forward)\b", re.I), r"\1"),
    (re.compile(r"\b(?:past|beyond)\s+ahead\s+straight\s+ahead\b", re.I), "off to the side"),
    (re.compile(r"\bahead\s+straight\s+ahead\b", re.I), "straight ahead"),
    (re.compile(r"\b(straight\s+ahead)\s+(?:ahead|forward)\b", re.I), r"\1"),
    (re.compile(r"\b(ahead|forward|naturally)\s+\1\b", re.I), r"\1"),
    (re.compile(r"\b(forward)\s+ahead\b", re.I), "forward"),
    (re.compile(r"\b(ahead)\s+forward\b", re.I), "ahead"),
    (re.compile(r"\s+([.,;:])"), r"\1"),
)

_CAMERA_UI_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(live\s*stream(ing|er)?|broadcast(ing)?|vlog(ging)?|danmaku|chat|viewer|audience)\b", re.I), ""),
)

_SFX_UI_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(live\s*stream(ing|er)?|broadcast|danmaku|overlay|subtitles?)\b", re.I), ""),
)

# Normalize revealing slip/spaghetti-strap cuts to an elegant draped off-shoulder neckline matching <Picture 1>'s
# silhouette (preserves Douyin compliance AND avoids structural pixel divergence from <Picture 1>!).
_MODEST_GARMENT_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bspaghetti[-\s]*strap(?:ped|s)?\b", re.I), "draped off-shoulder"),
    (re.compile(r"\bslip\s+dress\b", re.I), "draped off-shoulder evening dress"),
    (re.compile(r"\bslip[-\s]*style\s+dress\b", re.I), "draped off-shoulder evening dress"),
)


def normalize_safe_outfit_en(text: str) -> str:
    """Normalize revealing garment phrasing to elegant draped evening cuts before compliance checks."""
    s = (text or "").strip()
    if not s:
        return ""
    for pat, repl in _MODEST_GARMENT_SUBS:
        s = pat.sub(repl, s)
    return re.sub(r"\s{2,}", " ", s).strip()

_SPEECH_MOUTH_OCCLUSION_RE = re.compile(
    r"\b(?:covers?|hides?)\s+(?:her|his|their)\s+mouth\b|\bhand\s+over\s+(?:her|his|their)\s+mouth\b",
    re.I,
)

_HAND_NEAR_FACE_RE = re.compile(
    r"\b(?:touches?|brushes?|rubs?|taps?|rests?\s+(?:her|his|their)\s+(?:hand|fingers|chin)\s+(?:on|against)|"
    r"covers?)\s+(?:her|his|their)?\s*(?:face|cheek|mouth|lips|temple|jaw|chin)\b",
    re.I,
)

# Out-of-frame furniture / lower-body anatomy / unprompted props that trigger MiniMax-H3 hard shot cuts on tight bust portraits
# (applied automatically ONLY when the host environment has no desk/table/chair).
_BUST_OUT_OF_FRAME_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r",?\s*\b(?:resting|propping|leaning)\s+(?:her|his|their)?\s*elbows?\s+(?:on|against)\s+(?:the\s+)?(?:desk|table|counter)(?:\s+edge)?\b", re.I), ""),
    (re.compile(r",?\s*\b(?:her|his|their)?\s*(?:finger|fingers|fingertips?|hand|hands|palms?)\s+(?:tapping|taps?|resting|rests?|drumming|drums?|lightly\s+tapping|lightly\s+resting)\s+(?:once|twice|lightly|softly|gently)?\s*(?:on|against)\s+(?:the\s+)?(?:desk|table|counter|armrest|thigh|knee)(?:\s+edge)?\b", re.I), ""),
    (re.compile(r",?\s*\b(?:taps?|tapping|drums?|drumming|rests?|resting|places?|lays?)\s+(?:her|his|their|a|one)?\s*(?:finger|fingers|fingertips?|hand|hands|palms?)?\s*(?:once|twice|lightly|softly|gently)?\s*(?:on|against)\s+(?:the\s+)?(?:desk|table|counter|armrest|thigh|knee)(?:\s+edge)?\b", re.I), ""),
    # Unprompted cup/mug/coffee/table hallucination in empty baseline studio (`lifts her iced americano cup off the table`, `sets the cup down`)
    (re.compile(r"\b(?:lifts?|raises?|picks?\s+up|holds?|sips?\s+from|sets?|puts?\s+down)\s+(?:her|his|their|the|a|an)\s+(?:[a-z-]+\s+){0,3}(?:cup|mug|coffee|americano|latte|glass|drink|bottle)(?:\s+(?:slightly|lightly|gently|back|down|up))?(?:\s+(?:off|from|on|onto)\s+(?:the\s+)?(?:table|desk|counter))?(?:\s+down)?\b", re.I), "shifts poise slightly"),
    (re.compile(r"\b(?:crosses?|crossing|folds?|folding)\s+(?:her|his|their)?\s*arms?(?:\s+(?:loosely|lightly|casually))?(?:\s+(?:across|over)\s+(?:her|his|their)?\s*chest)?\b", re.I), "shifts shoulders slightly"),
    (re.compile(r"\b(?:stretches?|stretching)\s+(?:her|his|their)?\s*arms?\s+(?:overhead|upward|wide)\b", re.I), "rolls shoulders lightly"),
    (re.compile(r"\b(?:props?|propping|rests?|resting|settles?|settling)\s+(?:her|his|their)?\s*chin\s+(?:low\s+|lightly\s+|gently\s+|casually\s+)?(?:on|in|into)\s+(?:the\s+heel\s+of\s+|the\s+palm\s+of\s+)?(?:her|his|their|one|a)?\s*(?:hand|palm|knuckles|fist)\b", re.I), "tilts chin slightly"),
    (re.compile(r",?\s*\bchin\s+resting\s+(?:low\s+|lightly\s+|gently\s+|casually\s+)?(?:on|in)\s+(?:the\s+heel\s+of\s+)?(?:her|his|their|one|a)?\s*(?:hand|palm|knuckles|fist)\b", re.I), ""),
    (re.compile(r"\b(?:rests?|shifts?|leans?)\s+(?:her|his|their)\s+weight\s+(?:lazily\s+|casually\s+|lightly\s+)?onto\s+(?:one|her|his)\s+hip\b", re.I), "shifts shoulders comfortably"),
    (re.compile(r"\b(?:taps?|checks?|glances?\s+at)\s+(?:her|his|their)?\s*wrist(?:\s+twice|\s+once)?\b", re.I), "glances down briefly"),
    (re.compile(r",?\s*\b(?:settles?|leans?)\s+(?:back\s+)?into\s+(?:the|her|his)?\s*chair\b", re.I), "settles comfortably"),
)

_SILENT_PARTED_LIPS_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:breathes?|exhales?|sighs?)\s+(?:out\s+)?through\s+(?:slightly\s+)?parted\s+lips\b", re.I), "exhales softly with lips closed"),
    (re.compile(r"\b(?:her|his|their)\s+lips\s+part(?:ing|s)?\b[^,.;]*", re.I), "keeping lips softly closed"),
    (re.compile(r"\bparts?\s+(?:her|his|their)\s+lips\b[^,.;]*", re.I), "keeps lips softly closed"),
)

_DANGLING_NOUN_COMMA_RE = re.compile(r",\s*(?:her|his|their)?\s*(?:fingers?|fingertips?|hands?|elbows?)\s*,", re.I)

_SILENT_SPEECH_LEAK_RE = re.compile(
    r"\b(speaks?|speaking|talks?|talking|says?|saying|whispers?|whispering|sings?|singing|hums?|humming|"
    r"chats?|chatting|calls?\s+out|laughs?\s+audibly|laughs?\s+out\s+loud|chuckles?\s+audibly|"
    r"sighs?\s+audibly|exhales?\s+audibly)\b",
    re.I,
)

# -- Track B: Spoken Dialogue Egress Guards ----------------------------------

SPOKEN_ENG_LEAK_RE = re.compile(
    r"(<cutoff>|</?d>|\[Chinese\]|\[English\]|4\.25\s*秒|2\.833\s*秒|2\.125\s*秒|\btoken\b|提示词|大模型|渲染窗口|帧率|prompt_state)",
    re.I,
)

# 4th-wall production-crew leakage cleaner (NEVER blocks movie discussions like "王家卫导演"!)
_FOURTH_WALL_CLAUSE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:刚(?:才)?|这会儿)?(?:导播|场控|后台|系统)(?:刚(?:刚)?)?(?:点(?:单|了|的)|切(?:了|入|过来)?|给(?:我)?(?:换|递|切)?|安排(?:了|的)?|触发(?:了)?)?[，,、：: ]*", re.I), ""),
    (re.compile(r"(?:导演)(?:刚(?:刚)?|点(?:单|了|的)|切(?:了|入)|让(?:我)?|给(?:我)?(?:换|递|切)|安排(?:了|的)|催)[，,、：: ]*", re.I), ""),
    (re.compile(r"(?:参考图\s*[12]?|图\s*2\s*里的?)", re.I), "这个"),
    (re.compile(r"(?:导播|场控)", re.I), ""),
    (re.compile(r"\b(?:the\s+)?(?:director|producer|backstage\s+crew)\s+(?:just\s+)?(?:triggered|switched|handed\s+me|picked|put\s+up|sent)\b[,\s]*", re.I), ""),
    (re.compile(r"\b(?:reference\s+image\s*[12]?|picture\s*2)\b", re.I), "this look"),
)

PHANTOM_IDLE_ZH_RE = re.compile(
    r"(谢谢你(?:说|问|夸|的回复)|刚(?:才)?(?:那位|有朋友|有人)(?:说|问|夸|发)|看到你说|你刚问)",
    re.I,
)

PHANTOM_IDLE_EN_RE = re.compile(
    r"\b(thanks\s+for\s+(?:asking|saying|replying)|as\s+you\s+just\s+(?:said|asked)|saw\s+your\s+comment)\b",
    re.I,
)

_DANGLING_TAIL_WORDS = frozenset({
    "a", "an", "the", "with", "to", "in", "on", "of", "for", "at", "by", "from", "into",
    "toward", "towards", "and", "or", "but", "as", "while", "then", "her", "his", "their",
    "very", "quite", "slightly", "lightly", "softly", "warm", "subtle", "small", "gentle",
})

_CLAUSE_SUBJECT_OPENERS = frozenset({
    "her", "his", "their", "both", "one", "right", "left", "a", "an", "the",
    "eyes", "brows", "eyebrows", "lips", "shoulders", "fingers", "fingertips",
    "chin", "head", "gaze", "smile", "smirk", "hand", "hands",
})

_NON_PARTICIPLE_ING_VERBS = frozenset({
    "bring", "cling", "fling", "sling", "spring", "sting", "string", "swing", "wring",
})


def _truncate_clean_words(text: str, max_words: int) -> str:
    words = text.split()
    cap = max(12, int(max_words))
    if len(words) <= cap:
        return text.strip(" ,;")
    win = words[:cap]
    for idx in range(len(win) - 1, 5, -1):
        if win[idx].endswith((".", "!", "?")):
            return " ".join(win[: idx + 1]).strip(" ,;")
    for idx in range(len(win) - 1, 5, -1):
        if win[idx].endswith((",", ";")):
            return " ".join(win[: idx + 1]).rstrip(" .,;")
    while len(win) > 6 and win[-1].rstrip(".,;:").lower() in _DANGLING_TAIL_WORDS:
        win.pop()
    return " ".join(win).rstrip(" .,;")


def _lowercase_lead(s: str) -> str:
    if not s:
        return s
    first = s.split(None, 1)[0]
    if (len(first) >= 2 and first.isupper()) or first == "I":
        return s
    return s[0].lower() + s[1:]


def is_independent_subject_clause(action_en: str) -> bool:
    if not action_en:
        return False
    first = re.sub(r"[^a-zA-Z]", "", action_en.split(None, 1)[0]).lower()
    return first in _CLAUSE_SUBJECT_OPENERS


def compose_subject_clause(subj_lo: str, action_en: str) -> str:
    """Grammatically compose `<subj> + <predicate>` (eliminates `she shifting`, `she Sighs`, `she her hand`)."""
    act = (action_en or "").strip().rstrip(".")
    if not act:
        return ""
    act = re.sub(r"^(?:<Subject\s*1>|she|he)\s+", "", act, flags=re.I).strip()
    if not act:
        return ""
    act = _lowercase_lead(act)
    if is_independent_subject_clause(act):
        return act
    first = re.sub(r"[^a-zA-Z]", "", act.split(None, 1)[0]).lower()
    if len(first) > 4 and first.endswith("ing") and first not in _NON_PARTICIPLE_ING_VERBS:
        return f"{subj_lo} is {act}"
    return f"{subj_lo} {act}"


def sanitize_visual_intent(
    expr: str,
    *,
    envelope: MotionEnvelope | None = None,
    is_silent: bool = False,
    max_words: int = 44,
    bust_portrait_guard: bool = False,
) -> str:
    """Clean an English physical action for video generation (returns `""` if rejected — NO magic sentinel!)."""
    s = (expr or "").strip().replace('"', "'")
    if not s or CJK_RE.search(s):
        return ""
    for pat, repl in _VISUAL_UI_SUBS:
        s = pat.sub(repl, s)
    for pat, repl in _MAGIC_TELEPORT_SUBS:
        s = pat.sub(repl, s)
    if bust_portrait_guard:
        for pat, repl in _BUST_OUT_OF_FRAME_SUBS:
            s = pat.sub(repl, s)
    for pat, repl in _DUP_SPATIAL_SUBS:
        s = pat.sub(repl, s)
    if (not is_silent) and _SPEECH_MOUTH_OCCLUSION_RE.search(s):
        s = _SPEECH_MOUTH_OCCLUSION_RE.sub("", s)
    if is_silent and _SILENT_SPEECH_LEAK_RE.search(s):
        return ""
    if envelope is not None:
        if (not envelope.allow_hand_near_face) and _HAND_NEAR_FACE_RE.search(s):
            return ""
        for pat_s in envelope.forbidden_patterns:
            if pat_s and re.search(pat_s, s, re.I):
                return ""
    s = re.sub(r"\s{2,}", " ", s).strip(" .,;")
    s = re.sub(r"^(?:<Subject\s*1>|she|he)\s+", "", s, flags=re.I).strip()
    if not s:
        return ""
    s = _truncate_clean_words(s, max_words=max_words)
    return _lowercase_lead(s)


# Strips ANY unrequested drifting/swaying/zooming camera prose during static idle & baseline chat!
_CAMERA_DRIFT_LEAD_RE = re.compile(
    r"\b(?:the\s+)?camera\s+(?:drifts?|eases?|glides?|creeps?|moves?|pushes?|pulls?|zooms?|pans?|tilts?|trucks?|arcs?|shifts?|rolls?|sways?|settles?|rests?|holds?)"
    r"[^,.;]*?(?:(?:as|while)\s+|[.,;]\s*)",
    re.I,
)
_CAMERA_DRIFT_PHRASE_RE = re.compile(
    r"\b(?:the\s+)?camera\s+(?:drifts?|eases?|glides?|creeps?|pushes?|pulls?|zooms?|pans?|tilts?|trucks?|arcs?|shifts?|rolls?|sways?)\s+"
    r"(?:in|out|closer|back|sideways|left|right|up|down|slightly|gently|slowly|naturally|toward)[^,.;]*",
    re.I,
)


def sanitize_direct_shot_en(
    shot_en: str,
    *,
    is_silent: bool = False,
    bust_portrait_guard: bool = False,
    static_camera_lock: bool = False,
    max_words: int = 125,
) -> str:
    """Light, grammar-preserving sanitizer for S4+ Official H3 direct-authored `[Shot 1]` prose.

    Preserves official camera vocabulary during stunts while enforcing ZERO camera drift/sway
    (`static_camera_lock=True`) during calm baseline chat and living idle windows!
    """
    s = (shot_en or "").strip()
    if not s:
        return ""
    # Convert accidental raw `<d>...</d>` CJK or bare quoted CJK into `<SPEAK>` instead of discarding the shot!
    if not is_silent:
        s = re.sub(r"<d>.*?</d>", "<SPEAK>", s, flags=re.S)
    no_d = re.sub(r"<d>.*?</d>", "", s, flags=re.S)
    if CJK_RE.search(no_d):
        if is_silent:
            return ""
        # Strip stray CJK phrase (including Chinese em-dash/ellipsis) if shot still has substantial English description
        s = re.sub(r"[\u4e00-\u9fff，。！？；：、（）【】《》“”‘’—–…]+", " ", s)
        if len(re.findall(r"[a-zA-Z]{3,}", s)) < 5:
            return ""
    for pat, repl in _DIRECT_SHOT_UI_SUBS:
        s = pat.sub(repl, s)
    s = normalize_safe_outfit_en(s)
    # Normalize ALL `[Shot N]` markers so EVERY compiled window is strictly a single `[Shot 1]` (NEVER mid-window `[Shot 2]` cuts!)
    has_shot_tag = bool(re.search(r"\[Shot\s*\d+\]", s, flags=re.I))
    s = re.sub(r"\[Shot\s*\d+\]\s*", "", s, flags=re.I).strip()
    # Remove accidental stacked bracket camera tags like `[Push In]` (`base-en.txt` §4.3)
    s = re.sub(
        r"\[\s*(?:Push In|Pull Out|Zoom In|Zoom Out|Pan Left|Pan Right|Truck Left|Truck Right|"
        r"Tilt Up|Tilt Down|Arc Shot|Tracking Shot|Static Shot|Shake Slightly|Shake Strongly)\s*\]\s*",
        "",
        s,
        flags=re.I,
    )
    # Normalize bare `S1` -> `<Subject 1>` when LLM wrote shorthand (`S1 blinks` -> `<Subject 1> blinks`)
    s = re.sub(r"(?<!\()\bS1\b(?!\))", "<Subject 1>", s)
    # Scrub accidental meta-references like "continuing from BEAT1" into natural film continuity prose
    s = re.sub(r"\b(?:directly\s+)?from\s+BEAT\s*[1-5]\b", "seamlessly from the previous motion", s, flags=re.I)
    if static_camera_lock:
        # Completely eliminate unrequested idle/chat camera push/drift/sideways sway!
        s = _CAMERA_DRIFT_LEAD_RE.sub("", s)
        s = _CAMERA_DRIFT_PHRASE_RE.sub("", s)
    if bust_portrait_guard:
        for pat, repl in _BUST_OUT_OF_FRAME_SUBS:
            s = pat.sub(repl, s)
        s = _DANGLING_NOUN_COMMA_RE.sub(",", s)
        s = re.sub(r"\b(?:wet\s+floor|spins?\s+on\s+(?:her|his)\s+heel)\b", "shifts poise crisply", s, flags=re.I)
    if (not is_silent) and _SPEECH_MOUTH_OCCLUSION_RE.search(s):
        s = _SPEECH_MOUTH_OCCLUSION_RE.sub("", s)
    if is_silent:
        for pat, repl in _SILENT_PARTED_LIPS_SUBS:
            s = pat.sub(repl, s)
        if _SILENT_SPEECH_LEAK_RE.search(s):
            return ""
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+([.,;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;")
    if not s:
        return ""
    if has_shot_tag and not is_silent:
        s = "[Shot 1] " + s
    words = s.split()
    if len(words) > max_words:
        s = " ".join(words[:max_words]).rstrip(",;: ") + "."
    return s


def sanitize_camera_en(camera_en: str, *, allow_camera_move: bool = True, max_words: int = 22) -> str:
    if not allow_camera_move:
        return ""
    s = (camera_en or "").strip().replace('"', "'")
    if not s or CJK_RE.search(s):
        return ""
    for pat, repl in _CAMERA_UI_SUBS:
        s = pat.sub(repl, s)
    s = re.sub(r"\s{2,}", " ", s).strip(" .,;")
    return _truncate_clean_words(s, max_words=max_words).rstrip(" .,;") if s else ""


def sanitize_sfx_en(sfx: str, *, allow_sfx: bool = True, max_words: int = 32) -> str:
    if not allow_sfx:
        return ""
    s = (sfx or "").strip().replace('"', "'")
    if not s or CJK_RE.search(s):
        return ""
    for pat, repl in _SFX_UI_SUBS:
        s = pat.sub(repl, s)
    s = re.sub(r"\s{2,}", " ", s).strip(" .,;")
    return _truncate_clean_words(s, max_words=max_words).rstrip(" .,;") if s else ""


def sanitize_spoken_text(text: str) -> str:
    """Strip accidental engineering markup, 4th-wall production leaks, and decorative tildes/quotes."""
    s = (text or "").strip()
    if not s:
        return ""
    s = SPOKEN_ENG_LEAK_RE.sub("", s)
    for pat, repl in _FOURTH_WALL_CLAUSE_SUBS:
        s = pat.sub(repl, s)
    s = re.sub(r"\s*\|\s*", "，", s)
    s = re.sub(r"[~～]+", "", s)
    s = s.replace('"', "").replace("“", "").replace("”", "").replace("`", "")
    s = re.sub(r"([，。！？；：、])\1+", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip("，,、：: ")
    return s


def inspect_bundle_ingress(
    bundle: PerceivedBundle,
    governance: GovernancePolicy,
    *,
    is_en: bool,
) -> tuple[str, str, str]:
    """Single-SSOT ingress compliance & visual-redirect scanner across ALL event fields (fixes transcript & gift_name!)."""
    comp = governance.compliance
    crea = governance.creative
    policy_flag = ""
    policy_note = ""
    sanitized_parts: list[str] = []
    all_raw_texts: list[str] = []
    fallback_nick = default_viewer_label("en" if is_en else "zh")

    for ev in bundle.all_events():
        raw_nick = str(getattr(ev, "nickname", "") or "").strip() or fallback_nick
        nick, _ = comp.sanitize_nickname(raw_nick, fallback=fallback_nick)

        # Collect EVERY text-carrying field (never short-circuit `note or gift_name` and NEVER skip `transcript`!)
        fields = [
            str(getattr(ev, "text", "") or "").strip(),
            str(getattr(ev, "transcript", "") or "").strip(),
            str(getattr(ev, "gift_name", "") or "").strip(),
            str(getattr(ev, "note", "") or "").strip(),
        ]
        combined = " ".join(x for x in fields if x)
        all_raw_texts.append(combined)

        clean_t, hit = comp.sanitize_incoming_text(combined)
        if hit:
            if hit.startswith("hard_block"):
                policy_flag = "hard_block"
            elif not policy_flag:
                policy_flag = "banned_term"
            sanitized_parts.append(f"@{nick}: {clean_t}")
        else:
            sanitized_parts.append(f"@{nick}: {combined}" if combined else f"@{nick}")

    if policy_flag:
        policy_note = comp.deflection_style_en if is_en else comp.deflection_style_zh
        return policy_flag, policy_note, " | ".join(sanitized_parts)

    redir = crea.find_visual_redirect(" ".join(all_raw_texts))
    if redir is not None:
        src, dst = redir
        policy_flag = "visual_redirect"
        policy_note = (
            f"Safe visual redirect: turn '{src}' into festive visual: {dst}"
            if is_en
            else f"安全视觉转化：将「{src}」转为 {dst}（绝不画真实武器/烟酒，保持有趣）"
        )
        return policy_flag, policy_note, ""

    return "", "", ""


def guard_spoken_egress(
    say: str,
    governance: GovernancePolicy,
    *,
    is_en: bool,
    is_idle_talk: bool = False,
) -> tuple[str, bool, list[str]]:
    """1-Shot Deterministic Fail-Closed Speech Guard. Returns `(safe_say, was_redacted, notes)`."""
    comp = governance.compliance
    notes: list[str] = []
    cleaned = sanitize_spoken_text(say)
    if not cleaned:
        return ("Right, let's keep rolling." if is_en else "行，咱们接着聊。"), False, ["empty_say_fallback"]

    if comp.find_banned_speech(cleaned):
        fb = comp.egress_safe_fallback_en if is_en else comp.egress_safe_fallback_zh
        return fb, True, ["fail_closed_speech_redacted"]

    if SPOKEN_ENG_LEAK_RE.search(say):
        fb = comp.egress_safe_fallback_en if is_en else comp.egress_safe_fallback_zh
        return fb, True, ["eng_leak_redacted"]

    if is_en and CJK_RE.search(cleaned):
        return comp.egress_safe_fallback_en, True, ["en_host_cjk_redacted"]

    if is_idle_talk:
        if (not is_en) and PHANTOM_IDLE_ZH_RE.search(cleaned):
            return "这会儿公屏挺安静啊，大家都在忙什么呢？", False, ["phantom_idle_redacted"]
        if is_en and PHANTOM_IDLE_EN_RE.search(cleaned):
            return "Chat's nice and quiet right now—what's everyone up to?", False, ["phantom_idle_redacted"]

    return cleaned, False, notes
