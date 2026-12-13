"""Morphology-aware Chinese prosodic phrase splitter (zero mid-word / A-not-A / cross-comma corruption)."""

from __future__ import annotations

import re

from ..schema.plan import Boundary

SENT_PUNCT = "。！？!?…～~"
EN_SENT_PUNCT = "。！？!?…～~."
CLAUSE_PUNCT = "，、；：,;:"
TAIL_PUNCT = "”\"」）)’"
PIECE_RE = re.compile(
    r"[^" + re.escape(SENT_PUNCT + CLAUSE_PUNCT) + r"]+[" + re.escape(SENT_PUNCT + CLAUSE_PUNCT + TAIL_PUNCT) + r"]*|"
    r"[" + re.escape(SENT_PUNCT + CLAUSE_PUNCT) + r"]+[" + re.escape(TAIL_PUNCT) + r"]*"
)
EN_PIECE_RE = re.compile(
    r"(?:[^.!?,;:。！？，；：…～~]|(?<=\d)\.(?=\d))+(?:[.!?,;:。！？，；：…～~]+[" + re.escape(TAIL_PUNCT) + r"]*|$)"
)

ZH_BREAK_AFTER = (
    "但是", "不过", "其实", "结果", "居然", "直接", "然后", "接着", "还是", "或者", "而且", "所以",
    "因为", "感觉", "觉得", "以为", "发现", "想起", "后来", "平时", "以前", "每次", "当时", "现在",
    "的时候", "的话", "似的", "跟", "把", "被",
)
ZH_BREAK_CHARS = set("的了着过就都也还又却才要能会说看想")
ZH_SUFFIX_CHARS = set("的了着过地得们呢吧啊呀哦嗯嘛啦哈似的秒分天回次个家碗杯块只条张件把种点儿")
ZH_PREFIX_NUMS = set("一二三四五六七八九十两半几每这那哪")


EN_BREAK_BEFORE = {
    "and", "but", "so", "because", "though", "although", "while", "when", "where", "which", "that", "honestly", "actually",
}
EN_NO_SPLIT_BEFORE = {"for", "at", "to", "in", "on", "of", "with", "up", "out", "off", "it", "me", "us", "you", "them"}
EN_NO_SPLIT_AFTER = {"a", "an", "the", "to", "at", "for", "of", "in", "on", "with", "my", "your", "his", "her", "our", "their", "this", "that", "these", "those"}
EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def count_speech_chars(s: str, *, language: str = "zh") -> int:
    """Acoustic duration units (~0.168s/unit): exact CJK char count for Chinese, calibrated spoken words for English."""
    if language == "en" or (not CJK_RE.search(s) and EN_WORD_RE.search(s)):
        units = 0.0
        for w in EN_WORD_RE.findall(s):
            lw = len(w)
            if lw <= 3:
                units += 1.00
            elif lw <= 7:
                units += 1.45
            else:
                units += 1.95
        units += len(CJK_RE.findall(s))
        return int(round(units))
    return len(re.sub(r"[\W_]+", "", s))


def classify_punct(piece: str) -> Boundary:
    s = piece.rstrip(TAIL_PUNCT)
    if not s:
        return Boundary.PHRASE
    ch = s[-1]
    if ch in "？?":
        return Boundary.QUESTION
    if ch in "。！!.":
        return Boundary.SENTENCE
    if ch in "；：;:…～~":
        return Boundary.CLAUSE
    if ch in "，、,":
        return Boundary.PHRASE
    return Boundary.MINOR


def _split_prosodic_zh(piece: str, max_chars: int) -> list[tuple[str, Boundary]]:
    n = count_speech_chars(piece)
    b_end = classify_punct(piece)
    if n <= max_chars:
        return [(piece, b_end)]

    total_len = len(piece)
    mid = total_len / 2.0
    best_idx = -1
    best_score = 1e9

    for idx in range(3, total_len - 3):
        left = piece[:idx]
        right = piece[idx:]
        lc = count_speech_chars(left)
        rc = count_speech_chars(right)
        if lc < 4 or rc < 4:
            continue
        # Never detach suffixes/measure words, strand numerals, or split A|不A (会|不会, 是|不是)
        if right[0] in ZH_SUFFIX_CHARS or left[-1] in ZH_PREFIX_NUMS:
            continue
        if right.startswith("不") and len(right) >= 2 and left[-1] == right[1]:
            continue
        dist = abs(idx - mid) / max(1.0, total_len)
        bonus = 0.0
        if any(right.startswith(w) for w in ZH_BREAK_AFTER):
            bonus = -0.35
        elif left[-1] in ZH_BREAK_CHARS and right[0] not in ZH_BREAK_CHARS:
            bonus = -0.22
        score = dist + bonus
        if score < best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        best_idx = total_len // 2
    left_s = piece[:best_idx].strip()
    right_s = piece[best_idx:].strip()
    out: list[tuple[str, Boundary]] = []
    for seg_txt, seg_b in _split_prosodic_zh(left_s, max_chars):
        out.append((seg_txt, Boundary.MINOR if seg_txt == left_s else seg_b))
    if out:
        t0, _ = out[-1]
        out[-1] = (t0, Boundary.MINOR)
    out.extend(_split_prosodic_zh(right_s, max_chars))
    return out


def split_phrases_zh(text: str, max_phrase_chars: int = 9) -> list[tuple[str, Boundary]]:
    """Split Chinese speech into prosodic units while preserving ALL comma/clause boundaries intact."""
    raw_clauses: list[str] = []
    for m in PIECE_RE.findall(text.strip()):
        if raw_clauses and not re.search(r"[^\W_]", m):
            raw_clauses[-1] += m
        else:
            raw_clauses.append(m)
    out: list[tuple[str, Boundary]] = []
    for cl in raw_clauses:
        if count_speech_chars(cl) == 0:
            continue
        out.extend(_split_prosodic_zh(cl, max_phrase_chars))

    # Merge tiny <=4-char punctuation-bounded interjections ("哎，", "哈哈，") ONLY —
    # NEVER merge a MINOR prosodic fragment backward across a comma!
    merged: list[tuple[str, Boundary]] = []
    i = 0
    while i < len(out):
        txt, bnd = out[i]
        ch = count_speech_chars(txt)
        if (
            ch <= 4
            and i + 1 < len(out)
            and bnd in (Boundary.PHRASE, Boundary.CLAUSE)
            and out[i + 1][1] >= Boundary.PHRASE
            and (not merged or merged[-1][1] != Boundary.MINOR)
            and (ch + count_speech_chars(out[i + 1][0]) <= max_phrase_chars + 4)
        ):
            nxt_txt, nxt_bnd = out[i + 1]
            merged.append((txt + nxt_txt, nxt_bnd))
            i += 2
            continue
        if (
            ch <= 4
            and bnd >= Boundary.PHRASE
            and merged
            and merged[-1][1] in (Boundary.PHRASE, Boundary.CLAUSE)
            and (count_speech_chars(merged[-1][0]) + ch <= max_phrase_chars + 4)
        ):
            prev_txt, _ = merged[-1]
            merged[-1] = (prev_txt + txt, bnd)
            i += 1
            continue
        merged.append((txt, bnd))
        i += 1
    return merged


def _split_prosodic_en(piece: str, max_units: int) -> list[tuple[str, Boundary]]:
    b_end = classify_punct(piece)
    if count_speech_chars(piece, language="en") <= max_units:
        return [(piece.strip(), b_end)]
    words = piece.strip().split()
    if len(words) <= 3:
        return [(piece.strip(), b_end)]

    mid = len(words) / 2.0
    best_idx = -1
    best_score = 1e9
    for idx in range(2, len(words) - 1):
        left = " ".join(words[:idx])
        right = " ".join(words[idx:])
        if count_speech_chars(left, language="en") < 4 or count_speech_chars(right, language="en") < 4:
            continue
        w_prev = re.sub(r"[^a-zA-Z]", "", words[idx - 1]).lower()
        w_next = re.sub(r"[^a-zA-Z]", "", words[idx]).lower()
        # Never detach trailing prepositions/particles ("calls | for", "staring | at") or strand determiners ("these | neon")
        if w_next in EN_NO_SPLIT_BEFORE or w_prev in EN_NO_SPLIT_AFTER:
            continue
        dist = abs(idx - mid) / max(1.0, float(len(words)))
        bonus = -0.35 if w_next in EN_BREAK_BEFORE else 0.0
        score = dist + bonus
        if score < best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        best_idx = len(words) // 2
    left_s = " ".join(words[:best_idx]).strip()
    right_s = " ".join(words[best_idx:]).strip()
    out: list[tuple[str, Boundary]] = []
    for seg_txt, seg_b in _split_prosodic_en(left_s, max_units):
        out.append((seg_txt, Boundary.MINOR if seg_txt == left_s else seg_b))
    if out:
        t0, _ = out[-1]
        out[-1] = (t0, Boundary.MINOR)
    out.extend(_split_prosodic_en(right_s, max_units))
    return out


def split_phrases_en(text: str, max_phrase_units: int = 16) -> list[tuple[str, Boundary]]:
    """Split English speech strictly on punctuation & word boundaries (ZERO mid-word or preposition splits!)."""
    raw_clauses: list[str] = []
    for m in EN_PIECE_RE.findall(text.strip()):
        m = m.strip()
        if not m:
            continue
        if raw_clauses and not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", m):
            raw_clauses[-1] += m
        else:
            raw_clauses.append(m)
    out: list[tuple[str, Boundary]] = []
    for cl in raw_clauses:
        if count_speech_chars(cl, language="en") == 0:
            continue
        out.extend(_split_prosodic_en(cl, max_phrase_units))

    merged: list[tuple[str, Boundary]] = []
    i = 0
    while i < len(out):
        txt, bnd = out[i]
        u = count_speech_chars(txt, language="en")
        # Merge tiny <=5-unit vocatives/exclamations ("Sam!", "Hey Jordan,", "Whoa!") forward so 1-word windows NEVER happen
        if (
            u <= 5
            and i + 1 < len(out)
            and bnd in (Boundary.PHRASE, Boundary.CLAUSE, Boundary.SENTENCE)
            and out[i + 1][1] >= Boundary.PHRASE
            and (u + count_speech_chars(out[i + 1][0], language="en") <= max_phrase_units + 6)
        ):
            nxt_txt, nxt_bnd = out[i + 1]
            merged.append((f"{txt} {nxt_txt}".strip(), nxt_bnd))
            i += 2
            continue
        merged.append((txt, bnd))
        i += 1
    return merged


def split_phrases(text: str, max_phrase_units: int = 9, *, language: str = "zh") -> list[tuple[str, Boundary]]:
    if language == "en":
        return split_phrases_en(text, max_phrase_units=max(20, max_phrase_units + 10))
    return split_phrases_zh(text, max_phrase_chars=max_phrase_units)
