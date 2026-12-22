"""Single Shared NLU, Text Hygiene & Speech-Unit Module (`rh_infinite/agent/perception/nlu.py`).

Eliminates 10x duplicated CJK regexes, divergent `ACTION_REQUEST_RE` / `_STUNT_REQ_RE`,
divergent stopword lists, divergent anonymous-nickname sets, and broken mixed-language char clipping.
"""

from __future__ import annotations

import re
import unicodedata

# -- Canonical Regexes (Single Source of Truth) ------------------------------

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
MIXED_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")

# Unified crowd-triage priority hint (used ONLY for danmaku queue scoring — NEVER gates or restricts LLM intent!)
# Careful: NEVER match passive mentions like "戴眼镜吃火锅起雾"; require active request/stunt verbs or explicit outfits/FX/props!
ACTION_REQUEST_RE = re.compile(
    r"(靠近|凑近|贴近|放大|特写|拉近|推近|后退|往后退|退一步|多退|拉远|远一点|看全身|全身|半身|"
    r"侧脸|转身|回头|转头|转个圈|转一圈|转圈|眨眼|wink|比心|挥手|招手|"
    r"(?:推|扶|摘|取|拿下|抬手推).{0,3}眼镜|"
    r"(?:换|穿|披|套)(?:个|件|一身|一套|上|回)?(?:衣服|裙子|红裙|黑裙|白裙|长裙|礼服|貂|皮草|大衣|外套|风衣|西装|旗袍|汉服|卫衣|毛衣|毛呢|衬衫|夹克|制服|水手服|原装|原来)|"
    r"换衣服|换装|变装|看貂|红裙子|黑裙子|白裙子|穿貂|披貂|"
    r"戴(?:上|个|副)?(?:墨镜|猫耳|发箍|皇冠|帽子|耳机|围巾)|墨镜|猫耳|发箍|"
    r"换背景|切背景|换场景|去海边|去雪地|下雪|星空|樱花|花瓣|"
    r"拿个|举起|礼花|礼炮|烟花|加特林|加特里|冒蓝火|哒哒|特效|激光|闪电|霓虹|灯光|赛博|聚光灯|变暗|切.{0,4}灯|"
    r"BGM|配乐|电音|音乐|音效|声音要|猫叫|学.{0,3}叫|假装|小剧场|演一下|整活|整一个|耍帅|放电|信封|"
    r"放个|来个|表演|演示|唱歌|唱一首|跳舞|跳个舞|笑一个|严肃|挑眉|歪头|做鬼脸|敬礼|干杯|举杯|"
    r"lean\s+in|step\s+back|pull\s+out|zoom\s+out|full\s+body|spin\s+around|turn\s+around|closer|close[\s-]?up|"
    r"side\s+profile|turn\s+(?:your\s+)?head|wink|wave|heart\s+sign|"
    r"change\s+(?:your\s+)?(?:outfit|clothes|dress|coat)|wear\s+a\s+|red\s+dress|fur\s+coat|suit|hanfu|"
    r"push\s+up\s+(?:your\s+)?glasses|adjust\s+(?:your\s+)?glasses|sunglasses|cat\s+ears|neon|lighting|"
    r"bgm|soundtrack|music|sfx|firework|sparkler|gatling|stunt|skit|pretend|show\s+me|sing|dance)",
    re.I,
)

QUESTION_RE = re.compile(
    r"([?？]|怎么|为什|啥|哪个|哪些|多少|几|吗$|呢$|吧$|是不是|能不能|可以吗|行不行|靠谱吗|跑得动|能跑|"
    r"推荐|怎么看|觉得|如何|what|why|how|where|when|which|who|can\s+you|do\s+you|would\s+you)",
    re.I,
)

EMOTION_RE = re.compile(
    r"(累|加班|失眠|熬夜|睡不着|难过|开心|焦虑|郁闷|压力|烦|崩溃|治愈|陪伴|孤独|感动|心累|emo|"
    r"tired|overtime|insomnia|stressed|anxious|sad|happy|lonely|comfort|exhausted)",
    re.I,
)

TEASE_RE = re.compile(
    r"(哈哈|笑死|好冷|毒舌|高冷|傲娇|御姐|假装|装睡|复读机|机器|ai|数字人|真假|牛逼|离谱|太绝|666|"
    r"haha|lol|lmao|roast|savage|bot|ai\s+host|real\s+human)",
    re.I,
)

DEEP_TOPIC_RE = re.compile(
    r"(怎么看|为什么|觉得|建议|区别|比较|原理|架构|准备|输出|显卡|配置|模型|直播|工作|职场|感情|生活|熬夜|失眠|"
    r"电影|音乐|咖啡|旅行|未来|意义|行业|趋势|体验|攻略|方法|思路|聊聊|讲讲|说说|"
    r"why|how\s+do\s+you|what\s+do\s+you\s+think|advice|compare|difference|opinion|thoughts\s+on|story|experience)",
    re.I,
)

HARD_SPAM_RE = re.compile(
    r"^(?:[\s\W_]+|[0-9]{1,2}|[a-zA-Z]{1,2}|(.)\1{4,}|(?:666+|233+|888+|111+|哈哈哈+|嘻嘻+|呵呵+|嗯+|哦+|啊+))$",
    re.I,
)

SOFT_WATER_RE = re.compile(
    r"^(?:你好|哈喽|hello|hi|hey|主播好|晚上好|早上好|下午好|来了|打卡|路过|报道|报到|在吗|有人吗|"
    r"好看|好美|漂亮|帅|酷|不错|支持|赞|牛|厉害|666|绝了|爱了|冲|nice|cool|cute|pretty|awesome|wow|first|"
    r"扣1|扣2|1|2|\+1)[!！。.~～?？\s]*$",
    re.I,
)

# Nickname hygiene (international-friendly: allows spaces like "Alex Chen", accents, kana, CJK!)
ANONYMOUS_NICKNAMES = frozenset({"", "观众", "匿名观众", "路人", "viewer", "anonymous", "guest", "user", "连麦观众", "caller"})
_DEFAULT_PLATFORM_NICK_RE = re.compile(
    r"^(?:用户|抖音用户|快手用户|游客|路人|网友|粉丝|user|guest|momo|tiktok)[_\-\s]*[0-9a-z]{4,}$",
    re.I,
)
_ALNUM_GARBAGE_NICK_RE = re.compile(r"^(?:[0-9]{5,}|[a-z]{1,4}[0-9]{4,}|[a-z0-9_-]{9,})$", re.I)
_AD_PREFIX_NICK_RE = re.compile(r"(?:官方|客服|代理|兼职|福利|低价|代刷|主页|v信|微信号|扣扣)", re.I)

ZH_STOPWORDS = frozenset(
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严啊呀吧呢吗哈哦嗯嘛啦哇"
)

EN_STOPWORDS = frozenset(
    "a an the and or but in on at to for of with by from as is are was were be been being have has had "
    "do does did will would could should can may might shall this that these those it its i you he she we "
    "they me him her us them my your his our their just so very really too also here there now then well ok okay yeah yes no"
    .split()
)


def is_pronounceable_nickname(nickname: str, *, language: str = "zh") -> bool:
    """True when a viewer nickname sounds natural spoken aloud (international-friendly, rejects garbage IDs)."""
    raw = unicodedata.normalize("NFKC", (nickname or "").strip())
    if not raw or raw.lower() in ANONYMOUS_NICKNAMES:
        return False
    if _DEFAULT_PLATFORM_NICK_RE.match(raw) or _ALNUM_GARBAGE_NICK_RE.match(raw) or _AD_PREFIX_NICK_RE.search(raw):
        return False
    if len(raw) > 18:
        return False
    # Count readable letters (CJK, Latin, Kana, Hangul, Cyrillic, accented Latin)
    letters = sum(1 for ch in raw if ch.isalpha())
    digits = sum(1 for ch in raw if ch.isdigit())
    if letters == 0:
        return False
    if digits >= 4 and digits >= letters:
        return False
    # Reject raw multi-word gibberish without vowels in pure ASCII
    if raw.isascii():
        words = EN_WORD_RE.findall(raw)
        if not words:
            return False
        if len(words) == 1 and len(words[0]) >= 6 and not re.search(r"[aeiouy]", words[0], re.I):
            return False
        if language == "zh" and len(raw) > 12:
            return False
    return True


def is_hard_spam(text: str) -> bool:
    s = (text or "").strip()
    return (not s) or bool(HARD_SPAM_RE.match(s))


def is_water_danmaku(text: str) -> bool:
    s = (text or "").strip()
    return is_hard_spam(s) or bool(SOFT_WATER_RE.match(s))


def classify_danmaku_intent(text: str) -> str:
    s = (text or "").strip()
    if ACTION_REQUEST_RE.search(s):
        return "action_request"
    if QUESTION_RE.search(s):
        return "direct_question"
    if EMOTION_RE.search(s):
        return "emotional_share"
    if TEASE_RE.search(s):
        return "tease"
    return "chat"


def extract_content_tokens(text: str) -> set[str]:
    """Bilingual content-word extractor (powers BOTH ZH and EN thread continuity & anti-repeat!)."""
    s = unicodedata.normalize("NFKC", (text or "").lower())
    out: set[str] = set()
    # Chinese: 2-char bigrams + meaningful single chars
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", s)
    for run in cjk_runs:
        if len(run) == 1 and run not in ZH_STOPWORDS:
            out.add(run)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if not (bg[0] in ZH_STOPWORDS and bg[1] in ZH_STOPWORDS):
                out.add(bg)
    # English / Latin words
    for w in EN_WORD_RE.findall(s):
        if len(w) >= 3 and w not in EN_STOPWORDS:
            out.add(w)
    # Meaningful numbers (e.g., 5090, 5070, 1080p)
    for n in NUM_TOKEN_RE.findall(s):
        if len(n) >= 2:
            out.add(n)
    return out


def count_speech_units(text: str, *, is_en: bool = False) -> float:
    """Accurate acoustic speech-unit count (Mandarin: CJK-equivalent chars; English: semantic words)."""
    s = (text or "").strip()
    if not s:
        return 0.0
    if is_en:
        words = EN_WORD_RE.findall(s)
        nums = NUM_TOKEN_RE.findall(s)
        cjk = CJK_RE.findall(s)
        return float(len(words) + len(nums) + len(cjk))
    units = 0.0
    for tok in MIXED_TOKEN_RE.findall(s):
        if CJK_RE.match(tok):
            units += 1.0
        elif tok[0].isdigit():
            units += 1.0 if len(tok) <= 2 else (1.8 if len(tok) <= 4 else 2.6)
        elif tok.isupper() and 2 <= len(tok) <= 5:
            units += 0.85 * len(tok)
        else:
            units += 1.0 if len(tok) <= 3 else (1.45 if len(tok) <= 7 else 1.95)
    return units


def count_speech_chars(text: str) -> int:
    """Integer Mandarin-equivalent speech-char count (compatibility helper)."""
    return int(round(count_speech_units(text, is_en=False)))


def clip_speech_cleanly(text: str, *, max_units: int, is_en: bool) -> str:
    """Trim overlong single-window speech at a natural clause boundary WITHOUT splitting English/number tokens."""
    s = re.sub(r"[\r\n]+", " ", (text or "").strip()).strip(' "“”\'')
    if not s:
        return ""
    cap = max(6, int(max_units))
    if count_speech_units(s, is_en=is_en) <= cap:
        return s

    if is_en:
        words = s.split()
        cut = " ".join(words[:cap])
        m = re.search(r"^(.+[.!?—,;:])", cut)
        if m and len(m.group(1).split()) >= max(5, cap // 2):
            return m.group(1).strip()
        return cut.rstrip(",;: ") + "."

    # Token-aware Chinese walk so embedded "RTX5090" / "5070" is NEVER sliced mid-token!
    best_stop_end = -1
    best_comma_end = -1
    units = 0.0
    last_safe_end = 0
    for m in re.finditer(r"[\u4e00-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\s]", s):
        tok = m.group(0)
        end_pos = m.end()
        if MIXED_TOKEN_RE.fullmatch(tok):
            units += count_speech_units(tok, is_en=False)
            if units <= cap:
                last_safe_end = end_pos
        else:
            if units <= cap:
                last_safe_end = end_pos
                if tok in "。！？…":
                    best_stop_end = end_pos
                elif tok in "，、；—":
                    best_comma_end = end_pos
        if units > cap + 2.0:
            break

    if best_stop_end > 0 and count_speech_units(s[:best_stop_end], is_en=False) >= 5:
        return s[:best_stop_end].strip()
    if best_comma_end > 0 and count_speech_units(s[:best_comma_end], is_en=False) >= max(6, int(cap * 0.55)):
        return s[:best_comma_end].strip()
    return s[: max(1, last_safe_end)].rstrip("，、；— ") + "。"


def split_speech_into_beats(
    text: str,
    *,
    first_max_units: int,
    cont_max_units: int,
    max_beats: int = 5,
    is_en: bool = False,
) -> list[str]:
    """Split a complete natural human reply into snug, balanced multi-window breath beats.

    Guarantees:
      - Never clips mid-word / mid-number token.
      - Prefers sentence stops (`. ! ? 。 ！ ？`) and natural breath commas (`, ; — ， ； ：`).
      - Prevents awkward tiny orphan tails (e.g., a 3-char last beat) by rebalancing or merging cleanly.
    """
    s = re.sub(r"[\r\n]+", " ", (text or "").strip()).strip(' "“”\'')
    if not s:
        return []
    cap0 = max(8, int(first_max_units))
    cap_c = max(8, int(cont_max_units))
    limit = max(1, int(max_beats))

    if count_speech_units(s, is_en=is_en) <= cap0 or limit == 1:
        return [clip_speech_cleanly(s, max_units=cap0, is_en=is_en)]

    # Split into atomic natural clauses keeping trailing punctuation (and full `——` em-dashes!) attached
    if is_en:
        raw_clauses = [c.strip() for c in re.split(r"(?<=[.!?;—:,])\s+", s) if c.strip()]
    else:
        raw_clauses = [c.strip() for c in re.split(r"(?<=[。！？；…，、：])|(?<=——)", s) if c.strip()]

    # Sub-split any single clause that exceeds cap_c + 1 WITHOUT ever dropping a character!
    clauses: list[str] = []
    for cl in raw_clauses:
        rem = cl
        while count_speech_units(rem, is_en=is_en) > cap_c + 1:
            if is_en:
                words = rem.split()
                if len(words) <= 2:
                    break
                take = max(4, min(cap_c, len(words) // 2 if len(words) <= cap_c + 4 else cap_c))
                clauses.append(" ".join(words[:take]))
                rem = " ".join(words[take:]).strip()
            else:
                # Token-walk up to `take` units (prefer natural Chinese phrase boundary, NEVER split inside `就是`/`防晒`!)
                tot_u = count_speech_units(rem, is_en=False)
                take_u = max(5, int(tot_u / 2 + 0.5)) if tot_u <= cap_c * 1.55 else cap_c
                toks = list(re.finditer(r"[\u4e00-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\s]", rem))
                u = 0.0
                unit_ends: list[tuple[float, int]] = []
                for m in toks:
                    tok = m.group(0)
                    if MIXED_TOKEN_RE.fullmatch(tok):
                        u += count_speech_units(tok, is_en=False)
                    unit_ends.append((u, m.end()))
                # Gather candidate boundaries near `take_u` (+/- 3 units) and score them cleanly
                _BREAK_BEFORE_WORDS = (
                    "就是", "但是", "其实", "结果", "然后", "而且", "因为", "所以",
                    "不过", "还是", "只是", "比如", "原来", "反而", "或者", "突然",
                )
                _NO_BREAK_AFTER_CHARS = set("的了着过在把被向对给防最很太不没都也就还又再真超好这那")
                _NO_BREAK_PAIRS = ("就是", "防晒", "口红", "其实", "结果", "突然", "但是", "而且", "因为", "所以", "不过", "不要", "不敢", "不会", "不想", "真的", "特别", "完全", "已经", "一直")
                best_end = 0
                best_score = -1e9
                for cu, cend in unit_ends:
                    if cend <= 0 or cend >= len(rem):
                        continue
                    if cu < max(4.0, take_u - 3.5) or cu > min(float(cap_c + 1), take_u + 3.5):
                        continue
                    left_tail = rem[:cend]
                    right_head = rem[cend:]
                    sc = -abs(cu - take_u) * 1.5
                    if any(right_head.startswith(w) for w in _BREAK_BEFORE_WORDS):
                        sc += 12.0
                    elif left_tail and left_tail[-1] in _NO_BREAK_AFTER_CHARS:
                        sc -= 7.0
                    if left_tail and right_head:
                        pair = left_tail[-1] + right_head[0]
                        if pair in _NO_BREAK_PAIRS:
                            sc -= 12.0
                    if sc > best_score:
                        best_score = sc
                        best_end = cend
                cut_idx = best_end
                if cut_idx <= 0:
                    u = 0.0
                    for m in toks:
                        tok = m.group(0)
                        if MIXED_TOKEN_RE.fullmatch(tok):
                            du = count_speech_units(tok, is_en=False)
                            if u + du > take_u and cut_idx > 0:
                                break
                            u += du
                        cut_idx = m.end()
                if cut_idx <= 0 or cut_idx >= len(rem):
                    break
                clauses.append(rem[:cut_idx].strip())
                rem = rem[cut_idx:].lstrip(" ，、,; ")
        if rem:
            clauses.append(rem)

    # Greedily pack clauses into beats up to `cap0` / `cap_c` (never emit a tiny 1-4 unit head beat like "好呀，")
    # Allow +1 completion beat if dropping the final clause would leave an unfinished sentence mid-clause!
    beats: list[str] = []
    cur = ""
    joiner = " " if is_en else ""
    min_head = 4 if is_en else 5
    hard_limit = limit + 1  # Never trash the closing punchline of a complete thought!
    for cl in clauses:
        cap = cap0 if not beats else cap_c
        cand = f"{cur}{joiner}{cl}".strip() if cur else cl
        if cur and count_speech_units(cand, is_en=is_en) > cap:
            if (not beats) and count_speech_units(cur, is_en=is_en) < min_head:
                # Merge tiny interjection ("好呀，") with next clause so Beat 0 isn't a 2-char pause!
                if count_speech_units(cand, is_en=is_en) <= cap + 2:
                    cur = cand
                    continue
                # Balanced lossless split of `cand`
                half_u = max(min_head, min(cap, int(count_speech_units(cand, is_en=is_en) / 2 + 0.5)))
                if is_en:
                    ws = cand.split()
                    beats.append(" ".join(ws[:half_u]))
                    cur = " ".join(ws[half_u:]).strip()
                else:
                    u, cut_idx = 0.0, 0
                    for m in re.finditer(r"[\u4e00-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\s]", cand):
                        tok = m.group(0)
                        if MIXED_TOKEN_RE.fullmatch(tok):
                            du = count_speech_units(tok, is_en=False)
                            if u + du > half_u and cut_idx > 0:
                                break
                            u += du
                        cut_idx = m.end()
                    beats.append(cand[:cut_idx].strip())
                    cur = cand[cut_idx:].lstrip(" ，、,; ")
                if len(beats) >= hard_limit:
                    cur = ""
                    break
                continue
            beats.append(cur)
            if len(beats) >= hard_limit:
                cur = ""
                break
            cur = cl
        else:
            cur = cand
    if cur and len(beats) < hard_limit:
        beats.append(cur)

    # Avoid an awkward tiny orphan tail (<5 units ZH / <4 words EN): merge ONLY if snug within cap+2, else rebalance!
    min_tail = 4 if is_en else 5
    if len(beats) >= 2 and count_speech_units(beats[-1], is_en=is_en) < min_tail:
        merged = f"{beats[-2]}{joiner}{beats[-1]}".strip()
        cap_last = cap0 if len(beats) == 2 else cap_c
        if count_speech_units(merged, is_en=is_en) <= cap_last + 2:
            beats[-2] = merged
            beats.pop()
        else:
            # Rebalance: move the final sub-clause of beats[-2] to the front of beats[-1]
            sub_pat = r"(?<=[.!?;—:,])\s+" if is_en else r"(?<=[。！？；…，、：])|(?<=——)"
            parts = [p.strip() for p in re.split(sub_pat, beats[-2]) if p.strip()]
            if len(parts) >= 2:
                cand_prev = joiner.join(parts[:-1]).strip()
                cand_last = f"{parts[-1]}{joiner}{beats[-1]}".strip()
                if (
                    count_speech_units(cand_prev, is_en=is_en) >= (4 if is_en else 5)
                    and count_speech_units(cand_last, is_en=is_en) <= cap_c + 1
                ):
                    beats[-2] = cand_prev
                    beats[-1] = cand_last

    # Enforce strict per-window speech ceiling (+2 max slack for natural single-sentence finish, NEVER 18-21 chars!)
    out: list[str] = []
    for i, b in enumerate(beats[:hard_limit]):
        cap = (cap0 if i == 0 else cap_c) + 2
        cleaned = clip_speech_cleanly(b, max_units=cap, is_en=is_en)
        if cleaned:
            out.append(cleaned)
    # Never leave a turn hanging on a dangling colon/em-dash intro when hard_limit was hit!
    while len(out) >= 2 and out[-1].rstrip().endswith(("：", ":", "—")):
        out.pop()
    return out
