"""Deterministic Bilingual Contract Verifier (`CritiqueGate`) for livestream host utterances.

Checks (100% host-agnostic across ZH & EN hosts!):
  1. Language Purity Lock (EN hosts must not leak CJK characters!)
  2. Spatial Host x Screen-Viewer Reality (ZH + EN face-to-face delusion guard)
  3. Offscreen Hand/Prop Hallucination Guard (ZH + EN)
  4. Scene & Time-of-Day Reality Fence (driven dynamically by `host.visual.time_of_day` & `environment_en`!)
  5. Phantom Danmaku Reply Guard (ZH + EN when public chat is silent)
  6. Poetic Cliché, Abrupt Hard-Cut & Engineering-Term Leak Guard
  7. Direct-Hit & Gift-Thank Verification on Live Audience Events
  8. 80-Window Anti-Repeat + Session-Wide Anecdote Fingerprint Guard
"""

from __future__ import annotations

import re
from typing import Any

from ..memory.store import AntiRepeatIndex, ZH_STOP, cjk_only
from ..schema.events import DanmakuEvent, GiftEvent
from ..schema.host import HostPackage
from ..schema.plan import TurnDirective, UtteranceDraft

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

POETIC_CLICHE_RE = re.compile(
    r"像.{0,8}(似的|一样)|仿佛|如同|渗进心里|静下来|揉碎|烟火气|治愈|藏在.{0,8}里|小确幸|温柔的风|晚风温柔"
)
ABRUPT_CUT_RE = re.compile(
    r"(不说那个了|别说.{1,6}了|别聊.{1,6}了|算了不折腾了|算了不聊|不说吃的了|不提.{1,5}了|突然想起来个|突然想起个)"
)
PHANTOM_REPLY_ZH_RE = re.compile(
    r"^(哈哈(那咱们|原来你|你也|你也是|果然你也|真巧)|原来你也|你也(这么|是啊|爱|喜欢)|真巧咱们|哇刚看到有人说)"
)
PHANTOM_REPLY_EN_RE = re.compile(
    r"^(oh you too|haha same here|glad you asked|great question chat|saw someone say)", re.I
)
SIDE_BY_SIDE_ZH_RE = re.compile(
    r"(我看你(外套|衣服|拉链|头发|脸色|手)|你脚边|你包里带没带|你包里有没有|快帮我看看我头发|咱俩去旁边|咱俩走去|我把外套披你身上|你离路灯近点|把你手伸过去)"
)
SIDE_BY_SIDE_EN_RE = re.compile(
    r"(walking right beside me|standing next to me|let me hand you|zip up your jacket|pass me your)", re.I
)
OFFSCREEN_ZH_RE = re.compile(
    r"(提了.{0,4}肩带|单手扯着|扯着带子|拿手机回消息|掏出手机|端起杯|喝了一口|喝了口|假装.{0,4}摆pose|手里拿着.{0,4}(杯|奶茶|手机))"
)
OFFSCREEN_EN_RE = re.compile(
    r"(taking a sip right now|let me sip my|checking my phone right now|holding my umbrella|holding this mug)", re.I
)
ENG_LEAK_RE = re.compile(r"(4\.25\s*(秒|s\b)|cutoff|token|提示词|大模型|渲染窗口|帧率|prompt_state)", re.I)

# Scene-contradiction regexes (dynamically gated by host visual environment & time_of_day!)
DAYTIME_FORBIDDEN_ZH_RE = re.compile(r"(今晚|晚上好|夜里|夜市|烤串摊|灯笼|晚风|天黑了|针织开衫|毛衣|防晒衣|羽绒服)")
EVENING_FORBIDDEN_ZH_RE = re.compile(r"(大太阳|烈日|晒死|防晒霜|晒黑|浅粉色长发|露肩夏装)")
BEACH_EN_RE = re.compile(r"\b(sunny beach|sandy beach|ocean waves|seaside waves)\b", re.I)
BEACH_ZH_RE = re.compile(r"(海边沙滩|大太阳底下晒|海浪拍在沙滩|海风吹得)")


class CritiqueGate:
    """Fast deterministic bilingual quality & grounding verifier returning `(ok, reason)`."""

    def __init__(self, host: HostPackage, anti_repeat: AntiRepeatIndex) -> None:
        self.host = host
        self.anti_repeat = anti_repeat

    def reload_host(self, host: HostPackage) -> None:
        self.host = host

    def check(
        self,
        draft: UtteranceDraft,
        directive: TurnDirective,
        snap: dict[str, Any],
    ) -> tuple[bool, str]:
        sp = draft.speech.strip()
        is_en = self.host.persona.language == "en"

        if directive.force_quiet:
            return True, ""

        if not sp:
            if directive.must_not_be_quiet or directive.bundle is not None:
                return False, (
                    "You must speak on this turn — `speech` cannot be empty!"
                    if is_en
                    else "本轮必须开口说话，speech 不能为空"
                )
            return True, ""

        # Language purity lock for English hosts
        if is_en and CJK_RE.search(sp):
            return False, "Respond strictly in natural spoken ENGLISH — zero Chinese characters allowed!"

        if ENG_LEAK_RE.search(sp):
            return False, (
                "Never mention internal engineering/model terms — speak purely as a live streamer."
                if is_en
                else "严禁在台词里出现工程/模型术语，改用纯自然主播口语"
            )

        if (is_en and SIDE_BY_SIDE_EN_RE.search(sp)) or ((not is_en) and SIDE_BY_SIDE_ZH_RE.search(sp)):
            return False, (
                "Viewers are watching on their screens, NOT physically beside you!"
                if is_en
                else "观众在屏幕另一端看你直播，绝不站在你旁边的现场！改成和屏幕前直播间观众说话"
            )

        if (is_en and OFFSCREEN_EN_RE.search(sp)) or ((not is_en) and OFFSCREEN_ZH_RE.search(sp)):
            return False, (
                "Never invent unrendered in-frame hand/prop actions (sipping a cup, holding a phone/umbrella)."
                if is_en
                else "当前是正面近景特写，严禁编造画面里根本没拍出来的即时手部/道具动作，只聊真实经历和眼前自然景物"
            )

        # Dynamic scene & time-of-day reality fence (works for ALL hosts!)
        env_lo = self.host.visual.environment_en.lower()
        tod = self.host.visual.time_of_day
        is_coastal = any(k in env_lo for k in ("beach", "ocean", "sea", "coastal"))
        if not is_coastal:
            if is_en and BEACH_EN_RE.search(sp):
                return False, f"Your real scene is '{self.host.effective_presence_ui().scene_tag}', NOT a beach!"
            if (not is_en) and BEACH_ZH_RE.search(sp):
                return False, f"你此刻身处「{self.host.effective_presence_ui().scene_tag}」，不是海边沙滩，严禁提海浪沙滩！"

        if not is_en:
            if tod == "daytime_sunny" and is_coastal and DAYTIME_FORBIDDEN_ZH_RE.search(sp):
                return False, "现在是晴朗大白天户外，严禁提‘今晚/晚上好/夜市/灯笼/晚风/毛衣’"
            if tod == "dusk_evening" and EVENING_FORBIDDEN_ZH_RE.search(sp):
                return False, "当前是傍晚时分，严禁提‘大太阳/烈日/防晒霜/露肩夏装’"
            if POETIC_CLICHE_RE.search(sp):
                return False, "太像散文诗鸡汤了，改用鲜活接地气、带点幽默感的主播大白话"
            if ABRUPT_CUT_RE.search(sp):
                return False, "转折太生硬了！绝对不能说‘哎不说那个了/别聊XX了/算了’，请自然顺流过渡"

        # Audience interaction specific checks (bilingual ZH & EN!)
        bundle = directive.bundle
        if bundle is not None:
            ev = bundle.primary
            sp_lo = sp.lower()
            if isinstance(ev, GiftEvent):
                if is_en:
                    if not any(
                        k in sp_lo
                        for k in ("thank", "appreciate", "awesome", "sweet", "legend", "kind", "cheers", ev.gift_name.lower()[:4])
                    ):
                        return False, f"Viewer just gifted '{ev.gift_name}' — thank them warmly right away in English!"
                    if directive.require_nickname_echo and ev.nickname and ev.nickname.lower() not in sp_lo:
                        return False, f"Please call out viewer nickname '{ev.nickname}' warmly when thanking for '{ev.gift_name}'!"
                else:
                    if not any(k in sp for k in ("谢", "感谢", "破费", "老板", "大气", ev.gift_name[:2])):
                        return False, f"观众刚送了「{ev.gift_name}」，必须立刻开心点名感谢礼物！"
                    if directive.require_nickname_echo and ev.nickname and ev.nickname not in sp:
                        return False, f"请自然念出送礼观众昵称「{ev.nickname}」并感谢「{ev.gift_name}」！"
            elif isinstance(ev, DanmakuEvent):
                if is_en:
                    has_nick = bool(ev.nickname and ev.nickname.lower() in sp_lo)
                    ev_words = {w for w in re.findall(r"[a-z]{3,}", ev.text.lower())} - {
                        "the", "and", "you", "for", "are", "how", "what", "this", "that",
                    }
                    sp_words = set(re.findall(r"[a-z]{3,}", sp_lo))
                    if len(ev_words) >= 2 and not (ev_words & sp_words) and not has_nick and len(sp.split()) < 8:
                        return False, f"Directly answer @{ev.nickname}'s comment '{ev.text}' in natural spoken English!"
                else:
                    ev_cjk = set(cjk_only(ev.text)) - ZH_STOP
                    sp_cjk = set(cjk_only(sp))
                    has_nick = bool(ev.nickname and ev.nickname in sp)
                    if len(ev_cjk) >= 2 and len(ev_cjk & sp_cjk) == 0 and not has_nick and len(sp) < 18:
                        return False, f"没有正面接住 @{ev.nickname} 的弹幕「{ev.text}」，第一句必须明确点题或念昵称正面回应！"
            return True, ""

        # Solo broadcast checks (when public chat is silent!)
        if (is_en and PHANTOM_REPLY_EN_RE.search(sp)) or ((not is_en) and PHANTOM_REPLY_ZH_RE.search(sp)):
            return False, (
                "Chat is currently quiet — do not pretend a viewer just replied!"
                if is_en
                else "当前公屏是安静的，并没有观众刚才发弹幕回复你！请自然以主播第一人称往下聊"
            )

        dup, why_dup = self.anti_repeat.is_too_similar(
            sp,
            snap["all_recent_lines"],
            retired_anecdotes=snap["retired_anecdotes"],
        )
        if dup:
            return False, (
                f"Too repetitive with recent lines ({why_dup}) — share a fresh detail or angle."
                if is_en
                else f"和前面已经聊过的话或段子太重样了（{why_dup}），请换全新具体细节或新角度"
            )

        return True, ""
