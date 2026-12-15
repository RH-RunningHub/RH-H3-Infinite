"""Deterministic Host-Agnostic Bilingual Show Director (`ShowDirector`): explicit broadcast state machine -> `TurnDirective`.

100% scene-grounded & language-native (`zh` / `en`) — ZERO hardcoded Xiaoman or beach references!
"""

from __future__ import annotations

from typing import Any

from ..memory.store import TransactionalMemoryStore
from ..schema.events import DanmakuEvent, GiftEvent, PerceivedBundle, ViewerJoinEvent
from ..schema.host import HostPackage
from ..schema.plan import BroadcastMode, BroadcastState, TurnDirective
from .affect import AffectModel


class ShowDirector:
    """Computes deterministic bilingual `TurnDirective` for BOTH `passive` and `proactive` modes."""

    def __init__(
        self,
        store: TransactionalMemoryStore,
        affect: AffectModel,
        *,
        mode: BroadcastMode = BroadcastMode.PASSIVE,
    ) -> None:
        self.store = store
        self.affect = affect
        self.host = store.host
        self.mode = mode

    def set_mode(self, mode: BroadcastMode) -> None:
        self.mode = mode

    def reload_host(self, host: HostPackage) -> None:
        self.host = host

    def direct(
        self,
        snap: dict[str, Any],
        bundle: PerceivedBundle | None = None,
    ) -> TurnDirective:
        room = snap["room"]
        worn = tuple(snap["worn_words"])
        avoid_topics = tuple(snap["covered_topics"] + snap["retired_anecdotes"][-12:])
        ep_topic = snap["active_episode_topic"]
        ep_beats = int(snap["active_episode_beats"])
        ep_age = float(snap["active_episode_age_s"])
        hook_interval = self.host.persona.broadcast_style.hook_interval_s

        is_en = self.host.persona.language == "en"
        pui = self.host.effective_presence_ui()
        scene_tag = pui.scene_tag

        # 1. Explicit live audience / stage events (highest priority in BOTH modes!)
        if bundle is not None:
            uid, nick = bundle.primary_user()
            has_real_nick = nick not in ("", "观众", "匿名观众", "Viewer", "viewer")

            if bundle.bundle_kind == "quiet":
                aff = self.affect.step(BroadcastState.VIBE_QUIET, bundle)
                goal = (
                    f"Viewers want a quiet moment taking in the {scene_tag} atmosphere. "
                    'Keep `speech` as empty string "" and `rhythm` as "quiet", smiling naturally with closed lips.'
                    if is_en
                    else f"观众想一起安静感受会儿此刻「{scene_tag}」的氛围，这次把 speech 留空 \"\"、rhythm 设为 \"quiet\"，自然微笑闭唇陪播即可。"
                )
                return TurnDirective(
                    state=BroadcastState.VIBE_QUIET,
                    goal_zh=goal,
                    target_affect=aff,
                    bundle=bundle,
                    force_quiet=True,
                    recommended_rhythm="quiet",
                )

            if bundle.bundle_kind == "gift" and isinstance(bundle.primary, GiftEvent):
                g = bundle.primary
                aff = self.affect.step(BroadcastState.GIFT_THANK, bundle)
                if is_en:
                    nick_hint = f'call out "{nick}" warmly' if has_real_nick else "thank this viewer warmly"
                    cnt_s = f"{g.count}x " if g.count > 1 else ""
                    note_s = f' and respond naturally to their note "{g.note}"' if g.note else ""
                    goal = (
                        f'[LIVE GIFT] Immediately {nick_hint} for sending "{cnt_s}{g.gift_name}"{note_s}! '
                        "Let your reply length fit the moment naturally (15-50 spoken English words), "
                        "and never pretend you are physically holding the gift in frame."
                    )
                else:
                    nick_hint = f"点名「{nick}」" if has_real_nick else "热情称呼这位送礼的小伙伴"
                    cnt_s = f"{g.count}份" if g.count > 1 else ""
                    goal = (
                        f"【直播间礼物回应】立刻开心{nick_hint}感谢送出的「{cnt_s}{g.gift_name}」"
                        + (f"（并顺口回应附言：{g.note}）" if g.note else "")
                        + "！按真实聊兴自由决定回复长短（简短开心致谢或顺着这个礼物自然多聊两句都可以），绝不假装手里端着实物。"
                    )
                return TurnDirective(
                    state=BroadcastState.GIFT_THANK,
                    goal_zh=goal,
                    target_affect=aff,
                    bundle=bundle,
                    require_nickname_echo=has_real_nick,
                    require_direct_answer=True,
                    require_vivid_reaction=True,
                    must_not_be_quiet=True,
                    recommended_rhythm="expectant",
                )

            if bundle.bundle_kind == "join" and isinstance(bundle.primary, ViewerJoinEvent):
                aff = self.affect.step(BroadcastState.DANMAKU_REPLY, bundle)
                if is_en:
                    fan_s = "returning viewer" if bundle.primary.is_returning_fan else "viewer who just tuned in"
                    goal = f'Give a warm, casual shout-out to {fan_s} "{nick}" and share a quick vibe check from your {scene_tag} spot.'
                else:
                    fan_s = "老粉回归" if bundle.primary.is_returning_fan else "新刷进直播间"
                    goal = f"轻松自然地欢迎一下{fan_s}的「{nick}」，顺口分享此刻「{scene_tag}」的现场状态，简短自然即可。"
                return TurnDirective(
                    state=BroadcastState.DANMAKU_REPLY,
                    goal_zh=goal,
                    target_affect=aff,
                    bundle=bundle,
                    require_nickname_echo=has_real_nick,
                    require_vivid_reaction=True,
                    must_not_be_quiet=True,
                    recommended_rhythm="expectant",
                )

            # Danmaku / Multi-Danmaku / Voice reply — organic variable-length reaction!
            aff = self.affect.step(BroadcastState.DANMAKU_REPLY, bundle)
            if is_en:
                nick_hint = f'call out "{nick}" or hit their exact keywords in the first 6 words' if has_real_nick else "address their exact keywords right away"
                sec_hint = ""
                if bundle.secondary:
                    sec_parts = [
                        f'@{getattr(x, "nickname", "Viewer")} said "{getattr(x, "text", "")}"'
                        for x in bundle.secondary
                        if isinstance(x, DanmakuEvent)
                    ]
                    if sec_parts:
                        sec_hint = f"; if it flows naturally, give a quick nod to {'; '.join(sec_parts)}"
                goal = (
                    f"[LIVE CHAT REACTION] {nick_hint}{sec_hint}. "
                    "Respond organically in both speech and `action_en` (honoring any expression or physical action the viewer asks for). "
                    "Match reply depth organically to the topic: 12-22 words for a light greeting/question, "
                    "or 28-60 crisp conversational English words for a deeper story or emotional topic. "
                    "Stay strictly grounded in your real scene and never invent off-screen props."
                )
            else:
                nick_hint = f"先自然点出「{nick}」的昵称或原话关键词" if has_real_nick else "先直接接住这条弹幕的原话关键词"
                sec_hint = ""
                if bundle.secondary:
                    sec_parts = [
                        f"@{getattr(x, 'nickname', '观众')}说「{getattr(x, 'text', '')}」"
                        for x in bundle.secondary
                        if isinstance(x, DanmakuEvent)
                    ]
                    if sec_parts:
                        sec_hint = f"；如果顺嘴，后半段可以自然带一句旁边公屏的{'、'.join(sec_parts)}"
                goal = (
                    f"【公屏话题真实反应】{nick_hint}，第一句话前 8-12 字直接正面回应对方{sec_hint}。"
                    "回复长度完全由这个话题本身决定——简单小问题 1-2 句轻巧答完即可；有聊头、有情绪共鸣的话题就敞开心扉一次性连贯展开讲透（可 45-130 字），"
                    "在 `action_en` 中自然配合生动肢体与表情动作（若观众有动作互动请求直接响应），绝不为了凑时长跑题或编造画面外道具。"
                )
            return TurnDirective(
                state=BroadcastState.DANMAKU_REPLY,
                goal_zh=goal,
                target_affect=aff,
                bundle=bundle,
                require_nickname_echo=has_real_nick,
                require_direct_answer=True,
                require_vivid_reaction=True,
                must_not_be_quiet=True,
                avoid_words=worn[:4],
                recommended_rhythm="expectant",
            )

        # 2. PASSIVE MODE: No active viewer interaction -> calm Living Presence (ZERO forced monologues!)
        if self.mode == BroadcastMode.PASSIVE:
            aff = self.affect.step(BroadcastState.PRESENCE_IDLE)
            goal = (
                pui.idle_thought
                if is_en
                else f"公屏当前没有新交互，保持自然放松的「{pui.idle_chapter}」微笑与静默在场（不调用 LLM 编造台词）。"
            )
            return TurnDirective(
                state=BroadcastState.PRESENCE_IDLE,
                goal_zh=goal,
                target_affect=aff,
                force_quiet=True,
                recommended_rhythm="quiet",
            )

        # 3. PROACTIVE MODE (continuous autonomous broadcast, 100% scene-grounded & bilingual!)
        must_speak = room.consecutive_quiet_windows >= 1

        if must_speak:
            aff = self.affect.step(BroadcastState.SOLO_TALK)
            goal = (
                f"You just took a quick quiet breather in the {scene_tag}. Smile and resume chatting naturally "
                "with chat — share a grounded observation or relatable story and invite a quick reaction."
                if is_en
                else f"刚才已经陪直播间大家在「{scene_tag}」安静歇完嗓子啦！现在自然笑着重新开口聊天"
                "（不要再说‘咱们先闭麦/先安静会儿’，自然聊聊眼前感受或生活趣事）。"
            )
            return TurnDirective(
                state=BroadcastState.SOLO_TALK,
                goal_zh=goal,
                target_affect=aff,
                must_not_be_quiet=True,
                ask_hook_question=True,
                avoid_words=worn,
                avoid_topics=avoid_topics,
                recommended_rhythm="expectant",
            )

        if room.aired_windows == 0 and not snap["speculative_turns"]:
            aff = self.affect.step(BroadcastState.STREAM_OPENING)
            goal = (
                f"You just went live from {scene_tag}! Greet everyone tuning in with a natural smile, "
                "share what the vibe is like right here, and toss an easy question to kick off chat."
                if is_en
                else f"刚在「{scene_tag}」开播，笑着跟刚刷进直播间的小伙伴自然打个招呼，分享此刻眼前现场最直观的感受，顺手抛个轻松小问题暖暖场。"
            )
            return TurnDirective(
                state=BroadcastState.STREAM_OPENING,
                goal_zh=goal,
                target_affect=aff,
                must_not_be_quiet=True,
                ask_hook_question=True,
                recommended_rhythm="expectant",
            )

        if room.viewer_focus_left > 0 and room.active_viewer_topic:
            aff = self.affect.step(BroadcastState.DANMAKU_FOLLOWUP)
            goal = (
                f'You were just chatting about "{room.active_viewer_topic}". Add one fresh, concrete personal detail '
                "to wrap that thought cleanly — do not repeat prior wording or pretend a viewer just replied."
                if is_en
                else f"刚才直播间刚聊起「{room.active_viewer_topic}」，如果还有真正有趣的真实细节就自然补充讲完，"
                "不要复述上一轮用词、不要假装观众刚刚又回了话，也不要编造未出镜动作。"
            )
            return TurnDirective(
                state=BroadcastState.DANMAKU_FOLLOWUP,
                goal_zh=goal,
                target_affect=aff,
                must_not_be_quiet=True,
                ask_hook_question=(room.viewer_focus_left == 1),
                avoid_words=worn,
                avoid_topics=avoid_topics,
                recommended_rhythm="expectant" if room.viewer_focus_left == 1 else "flow",
            )

        need_pivot = (ep_beats >= 3) or (ep_beats >= 2 and ep_age >= 26.0)
        since_hook = room.now_s - room.last_hook_s
        want_hook = since_hook >= hook_interval

        if need_pivot:
            aff = self.affect.step(BroadcastState.SOLO_HOOK_PIVOT)
            opts = self.store.peek_pivot_options(3)
            goal = (
                f'You finished covering "{ep_topic}". Wrap it lightly and transition naturally into a fresh relatable topic '
                f"fitting your {scene_tag} vibe (never do awkward abrupt cuts like 'anyway forget that')."
                if is_en
                else f"「{ep_topic}」已经讲完整啦！自然轻轻收个尾，顺着此刻的好心情和「{scene_tag}」氛围开启一个全新生活小话题"
                "（严禁为了过渡硬玩字面谐音/抓字眼硬接龙，也严禁“哎不说那个了/算了”式硬切）。"
            )
            return TurnDirective(
                state=BroadcastState.SOLO_HOOK_PIVOT,
                goal_zh=goal,
                target_affect=aff,
                must_not_be_quiet=must_speak,
                ask_hook_question=want_hook,
                pivot_options=opts,
                avoid_words=worn,
                avoid_topics=avoid_topics,
                recommended_rhythm="expectant" if want_hook else "beat",
            )

        if ep_beats >= 1 and ep_topic:
            aff = self.affect.step(BroadcastState.SOLO_DEEPEN)
            extra_breath = room.consecutive_speech_windows >= 6
            goal = (
                f'Chat is listening quietly. Continue your story on "{ep_topic}" with a fresh concrete angle '
                "(never repeat earlier adjectives, never pretend chat just replied, never invent off-screen props)."
                if is_en
                else f"公屏正在安静听你聊，顺着刚才「{ep_topic}」自然把这段真实小故事或想法讲完整"
                "（严禁复述上一轮形容词，严禁假装公屏刚才有人回话，严禁编造画面里没演出的动作）。"
            )
            return TurnDirective(
                state=BroadcastState.SOLO_DEEPEN,
                goal_zh=goal,
                target_affect=aff,
                must_not_be_quiet=must_speak,
                ask_hook_question=want_hook,
                avoid_words=worn,
                avoid_topics=avoid_topics,
                recommended_rhythm="expectant" if want_hook else ("beat" if extra_breath else "flow"),
            )

        aff = self.affect.step(BroadcastState.SOLO_TALK)
        goal = (
            f"Chat casually with viewers about something grounded in your {scene_tag} vibe or everyday life, keeping it lively and authentic."
            if is_en
            else f"轻松自然地和直播间大家聊此刻「{scene_tag}」见闻或真实生活小事，自然带起聊天氛围。"
        )
        return TurnDirective(
            state=BroadcastState.SOLO_TALK,
            goal_zh=goal,
            target_affect=aff,
            must_not_be_quiet=True,
            ask_hook_question=want_hook,
            avoid_words=worn,
            avoid_topics=avoid_topics,
            recommended_rhythm="expectant" if want_hook else "flow",
        )
