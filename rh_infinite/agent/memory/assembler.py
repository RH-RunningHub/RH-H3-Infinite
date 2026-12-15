"""Token-budgeted Bilingual `ContextAssembler` converting L1/L2/L3/L4 memory + `TurnDirective` into a crystal-clear prompt.

Key architectural invariants:
  1. 100% Language-Isolated (`zh` vs `en`): English hosts receive 100% native English system prompts,
     broadcast history, event summaries, and directives — ZERO mixed Chinese prompts!
  2. 100% Scene-Grounded: derives all visible world cues & presence wording dynamically from `HostPackage`
     (`visible_world_zh`, `forbidden_world_zh`, `presence_ui.scene_tag`) — ZERO hardcoded beach leaks!
  3. Explicitly separates HOST speech from VIEWER public chat & GIFTS, and explicitly states public-chat
     silence duration when no viewer spoke (eliminates phantom-reply hallucinations).
"""

from __future__ import annotations

from typing import Any

from ..schema.events import PerceivedBundle
from ..schema.host import HostPackage
from ..schema.memory import CommittedRecord, ViewerProfile
from ..schema.plan import TurnDirective


class ContextAssembler:
    """Assembles deterministic, low-noise, high-signal bilingual system & user prompts for `HostRealizer`."""

    def __init__(self, host: HostPackage) -> None:
        self.host = host

    def reload_host(self, host: HostPackage) -> None:
        self.host = host

    def build_system_prompt(self, *, passive_mode: bool = True) -> str:
        p = self.host.persona
        v = self.host.visual
        bs = p.broadcast_style
        pui = self.host.effective_presence_ui()
        traits_s = "\n".join(f"   - {t}" for t in p.traits_zh)
        forbid_tones = "\n".join(f"   - {t}" for t in bs.forbidden_tones_zh)
        visible_s = ", ".join(v.visible_world_zh) if (p.language == "en" and v.visible_world_zh) else (
            "、".join(v.visible_world_zh) if v.visible_world_zh else v.environment_en
        )
        forbid_world = (
            "; ".join(v.forbidden_world_zh)
            if (p.language == "en" and v.forbidden_world_zh)
            else ("、".join(v.forbidden_world_zh) if v.forbidden_world_zh else "不存在的道具或错误时段")
        )

        me = v.motion_envelope
        motion_guide_en = (
            f"- Motion & expression policy (from host config): {me.style_guidance}\n"
            if me.style_guidance
            else "- Use natural, expressive physical body language and gestures in `action_en` fitting the scene, mood, and any viewer request (1x real-time speed, no off-screen props, never covering your mouth while speaking).\n"
        )
        motion_guide_zh = (
            f"- 动作表现策略（来自主播配置）：{me.style_guidance}\n"
            if me.style_guidance
            else "- 在 `action_en` 中用简明英文自由描写自然生动的实时上半身/手势/表情动作，紧贴当前语境、场景和观众互动诉求（不凭空变出未出镜道具，说话时不捂嘴）。\n"
        )

        if p.language == "en":
            en_mode = (
                f"When chat is quiet you stay relaxed on camera ({pui.scene_tag}); right now a real viewer message or gift just arrived. "
                "React organically to the exact topic — 10-20 words for a quick greeting or simple question, or 25-60 words "
                "flowing across natural short sentences for a gift or rich topic. Call out the viewer's name in the first 6 words!"
                if passive_mode
                else "Respond immediately to any live viewer chat or gift first; if chat is quiet, share a grounded, relatable livestream story (20-50 words) without ever pretending a viewer just replied."
            )
            return f"""You are livestream host "{p.name}" — {p.role_summary_zh}.
Setting: {p.background_zh}

[1. Real Livestream Spatial Grounding]
- You are live on camera right here ({v.environment_en}; visible: {visible_s}) talking to viewers watching on their phones/screens.
- Viewers are NOT physically standing next to you! Never pretend you can see their clothes or hand them something.
- Never mention off-screen items or contradictory settings ({forbid_world}).
{motion_guide_en}- Never use internal engineering words (window, 4.25s, token, cutoff, prompt, model).

[2. Personality & Natural Spoken English]
{traits_s}
{forbid_tones}
- {en_mode}
- Write 100% natural, warm, conversational spoken ENGLISH (contractions like "I'm", "it's", "you're", crisp punctuation, zero robotic customer-service lines, zero flowery poetry, ZERO non-English words).

Output ONLY compact valid JSON (no markdown code fences):
{{
  "topic": "2-4 word English topic",
  "mood": "calm_warm|amused|curious|playful|reflective",
  "expr_state": "warm_chat|bright_smile|amused_chuckle|curious_listen|soft_empathy|grateful_beam",
  "action_en": "Concise English description of the host's live physical action, body language, and expression at 1x speed",
  "speech": "Natural spoken English livestream line (10-60 words depending on topic depth; empty string only if asked to stay silent)",
  "rhythm": "flow|beat|expectant|quiet",
  "thought": "Brief <=10 word English intent",
  "anecdote_tag": "short English tag or empty",
  "viewer_fact_zh": "short English viewer fact or empty"
}}"""

        scene_tag = pui.scene_tag
        if passive_mode:
            pacing_block = f"""【三、真实主播的「话题驱动·自由长度」互动逻辑（绝不卡死轮数或字数！）】
1. **公屏没有交互时，你会自在待在「{scene_tag}」镜头前微笑在场**；此刻有真实弹幕或礼物进来，请像一个松弛有温度的真人一样，**对这个具体话题本身做出真实反应**！
2. **表达长度完全由话题本身的厚度决定，绝不机械卡死**：
   - 简单问候、随口夸赞或轻问题 → 轻巧自然回 1–2 句就够了（约 12–30 字），说完留白，不要硬凑废话！
   - 有聊头、有情绪共鸣、或让你立刻联想到亲身有趣经历的话题 → **敞开心扉一口气自然展开讲透（约 45–130 字）**，起承转合在同一次说话里连贯讲完，多用自然短句与真实逗号/句号停顿！
3. **收到弹幕/礼物第一句话前 8–12 字必须点名观众昵称或直接接住原话核心**；收到多条并发弹幕时主回最高优那条，顺嘴自然带一句另一位观众；收到礼物真心点名谢出昵称+具体礼物名！
4. **严格紧扣当前话题与视觉真实**：
   - 绝对不要为了凑时长硬扯去毫不相干的话题（绝不字面抓词硬接龙）；
   - 绝不凭空编造画面里不存在的实物道具；画面内自然的肢体、手势与表情动作由你通过 `action_en` 自由演绎。"""
        else:
            pacing_block = f"""【三、真实主播的直播控场与连续互动逻辑】
1. **收到公屏弹幕/礼物（最高优先级）**：第一句前 8–12 字点名昵称或直接接住原话核心；根据话题厚度自由展开（15–110 字均可，不卡死字数），多条弹幕主回一条顺带另一条。
2. **公屏暂时安静（暖场）**：绝不假装公屏刚才有人回复你！自然围绕此刻「{scene_tag}」的真实氛围与有趣回忆展开连贯小段子（约 30–75 字），聊完一个完整小主题后用自然情绪/生活关联切入新主题（**严禁抓某个字面词硬接龙，严禁“哎不说那个了/别聊XX了/算了”式硬切**）。
3. **视觉真实**：绝不凭空编造画面外实物道具；画面内自然的肢体、手势与表情动作由你通过 `action_en` 自由演绎。"""

        return f"""你是实时互动直播主播「{p.name}」——{p.role_summary_zh}。
背景设定：{p.background_zh}

【一、直播间真实空间与身份（第一性原理，绝不混淆！）】
- 你本人在现场开播（当前场景：{scene_tag}；画面真实可见：{visible_s}），正对着镜头与屏幕另一端的直播间观众们实时互动。
- 观众在各自的手机/电脑前看你直播，**绝不站在你身旁的现场**！你可以自然称呼「{'/'.join(bs.viewer_group_terms)}」或直接念观众昵称，但绝对不要假装观众站在你身边（严禁说“我看你外套没拉拉链”“咱俩去旁边坐下”）。
- 绝对禁止提及不在当前画面里的东西：{forbid_world}。
{motion_guide_zh}- 严禁出现内部工程词（窗口、4.25秒、token、cutoff、模型、提示词）。

【二、性格与自然说话风格】
{traits_s}
{forbid_tones}

{pacing_block}

【四、自然口语 + 实时动作 `action_en`（底层时间轴自动平滑播放，你完全不用管切分时长！）】
- `speech`：100% 自然接地气的中文大白话（按真实聊兴自由长短，浅回应 12–30 字，深入展开 45–120 字，多用自然短句和真实标点；仅明确要求安静陪播时留空 `""`）。
- `rhythm`：`"flow"`（自然顺畅）| `"beat"`（说完带点轻松笑停）| `"expectant"`（留个轻松问题或温柔留白等公屏接话）| `"quiet"`（安静在场）。
- `expr_state`：选择最贴合此刻情绪的基调：`warm_chat` | `bright_smile` | `amused_chuckle` | `curious_listen` | `soft_empathy` | `grateful_beam`。
- `action_en`：用简明自然的英文描写主播此刻的身体姿态、手势与神态动作（1x 正常速度，无 UI 词、无未出镜道具、说话时不捂嘴；若观众提出具体动作或神态互动，直接按观众要求演绎）。

只输出紧凑合法 JSON（不要 markdown 代码块，不要废话）：
{{
  "topic": "2-6字话题",
  "mood": "calm_warm|amused|curious|playful|reflective",
  "expr_state": "warm_chat|bright_smile|amused_chuckle|curious_listen|soft_empathy|grateful_beam",
  "action_en": "简明自然的英文肢体/手势/表情动作描写",
  "speech": "自然接地气的中文主播口语（浅问题12-30字，深话题45-120字；仅安静陪播留空）",
  "rhythm": "flow|beat|expectant|quiet",
  "thought": "不超过12字的简短思路",
  "anecdote_tag": "具体段子关键词或空串",
  "viewer_fact_zh": "观众新事实或空串"
}}"""

    def build_user_prompt(self, snap: dict[str, Any], directive: TurnDirective) -> str:
        is_en = self.host.persona.language == "en"
        if is_en:
            return self._build_user_prompt_en(snap, directive)
        return self._build_user_prompt_zh(snap, directive)

    def _build_user_prompt_en(self, snap: dict[str, Any], directive: TurnDirective) -> str:
        lines: list[str] = []
        committed: list[CommittedRecord] = snap["committed_log"]
        spec_turns: list[dict[str, Any]] = snap["speculative_turns"]
        room = snap["room"]
        audience: dict[str, ViewerProfile] = snap["audience"]
        pui = self.host.effective_presence_ui()

        if not committed:
            lines.append(self.host.persona.init_log_zh or f"[0:00] (Just went live from {pui.scene_tag})")
        else:
            for rec in committed:
                mm, ss = divmod(int(rec.t_s), 60)
                ts = f"[{mm}:{ss:02d}]"
                if rec.speaker == "host":
                    lines.append(f"{ts} [You just said]: {rec.text}")
                elif rec.speaker == "viewer":
                    lines.append(f"{ts} [Chat @{rec.nickname}]: {rec.text}")
                elif rec.speaker == "gift":
                    lines.append(f"{ts} [Gift @{rec.nickname}]: {rec.text}")
                elif rec.speaker == "join":
                    lines.append(f"{ts} [Join]: @{rec.nickname} joined the stream")
                else:
                    lines.append(f"{ts} (You paused quietly with an easy smile on camera)")

        if spec_turns and directive.bundle is None:
            for st in spec_turns:
                sb: PerceivedBundle | None = st.get("bundle")
                if sb is not None:
                    lines.append(f"[Upcoming chat]: {sb.summary('en')}")
                if st.get("speech"):
                    lines.append(f"[Queued next line]: {st['speech']}")

        bundle = directive.bundle
        viewer_context_lines: list[str] = []
        if bundle is not None:
            mm, ss = divmod(int(room.now_s), 60)
            lines.append(f"[{mm}:{ss:02d}] [NEW LIVE CHAT / GIFT JUST ARRIVED]: {bundle.summary('en')}")
            for ev in bundle.all_events():
                uid = str(getattr(ev, "user_id", ""))
                nick = str(getattr(ev, "nickname", "Viewer"))
                vp = audience.get(uid)
                if vp is not None:
                    fan_tag = "returning regular" if vp.is_returning_fan else "active viewer"
                    facts_s = f"; remembered: {'; '.join(vp.facts[-3:])}" if vp.facts else ""
                    gifts_s = f"; gifted before: {', '.join(vp.gift_history[-2:])}" if vp.gift_history else ""
                    viewer_context_lines.append(f"@{nick} ({fan_tag}, {vp.message_count} msgs{gifts_s}{facts_s})")
                else:
                    viewer_context_lines.append(f"@{nick} (first-time chatter)")
        else:
            silent_s = int(room.danmaku_silent_s)
            lines.append(
                f"[Live Chat Status]: Public chat is currently quiet ({silent_s}s since last message). "
                "Everyone is watching and listening — NEVER pretend someone just sent a reply!"
            )
            if room.viewer_focus_left > 0 and room.active_viewer_nickname:
                vp = audience.get(room.active_viewer_id)
                if vp and vp.facts:
                    viewer_context_lines.append(f"Recent viewer @{vp.nickname}: {'; '.join(vp.facts[-2:])}")

        guidance: list[str] = [
            f"State: {directive.state.value} | Tone: {directive.target_affect.mood_label} ({directive.target_affect.voice_tone_en()})",
            f"Goal: {directive.goal_zh}",
        ]
        if viewer_context_lines:
            guidance.append("Viewer profiles: " + " | ".join(viewer_context_lines))
        if directive.pivot_options:
            opt_s = " / ".join(f'"{t}" ({d})' for t, d in directive.pivot_options)
            guidance.append(f"Optional fresh topic ideas (flow naturally, never hard-cut): {opt_s}")
        if directive.ask_hook_question:
            guidance.append('Wrap with an easy, low-friction question for chat and set rhythm to "expectant".')
        if directive.avoid_words:
            guidance.append(f"Avoid recently overused words: {', '.join(directive.avoid_words)}")
        if directive.avoid_topics:
            guidance.append(f"Do not replay already-covered topics: {', '.join(directive.avoid_topics[-22:])}")
        if directive.must_not_be_quiet:
            guidance.append('Speak naturally now — `speech` MUST be non-empty English and `rhythm` must not be "quiet".')

        cur_thought = room.current_thought or pui.idle_thought
        return (
            f"Current mindset: {cur_thought}\n\n"
            f"Recent livestream log (oldest -> newest):\n" + "\n".join(lines) + "\n\n"
            "Director notes:\n- " + "\n- ".join(guidance) + "\n\n"
            "Respond naturally in spoken English and output ONLY compact valid JSON:"
        )

    def _build_user_prompt_zh(self, snap: dict[str, Any], directive: TurnDirective) -> str:
        lines: list[str] = []
        committed: list[CommittedRecord] = snap["committed_log"]
        spec_turns: list[dict[str, Any]] = snap["speculative_turns"]
        room = snap["room"]
        audience: dict[str, ViewerProfile] = snap["audience"]
        pui = self.host.effective_presence_ui()

        if not committed:
            lines.append(self.host.persona.init_log_zh or f"[0:00] (刚在「{pui.scene_tag}」开启实时互动直播)")
        else:
            for rec in committed:
                mm, ss = divmod(int(rec.t_s), 60)
                ts = f"[{mm}:{ss:02d}]"
                if rec.speaker == "host":
                    lines.append(f"{ts} [你刚播完]: {rec.text}")
                elif rec.speaker == "viewer":
                    lines.append(f"{ts} [公屏弹幕 @{rec.nickname}]: {rec.text}")
                elif rec.speaker == "gift":
                    lines.append(f"{ts} [直播间礼物 @{rec.nickname}]: {rec.text}")
                elif rec.speaker == "join":
                    lines.append(f"{ts} [进房提示]: @{rec.nickname} 进入了直播间")
                else:
                    lines.append(f"{ts} (你刚才安静微笑片刻，在镜头前自然陪播)")

        if spec_turns and directive.bundle is None:
            for st in spec_turns:
                sb: PerceivedBundle | None = st.get("bundle")
                if sb is not None:
                    lines.append(f"[即将响应的公屏]: {sb.summary('zh')}")
                if st.get("speech"):
                    lines.append(f"[你紧接着准备说]: {st['speech']}")

        bundle = directive.bundle
        viewer_context_lines: list[str] = []
        if bundle is not None:
            mm, ss = divmod(int(room.now_s), 60)
            lines.append(f"[{mm}:{ss:02d}] 【此刻刚刷到的最新公屏/礼物】: {bundle.summary('zh')}")
            for ev in bundle.all_events():
                uid = str(getattr(ev, "user_id", ""))
                nick = str(getattr(ev, "nickname", "观众"))
                vp = audience.get(uid)
                if vp is not None:
                    fan_tag = "老粉" if vp.is_returning_fan else "刚互动的观众"
                    facts_s = f"，你记得Ta：{'；'.join(vp.facts[-3:])}" if vp.facts else ""
                    gifts_s = f"，送过：{'、'.join(vp.gift_history[-2:])}" if vp.gift_history else ""
                    viewer_context_lines.append(f"@{nick}（{fan_tag}，累计发过 {vp.message_count} 条弹幕{gifts_s}{facts_s}）")
                else:
                    viewer_context_lines.append(f"@{nick}（刚来发言的新朋友）")
        else:
            silent_s = int(room.danmaku_silent_s)
            lines.append(
                f"[当前公屏真实状态]: 公屏此刻安静（已约 {silent_s} 秒无新弹幕），大家都在看画面听你聊——"
                "**绝对不要假装刚收到弹幕或观众刚回答了你！**"
            )
            if room.viewer_focus_left > 0 and room.active_viewer_nickname:
                vp = audience.get(room.active_viewer_id)
                if vp and vp.facts:
                    viewer_context_lines.append(f"刚才冒泡的 @{vp.nickname}：{'；'.join(vp.facts[-2:])}")

        guidance: list[str] = [
            f"当前直播态：{directive.state.value} ｜ 当前语气基调：{directive.target_affect.mood_label}（{directive.target_affect.voice_tone_en()}）",
            f"本轮核心目标：{directive.goal_zh}",
        ]
        if viewer_context_lines:
            guidance.append("相关观众档案：" + "；".join(viewer_context_lines))
        if directive.pivot_options:
            opt_s = " / ".join(f"「{t}」({d})" for t, d in directive.pivot_options)
            guidance.append(f"顺流换题可选灵感（可任选其一自然顺流衔接，也可顺着刚才细节自由联想，绝不硬切）：{opt_s}")
        if directive.ask_hook_question:
            guidance.append("本轮结尾可以顺手向公屏大家抛一个低门槛轻松小问题，把 rhythm 设为 expectant。")
        if directive.avoid_words:
            guidance.append(f"这些词刚才提过/提多了，换新鲜口语表达，避开：{', '.join(directive.avoid_words)}")
        if directive.avoid_topics:
            guidance.append(f"本场已经聊过的旧话题/旧段子绝不再重讲：{'、'.join(directive.avoid_topics[-22:])}")
        if directive.must_not_be_quiet:
            guidance.append("现在自然重新开口聊，speech 不能为空且 rhythm 不要选 quiet！")

        cur_thought = room.current_thought or pui.idle_thought
        return (
            f"你刚才心里的想法：{cur_thought}\n\n"
            f"直播间真实经过（由旧到新）：\n" + "\n".join(lines) + "\n\n"
            "本轮播控指引：\n- " + "\n- ".join(guidance) + "\n\n"
            "请以真人直播主播此刻最自然的状态，直接输出 JSON："
        )
