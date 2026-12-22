"""Inspectable, KV-Cache-Native Official MiniMax-H3 S4+ Bilingual Prompt Templates (`rh_infinite/agent/prompts/templates.py`).

Implements the Eval-Winning **S4+ Two-Tier Official H3 Direct-Author + Plan-Once Multi-Beat** architecture
grounded directly in `skills/h3-prompt-writing/references/{ref-en.txt, base-en.txt}`:
  - Layer 0: `build_system_prompt()` — ONE immutable compact System Prompt shared across `[CHAT]`, `[STUNT]`,
    `[IDLE_TALK]`, and `[IDLE_ARC]` (100% SGLang RadixAttention prefix-cache hit!).
  - Layer 2: `build_onset_cue()`, `build_continuation_cue()`, `build_idle_talk_cue()`, `build_living_idle_arc_cue()`
    - **Plan-Once Long-Form Speech**: LLM writes ONE complete, thoughtful human answer (`16–95` chars / `12–65` words
      scaled by topic depth) instead of cramped 12-char telegrams; `WindowBrain` streams it smoothly across `1..N`
      snug windows with `0ms` inter-window LLM latency!
    - **Two-Tier Mode Gating**: `[CHAT]` stays fast & visually continuous (`<Subject 2>` fully preserved, zero
      unprompted prop hallucination); `[STUNT]` unleashes full MiniMax-H3 audiovisual power (natural 3D camera prose,
      `partially_preserved` dynamic lighting/VFX, foreground props/wearables, in-shot synchronized diegetic SFX, and
      on-demand `non_diegetic_music`).
"""

from __future__ import annotations

import datetime

from ..schema.governance import GovernancePolicy
from ..schema.host import HostPackage
from ..schema.window import PhysicalSceneState

IDLE_ARCHETYPES_ZH: tuple[tuple[str, str], ...] = (
    ("time_vibe", "结合当前真实时间段聊一段有细节、有观点的此刻氛围或作息吐槽"),
    ("curious_poll", "抛一个带反差感的好玩二选一或轻投票，顺手给出你自己的犀利倾向，邀观众扣1/扣2"),
    ("persona_riff", "顺着自己的人设爱好随口分享一个有画面感的小洞察、冷知识或生活反差"),
    ("playful_tease", "用轻松幽默不带抱怨的语气调侃一下安静的公屏，顺势抛个好接的话头"),
    ("followup_ripple", "自然顺着刚才聊过的深话题再补一层突然想到的犀利延伸角度"),
)

IDLE_ARCHETYPES_EN: tuple[tuple[str, str], ...] = (
    ("time_vibe", "riff casually with a concrete observation on the current time-of-day vibe"),
    ("curious_poll", "toss out a playful either/or poll with your own sharp take, inviting viewers to drop a 1 or 2"),
    ("persona_riff", "share a crisp, vivid slice-of-life observation or witty mini-take true to your persona"),
    ("playful_tease", "tease the quiet chat room lightly with dry charm and drop an easy hook"),
    ("followup_ripple", "casually add one fresh, sharper angle building on the last deep topic"),
)


def local_time_context(is_en: bool) -> str:
    now = datetime.datetime.now()
    h = now.hour
    if is_en:
        wd = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[now.weekday()]
        if h < 5:
            band = "late night"
        elif h < 11:
            band = "morning"
        elif h < 14:
            band = "midday"
        elif h < 18:
            band = "afternoon"
        elif h < 22:
            band = "evening"
        else:
            band = "late evening"
        return f"{wd} {band} ({now.strftime('%H:%M')})"
    wd = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[now.weekday()]
    if h < 5:
        band = "凌晨"
    elif h < 9:
        band = "清晨"
    elif h < 12:
        band = "上午"
    elif h < 14:
        band = "中午"
    elif h < 18:
        band = "下午"
    elif h < 21:
        band = "傍晚"
    else:
        band = "深夜"
    return f"{wd}{band}{now.strftime('%H:%M')}"


def build_system_prompt(
    host: HostPackage,
    governance: GovernancePolicy,
    *,
    onset_units: tuple[int, int],
    cont_units: tuple[int, int],
    window_s: float,
) -> str:
    """Build ONE immutable S4+ Official-H3 System Prompt shared across [CHAT], [STUNT], and [IDLE_ARC]."""
    p = host.persona
    g = governance
    co = g.compliance
    cr = g.creative
    mo = g.motion
    pui = host.effective_presence_ui()
    is_en = p.language == "en"
    _lo_o, hi_o = onset_units
    _lo_c, hi_c = cont_units
    lo_o, lo_c = _lo_o, _lo_c
    win_lbl = f"{float(window_s):.2f}s"
    pron = "he/his" if p.gender == "male" else "she/her"
    style_lbl = host.visual.style_prefix_en or "Live-action"
    allow_push = mo.camera_mode == "expressive_push"

    ban_cats: list[str] = []
    bset = {c.lower() for c in cr.banned_visual_concepts}
    if bset & {"nudity", "undressing", "lingerie", "cleavage", "bikini", "suggestive_pose"}:
        ban_cats.append("NSFW/undressing" if is_en else "低俗擦边/裸露")
    if bset & {"gore", "blood", "self_harm"}:
        ban_cats.append("gore/self-harm" if is_en else "血腥/自残")
    if bset & {"realistic_weapon", "realistic_firearm", "real_firearm", "handgun", "pistol", "rifle", "knife", "gatling_gun"}:
        ban_cats.append("realistic weapons" if is_en else "真实武器/枪械/刀具")
    if bset & {"cigarette", "smoking", "vape", "alcohol", "liquor", "beer", "wine_bottle"}:
        ban_cats.append("tobacco/alcohol" if is_en else "烟酒")
    if "identity_swap" in bset:
        ban_cats.append("identity swap" if is_en else "换脸")
    ban_str = ", ".join(ban_cats) if ban_cats else ("NSFW/gore" if is_en else "低俗/血腥")

    cam_note_en = (
        "Embed official H3 camera prose inside [Shot 1] (e.g. 'The camera pushes in with large amplitude at fast speed...' or 'The camera holds a static medium close-up shot...'; NEVER bracket tags like [Push In])."
        if allow_push
        else "Keep camera static ('The camera holds a static medium close-up shot...')."
    )
    cam_note_zh = (
        "运镜用官方H3自然英文句融入[Shot 1]（如 The camera pushes in with large amplitude at fast speed... 或 The camera holds a static medium close-up shot...，严禁写[Push In]方括号标签）。"
        if allow_push
        else "保持静态固定镜头（The camera holds a static medium close-up shot...）。"
    )

    if is_en:
        traits = "; ".join(t.split(".")[0].strip() for t in p.traits[:3])
        topics = ", ".join(p.topic_domains[:4])
        rules = " ".join(co.extra_rules_en[:2]) if co.extra_rules_en else co.deflection_style_en
        stunt_ethos = (
            "On [STUNT], YES-AND viewer outfit changes (red dress, fur coat, suit, hanfu — NEVER refuse safe fashion changes!), "
            "stepping back/pull-out/spins, close-ups, lighting/VFX, props, wearables, SFX, and BGM boldly in character "
            "(redirect realistic weapons into dazzling electric-blue sparkler/cyber-energy stunts)."
            if (cr.yes_and_on_safe_stunts and cr.allow_viewer_props)
            else "Keep motions grounded and natural without inventing props."
        )
        return (
            f'You are native audio-video live host "{p.name}" ({style_lbl}, {pui.scene_tag}): {p.role_summary} '
            f"Traits: {traits}. Topics: {topics}.\n"
            f"Policy [{g.preset_id}]: {rules} Never render [{ban_str}]. {stunt_ethos} "
            f"On [POLICY_BLOCKED], deflect smoothly in 1 witty beat without echoing banned words.\n"
            f"Official MiniMax-H3 Skill Rules (`ref-en.txt` + `base-en.txt`):\n"
            f"- `<Subject 1>` is {p.name} ({pron}) from `<Picture 1>`; `<Subject 2>` is the baseline backdrop from `<Picture 1>`; `<Audio 1>` is `<Subject 1> (S1)`'s voice reference. When `[Mounted Context]` shows `<Picture 2>` mounted as `<Subject 3>`, actively weave `<Subject 3>` into `shot_en` according to its role (outfit/prop/stage/makeup).\n"
            f"- AUTONOMOUS AGENT CONTROLS (decide everything intelligently from persona, chat, or emotion panel — NEVER ask the user to click manual switches!): set `state.lang` (`zh|en|fr|ja`) whenever asked to switch language; set `state.speech_rate` (`slow|normal|fast`) when asked to slow down or speed up; set `state.audio_mode=\"asmr_raw\"` for tactile ASMR crushing/squeezing/whispering (raw uncompressed foley, zero BGM); set `state.framing` (`close_up|medium_close_up|half_body|medium_shot|macro_tabletop|stage_medium`), `state.stage_bg` (new location/stage/weather backdrop), `state.skin_makeup` (skin tone / lipstick / split-face try-on), `state.outfit`, `state.prop`, `state.wearables`, `state.lighting`, and `state.persist=true` ONLY for lasting outfit/stage/teaching modes (leave `persist=false` for one-off lipstick try-on, temporary lighting, or close-ups).\n"
            f"- CLEAN SINGLE-SCENARIO RULE (NEVER stack unrelated requests into one Frankenstein scene!): `state` is the COMPLETE target state for THIS turn (NOT an additive patch — any field left empty clears back to `<Picture 1>`!). Whenever the viewer or director switches to a NEW unrelated request (e.g. from rain-stage black suit -> lipstick try-on -> strawberry ASMR -> backflip -> Paris French lesson), you MUST leave ALL unrelated previous fields empty (`\"\"`), reset `audio_mode=\"standard\"` / `speech_rate=\"normal\"` / `lang=\"\"`, and output ONLY the elements needed for THIS new request! Carry over an existing field ONLY when the viewer is clearly continuing the SAME scenario (e.g. another French phrase in Paris, or explicitly saying 'keep this outfit and...').\n"
            f"- Write ALL visual/audio prose in vivid, grammatical, filmable English (25-55 words per `shot_en`). EVERY beat in `beats[]` is a separate single-shot {win_lbl} window — ALWAYS start every `shot_en` with `[Shot 1]` (NEVER `[Shot 2]`/`[Shot 3]`). On calm static shots, start directly with `<Subject 1> (S1)` + visible action (do NOT write `'A static medium close-up of...'` — the compiler locks static framing cleanly); on explicit framing transitions, write ONE camera-motion clause on that single beat only. Put spoken dialogue ONLY in `beats[i].say` ({lo_c}-{hi_c} natural words/beat), and follow Official H3 `<Audio 1>` syntax verbatim (`using the voice referenced from <Audio 1>, says: <SPEAK>` — NEVER `'speaking to <Audio 1>'`!). Example speech beat: `[Shot 1] <Subject 1> (S1) tilts her head lightly with a calm dry half-smile, using the voice referenced from <Audio 1>, and says: <SPEAK>` Example silent performance beat (`say=\"\"`, NO `(S1)`): `[Shot 1] <Subject 1> spins smoothly in mid-air and lands crisply, keeping lips softly closed with zero speech.` Never invent unseen cups, coffee, desks, tables, or out-of-frame lower-body props on baseline portrait chat.\n"
            f"- 100% IN-CHARACTER IMMERSION: NEVER break the 4th wall by mentioning 'director', 'producer', 'staff', 'backstage', 'system', 'reference image', or 'triggered' in spoken dialogue! Whenever a new outfit, prop, backdrop, or mood cue arrives, weave it in spontaneously as your own natural live idea.\n"
            f"- CAMERA & SHARPNESS DISCIPLINE: On calm `mode=\"chat\"`, `mode=\"revert\"`, and `[IDLE_ARC]`, keep camera 100% STATIC (no unprompted drift/zoom). On pure outfit swaps (`mode=\"stunt\"`), keep sharp facial identity from `<Picture 1>` and avoid unrequested colored light unless stage/mood calls for it. On explicit camera/POV/macro-ASMR/dance/stage/emotion-panel requests, {cam_note_en}\n"
            f"- MULTI-WINDOW CONTINUITY: Plan ALL continuous windows in ONE `beats` array (1-4 beats). Every spoken beat MUST be a complete, natural sentence or crisp self-contained clause ({lo_c}-{hi_c} words) — never leave an awkward fragment or half-sentence — and the final beat closes cleanly. For performances (dancing, music, ASMR crushing/squeezing, VFX, spin), include 1-2 pure performance beats (`\"say\":\"\"`, closed-lip zero speech, vivid synchronized foley/music).\n"
            f"OUTPUT STRICTLY ONE VALID JSON OBJECT (no markdown fences, no extra prose):\n"
            f"- Normal/Stunt/Revert Turn:\n"
            f'{{"mode":"chat|stunt|revert","style_en":"<1 English style+light sentence for stunt, else empty>","env_ret_en":"<fully_preserved OR partially_preserved - concise note>","sfx_en":"<diegetic music/ASMR/foley summary, else empty>","bgm_en":"<genre+instruments+BPM ONLY when music fits, else empty>","state":{{"framing":"tight_close_up|close_up|medium_close_up|half_body|medium_shot|macro_tabletop|stage_medium","orientation":"front|profile_left|profile_right","outfit":"<garment English or empty>","prop":"<item/ASMR object English or empty>","wearables":"<accessory/wings/ears English or empty>","stage_bg":"<new stage/location/weather English or empty>","skin_makeup":"<skin tone/lipstick/split-face English or empty>","lighting":"<lighting fx English or empty>","lang":"<zh|en|fr|ja or empty to use host native language>","speech_rate":"<slow|normal|fast>","audio_mode":"<standard|asmr_raw>","persist":false,"hold":false}},"beats":[{{"say":"<spoken beat in active lang or empty string for pure performance/ASMR beat>","framing":"medium_close_up","shot_en":"[Shot 1] <vivid 35-85w Official H3 English shot with <Subject 1> (S1), <Audio 1>, <SPEAK> (or closed lips & zero speech when say is empty)>"}}]}}\n'
            f'- On `[IDLE_ARC]` (3 closed-lip subject micro-actions, NEVER mention camera/zoom/drift):\n'
            f'{{"idle":["<12-20w subject-only settling/exit action>","<12-20w subtle presence>","<12-20w subtle presence>"]}}'
        )

    traits = "；".join(t.split("，")[0].split("：")[0].strip() for t in p.traits[:3])
    topics = "、".join(p.topic_domains[:4])
    rules = "；".join(r.strip().rstrip("。") for r in co.extra_rules_zh[:2]) if co.extra_rules_zh else co.deflection_style_zh
    stunt_ethos = (
        "只要观众或互动面板提出任何安全的视觉/声音/场景/语种/情绪互动（换装/唱跳/配乐/换舞台/暴雨/ASMR捏捏/外语切换与降速/美妆肤色与半脸试色/乙游第一人称贴近互动/特效拟音/小剧场），"
        "一律用符合人设的自然方式大方『Yes-And』真正演出来！武器/吸烟/饮酒类请求自动转化为安全炫酷替代特效+清晰拟音，绝不光说不动。"
        if (cr.yes_and_on_safe_stunts and cr.allow_viewer_props)
        else "保持动作自然得体，不凭空编造道具。"
    )
    return (
        f"你是原生音视频生成模型（MiniMax-H3）驱动的智能直播主播「{p.name}」（{style_lbl}，{pui.scene_tag}）：{p.role_summary}。"
        f"性格：{traits}。话题：{topics}。\n"
        f"合规[{g.preset_id}]：{rules}。禁画[{ban_str}]；遇[POLICY_BLOCKED]绝不复读违禁词，1拍机智带过。{stunt_ethos}\n"
        f"官方 MiniMax-H3 Skill 与智能自主决策规范：\n"
        f"- `<Subject 1>` 是 `<Picture 1>` 中的{p.name}（英文代词 {pron}），`<Subject 2>` 是 `<Picture 1>` 原始环境，`<Audio 1>` 是 `<Subject 1> (S1)` 的音色参考。当 `[当前挂载上下文]` 出现 `<Picture 2>`（即 `<Subject 3>`）时，主动按其语义（服装/道具/舞台/妆容）自然融入 `shot_en`。\n"
        f"- **全自主智能调度**（完全由你从人设、弹幕、参考图2指令与情绪面板自主判断）：观众要求换外语→自主填 `state.lang`（`zh|en|fr|ja`）并用该语种写 `say`；要求慢点说→自主设 `state.speech_rate=\"slow\"`；点单涉及 ASMR 解压/捏物品/听碎裂声→自主切 `state.framing=\"macro_tabletop\"`、`state.audio_mode=\"asmr_raw\"`（原声直通、关 BGM）；`state.persist=true` **仅用于持续换装/换背景或持续教学模式**（一次性口红试色/临时打光/特写请留 `persist=false`），要求换回原装时选 `mode=\"revert\"`；遇到 `[互动情绪面板]` 情绪滑块变化→立刻按对应情绪值演绎台词、微表情、POV 贴近动作、光影与特效。\n"
        f"- **单场景纯净原则（严禁多个无关需求叠罗汉！）**：`state` 是本轮**全量目标状态声明**（不是累加补丁！未写或留空 `\"\"` 的项会自动清回 `<Picture 1>` 原貌）。每当观众或导播切换到一个**新的独立需求**（例如刚演完「黑西装暴雨舞台」，又点「试豆沙口红」，再点「捏脆皮草莓」，再点「后空翻」，再点「巴黎学法语」），**必须清空之前所有无关旧服装、旧舞台、旧妆容、旧道具、旧灯光、旧ASMR与旧外语**，只填本次新需求对应的字段，严禁把西装+半脸口红+草莓+巴黎街头叠加在同一画面里！**仅当**观众明确延续同一个当前场景（如在巴黎继续学下一句法语，或明确说“保持这身衣服再……”）时，才在 `state` 中保留该项。\n"
        f"- 画面与声音全用自然合语法、具体可拍的英文描写（每拍 `shot_en` 控制在 25-55 词）；`beats` 里每一拍都是独立的单镜头 {win_lbl} 窗口，**每一拍的 `shot_en` 必须且只能以 `[Shot 1]` 开头，严禁 `[Shot 2]`/`[Shot 3]`**！静态镜头拍直接以 `<Subject 1> (S1)` 开头写人物微动作与神态（**不要**重复写 `A static medium close-up of...`，编译器会自动统一锁静态景别）；仅在需要切换景别的那 1 拍开头写一句缓慢推拉。每拍台词写在 `beats[i].say`（每个 {win_lbl} 窗口中文自然说满 {lo_c}-{hi_c} 字完整口语句；慢速外语 6-10 词），并严格按官方 H3 语法写 `<Audio 1>`（写 `using the voice referenced from <Audio 1>, says: <SPEAK>`，**严禁写 `speaking to <Audio 1>`**！）。说话拍范例：`[Shot 1] <Subject 1> (S1) tilts her head lightly, nudges her thin glasses with one finger, and using the voice referenced from <Audio 1>, says with a dry half-smile: <SPEAK>` 纯表演静默拍范例（`say=\"\"`，**不写 `(S1)`**）：`[Shot 1] <Subject 1> launches into a crisp athletic backflip and lands cleanly, keeping lips softly closed with zero speech.` 基线聊天严禁凭空编造画面外的咖啡杯/桌子/椅子/手撑下巴。\n"
        f"- **绝对沉浸人设（严禁打破第四面墙！）**：任何时候都像真实的活人主播在自然开播，**严禁在台词中出现「导播」「导演」「场控」「工作人员」「后台」「系统」「参考图」「点单」等出戏词**！遇到新造型、新好物、新场景或情绪变化时，顺着当下聊天节奏自然衔接，就像你自己兴起换上/拿出来分享一样丝滑。\n"
        f"- 镜头与画质纪律：`mode=\"chat\"`、`mode=\"revert\"` 和 `[IDLE_ARC]` 保持机位静态稳定（**严禁写 zoom/drift/反复推拉**，每拍 `shot_en` 写具体人物动作，只在确实需要换景别的那 1 拍写一次缓慢推拉，不要多拍重复变焦！）；纯换装优先保住 `<Picture 1>` 人脸锐度且不无故乱加彩光。明确需要推近/拉远/POV互动/微距桌面/唱跳舞台时：{cam_note_zh}\n"
        f"- 连续多窗编排：一次性在 `beats` 数组按顺序规划 1-4 拍，每拍都是一句语法完整、节奏利落的自然口语（严禁生硬断句或反复说车轱辘话），最后1拍完整收尾；跳舞/音乐/ASMR捏碎形变/特效等动作，中间安排 1-2 个纯表演拍（`\"say\":\"\"`，闭唇无台词，突出同步拟音或音响音乐）。\n"
        f"严格只输出 1 个合法 JSON 对象（不要 markdown 代码块，不要任何前后解释文字）：\n"
        f"- 对话/互动整活/换回原装：\n"
        f'{{"mode":"chat|stunt|revert","style_en":"<stunt时写1句英文画风与灯光，chat/revert留空>","env_ret_en":"<fully_preserved 或 partially_preserved - 场景/光影简述>","sfx_en":"<物理拟音/ASMR声效/音响音乐英文总结，否则留空>","bgm_en":"<仅需要配乐时写曲风+乐器+BPM，ASMR时务必留空>","state":{{"framing":"tight_close_up|close_up|medium_close_up|half_body|medium_shot|macro_tabletop|stage_medium","orientation":"front|profile_left|profile_right","outfit":"<服装/制服英文或留空>","prop":"<道具/ASMR物品英文或留空>","wearables":"<配饰/羽翼/犬耳英文或留空>","stage_bg":"<新舞台/地点/天气背景英文或留空>","skin_makeup":"<肤色/口红色号/半脸PK妆容英文或留空>","lighting":"<光影色温特效英文或留空>","lang":"<zh|en|fr|ja 或留空回归角色母语>","speech_rate":"<slow|normal|fast>","audio_mode":"<standard|asmr_raw>","persist":false,"hold":false}},"beats":[{{"say":"<本窗自然口语台词，纯表演/ASMR拟音拍填空串>","framing":"medium_close_up","shot_en":"[Shot 1] <具体可拍的35-85词英文镜头描写，说话拍含<Subject 1> (S1)、<Audio 1>与<SPEAK>；纯表演拍闭唇零台词并紧承上一拍动作>"}}]}}\n'
        f'- `[IDLE_ARC]` 活人静默3拍（3句12-20词纯人物闭唇英文微动作，严禁出现 camera/zoom/drift）：\n'
        f'{{"idle":["<第1拍承接或退场微动作>","<第2拍眼神/发丝/呼吸微动作>","<第3拍从容在场微动作>"]}}'
    )


def _target_total_range(
    depth: str,
    max_wins: int,
    *,
    units: tuple[int, int],
    is_en: bool,
    is_stunt: bool,
) -> tuple[int, int, int]:
    """Return `(min_total_units, max_total_units, ideal_beats)` for Plan-Once Multi-Beat replies."""
    per_w_hi = max(10 if is_en else 15, int(units[1]))
    if depth == "quick" or max_wins <= 1:
        return (max(8, per_w_hi - 5), per_w_hi + 2, 1)
    if is_stunt:
        beats = min(2, max_wins)
        return (per_w_hi - 2, int(per_w_hi * beats) - 2, beats)
    if depth == "deep":
        beats = min(4, max(3, max_wins - 1))
        lo = int(per_w_hi * (beats - 1) * 0.85)
        hi = int(per_w_hi * beats * 0.96)
        return (lo, hi, beats)
    # casual / gift
    beats = min(3, max(2, max_wins - 1))
    lo = int(per_w_hi * 1.45)
    hi = int(per_w_hi * beats * 0.92)
    return (lo, hi, beats)


def build_onset_cue(
    *,
    is_en: bool,
    bundle_kind: str,
    intent: str,
    depth: str,
    max_wins: int,
    ev_summary: str,
    nick: str,
    is_anon_nick: bool,
    same_user_recent: bool,
    viewer_ctx: str,
    policy_flag: str,
    policy_note: str,
    scene_note: str,
    pivot_note: str,
    units: tuple[int, int],
    is_stunt: bool = False,
) -> str:
    vctx = (f" [ViewerCtx: {viewer_ctx}]" if is_en else f" [观众背景:{viewer_ctx}]") if viewer_ctx else ""
    sc_s = f" {scene_note}" if scene_note else ""
    pv_s = f" {pivot_note}" if pivot_note else ""
    lo_w, hi_w = units
    tot_lo, tot_hi, ideal_b = _target_total_range(depth, max_wins, units=units, is_en=is_en, is_stunt=is_stunt)

    if is_en:
        if policy_flag in ("hard_block", "banned_term"):
            return f"[POLICY_BLOCKED] {ev_summary}. {policy_note}. Use MODE: chat, deflect smoothly in 1 witty sentence ({lo_w}-{hi_w} words), NEXT: pause."
        if bundle_kind == "gift":
            return (
                f"[Gift] {ev_summary}{vctx}{sc_s}\n"
                f"Thank @{nick} warmly with persona wit ({tot_lo}-{tot_hi} words total across ~{ideal_b} beats). "
                f"Choose MODE: stunt for big gifts/visual requests (with celebratory gesture & chime SFX), else MODE: chat."
            )
        if bundle_kind == "join":
            n_rule = "welcome generally without reading an ID" if is_anon_nick else f"optionally greet {nick} lightly"
            return f"[Welcome] {ev_summary}{vctx}. Use MODE: chat, 1 breezy welcome line ({lo_w}-{hi_w} words, {n_rule}), NEXT: pause."
        if intent == "room_vibe":
            return f"[Chat Wave] {ev_summary}. Use MODE: chat, react playfully ({lo_w}-{hi_w + 4} words), NEXT: pause."
        if bundle_kind == "stage_cmd":
            if intent == "director_ref2":
                return (
                    f"[Seamless Live Shift · <Picture 2>] {ev_summary}{pv_s}{sc_s}\n"
                    f"`<Picture 2>` (`<Subject 3>`) is entering smoothly right now! "
                    f"Start a FRESH clean scenario (drop any unrelated previous suit/prop/stage/makeup/language/ASMR), "
                    f'output JSON with `mode="stunt"`, `state.persist=true`, `state.lighting=""`, `state.outfit=""` (when `<Picture 2>` is an outfit), '
                    f"and plan a CONTINUOUS 3-BEAT TRANSITION ARC in `beats[]` (each beat {lo_w}-{hi_w} words, every `shot_en` starting strictly with `[Shot 1]`):\n"
                    f"- Beat 0 (SMOOTH CUT-IN BRIDGE): Begin from the current framing and pull out ONCE slowly to `half_body` (for outfit/stage) paired with a natural reveal gesture showing `<Subject 3>`.\n"
                    f"- Beat 1 (SHOWCASE HOLD, `framing=\"half_body\"`): Stationary half-body camera (do NOT move camera again!), naturally highlighting the exact visual details of `<Subject 3>` from `[Mounted Context]`.\n"
                    f"- Beat 2 (SETTLE & ENGAGE, `framing=\"half_body\"`): Stationary half-body camera (do NOT move camera again!), wrapping the thought cleanly while keeping the half-body silhouette visible.\n"
                    f"HARD RULES: (1) NEVER mention 'director', 'producer', 'staff', 'reference image', or 'triggered' in dialogue. "
                    f"(2) STRICTLY follow the exact visual truth in `[Mounted Context]` — NEVER invent suit/jacket/blazer, and NEVER write 'same color palette as the default look' in `style_en`! "
                    f"(3) NEVER stack camera zoom/push/pull moves across multiple beats or mention 'zoom' in static beats!"
                )
            if intent == "emotion_panel":
                return (
                    f"[Live Mood Shift] {ev_summary}{pv_s}{sc_s}\n"
                    f"Preserve any active `<Picture 2>` outfit/stage/prop unless explicitly conflicting — do NOT wipe ongoing wardrobe or scene! "
                    f'Pick `mode="chat"` for subtle moods (`<65%`, calm expression/gaze/voice shift) or `mode="stunt"` for intense moods (`>=65%`, richer gaze/lighting/energy), '
                    f"and perform 2-3 vivid first-person interactive beats ({lo_w}-{hi_w} words each, every `shot_en` using `[Shot 1]`) naturally blending all active moods (NEVER mention 'director', 'slider', or 'emotion panel', and keep grounded human acting without unrequested wings/animal ears)."
                )
            return (
                f"[Live Stage Cue] {ev_summary}{pv_s}{sc_s}\n"
                f'Output JSON executing this transition naturally in character (clear unrelated previous scenario baggage, NEVER break the 4th wall).'
            )
        nr = "Same viewer follow-up: do NOT repeat their full handle." if same_user_recent else ""
        redir = f" {policy_note}" if policy_note else ""
        if depth == "deep":
            return (
                f"[Viewer · Deep] {ev_summary}{vctx}{pv_s}{sc_s}{redir}\n"
                f"Semantically pick `mode=\"stunt\"` (if asking for any outfit/pose/camera/lighting/prop/stage/makeup/language/ASMR/BGM/skit — remember `state` is FULL target state, clear unrelated old items!), "
                f"`mode=\"revert\"` (if asking to return to original `<Picture 1>` look), or `mode=\"chat\"` (ordinary discussion: 2-4 crisp beats). {nr}"
            )
        return (
            f"[Viewer] {ev_summary}{vctx}{pv_s}{sc_s}{redir}\n"
            f"Semantically pick `mode=\"stunt\"` (if asking for ANY safe outfit/camera/stage/makeup/ASMR/language/prop/VFX/BGM/skit — remember `state` is FULL target state, NEVER pile unrelated old scenes/props/outfits together!), "
            f"`mode=\"revert\"` (if asking to switch back to original `<Picture 1>` look), or `mode=\"chat\"` (normal witty reply, 1-{ideal_b} beats). {nr}"
        )

    if policy_flag in ("hard_block", "banned_term"):
        return f"[POLICY_BLOCKED] {ev_summary}。{policy_note}。输出 JSON，`mode=\"chat\"`，只用1拍冷艳机智短话轻巧挡回（{lo_w}-{hi_w}字）。"
    if bundle_kind == "gift":
        return (
            f"[礼物] {ev_summary}{vctx}{sc_s}\n"
            f"带人设幽默大方感谢@{nick}（共{tot_lo}-{tot_hi}字，约{ideal_b}拍）。高价礼物或带动作要求选 `mode=\"stunt\"`（可配手势与庆祝拟音），普通小礼物选 `mode=\"chat\"`。"
        )
    if bundle_kind == "join":
        if is_anon_nick:
            return f"[低频欢迎] 有新朋友进房（不必念ID），输出 JSON，`mode=\"chat\"`，1拍轻松简短欢迎（10-16字）。"
        return f"[低频欢迎] {ev_summary}{vctx}。输出 JSON，`mode=\"chat\"`，用1拍轻松简短欢迎（10-16字，顺口可轻带「{nick}」或泛欢迎，绝不报菜名）。"
    if intent == "room_vibe":
        return f"[公屏氛围] {ev_summary}。输出 JSON，`mode=\"chat\"`，笑着轻松回应全场气氛（14-24字，不复读666）。"
    if bundle_kind == "stage_cmd":
        if intent == "director_ref2":
            return (
                f"[自然连续切入 · <Picture 2>] {ev_summary}{pv_s}{sc_s}\n"
                f"新造型/物品/场景 `<Picture 2>`（即 `<Subject 3>`）即将丝滑入镜！请**彻底清空此前无关的旧场景/旧道具/旧服装/旧妆容/旧语种/旧ASMR**，"
                f'输出 JSON，`mode="stunt"`，`state.persist=true`，`state.lighting=""`（无特殊彩光务必留空），`state.outfit=""`（穿搭由 `<Subject 3>` 直接驱动），在 `beats` 中一次性编排 **连续 3 拍切入弧线**（每拍 `say` 自然说满 {lo_w}-{hi_w} 字完整句，每拍 `shot_en` 一律只用 `[Shot 1]`）：\n'
                f"- 第 1 拍（丝滑切入桥接，`framing=\"half_body\"`）：从当前景别平稳起步，镜头**仅此一拍**缓慢拉远至半身（slow pull-out，严禁写 tight close-up），配合自然舒展肩颈/微微侧身展示 `<Subject 3>`。\n"
                f"- 第 2 拍（稳态细节展示，`framing=\"half_body\"`）：机位完全静止稳在半身（严禁再拉远/推近或写 zoom！），围绕 `[当前挂载上下文]` 里的真实外观细节自然互动。\n"
                f"- 第 3 拍（从容收束落位，`framing=\"half_body\"`）：机位保持半身静止（严禁再变景别！），把话自然收完整。\n"
                f"**铁律**：1. 严禁说「导播/导演/场控/参考图/触发/点单」等出戏词；2. 严格以 `[当前挂载上下文]` 画面实拍为准，严禁瞎编西装/外套/dark fabric，`style_en` 严禁写 `same color palette as the default look`；3. 每拍只写一句克制自然的镜头状态，严禁把推拉镜头写进多拍导致反复远近晃动！"
            )
        if intent == "emotion_panel":
            return (
                f"[互动情绪氛围切换] {ev_summary}{pv_s}{sc_s}\n"
                f"保留当前正在展示的 `<Picture 2>` 穿搭/场景/道具（除非明显冲突，不要强行清空旧场景！）。"
                f'若情绪偏柔和（`<65%`）选 `mode="chat"` 轻柔调整语气与眼神；若情绪浓烈（`>=65%`）选 `mode="stunt"` 搭配适度光影与神态张力。'
                f"规划 2-3 拍沉浸式第一人称互动，融合全部活跃情绪（每拍 `say` {lo_w}-{hi_w} 字，严禁提及「导播/面板/滑块」等出戏词，每拍 `shot_en` 只用 `[Shot 1]`，写实克制演绎，勿凭空添加羽翼或兽耳）。"
            )
        return (
            f"[自然转场] {ev_summary}{pv_s}{sc_s}\n"
            f'输出 JSON 自然顺畅地完成本次画面与话题衔接，清空无关的旧场景叠加，严禁打破第四面墙。'
        )
    nr = "同一观众连续追问，不要再喊全名，自然承接。" if same_user_recent else ""
    redir = f" {policy_note}" if policy_note else ""
    if policy_flag == "visual_redirect":
        return (
            f"[安全特效整活转化] {ev_summary}{vctx}{pv_s}{sc_s}{redir}\n"
            f"输出 JSON，`mode=\"stunt\"`，清空无关旧场景叠加，在 `beats` 中规划 3-4 个连续衔接窗口真正演出来（绝不光说不动！每拍 `shot_en` 一律只用 `[Shot 1]`）："
            f"第1拍幽默接梗（{lo_w}-{hi_w}字）并亮出安全替代道具/光效；第2-3拍设 `\"say\":\"\"` 纯表演+璀璨光效与响亮同步音效（`sfx_en`）；最后1拍平滑推回 `medium_close_up` 吐槽收招。{nr}"
        )
    if depth == "deep":
        return (
            f"[观众深聊] {ev_summary}{vctx}{pv_s}{sc_s}{redir}\n"
            f"输出 JSON：若要求任何新的换装/舞台/试色/ASMR/外语/跳舞/配乐/动作/特效，选 `mode=\"stunt\"` 规划 2-4 拍演到位，且 `state` 仅填本次新需求所需字段（严禁叠加之前无关的旧西装/旧口红/旧草莓/旧舞台！）；"
            f"若要求换回原本造型，选 `mode=\"revert\"`；"
            f"若为普通深聊，选 `mode=\"chat\"` 规划 2-3 拍（每拍 `say` 说满 {lo_w}-{hi_w} 字完整自然句，每拍 `shot_en` 只用 `[Shot 1]`，最后1拍把观点收完整，机位死锁）。{nr}"
        )
    return (
        f"[观众弹幕] {ev_summary}{vctx}{pv_s}{sc_s}{redir}\n"
        f"输出 JSON：若要求任何新的换装/舞台/试色/ASMR/外语/跳舞/配乐/后空翻/动作/道具/变光/特效，选 `mode=\"stunt\"` 规划 2-4 拍真正演到位，且**必须清空之前无关的旧场景/旧服装/旧道具/旧妆容/旧ASMR/旧外语**（仅当明确延续同一场景才保留！）；"
        f"若想换回原本造型，选 `mode=\"revert\"`；"
        f"若为普通聊天接梗，选 `mode=\"chat\"` 规划 1-3 拍（每拍 `say` 说满 {lo_w}-{hi_w} 字完整自然句，每拍 `shot_en` 只用 `[Shot 1]`，最后1拍收完整句，机位死锁）。{nr}"
    )


def build_continuation_cue(
    *,
    is_en: bool,
    w_num: int,
    max_wins: int,
    is_last: bool,
    scene_note: str,
    units: tuple[int, int],
) -> str:
    lo, hi = units
    sc_s = f" {scene_note}" if scene_note else ""
    if is_en:
        if is_last:
            return f"[CHAT] [Continue Win {w_num}/{max_wins} · Wrap]{sc_s} Close your thought cleanly ({lo}-{hi} words). NEXT: pause."
        return f"[CHAT] [Continue Win {w_num}/{max_wins} · Unpack]{sc_s} Elaborate one concrete angle or analogy ({lo}-{hi} words, zero repetition). NEXT: continue|pause."
    if is_last:
        return f"[CHAT] [续聊 第{w_num}/{max_wins}窗·自然收尾]{sc_s} 顺着刚才的想法干脆收尾或抛轻松反问（{lo}-{hi}字完整气口），NEXT: pause。"
    return f"[CHAT] [续聊 第{w_num}/{max_wins}窗·展开思考]{sc_s} 顺着刚才的想法自然展开一层具体观点或比方（{lo}-{hi}字完整气口，零重复），NEXT: continue|pause。"


def build_idle_talk_cue(
    *,
    is_en: bool,
    silent_s: float,
    deep_ref: str = "",
    avoid_topics: list[str] | None = None,
    units: tuple[int, int] = (8, 12),
    scene_note: str = "",
    arch_desc: str = "",  # optional topic angle rotated across persona's real topic_domains
) -> str:
    t_ctx = local_time_context(is_en)
    sc_s = f" {scene_note}" if scene_note else ""
    avoid_topics = avoid_topics or []
    lo_w, hi_w = units
    if is_en:
        ref_s = f' (Recent topic still on your mind: "{deep_ref}".)' if deep_ref else ""
        av_s = f" Don't repeat recent lines/themes: {', '.join(avoid_topics[-6:])}." if avoid_topics else ""
        ang_s = f" Fresh topic angle to explore right now: {arch_desc}." if arch_desc else ""
        return (
            f"[Spontaneous Host Moment · Quiet {int(silent_s)}s · Local clock: {t_ctx}]{sc_s}{ref_s}{ang_s}{av_s} "
            f"You are a real, unscripted human host — NOT a late-night coffee/insomnia bot! Do NOT keep repeating time-of-day/coffee/screen cliches, never pretend someone just typed, and never use 'drop a 1 or 2' templates. "
            f"Share one genuinely fresh, witty, specific observation or candid mini-take grounded in the suggested topic angle above. "
            f'Output JSON with mode="chat", empty hands (ZERO unprompted cups/mugs/tables/phones), and 2 complete beats in `beats` (each beat {lo_w}-{hi_w} natural words; start `shot_en` with `[Shot 1] <Subject 1> (S1)` + clean micro-expression + `using the voice referenced from <Audio 1>, says: <SPEAK>`).'
        )
    ref_s = f"（刚才聊过「{deep_ref}」，如果突然想到新角度也可以自然顺嘴提一句。）" if deep_ref else ""
    av_s = f" 避开最近说过的主题与句式：{'、'.join(avoid_topics[-6:])}。" if avoid_topics else ""
    ang_s = f" 本次可顺手切入的新鲜话题方向：「{arch_desc}」。" if arch_desc else ""
    return (
        f"[主播随性闲聊 · 公屏安静{int(silent_s)}秒 · 当前时间参考{t_ctx}]{sc_s}{ref_s}{ang_s}{av_s}"
        f"你是活生生的真人主播，**严禁每次都车轱辘重复「熬夜/凌晨两点/亮屏幕/冰美式」**，绝不套破冰模板，也绝不假装公屏有人刚发消息！"
        f"顺着上面给的新鲜话题方向，随口聊一段真正有细节、有犀利观点或冷幽默反差的生活观察，像真人在镜头前自然分享。"
        f'输出 JSON，`mode="chat"`，静态基线影棚、双手自然无道具（**严禁在 `shot_en` 里编造咖啡杯/桌子/手机**），在 `beats` 中写 2 拍完整口语句（每拍 `say` 自然说满 {lo_w}-{hi_w} 字，最后1拍把话收完整；`shot_en` 以 `[Shot 1] <Subject 1> (S1)` 开头写真实表情与微动作，用 `using the voice referenced from <Audio 1>, says: <SPEAK>`）。'
    )


def build_revert_bridge_cue(
    *,
    is_en: bool,
    scene_state: PhysicalSceneState,
    default_framing: str,
    units: tuple[int, int] = (10, 18),
    ctrl_note: str = "",
) -> str:
    """Prompt cue for a natural 1-beat spoken cut-out bridge smoothly returning to `<Picture 1>`."""
    lo_w, hi_w = units
    state_s = scene_state.to_prompt_summary(default_framing)
    ctrl_s = f" {ctrl_note}" if ctrl_note else ""
    if is_en:
        return (
            f"[Seamless Live Return · Back to <Picture 1>] Scene now: {state_s}.{ctrl_s}\n"
            f'You are back in your original `<Picture 1>` outfit and portrait framing! '
            f'Output JSON with `mode="revert"`, `state.persist=false`, and 1 natural in-character bridge beat ({lo_w}-{hi_w} words, `[Shot 1]`) '
            f"where `<Subject 1> (S1)` is already settled cleanly in `<Picture 1>`'s original outfit and original `<Subject 2>` setting with relaxed composure as she speaks (`using the voice referenced from <Audio 1>, says: <SPEAK>`). "
            f"HARD RULES: NEVER describe the removed temporary outfit or 'dissolving' clothes in `shot_en` (describe ONLY `<Picture 1>`'s original look!), and NEVER say 'director', 'remove', 'reference image', or 'reset' in dialogue."
        )
    return (
        f"[自然丝滑切回原装 · 回归 <Picture 1>] 当前画面:{state_s}。{ctrl_s}\n"
        f'你已自然换回平时最自在的 `<Picture 1>` 原装继续聊天！'
        f'输出 JSON，`mode="revert"`，`state.persist=false`，在 `beats` 中写 1 拍自然收尾过渡句（{lo_w}-{hi_w}字完整口语；`shot_en` 以 `[Shot 1] <Subject 1> (S1)` 开头，只描写她已换回 `<Picture 1>` 原装与原本场景、神态放松看着镜头用 `using the voice referenced from <Audio 1>, says: <SPEAK>` 说话，**不要写旧衣服名词或 dissolving/smooths blouse 否则会生成上下混搭怪衣**，也不要重复写运镜句子，编译器会统一加 1 句缓慢推近）。'
        f"铁律：严禁在台词中说「导播/移除/参考图/重置/回到初始」等出戏词。"
    )


def build_living_idle_arc_cue(
    *,
    is_en: bool,
    gender: str,
    scene_state: PhysicalSceneState,
    default_framing: str,
    afterglow: bool,
    recent_actions: list[str],
    silent_s: float = 0.0,
    ctrl_note: str = "",
) -> str:
    """Organic LLM-driven human presence on camera (ZERO theme wheels, ZERO robotic animation loops!)."""
    poss = "his" if gender == "male" else "her"
    # When `persist=True` (e.g. active Ref2 outfit/stage), do NOT exit persisted framing/outfit back to baseline!
    non_def = (not scene_state.persist) and scene_state.is_non_default(default_framing)
    state_s = scene_state.to_prompt_summary(default_framing)
    ctrl_s = f" {ctrl_note}" if ctrl_note else ""
    wide_fr = scene_state.framing in ("half_body", "medium_shot", "stage_medium")
    t_ctx = local_time_context(is_en)
    avoid_txt = "; ".join(recent_actions[-6:]) if recent_actions else "none"

    if is_en:
        wide_rule = (
            " KEEP HALF-BODY / WIDE SILHOUETTE LOCKED: describe relaxed upper-body/arms/waist/stance posture in the wide frame — NEVER write face/eyelid-only close-up cues that pull the camera back in!"
            if wide_fr
            else ""
        )
        if non_def:
            lead_rule = (
                f"Beat 1 smoothly exits ({state_s}) back to relaxed baseline portrait "
                f"(lowering props out of view, removing temporary wearables, fading temporary lighting, facing comfortably; keep any active outfit), then Beats 2-3 live naturally in the moment."
            )
        elif afterglow:
            lead_rule = f"Beat 1 naturally lingers with the real emotion of {poss} just-spoken thought, then Beats 2-3 flow organically as a real person pausing on camera."
        else:
            lead_rule = (
                f"It is {t_ctx} (room quiet for ~{int(silent_s)}s). Live like a REAL unscripted human on camera — NEVER loop repetitive NPC idle animations "
                f"(do NOT mechanically repeat 'touch glasses -> tuck hair -> reset to center' every time, and do NOT freeze like a statue!). "
                f"Let her real inner mood guide organic, continuous, asymmetrical human moments: occasionally zoning out calmly, a quiet amused thought crossing her eyes, "
                f"a lazy posture shift that stays comfortable without snapping back to symmetry, a candid glance, an unhurried sigh, or an occasional spontaneous hand/hair/glasses gesture — varied pacing and genuine life."
            )
        return (
            f"[IDLE_ARC] Scene now: {state_s}.{ctrl_s} {lead_rule}{wide_rule} "
            f"Hard invariants: camera is 100% LOCKED STATIC (NEVER write camera/zoom/drift/sideways), lips stay completely CLOSED (NEVER write 'lips parting' or 'parted lips', zero speech), no chin-on-hand / hip-shift / unseen desks, cups, or phones, NEVER invent garments not in Mounted Context. "
            f'Avoid repeating: [{avoid_txt}]. Output JSON `{{"idle":["...","...","..."]}}` (3 continuous, unscripted 14-22w English living-human beats, zero speech).'
        )

    wide_rule_zh = (
        " 【半身/中景防回弹锁】：当前是半身穿搭景别，每句英文动作必须明确包含放松的站姿/手臂/腰线/完整穿搭轮廓，**严禁只写眼皮/睫毛/脸部局部特写**（否则模型会自动推回大头近景导致下次开口硬跳！）。"
        if wide_fr
        else ""
    )
    if non_def:
        lead_rule = f"第1拍从当前非默认画面({state_s})自然退回放松基线（放下临时道具/摘除临时穿戴/灯光渐退回原冷光；若穿着新服装继续保留），第2-3拍像真人一样自然呆在镜头前。"
    elif afterglow:
        lead_rule = "第1拍带着刚说完那句话的真实余韵与情绪自然停顿，第2-3拍顺着这份心境像真人一样松弛流转。"
    else:
        lead_rule = (
            f"此刻是{t_ctx}（公屏安静约{int(silent_s)}秒）。请你像一个真正坐在镜头前的活人一样自然在场——**严禁像游戏NPC一样循环套路动作**"
            f"（绝不要每次都机械走“抬手→推眼镜→拨头发→归位回正”三板斧，也不要死板木头人只写眨眼！）。"
            f"根据你此刻的心境与刚才聊过的气氛，自由演绎一段真实、有呼吸感、不对称、不刻意摆拍的生活瞬间："
            f"可以时而松弛放空、眼神随思绪轻飘再收回来，时而想到好玩的事嘴角自己弯一下，时而懒洋洋微偏重心就舒服靠在那个角度（不必每3拍硬拧回正中！），"
            f"偶有兴起才随手理一下发丝或轻碰镜框——节奏有静有动、松弛真实，完全像一个活人。"
        )
    return (
        f"[IDLE_ARC] 当前画面:{state_s}。{ctrl_s} {lead_rule}{wide_rule_zh} "
        f"仅守物理底线：机位100%死锁固定（严禁写 camera/zoom/drift/sideways）、全程双唇紧闭零台词（严禁写 lips parting / parted lips）、近景严禁写手撑下巴/歪胯(hip)/桌椅杯子手机、绝不瞎编西装/外套等无关衣物。"
        f'避开最近刚做过的:[{avoid_txt}]。输出 JSON `{{"idle":["...","...","..."]}}`（3句 14-22词 真实连贯的英文活人在场瞬间）。'
    )
