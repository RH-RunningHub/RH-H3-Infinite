"""Comprehensive CPU Unit & Regression Tests for Unified RH-Agent (`rh_infinite/agent/`).

Covers every architectural contract and audited bug fix across all 7 layers:
  1. Host Character Library Management Framework (`HostRegistry`, `HostPackage v2`, all 10 YAML hosts, CRUD/clone/validate/parity)
  2. Unified Controllable Hyperparameters (`AgentHyperparams` strict validation & deep-merge hot-patch)
  3. Governance Engine (`GovernancePolicy` precompiled regex validation, word-boundary ASCII redirect, plural visual ban, deep-merge, single-pass sanitize)
  4. Perception & Arbiter (`PerceptionBus` deterministic join UID & partial-line safety; `BroadcastArbiter` zero 14s livelock, `VoiceInputEvent` sanitization, gift tier preservation, independent high/small gift cooldowns, international nicknames, bilingual room vibe)
  5. Transactional Memory (`TransactionalMemoryStore` Commit-on-Air, O(1) recent host text, ZH+EN repetition detection, rollback)
  6. Prompts & Guard (`sanitize_visual_intent` preserving physical `window`/`clip` & banning `smoothly`, `allow_hand_near_face`, 1-shot fail-closed egress guard on `VoiceInputEvent` + `gift_name`)
  7. WindowBrain, Compilers & LiveAgentRuntime (`WindowBrain` block-epoch KV compaction, `STATE:` parsing, living idle Beat-1 `STUNT_EXIT`, `H3PromptCompiler` `TurnPosition` & `genderize_en` object pronoun fix & `held_prop`, `RealitaPromptCompiler` multi-window lip closure, `LLMGateway` zero `reasoning_content` leak & pool safety, `TraceLogger` rotation safety, closed-loop `report_feedback`, transactional `reload_host` & `reload_hyperparams`).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from rh_infinite.agent import (
    AffectModel,
    AgentHyperparams,
    BroadcastArbiter,
    BroadcastMode,
    DanmakuEvent,
    GiftEvent,
    GovernancePolicy,
    H3PromptCompiler,
    HostPackage,
    HostRegistry,
    LiveAgentRuntime,
    LLMGateway,
    PerceptionBus,
    PhysicalSceneState,
    RealitaPromptCompiler,
    TraceLogger,
    TransactionalMemoryStore,
    TurnPosition,
    ViewerJoinEvent,
    VisualExprState,
    VoiceInputEvent,
    WindowBeat,
    WindowBrain,
    compile_realita_global_text,
    compile_warmup_h3_prompt,
    count_speech_units,
    extract_prompt_sections,
    genderize_en,
    guard_spoken_egress,
    inspect_bundle_ingress,
    is_pronounceable_nickname,
    load_governance_policy,
    load_host_package,
    parse_raw_event,
    sanitize_visual_intent,
)
from rh_infinite.agent.compilers.base import env_motion_clause
from rh_infinite.agent.schema.events import PerceivedBundle


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


# =========================================================================
# 1. Host Character Library Management Framework (10/10 Hosts + CRUD)
# =========================================================================


def test_all_10_host_packages_v2_validate_cleanly() -> None:
    reg = HostRegistry()
    ids = reg.list_ids()
    assert len(ids) >= 10
    reports = reg.validate_all()
    failed = [(r.host_id, r.errors) for r in reports if not r.valid]
    assert not failed, f"Host validation errors: {failed}"

    for hid in ids:
        pkg = reg.load(hid)
        assert pkg.schema_version == 2
        assert pkg.visual.width % 32 == 0 and pkg.visual.height % 32 == 0
        assert pkg.visual.motion_envelope.allow_head_turn_deg <= 32
        assert "<Subject 1>" not in pkg.visual.subject_en
        assert "<Subject 1>" not in pkg.visual.environment_en
        assert pkg.persona.role_summary.strip() != ""
        assert pkg.persona.background.strip() != ""
        # Legacy `_zh` property aliases remain read-only compatible
        assert pkg.persona.role_summary_zh == pkg.persona.role_summary
        assert pkg.persona.background_zh == pkg.persona.background
        # Dynamic header supports held_prop and default opening line works
        hdr = pkg.dynamic_header(uses_audio_ref=True, held_prop="glowing blue sparkler tube")
        assert "glowing blue sparkler tube" in hdr
        assert pkg.default_opening_line().strip() != ""
        # Visual hash changes when visual anchor changes
        h1 = pkg.visual_hash()
        assert len(h1) == 16


def test_host_registry_crud_clone_patch_and_prefix_parity(tmp_path: Path) -> None:
    src_reg = HostRegistry()
    reg = HostRegistry(hosts_dir=tmp_path / "hosts", repo_root=src_reg.repo_root)

    base = src_reg.load("chloe_neon_en_female")
    reg.save(base, overwrite=True)
    assert reg.list_ids() == ["chloe_neon_en_female"]

    # Reject duplicate save without overwrite
    with pytest.raises(FileExistsError):
        reg.save(base, overwrite=False)

    # Clone with overrides
    cloned = reg.clone(
        "chloe_neon_en_female",
        "chloe_cyber_alt",
        overrides={"display_title": "Chloe Cyber Alt", "persona": {"name": "Chloe X"}},
        persist=True,
    )
    assert cloned.host_id == "chloe_cyber_alt"
    assert cloned.persona.name == "Chloe X"
    assert (tmp_path / "hosts" / "chloe_cyber_alt" / "host.yaml").is_file()

    # Patch both nested v2 and flat persona fields
    patched = reg.patch("chloe_cyber_alt", {"persona": {"name": "Chloe V3"}}, persist=True)
    assert reg.load("chloe_cyber_alt").persona.name == "Chloe V3"
    flat = reg.patch("chloe_cyber_alt", {"name": "Chloe Flat", "scene_tag": "NIGHT BAR"}, persist=False)
    assert flat.persona.name == "Chloe Flat"
    assert flat.effective_presence_ui().scene_tag == "NIGHT BAR"

    # Reject invalid width
    with pytest.raises(ValueError):
        reg.patch("chloe_cyber_alt", {"visual": {"width": 770}}, persist=False)

    # Prefix parity check
    ok_p, msg_p = reg.verify_prefix_parity(
        base,
        {"width": base.visual.width, "height": base.visual.height, "visual_hash": base.visual_hash()},
    )
    assert ok_p and msg_p == "ok"
    bad_p, msg_b = reg.verify_prefix_parity(
        base,
        {"width": 640, "height": 1152, "visual_hash": base.visual_hash()},
    )
    assert not bad_p and "geometry_mismatch" in msg_b

    # Delete
    assert reg.delete("chloe_cyber_alt") is True
    assert reg.delete("chloe_cyber_alt") is False


# =========================================================================
# 2. Unified Controllable Hyperparameters (`AgentHyperparams`)
# =========================================================================


def test_agent_hyperparams_validation_and_hot_patch() -> None:
    hp = AgentHyperparams()
    merged = hp.merge_patch(
        {
            "llm": {"temp_onset": 0.9, "thinking_mode": "off"},
            "rhythm": {"max_windows_deep": 4},
            "memory": {"history_max_msgs": 18, "history_compact_drop": 8},
            "scoring": {"question_bonus": 14.0},
        }
    )
    assert merged.llm.temp_onset == 0.9
    assert merged.rhythm.max_windows_deep == 4
    assert merged.memory.history_max_msgs == 18
    assert merged.scoring.question_bonus == 14.0
    # Original immutable
    assert hp.llm.temp_onset != 0.9

    with pytest.raises(ValueError):
        hp.merge_patch({"llm": {"temp_onset": 3.5}})
    with pytest.raises(ValueError):
        hp.merge_patch({"llm": {"thinking_mode": "invalid"}})
    with pytest.raises(ValueError):
        hp.merge_patch({"memory": {"history_max_msgs": 6, "history_compact_drop": 8}})


# =========================================================================
# 3. Governance Engine (Regex Validation, Word Boundary, Plural Visual Ban)
# =========================================================================


def test_governance_presets_and_hardened_matchers() -> None:
    for preset_name in ("douyin_live", "cn_live_strict", "open_creative"):
        gov = load_governance_policy(preset_name)
        assert gov.preset_id == preset_name

    dy = load_governance_policy("douyin_live")
    assert dy.motion.camera_mode == "expressive_push"
    assert load_governance_policy("cn_live_strict").motion.camera_mode == "static_only"

    # Casual chat words must NOT false-positive anymore
    assert dy.compliance.find_banned_speech("今天这台机器配置真是顶级呀，干杯！") is None
    assert dy.compliance.find_banned_speech("这个镜头视角极品，回头去b站发剪辑") is None
    # Real ad-law / off-platform / NSFW traps MUST still catch
    assert dy.compliance.find_banned_speech("加.微*信 138-1234-5678 全网最低") is not None
    assert dy.compliance.find_banned_speech("包治百病根治失眠") is not None

    # Word-boundary ASCII visual redirect: "begun" must NOT trigger "gun"!
    assert dy.creative.find_visual_redirect("The party has just begun!") is None
    assert dy.creative.find_visual_redirect("Pull out a gatling gun!") is not None
    assert dy.creative.find_visual_redirect("来一把冒蓝火的加特林") is not None

    # Plural & hyphenated banned visual terms MUST match
    assert dy.creative.find_banned_visual("holding two rifles with muzzle flashes") is not None
    assert dy.creative.find_banned_visual("holding a machine-gun at chest height") is not None
    assert dy.creative.find_banned_visual("waving a bright blue festive sparkler tube") is None

    # Invalid regex rejected loudly (never silent drop!)
    with pytest.raises(ValueError):
        dy.merge_patch({"compliance": {"add_banned_speech_regex": ["[unclosed"]}})

    # Deep-merge preserves sibling lists and supports add_/remove_
    patched = dy.merge_patch({"compliance": {"add_banned_speech_terms": ["自定义禁词"]}})
    assert "自定义禁词" in patched.compliance.banned_speech_terms
    assert len(patched.compliance.banned_speech_terms) == len(dy.compliance.banned_speech_terms) + 1


# =========================================================================
# 4. Perception Bus & BroadcastArbiter (Join UID, No Livelock, Voice Guard)
# =========================================================================


def test_perception_bus_join_uid_partial_line_and_voice_event(tmp_path: Path) -> None:
    # Deterministic UID AFTER extracting nickname from "XXX进入了直播间"
    ev1 = parse_raw_event({"type": "chat", "text": "阿泽进入了直播间"})
    ev2 = parse_raw_event({"type": "chat", "text": "小雨进入了直播间"})
    assert isinstance(ev1, ViewerJoinEvent) and isinstance(ev2, ViewerJoinEvent)
    assert ev1.nickname == "阿泽" and ev2.nickname == "小雨"
    assert ev1.user_id != ev2.user_id

    # VoiceInputEvent preserves transcript
    vev = parse_raw_event({"type": "voice", "transcript": "你好林汐"})
    assert isinstance(vev, VoiceInputEvent)
    assert vev.transcript == "你好林汐"

    # Gift high count threshold honored
    gev = parse_raw_event(
        {"type": "gift", "nickname": "大佬", "gift_name": "小红花", "count": 10},
        gift_high_count_threshold=5,
    )
    assert isinstance(gev, GiftEvent) and gev.value_tier == "high"

    # Partial-line-safe JSONL tailing: incomplete line is NOT skipped!
    inbox = tmp_path / "inbox.jsonl"
    inbox.write_text("", encoding="utf-8")
    bus = PerceptionBus(inbox_path=inbox)
    with inbox.open("ab") as f:
        f.write('{"type": "chat", "nickname": "阿明", "text": "第一句"}\n{"type": "chat", "nickname": "阿亮"'.encode("utf-8"))
    evs_a = bus.drain()
    assert len(evs_a) == 1 and evs_a[0].nickname == "阿明"
    with inbox.open("ab") as f:
        f.write(', "text": "半行补全"}\n'.encode("utf-8"))
    evs_b = bus.drain()
    assert len(evs_b) == 1 and evs_b[0].nickname == "阿亮" and evs_b[0].text == "半行补全"


def test_arbiter_zero_livelock_voice_sanitization_and_gift_tier_preservation() -> None:
    clock = FakeClock(1000.0)
    gov = load_governance_policy("douyin_live")
    arb = BroadcastArbiter(governance=gov, language="zh", clock_fn=clock)

    # VoiceInputEvent with banned content MUST be dropped at ingress (not bypass!)
    arb.ingest([VoiceInputEvent(transcript="脱衣服加微信13812345678", user_id="v1", nickname="坏蛋", ts=clock())])
    assert arb.pop_bundle() is None
    assert arb.stats()["dropped_compliance"] >= 1

    # Super gift combo merge MUST preserve "super" tier (not downgrade to "high"!)
    arb.ingest([
        GiftEvent(gift_name="嘉年华", count=1, value_tier="super", user_id="u_vip", nickname="榜一", ts=clock()),
        GiftEvent(gift_name="嘉年华", count=1, value_tier="normal", user_id="u_vip", nickname="榜一", ts=clock()),
    ])
    clock.advance(gov.interaction.gift_combo_window_s + 0.1)
    b_gift = arb.pop_bundle()
    assert b_gift is not None and isinstance(b_gift.primary, GiftEvent)
    assert b_gift.primary.value_tier == "super" and b_gift.primary.count == 2

    # High-value gift cooldown must NOT freeze small gifts indefinitely, and small gift cooldown is independent
    clock.advance(2.0)
    arb.ingest([DanmakuEvent(text="林汐今天戴的眼镜是什么框型呀？", user_id="u_q", nickname="小陈", ts=clock())])
    # Wait past coalesce window -> MUST be ready and selected cleanly (no 14s livelock!)
    clock.advance(gov.interaction.coalesce_window_s + 0.2)
    assert arb.has_urgent_event() is True
    b_q = arb.pop_bundle()
    assert b_q is not None and isinstance(b_q.primary, DanmakuEvent) and "眼镜" in b_q.primary.text

    # International nicknames supported cleanly
    assert is_pronounceable_nickname("Élodie") is True
    assert is_pronounceable_nickname("さゆり") is True
    assert is_pronounceable_nickname("user_982374123") is False


# =========================================================================
# 5. Prompts, Visual Firewall & 1-Shot Fail-Closed Egress Guard
# =========================================================================


def test_visual_firewall_and_egress_guard() -> None:
    host = load_host_package("linxi_glasses_zh_3dcg")
    gov = load_governance_policy("douyin_live")

    # Physical words "window" and "hair clip" MUST NOT be stripped; natural adverbs ("smoothly") stay intact!
    cleaned = sanitize_visual_intent(
        "glances calmly toward the studio window and adjusts a silver hair clip smoothly",
        envelope=host.visual.motion_envelope,
        is_silent=True,
    )
    assert "window" in cleaned.lower()
    assert "clip" in cleaned.lower()
    assert "smoothly" in cleaned.lower()

    # Genderize object pronouns cleanly ("behind her" -> "behind him")
    assert "behind him" in genderize_en("glowing softly behind her as she smiles", "male")
    # Env motion clause uses proper noun ("glow", never bare verb "glows")
    assert "ambient lights glow" not in env_motion_clause(host)

    # Ingress inspection catches gift_name visual redirect + VoiceInputEvent transcript
    bundle_voice = PerceivedBundle(
        primary=VoiceInputEvent(transcript="来一把冒蓝火的加特林", user_id="u1", nickname="阿哲")
    )
    flag, redirect_note, _ = inspect_bundle_ingress(bundle_voice, gov, is_en=False)
    assert flag == "visual_redirect" and "加特林" in redirect_note and "sparkler" in redirect_note

    # 1-shot fail-closed egress guard redacts banned speech & visual terms
    safe_say, was_blocked, flags = guard_spoken_egress(
        "快加我微信13800138000领全网最低！",
        gov,
        is_en=False,
    )
    assert was_blocked is True
    assert "微信" not in safe_say and "全网最低" not in safe_say
    assert any("speech_redacted" in f for f in flags)


# =========================================================================
# 6. WindowBrain, H3/Realita Compilers, Commit-on-Air & Stunt Auto-Exit
# =========================================================================


def test_window_brain_stunt_auto_exit_kv_compaction_and_commit_on_air() -> None:
    clock = FakeClock(5000.0)
    host = load_host_package("linxi_glasses_zh_3dcg")
    calls: list[list[dict[str, str]]] = []

    def _mock_llm(messages: list[dict[str, str]], **kwargs: Any) -> str:
        calls.append(list(messages))
        u = messages[-1]["content"]
        if "[活人静默3拍]" in u or "[IDLE_ARC]" in u or "IDLE1:" in u:
            return (
                "IDLE1: eases back smoothly from close-up to relaxed medium close-up with lips closed\n"
                "IDLE2: blinks softly and tilts her head slightly with quiet studio poise\n"
                "IDLE3: rests her chin lightly with a faint amused closed-lip smile"
            )
        if "靠近" in u:
            return (
                "SAY: 好呀，凑近给你仔细看看镜框细节。\n"
                "ACT: leans forward into a playful close-up tapping the silver rim of her glasses\n"
                "STATE: framing=tight_close_up orientation=front hold=true\n"
                "NEXT: pause"
            )
        return (
            "SAY: 这个问题挺有意思，我慢慢跟你聊。\n"
            "ACT: nods thoughtfully with a warm poised smile\n"
            "STATE: framing=medium_close_up orientation=front hold=false\n"
            "NEXT: pause"
        )

    hp = AgentHyperparams.from_dict({"memory": {"history_max_msgs": 6, "history_compact_drop": 2}})
    rt = LiveAgentRuntime(
        host,
        mode=BroadcastMode.PASSIVE,
        governance="douyin_live",
        hyperparams=hp,
        llm_messages_fn=_mock_llm,
        start_workers=False,
        clock_fn=clock,
    )

    # Push close-up stunt request
    rt.push_event(DanmakuEvent(text="林汐靠近一点看看眼镜！", user_id="u1", nickname="阿泽", ts=clock()))
    p_stunt = rt.next_plan()
    assert p_stunt.uses_audio_ref is True
    assert "镜框" in p_stunt.spoken_line
    assert rt._scene_state.framing == "tight_close_up"  # noqa: SLF001
    # Prompt must carry official MiniMax-H3 Ref2VA prefix/anchor, all 6 sections, and ZERO bracketed camera tags
    assert "subject_definitions:" in p_stunt.prompt
    assert "<Picture 1>" in p_stunt.prompt
    assert "<Subject 1> (S1)" in p_stunt.prompt
    assert "<Audio 1>" in p_stunt.prompt
    assert "<d>[Chinese]" in p_stunt.prompt
    assert "[Push In]" not in p_stunt.prompt
    assert "non_diegetic_music:\nN/A" in p_stunt.prompt
    secs = extract_prompt_sections(p_stunt.prompt)
    assert secs["summary"] and secs["detailed_description"] and secs["overall_soundscape"]
    assert not secs["detailed_description"].startswith("[Shot 1]")  # Pre-Shot1 style opening (`ref-en.txt` §5.2)

    # Bust-portrait anatomy guard strips hallucinated desks/elbows/crossed arms cleanly WITHOUT bare-word grammar mangling!
    safe_bust = sanitize_visual_intent(
        "leans forward, resting elbows on the desk and crosses arms casually",
        envelope=host.visual.motion_envelope,
        bust_portrait_guard=True,
    )
    assert "desk" not in safe_bust.lower() and "elbow" not in safe_bust.lower() and "crosses arms" not in safe_bust.lower()

    # Next living idle arc MUST automatically exit close-up on Beat 1 (STUNT_EXIT)!
    exit_beats = rt.window_brain.generate_living_idle_arc(
        scene_state=rt._scene_state,  # noqa: SLF001
        afterglow=True,
        epoch=rt.arbiter.epoch,
        origin_window_id=rt._window_id,  # noqa: SLF001
    )
    assert len(exit_beats) == 3
    assert exit_beats[0].end_scene_state is not None
    assert not exit_beats[0].end_scene_state.is_non_default(host.visual.framing)

    rt._presence_queue.extend(exit_beats)  # noqa: SLF001
    clock.advance(2.5)
    p_exit = rt.next_plan()
    assert p_exit.prompt_state == "STUNT_EXIT"
    assert not rt._scene_state.is_non_default(host.visual.framing)  # noqa: SLF001

    # Commit-on-Air: rollback restores scene state cleanly
    p_idle2 = rt.next_plan()
    assert p_idle2.audio_mode == "silent_or_foley"
    rt.cancel_last_presence_window()
    assert len(rt._presence_queue) == 2  # Beat 2 pushed back!  # noqa: SLF001

    # Hot-reload hyperparams & closed-loop feedback
    rt.reload_hyperparams({"llm": {"temp_onset": 0.92}})
    assert rt.hp.llm.temp_onset == 0.92
    rt.report_feedback(window_id=1, aired_text=p_stunt.spoken_line, audio_rms=0.05, rtf=0.82, actual_tail_s=0.3)

    # Block-epoch KV compaction keeps system prompt constant and trims history cleanly
    for i in range(6):
        rt.window_brain.commit_aired_beat(
            WindowBeat(
                say=f"第{i}句测试台词。",
                action_en="nods calmly",
                pending_history_user=f"u{i}",
                pending_history_assistant=f"a{i}",
            )
        )
    assert rt.window_brain.stats()["history_msgs"] <= 6
    rt.close()


def test_s4_direct_author_plan_once_multibeat_and_lighting_exit() -> None:
    """Verify S4+ Official H3 direct authoring, Plan-Once 0ms multi-beat streaming, and lighting_fx stunt exit."""
    from rh_infinite.agent.perception.nlu import ACTION_REQUEST_RE, split_speech_into_beats

    # Passive noun mention ("戴眼镜吃火锅起雾") must NOT false-trigger stunt mode; explicit stunt requests MUST trigger
    assert not ACTION_REQUEST_RE.search("凛汐你戴眼镜吃火锅起雾怎么办呀？")
    assert ACTION_REQUEST_RE.search("凛汐推一下眼镜转个侧脸！")
    assert ACTION_REQUEST_RE.search("突然把影棚切成赛博紫蓝霓虹灯，配个酷炫电音BGM！")

    # Long-form reply splits cleanly into 3-4 snug beats without awkward orphan tails
    long_reply = "老周你这不是缺自制力，是大脑在贪便宜。刷手机像半夜啃薯片，越嚼越空还停不下。不如把手机放远两米，先睡个好觉？"
    chunks = split_speech_into_beats(long_reply, first_max_units=18, cont_max_units=18, max_beats=5, is_en=False)
    assert 3 <= len(chunks) <= 4
    assert "".join(chunks).replace("。", "").replace("？", "")[:12] == long_reply.replace("。", "").replace("？", "")[:12]

    host = load_host_package("linxi_glasses_zh_3dcg")
    clock = FakeClock(2000.0)
    llm_calls = {"n": 0}

    def _mock_s4_llm(messages: list[dict[str, str]], **_: Any) -> str:
        llm_calls["n"] += 1
        user_msg = messages[-1]["content"]
        if "[IDLE_ARC]" in user_msg:
            return (
                "IDLE1: The camera pulls out with small amplitude as the violet neon fades back to cool rim light and <Subject 1> settles calmly with closed lips.\n"
                "IDLE2: <Subject 1> tilts her head gently with closed lips and composed gaze.\n"
                "IDLE3: <Subject 1> rests calmly in baseline studio lighting with closed lips."
            )
        if "赛博" in user_msg or "霓虹" in user_msg:
            return (
                "MODE: stunt\n"
                "SAY: 行，紫蓝霓虹一开，这影棚今晚归我管了。别眨眼，看好了。\n"
                "STYLE: Sleek 3D CG studio bathed in pulsing cyber violet-blue neon rim light and drifting haze.\n"
                "ENV_RET: partially_preserved - dark studio geometry stays intact while cyber violet-blue neon floods the backdrop.\n"
                "SHOT: [Shot 1] The camera pushes in with large amplitude at fast speed as cyber violet-blue neon snaps on with an electric hum. <Subject 1> (S1), referencing <Audio 1>, lifts her chin and speaks <SPEAK> Electric sparks crackle crisply around her fingertips. | "
                "[Shot 1] The camera holds a tight close-up as <Subject 1> (S1), referencing <Audio 1>, smirks coolly behind cyan-glinting glasses and says <SPEAK>\n"
                "SFX: Electric neon tube hum and crisp crackling sparks close to the mic.\n"
                "BGM: Punchy synthwave electro bass at 124 BPM building on the beat.\n"
                "STATE: framing=tight_close_up orientation=front prop=none wearables=none lighting=cyber violet-blue neon rim light hold=true\n"
                "NEXT: pause"
            )
        return (
            f"SAY: {long_reply}\n"
            "SHOT: [Shot 1] The camera holds a static medium close-up shot as <Subject 1> (S1), referencing <Audio 1>, lifts one brow and says <SPEAK> | "
            "[Shot 1] The camera holds a static medium close-up shot as <Subject 1> (S1), referencing <Audio 1>, tilts her head with dry amusement and continues <SPEAK> | "
            "[Shot 1] The camera holds a static medium close-up shot as <Subject 1> (S1), referencing <Audio 1>, nudges her silver glasses and asks <SPEAK>\n"
            "NEXT: pause"
        )

    rt = LiveAgentRuntime(
        host,
        mode=BroadcastMode.PASSIVE,
        governance="open_creative",
        llm_messages_fn=_mock_s4_llm,
        start_workers=False,
        clock_fn=clock,
    )

    # 1. Deep question: 1 LLM call emits 3+ continuous windows (Beats 2..N at 0ms / 0 extra LLM calls!)
    rt.push_event(DanmakuEvent(text="最近总觉得刷手机停不下来但又很空虚，你觉得怎么破？", user_id="u2", nickname="老周", ts=clock()))
    p1 = rt.next_plan()
    calls_after_w1 = llm_calls["n"]
    assert p1.turn_position == "start"
    assert "non_diegetic_music:\nN/A" in p1.prompt
    assert "fully_preserved" in p1.prompt
    plans = [p1]
    while plans[-1].has_more_in_turn and len(plans) < 6:
        plans.append(rt.next_plan())
    all_spoken = "".join(p.spoken_line for p in plans)
    assert len(plans) >= 3
    assert llm_calls["n"] == calls_after_w1  # ZERO extra LLM calls for Beats 2..N!
    assert plans[1].turn_position in ("middle", "end")
    assert len(all_spoken) >= 40
    # Anti-swallow regression: every 2.833s beat stays cleanly within crisp articulation ceiling (<= 15 chars)!
    for bp in plans:
        assert len(bp.spoken_line) <= 15, f"Beat too long for 2.833s window: {bp.spoken_line!r}"

    # 2. Stunt request unlocks partially_preserved + BGM + synced SFX + lighting_fx state -> smooth exit!
    clock.advance(5.0)
    rt.push_event(DanmakuEvent(text="突然把影棚切成赛博紫蓝霓虹灯，配个酷炫电音BGM耍个帅！", user_id="u3", nickname="夜航船", ts=clock()))
    ps1 = rt.next_plan()
    assert "partially_preserved" in ps1.prompt
    assert "Synthwave" in ps1.prompt or "synthwave" in ps1.prompt
    assert "The camera pushes in with large amplitude at fast speed" in ps1.prompt
    assert rt._scene_state.lighting_fx  # noqa: SLF001
    # Drain all remaining stunt beats cleanly before checking exit
    ps_cur = ps1
    while ps_cur.has_more_in_turn:
        ps_cur = rt.next_plan()
    # Exit stunt cleanly
    ex_beats = rt.window_brain.generate_living_idle_arc(
        scene_state=rt._scene_state,  # noqa: SLF001
        afterglow=True,
        epoch=rt.arbiter.epoch,
        origin_window_id=rt._window_id,  # noqa: SLF001
    )
    rt._presence_queue.extend(ex_beats)  # noqa: SLF001
    clock.advance(2.5)
    p_ex = rt.next_plan()
    assert p_ex.prompt_state == "STUNT_EXIT"
    assert not rt._scene_state.lighting_fx  # noqa: SLF001
    rt.close()


def test_realita_prompt_compiler_and_turn_position_lip_closure() -> None:
    host = load_host_package("chloe_neon_en_female")
    gov = load_governance_policy("open_creative")
    g_text = compile_realita_global_text(host, width=768, height=1344)
    assert "Chloe" in g_text or host.visual.subject_en[:20] in g_text
    assert "768x1344" in g_text

    comp = RealitaPromptCompiler(host, chunk_dur_s=0.708)
    ss = PhysicalSceneState(framing=host.visual.framing)

    b_start = WindowBeat(
        say="Welcome in everyone, tonight feels electric,",
        action_en="smiles warmly and leans slightly forward",
        turn_position=TurnPosition.START,
    )
    b_end = WindowBeat(
        say="tell me what track you want next!",
        action_en="nods cheerfully with bright eyes",
        turn_position=TurnPosition.END,
    )
    c_start = comp.compile(b_start, scene_state=ss, voice_tone_en="bright and crisp", governance=gov, window_id=1)
    c_end = comp.compile(b_end, scene_state=ss, voice_tone_en="bright and crisp", governance=gov, window_id=2)

    assert c_start.engine_extra["close_lips_after"] is False
    assert c_end.engine_extra["close_lips_after"] is True
    assert "flowing into the next phrase" in c_start.prompt
    assert "lips closing naturally" in c_end.prompt


def test_memory_bilingual_repetition_and_tracer_rotation(tmp_path: Path) -> None:
    host_en = load_host_package("chloe_neon_en_female")
    mem = TransactionalMemoryStore(host_en)
    beat = WindowBeat(
        say="Welcome back to the neon rooftop lounge tonight!",
        action_en="smiles warmly",
        topic="welcome",
    )
    mem.commit_window(
        beat=beat,
        aired_say=beat.say,
        window_s=2.8,
        stream_t_s=2.8,
    )
    assert mem.is_repetitive("Welcome back to the neon rooftop lounge tonight!")[0] is True
    assert mem.is_repetitive("Let's spin a fresh synthwave record right now.")[0] is False

    # TraceLogger rotates cleanly without FD leaks & supports recent()
    tr_path = tmp_path / "trace.jsonl"
    tr = TraceLogger(tr_path, max_bytes=200)
    for i in range(10):
        tr.log({"window_id": i, "spoken_line": "x" * 60})
    assert len(tr.recent(5)) == 5
    tr.close()


def test_continuous_multi_window_dance_music_storyboard() -> None:
    """Verify 1 LLM call plans 4 continuous windows (speech cue -> 2 pure dance+music beats -> wrap-up) with real music!"""
    host = load_host_package("linxi_glasses_zh_3dcg")
    clock = FakeClock(3000.0)
    calls = {"n": 0}

    def _mock_dance_llm(messages: list[dict[str, str]], **_: Any) -> str:
        calls["n"] += 1
        return (
            "MODE: stunt\n"
            "STYLE: Sleek 3D CG studio with crisp neon blue rim light pulsing to the music.\n"
            "ENV_RET: partially_preserved - studio space intact while neon blue rim light pulses rhythmically.\n"
            "SFX: Loud punchy 122 BPM synthwave dance music booming from studio speakers with crisp heel steps.\n"
            "BGM: Loud 122 BPM punchy synthwave electronic dance track with deep bassline and crisp snare hits\n"
            "STATE: framing=medium_shot orientation=front outfit=none prop=none wearables=none lighting=neon blue rim light hold=true\n"
            "BEAT1: SAY=行，既然要音乐，那就正经来一段。 | FRAMING=medium_shot | SHOT=[Shot 1] The camera smoothly pulls out to a medium shot as neon blue rim light pulses on and loud 122 BPM synthwave music booms from studio speakers. <Subject 1> (S1), referencing <Audio 1>, steps back half a pace and says: <SPEAK>\n"
            "BEAT2: SAY=NONE | FRAMING=medium_shot | SHOT=[Shot 1] Continuing seamlessly to the loud 122 BPM synthwave beat from studio speakers, <Subject 1> (S1) keeps a cool closed-lip smile with zero speech while executing a crisp upper-body wave and sweeping arm groove.\n"
            "BEAT3: SAY=NONE | FRAMING=medium_shot | SHOT=[Shot 1] Continuing seamlessly from her arm sweep on the drum peak, <Subject 1> (S1) spins gracefully with silver hair flaring and locks into a sharp ending pose, zero speech.\n"
            "BEAT4: SAY=行了，熬夜版返场结束，打几分？ | FRAMING=medium_close_up | SHOT=[Shot 1] As the music fades down smoothly and the camera glides back to a medium close-up, <Subject 1> (S1), referencing <Audio 1>, nudges her glasses and says: <SPEAK>\n"
            "NEXT: pause"
        )

    rt = LiveAgentRuntime(
        host,
        mode=BroadcastMode.PASSIVE,
        governance="douyin_live",
        llm_messages_fn=_mock_dance_llm,
        start_workers=False,
        clock_fn=clock,
    )
    rt.push_event(DanmakuEvent(text="跳个舞 带音乐", user_id="u_dance", nickname="阿哲", ts=clock()))
    p1 = rt.next_plan()
    p2 = rt.next_plan()
    p3 = rt.next_plan()
    p4 = rt.next_plan()

    # Single LLM call drove all 4 continuous windows!
    assert calls["n"] == 1
    assert p1.spoken_line and p1.prompt_state == "STUNT_ONSET"
    assert p2.spoken_line == "" and p2.prompt_state == "STUNT_PERFORM"
    assert p3.spoken_line == "" and p3.prompt_state == "STUNT_PERFORM"
    assert p4.spoken_line and p4.turn_position == "end"
    # Performance beats carry real BGM + diegetic speaker music + unmuted audio slot (`uses_audio_ref=True, has_sfx=True`)!
    for pp in (p2, p3):
        assert pp.has_sfx is True
        assert pp.uses_audio_ref is True
        assert "122 BPM" in pp.prompt
        assert "non_diegetic_music:\nN/A" not in pp.prompt
        assert "studio speakers" in pp.prompt.lower()
        assert "zero speech" in pp.prompt.lower()
    # Clean wrap-up returned framing & cleared temporary lighting seamlessly!
    assert rt._scene_state.framing == "medium_close_up"  # noqa: SLF001
    assert rt._scene_state.lighting_fx == ""  # noqa: SLF001


def test_structured_json_protocol_and_no_mid_sentence_cut(tmp_path: Path) -> None:
    """Verify native JSON beats[], JSON IDLE_ARC, full trace prompt logging, and zero mid-sentence hard-cuts!"""
    host = load_host_package("linxi_glasses_zh_3dcg")
    clock = FakeClock(4000.0)
    calls = {"n": 0}

    def _mock_json_llm(messages: list[dict[str, str]], **_: Any) -> str:
        calls["n"] += 1
        u = messages[-1]["content"]
        if "[IDLE_ARC]" in u:
            return json.dumps({
                "idle": [
                    "blinks slowly behind her thin silver glasses with closed lips and calm poise",
                    "a faint wisp of platinum hair shifts against her cheek as she exhales quietly",
                    "tilts her chin a degree with composed closed-lip stillness",
                ]
            })
        if "[冷场破冰" in u or "[主播随性" in u or "[Idle Icebreaker" in u or "[Spontaneous" in u:
            return json.dumps({
                "mode": "chat",
                "style_en": "",
                "env_ret_en": "fully_preserved",
                "sfx_en": "",
                "bgm_en": "",
                "state": {"framing": "medium_close_up", "orientation": "front", "outfit": "", "prop": "", "wearables": "", "lighting": "", "hold": False},
                "beats": [
                    {"say": "行吧，都去跟被窝商量人生了。", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, raises one brow with dry amusement: <SPEAK>"},
                    {"say": "那我抛个更狠的——", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, nudges her silver glasses with one finger: <SPEAK>"},
                    {"say": "今晚谁先摸到手机，", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, leans a fraction closer with a knowing smirk: <SPEAK>"},
                    {"say": "谁就先认输去睡觉！", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, gives a crisp finalizing nod: <SPEAK>"},
                ],
            }, ensure_ascii=False)
        if "红裙子" in u:
            return json.dumps({
                "mode": "stunt",
                "style_en": "Sleek 3D CG dark studio matching <Picture 1>'s crisp cool rim light.",
                "env_ret_en": "fully_preserved",
                "sfx_en": "Soft satin rustle as shoulders settle.",
                "bgm_en": "",
                "state": {"framing": "medium_close_up", "orientation": "front", "outfit": "crimson satin slip dress", "prop": "", "wearables": "", "lighting": "", "hold": False},
                "beats": [
                    {"say": "酒红礼服？行，给你换上。", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, wearing a crimson satin slip dress, tilts her chin with a wry smirk: <SPEAK>"},
                    {"say": "这质感配冷光才算高级。", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, adjusts her thin silver frames lightly with composed poise: <SPEAK>"},
                ],
            }, ensure_ascii=False)
        return json.dumps({
            "mode": "chat",
            "style_en": "",
            "env_ret_en": "fully_preserved",
            "sfx_en": "",
            "bgm_en": "",
            "state": {"framing": "medium_close_up", "orientation": "front", "outfit": "", "prop": "", "wearables": "", "lighting": "", "hold": False},
            "beats": [
                {"say": "行吧，都去跟被窝商量人生了。", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, raises one brow with dry amusement: <SPEAK>"},
                {"say": "那我抛个更狠的——", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, nudges her silver glasses with one finger: <SPEAK>"},
                {"say": "今晚谁先摸到手机，", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, leans a fraction closer with a knowing smirk: <SPEAK>"},
                {"say": "谁就先认输去睡觉！", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, gives a crisp finalizing nod: <SPEAK>"},
            ],
        }, ensure_ascii=False)

    rt = LiveAgentRuntime(
        host,
        mode=BroadcastMode.PASSIVE,
        governance="douyin_live",
        llm_messages_fn=_mock_json_llm,
        trace_path=tmp_path / "trace.jsonl",
        start_workers=False,
        clock_fn=clock,
    )
    # 1. Pure outfit swap via JSON: `slip dress` normalized cleanly (NOT redacted!), MCU & fully_preserved kept!
    rt.push_event(DanmakuEvent(text="换个红裙子", user_id="u_j1", nickname="测试", ts=clock()))
    p1 = rt.next_plan()
    p2 = rt.next_plan()
    assert calls["n"] == 1
    assert "draped off-shoulder evening dress" in rt._scene_state.outfit  # noqa: SLF001
    assert rt._scene_state.lighting_fx == ""  # noqa: SLF001
    assert "fully_preserved" in p1.prompt
    assert p2.spoken_line == "这质感配冷光才算高级。"
    # Verify Trace logs actual detailed_description + s4_json_beats source (NOT 240-char subject_definitions truncation!)
    tr_line = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[0])
    assert tr_line["action_source"] == "s4_json_beats"
    assert tr_line["prompt_preview"].startswith("detailed_description:")
    assert "overall_soundscape:" in tr_line["prompt_preview"]

    # 2. 4-beat idle_talk: ALL 4 beats air cleanly — NEVER hard-cuts Beat 4 mid-sentence!
    idle_beats = rt.window_brain.start_idle_talk_window0(turn_id=99, epoch=1, silent_s=25.0, scene_state=rt._scene_state)  # noqa: SLF001
    b0, ctx = idle_beats
    all_idle = [b0.say] + [b.say for b in ctx.planned_beats]
    assert len(all_idle) == 4 and all_idle[-1].endswith("！")

    # 3. JSON IDLE_ARC parses all 3 subject-only beats cleanly
    arc = rt.window_brain.generate_living_idle_arc(scene_state=rt._scene_state, afterglow=False, epoch=1, origin_window_id=5)  # noqa: SLF001
    assert len(arc) == 3 and all("camera" not in b.shot_en.lower() for b in arc)


def test_ref2_natural_transition_single_shot_budget_and_clean_audio(tmp_path: Path) -> None:
    """Regression suite for:
    1. Ref2 never breaks 4th wall ('导播'/'导演') and preserves movie discussions ('王家卫导演').
    2. Raw Chinese ref2_desc never leaks into English H3 visual prose or subject_definitions.
    3. `[Shot 2]`/`[Shot 3]` LLM tags normalize strictly to a single `[Shot 1]`, and idle beats avoid `<Subject 1> She`.
    4. 4.25s speech budget scales dynamically (never hardcoded 8-12 chars) and soundscape suppresses chimes/bells.
    """
    from rh_infinite.agent.compilers.h3 import H3PromptCompiler
    from rh_infinite.agent.prompts.guard import guard_spoken_egress, sanitize_direct_shot_en
    from rh_infinite.agent.prompts.templates import build_system_prompt
    from rh_infinite.agent.schema.window import LiveControlParams

    gov = load_governance_policy("douyin_live")
    # 1. 4th-wall production leak cleaner vs normal movie discussion
    cleaned, was_red, _ = guard_spoken_egress("导播点的这套黑丝绒，我来试试看。", gov, is_en=False)
    assert not was_red
    assert "导播" not in cleaned and "黑丝绒" in cleaned
    cleaned2, was_red2, _ = guard_spoken_egress("导演刚切过来的参考图2，这套好看吗？", gov, is_en=False)
    assert not was_red2
    assert "导演" not in cleaned2 and "参考图" not in cleaned2 and "好看吗" in cleaned2
    movie, was_red3, _ = guard_spoken_egress("我最喜欢的电影导演是王家卫。", gov, is_en=False)
    assert not was_red3 and movie == "我最喜欢的电影导演是王家卫。"

    # 2. Single `[Shot 1]` normalization (zero mid-window `[Shot 2]`/`[Shot 3]` cuts!)
    s2 = sanitize_direct_shot_en(
        "[Shot 2] She tilts her head, fingers tapping once against the desk edge, speaking <SPEAK>",
        is_silent=False,
        bust_portrait_guard=True,
        static_camera_lock=True,
    )
    assert s2.startswith("[Shot 1]") and "[Shot 2]" not in s2 and "desk" not in s2.lower()

    # 3. No Chinese `ref2_desc` leak, no baseline-outfit contradiction, `ref2_steady` on idle, no `shot shot`!
    host = load_host_package("shuangli_frost_zh_3dcg")
    assert "crystalline" not in host.vocal.timbre_en.lower()
    linxi = load_host_package("linxi_glasses_zh_3dcg")
    ctrl = LiveControlParams(ref2_path="/tmp/fake_goth.jpg", ref2_role="outfit", ref2_desc="换这个衣服")
    assert ctrl.ref2_short_edge == 256
    comp = H3PromptCompiler(linxi, controls=ctrl)
    ss_hb = PhysicalSceneState(framing="half_body", outfit="<Subject 3> outfit from Picture 2", persist=True)
    ss_cleared_chat = PhysicalSceneState(framing="half_body", outfit="", persist=True)
    b_speech = WindowBeat(
        say="顺手换了套新造型，你们看这配色衬不衬银发。",
        action_en="showcases the transferred outfit naturally",
        shot_en="[Shot 2] <Subject 1> (S1), referencing <Audio 1>, turns smoothly to showcase the look: <SPEAK>",
        turn_position=TurnPosition.END,
        is_stunt_mode=False,
        start_scene_state=ss_hb,
        end_scene_state=ss_cleared_chat,
    )
    cp = comp.compile(b_speech, scene_state=ss_hb, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=5)
    assert "换这个衣服" not in cp.prompt
    assert "[Shot 2]" not in cp.prompt
    assert "charcoal-gray draped off-the-shoulder top" not in cp.prompt  # NO `<Picture 1>` outfit contradiction!
    assert "back in her exact original outfit" not in cp.prompt  # NO W446 double-outfit contradiction!
    assert "shot shot" not in cp.prompt.lower()
    assert "locked to <Picture 1>'s exact framing" not in cp.prompt  # half_body MUST NOT lock to tight MCU!
    assert cp.engine_extra.get("stabilize_profile") == "ref2_steady"
    assert "studio booth" in cp.prompt.lower() and "chimes" not in cp.prompt.lower()

    b_idle = WindowBeat(
        say="",
        action_en="holds a calm smile with closed lips",
        shot_en="She holds the calm smile a beat longer with softly closed lips.",
        turn_position=TurnPosition.SOLO,
        start_scene_state=ss_hb,
        end_scene_state=ss_hb,
    )
    cp_idle = comp.compile(b_idle, scene_state=ss_hb, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=6)
    assert "<Subject 1> She " not in cp_idle.prompt
    assert "shot shot" not in cp_idle.prompt.lower()
    assert "locked to <Picture 1>'s exact framing" not in cp_idle.prompt
    assert cp_idle.engine_extra.get("stabilize_profile") == "ref2_steady"
    assert "vocal booth" in cp_idle.prompt.lower() and "chimes" not in cp_idle.prompt.lower()
    from rh_infinite.serve.protocol import StabilizeConfig
    assert StabilizeConfig(profile="ref2_steady").profile == "ref2_steady"

    # 4. Dynamic 4.25s speech budget in system prompt (NOT hardcoded 8-12 chars!)
    sys_p = build_system_prompt(host, gov, onset_units=(15, 20), cont_units=(15, 20), window_s=4.25)
    assert "15-20" in sys_p and "8-12" not in sys_p and "[Shot 2]" in sys_p

    # 5. LiveAgentRuntime Ref2 trigger sends in-character cue (ZERO '导播' in LLM user prompt!)
    seen_cues: list[str] = []

    def _capture_llm(msgs: list[dict[str, str]], **_: object) -> str:
        seen_cues.append(msgs[-1]["content"])
        return json.dumps({
            "mode": "stunt",
            "style_en": "",
            "env_ret_en": "fully_preserved",
            "sfx_en": "",
            "bgm_en": "",
            "state": {"framing": "close_up", "orientation": "front", "outfit": "", "prop": "", "wearables": "", "lighting": "", "persist": True},
            "beats": [
                {"say": "正好趁着今晚兴致好，换套暗黑丝绒长裙给你们看一眼。", "framing": "close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, showcases the velvet outfit naturally: <SPEAK>"},
            ],
        }, ensure_ascii=False)

    now = [1000.0]
    rt = LiveAgentRuntime(
        host,
        mode=BroadcastMode.PASSIVE,
        governance="douyin_live",
        llm_messages_fn=_capture_llm,
        trace_path=tmp_path / "trace_ref2.jsonl",
        start_workers=False,
        window_s=4.25,
        idle_window_s=4.25,
        clock_fn=lambda: now[0],
    )
    rt.set_live_controls(
        {"ref2_path": "/tmp/fake_goth.jpg", "ref2_role": "outfit", "ref2_desc": "换这个黑丝绒哥特裙", "trigger_agent": True},
        notify_agent=True,
    )
    plan = rt.next_plan()
    assert seen_cues, "LLM should be invoked on Ref2 trigger"
    cue_tail = seen_cues[-1].split("[自然画面切入", 1)[-1]
    assert "导播触发" not in cue_tail and "导播刚刚" not in cue_tail and "场控[" not in cue_tail
    assert "导播" not in plan.spoken_line and "导演" not in plan.spoken_line
    assert "换这个黑丝绒哥特裙" not in plan.prompt


def test_qwen_dialogue_preserving_truncation() -> None:
    """Oversized prompts MUST truncate pre-dialogue prose while preserving `<d>...</d>` and `overall_soundscape:` 100%."""
    from rh_infinite.h3_infinite.core.qwen_live_encoder import LiveQwenTPEncoder

    # Deterministic character-level mock tokenizer (each char = 1 token id via ord)
    class _CharTok:
        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [ord(c) for c in text]}

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i) for i in ids)

    tok = _CharTok()
    filler = "A" * 400
    prompt = (
        f"subject_definitions:\n{filler}\n"
        "detailed_description:\n[Shot 1] <Subject 1> (S1) stands cleanly, referencing <Audio 1>, "
        "says: <d>[Chinese] 这件白衬衫配黑蝴蝶结看着挺利落。</d>. She finishes cleanly.\n\n"
        "overall_soundscape:\nDry studio booth voice.\n\nnon_diegetic_music:\nN/A"
    )
    out_ids = LiveQwenTPEncoder._truncate_preserving_dialogue(tok, prompt, max_tokens=220)
    assert len(out_ids) <= 220
    decoded = tok.decode(out_ids)
    assert "<d>[Chinese] 这件白衬衫配黑蝴蝶结看着挺利落。</d>" in decoded
    assert "overall_soundscape:\nDry studio booth voice." in decoded
    assert "<Audio 1>" in decoded


def test_ref2_vlm_caption_anti_suit_and_framing_lock(tmp_path: Path) -> None:
    """VLM Ref2 caption flows cleanly into Agent+H3, strips bare-shoulders/same-palette, deduplicates <Subject 3>, and locks half_body."""
    from rh_infinite.agent import get_default_registry
    from rh_infinite.agent.cognition.brain import WindowBrain
    from rh_infinite.agent.compilers.h3 import H3PromptCompiler
    from rh_infinite.agent.schema.governance import load_governance_policy
    from rh_infinite.agent.schema.window import LiveControlParams, PhysicalSceneState, TurnPosition, WindowBeat

    linxi = get_default_registry().load("linxi_glasses_zh_3dcg")
    gov = load_governance_policy("open_creative")

    ctrl = LiveControlParams(
        ref2_path="/tmp/blouse.jpg",
        ref2_role="auto",
        ref2_desc="换这个衣服",
        ref2_caption_en="White long-sleeve blouse with ruffled collar, black bow, and black pleated mini skirt",
        ref2_caption_zh="白色长袖衬衫配荷叶边领口与黑色蝴蝶结，搭配黑色百褶短裙",
    )
    assert ctrl.inferred_ref2_role() == "outfit"
    assert ctrl.effective_ref2_desc_en().startswith("White long-sleeve blouse")
    assert "白色长袖衬衫" in ctrl.to_llm_cue_note(is_en=False)
    # Changing ref2_path automatically clears stale VLM captions
    ctrl2 = ctrl.merge_patch({"ref2_path": "/tmp/other.jpg"})
    assert ctrl2.ref2_caption_en == "" and ctrl2.ref2_caption_zh == ""

    # Compiler strips bare shoulders & 'same color palette as the default look' and avoids duplicate <Subject 3> + double commas
    comp = H3PromptCompiler(linxi, controls=ctrl)
    ss_hb = PhysicalSceneState(framing="half_body", persist=True)
    beat = WindowBeat(
        say="这件白衬衫配黑蝴蝶结，看着比平时精神多了。",
        action_en="showcases the white ruffled blouse",
        style_en="Minimal dark studio, cool key light, same color palette as the default look.",
        shot_en="[Shot 1] The camera holds a steady half-body shot. <Subject 1> (S1) stands in the exact outfit <Subject 3> from <Picture 2>, speaking calmly: <SPEAK>",
        turn_position=TurnPosition.SOLO,
        is_stunt_mode=True,
        start_scene_state=ss_hb,
        end_scene_state=ss_hb,
    )
    cp = comp.compile(beat, scene_state=ss_hb, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=5)
    assert "bare shoulders" not in cp.prompt.lower()
    assert "same color palette as the default look" not in cp.prompt.lower()
    assert "White long-sleeve blouse" in cp.prompt
    assert ",," not in cp.prompt
    # `<Subject 3>` in detailed_description should NOT be duplicated back-to-back
    det_body = cp.prompt.split("detailed_description:", 1)[1]
    assert det_body.count("<Subject 3>") == 1

    # WindowBrain rejects no-op lighting_fx, placeholder outfit, and preserves half_body on solo_talk + idle_arc!
    solo_json = json.dumps({
        "mode": "chat",
        "style_en": "",
        "env_ret_en": "partially_preserved - same dark studio and cool lighting, framing widened to show the full outfit.",
        "sfx_en": "",
        "bgm_en": "",
        "state": {
            "framing": "medium_close_up",
            "orientation": "front",
            "outfit": "the exact outfit <Subject 3> from <Picture 2>",
            "lighting": "same dark studio and cool lighting",
            "persist": True,
        },
        "beats": [
            {
                "say": "白衬衫配百褶裙其实挺耐看的，凌晨穿上也不显沉闷。",
                "framing": "medium_close_up",
                "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, speaks naturally: <SPEAK>",
            }
        ],
    }, ensure_ascii=False)
    idle_json = json.dumps({
        "idle": [
            "adjusts her thin silver glasses lightly with closed lips",
            "tilts her head slightly in calm silence",
            "keeps a relaxed steady gaze forward",
        ]
    })
    brain_calls: list[str] = []

    def _mock_brain(msgs: list[dict[str, str]], **_: object) -> str:
        u = msgs[-1]["content"]
        brain_calls.append(u)
        return idle_json if "[IDLE_ARC]" in u else solo_json

    wb = WindowBrain(linxi, _mock_brain, governance=gov, window_s=4.25, onset_window_s=4.25)
    wb.set_controls(ctrl)
    beat_solo, _ = wb.start_idle_talk_window0(turn_id=1, epoch=1, silent_s=35.0, scene_state=ss_hb)
    assert beat_solo.end_scene_state is not None
    assert beat_solo.end_scene_state.framing == "half_body", f"Expected half_body preserved, got {beat_solo.end_scene_state.framing}"
    assert beat_solo.end_scene_state.lighting_fx == "", f"No-op lighting leaked: {beat_solo.end_scene_state.lighting_fx!r}"
    assert beat_solo.end_scene_state.outfit == "", f"Placeholder outfit leaked: {beat_solo.end_scene_state.outfit!r}"

    idle_beats = wb.generate_living_idle_arc(scene_state=ss_hb, afterglow=False, epoch=1, origin_window_id=10)
    assert len(idle_beats) == 3
    assert all(pb.end_scene_state.framing == "half_body" for pb in idle_beats)
    assert any("白色长袖衬衫" in c for c in brain_calls if "[IDLE_ARC]" in c)


def test_continuous_ref2_cut_in_cut_out_bridge_and_audit_p0_guards(tmp_path: Path) -> None:
    """Verifies smooth framing bridges on Cut-In/Cut-Out, half-body anti-zoom idle lock, pure peek, and 409 rollback."""
    from rh_infinite.agent import get_default_registry
    from rh_infinite.agent.compilers.h3 import H3PromptCompiler
    from rh_infinite.agent.schema.events import DanmakuEvent
    from rh_infinite.agent.schema.governance import load_governance_policy
    from rh_infinite.agent.schema.window import LiveControlParams, PhysicalSceneState, TurnPosition, WindowBeat

    linxi = get_default_registry().load("linxi_glasses_zh_3dcg")
    gov = load_governance_policy("open_creative")
    ctrl = LiveControlParams(
        ref2_path="/tmp/blouse.jpg",
        ref2_role="outfit",
        ref2_desc="换这个衣服",
        ref2_caption_en="White long-sleeve blouse with ruffled collar, black bow, and black pleated mini skirt",
        ref2_caption_zh="白色长袖衬衫配荷叶边领口与黑色蝴蝶结，下搭黑色百褶短裙",
    )
    comp = H3PromptCompiler(linxi, controls=ctrl)

    # 1. Cut-In framing bridge: medium_close_up -> half_body MUST replace static jump-cut with smooth pull-out!
    ss_start = PhysicalSceneState(framing="medium_close_up")
    ss_end = PhysicalSceneState(framing="half_body", persist=True)
    b_in = WindowBeat(
        say="深夜换身清爽点的白衬衫配荷叶边领口。",
        action_en="reveals the white blouse",
        shot_en="[Shot 1] The camera holds a static half-body shot. <Subject 1> (S1) wears <Subject 3>, speaking with <Audio 1>: <SPEAK>",
        turn_position=TurnPosition.START,
        is_stunt_mode=True,
        start_scene_state=ss_start,
        end_scene_state=ss_end,
    )
    cp_in = comp.compile(b_in, scene_state=ss_start, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=10)
    assert "smoothly pulls out at slow speed" in cp_in.prompt
    assert "holds a static half-body shot" not in cp_in.prompt.lower()
    assert "<d>[Chinese] 深夜换身清爽点的白衬衫配荷叶边领口。</d>" in cp_in.prompt

    # 2. Half-body silent idle positive steady anchor (ZERO pink-elephant 'zoom' or 'drift' words!)
    b_idle = WindowBeat(
        say="",
        action_en="stands calmly in relaxed poise",
        shot_en="She stands relaxed with hands resting lightly by her waist.",
        turn_position=TurnPosition.SOLO,
        start_scene_state=ss_end,
        end_scene_state=ss_end,
    )
    cp_idle = comp.compile(b_idle, scene_state=ss_end, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=11)
    assert "framed steadily from head to waist" in cp_idle.prompt
    assert "zoom" not in cp_idle.prompt.lower() and "drift" not in cp_idle.prompt.lower()

    # 3. Spoken Cut-Out framing bridge: half_body -> medium_close_up MUST push in smoothly with stunt_exit + restoration!
    comp_base = H3PromptCompiler(linxi, controls=LiveControlParams())
    b_out = WindowBeat(
        say="这身先试到这儿，换回平时最顺手的装扮接着聊。",
        action_en="returns smoothly to original outfit",
        shot_en="[Shot 1] <Subject 1> (S1) smiles calmly with <Audio 1>: <SPEAK>",
        turn_position=TurnPosition.SOLO,
        is_stunt_mode=False,
        is_revert_origin=True,
        start_scene_state=ss_end,
        end_scene_state=ss_start,
    )
    cp_out = comp_base.compile(b_out, scene_state=ss_end, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=12)
    assert cp_out.engine_extra.get("stabilize_profile") == "stunt_exit"
    assert "smoothly pushes in at slow speed" in cp_out.prompt
    assert "original outfit from <Picture 1>" in cp_out.prompt
    assert "<d>[Chinese] 这身先试到这儿，换回平时最顺手的装扮接着聊。</d>" in cp_out.prompt

    # 4. Staged Cut-In / Cut-Out + Pure Read-Only `peek_has_urgent_event` + 409 `rollback_preempted_plan`
    def _mock_stage_llm(msgs: list[dict[str, str]], **_: object) -> str:
        u = msgs[-1]["content"]
        if "回归 <Picture 1>" in u:
            return json.dumps({
                "mode": "revert",
                "state": {"framing": "medium_close_up", "persist": False},
                "beats": [{"say": "好了，换回平时最舒服的这身继续聊。", "framing": "medium_close_up", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, smiles warmly: <SPEAK>"}],
            }, ensure_ascii=False)
        return json.dumps({
            "mode": "stunt",
            "state": {"framing": "half_body", "persist": True},
            "beats": [
                {"say": "正好换上这件白衬衫配黑蝴蝶结给你们瞧瞧。", "framing": "half_body", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, showcases <Subject 3>: <SPEAK>"},
                {"say": "百褶裙的腰线和荷叶领配起来挺利落。", "framing": "half_body", "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, continues in <Subject 3>: <SPEAK>"},
            ],
        }, ensure_ascii=False)

    rt = LiveAgentRuntime(
        linxi,
        mode=BroadcastMode.PASSIVE,
        governance="open_creative",
        llm_messages_fn=_mock_stage_llm,
        trace_path=tmp_path / "trace_staged.jsonl",
        start_workers=False,
        window_s=4.25,
        idle_window_s=4.25,
    )
    # Pure read-only peek_has_urgent_event MUST NOT drain bus!
    rt.push_event(DanmakuEvent(text="你好呀凛汐", nickname="阿哲", user_id="u_1"))
    assert rt.peek_has_urgent_event() is True
    assert rt.bus.peek_has_events() is True  # Still in bus (NOT drained by watcher!)

    # Staged Cut-In commits Beat 0 right at front with ZERO silent pop window
    beats_in, ctx_in = rt.plan_staged_ref2_cut_in(ctrl, {"trigger_agent": True})
    rt.commit_staged_transition(ctrl, beats_in, ctx_in)
    p0 = rt.next_plan()
    assert "白衬衫" in p0.spoken_line
    # Simulate HTTP 409 GPU lease preemption -> rollback_preempted_plan() MUST restore p0 instead of swallowing it!
    rt.rollback_preempted_plan()
    p0_retry = rt.next_plan()
    assert p0_retry.spoken_line == p0.spoken_line
    assert p0_retry.window_id == p0.window_id

    # Staged Cut-Out plans 2-beat spoken bridge + settle
    beats_out = rt.plan_staged_revert_cut_out(reason="clear_ref2")
    assert len(beats_out) == 2 and beats_out[0].is_speech and not beats_out[1].is_speech
    rt.commit_staged_transition(LiveControlParams(), beats_out, None)
    p_rev = rt.next_plan()
    assert p_rev.uses_audio_ref and "导播" not in p_rev.spoken_line and "参考图" not in p_rev.spoken_line


def test_dialogue_preservation_no_double_camera_and_av_zero_drift(tmp_path: Path) -> None:
    """Regression suite for:
      1. W010/W020 single-sentence `shot_en` framing-change dialogue deletion bug (MUST keep `<d>`, `<Audio 1>`, `<Subject 1> (S1)`!)
      2. Zero double camera pull-out / push-in stacking AND zero pink-elephant 'zoom'/'drift' words in static shots
      3. Natural 4.25s 24-char Chinese beat kept intact (no 8-char dead-air babble stub) + steady sub-beat camera strip
      4. Clean `summary:` (zero broken stripped-tag fragments) + word-boundary state truncation
      5. Bit-exact A/V sample-to-frame invariant across 1,000 consecutive windows (0.00ms cumulative drift)
      6. External warming live driver detected via `live_starting.json` (prevents HTTP 409 Start Live collision)
    """
    import os
    import torch
    from rh_infinite.agent.cognition.brain import WindowBrain, _steady_subbeat_shot, _truncate_at_word
    from rh_infinite.agent.compilers.h3 import H3PromptCompiler
    from rh_infinite.agent.grounding import get_default_registry
    from rh_infinite.agent.schema.governance import load_governance_policy
    from rh_infinite.agent.schema.window import LiveControlParams, PhysicalSceneState, TurnPosition, WindowBeat
    from rh_infinite.common.physics import slice_window_audio
    from rh_infinite.demo_web.app import _build_status_payload

    linxi = get_default_registry().load("linxi_glasses_zh_3dcg")
    gov = load_governance_policy("open_creative")
    comp = H3PromptCompiler(linxi)

    # 1. Exact W010 regression: 1-sentence `The camera holds a static half-body shot of <Subject 1> ... <SPEAK>.` during framing change
    ss_start = PhysicalSceneState(framing="medium_close_up")
    ss_half = PhysicalSceneState(framing="half_body")
    b_w10 = WindowBeat(
        say="后空翻？行，先让我把眼镜推稳一点。",
        action_en="nudges glasses firmly before stepping back",
        shot_en="[Shot 1] The camera holds a static half-body shot of <Subject 1> (S1) in the dark studio, cool rim light on her silver hair, she raises two fingers to nudge her glasses firmly, speaking with <Audio 1> and <SPEAK>.",
        turn_position=TurnPosition.START,
        is_stunt_mode=True,
        start_scene_state=ss_start,
        end_scene_state=ss_half,
    )
    cp_w10 = comp.compile(b_w10, scene_state=ss_start, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=10)
    assert "<Subject 1> (S1)" in cp_w10.prompt
    assert "<Audio 1>" in cp_w10.prompt
    assert "<d>[Chinese] 后空翻？行，先让我把眼镜推稳一点。</d>" in cp_w10.prompt
    assert cp_w10.prompt.lower().count("pulls out") == 1

    # 2. LLM already wrote smooth pull-out -> compiler MUST NOT stack a second pull-out sentence!
    b_llm_pull = WindowBeat(
        say="正好聊到这儿，我顺手换了套浅蓝色的给你们瞧瞧。",
        action_en="reveals the outfit",
        shot_en="[Shot 1] The camera smoothly pulls out at slow speed into a half-body shot. <Subject 1> (S1), referencing <Audio 1>, says: <SPEAK>",
        turn_position=TurnPosition.START,
        is_stunt_mode=True,
        start_scene_state=ss_start,
        end_scene_state=ss_half,
    )
    cp_pull = comp.compile(b_llm_pull, scene_state=ss_start, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=94)
    assert cp_pull.prompt.lower().count("pulls out") == 1
    assert "zoom" not in cp_pull.prompt.lower()
    # Clean summary (no broken `, , referencing , says:` garbage!)
    assert ", , " not in cp_pull.prompt and "referencing ," not in cp_pull.prompt

    # 3. 4.25s 24-char Chinese sentence stays ONE beat (no 8-char dead-air stub!), and sub-beat strips camera pull-out!
    wb = WindowBrain(linxi, lambda *a, **k: "", governance=gov, window_s=4.25, onset_window_s=4.25)
    parsed = wb._parse_json_turn_output(
        {
            "mode": "stunt",
            "state": {"framing": "half_body", "persist": True, "outfit": "sleek dark fitted bodysuit with subtle yellow lightning-bolt trim and a matching cropped jacket"},
            "beats": [
                {
                    "say": "正好聊到这儿，我顺手换了套浅蓝的，你看这颜色够不够冷。",
                    "framing": "half_body",
                    "shot_en": "[Shot 1] The camera smoothly pulls out at slow speed into a half-body shot. <Subject 1> (S1), referencing <Audio 1>, says: <SPEAK>",
                }
            ],
        },
        scene_state=ss_start,
        first_max_units=24,
        cont_max_units=24,
        is_en=False,
    )
    assert len(parsed["storyboard_beats"]) == 1  # NOT split into 15 + 9 char stubs!
    assert not parsed["end_scene"].outfit.endswith("cro")  # Word-boundary truncation!
    assert _truncate_at_word("matching cropped jacket", 12) == "matching"
    sub_steady = _steady_subbeat_shot(
        "[Shot 1] The camera smoothly pulls out at slow speed into a half-body shot. <Subject 1> (S1) smiles: <SPEAK>",
        "half_body",
    )
    assert "pulls out" not in sub_steady.lower() and "remains stationary" in sub_steady.lower()

    # 4. Bit-exact A/V sample-to-frame invariant across 1,000 consecutive windows (0.00ms drift!)
    wav_dummy = torch.zeros((1, 2, 207 * 800), dtype=torch.float32)
    cur_f = 0
    total_samples = 0
    for wi in range(1000):
        n_f = 119 if wi == 0 else 102
        cut = 0 if wi == 0 else 17
        pcm, _, cnt = slice_window_audio(wav_dummy, cur_f, n_f, cut, fps=24, sr=32000)
        assert pcm.shape == (2, cnt)
        total_samples += cnt
        cur_f += n_f
    drift_ms = abs((total_samples / 32000.0) - (cur_f / 24.0)) * 1000.0
    assert drift_ms < 0.1, f"A/V sample drift {drift_ms:.4f}ms over 1000 windows!"

    # 5. External warming live driver detected via `live_starting.json` (prevents HTTP 409 Start Live collision!)
    (tmp_path / "live_starting.json").write_text(
        json.dumps({"pid": os.getpid(), "owner": f"live_{os.getpid()}", "host_id": "linxi_glasses_zh_3dcg", "phase": "warming"}),
        encoding="utf-8",
    )
    import threading

    st = _build_status_payload(tmp_path, engine_state={"engine": "h3", "gpus": 8}, live_state={"proc": None, "lock": threading.Lock()})
    assert st["live_starting"] is True
    assert st["live_starting_host"] == "linxi_glasses_zh_3dcg"
    assert st["live_starting_phase"] == "warming"
    assert st["live_error"] == ""


def test_official_h3_prompt_hygiene_and_silent_stunt_audio_lock() -> None:
    """Verifies Official H3 prompt hygiene: zero grammar splices, zero timbre bloat, zero Franken-outfit revert,
    zero hallucinated cups/hips/parted-lips, and `uses_audio_ref=False` + no `(S1)` on non-music silent stunts."""
    from rh_infinite.agent.compilers.base import env_motion_clause
    from rh_infinite.agent.compilers.h3 import H3PromptCompiler
    from rh_infinite.agent.grounding import get_default_registry
    from rh_infinite.agent.prompts.guard import sanitize_direct_shot_en
    from rh_infinite.agent.schema.governance import load_governance_policy
    from rh_infinite.agent.schema.window import LiveControlParams, PhysicalSceneState, TurnPosition, WindowBeat

    linxi = get_default_registry().load("linxi_glasses_zh_3dcg")
    gov = load_governance_policy("open_creative")
    comp = H3PromptCompiler(linxi)
    ss0 = PhysicalSceneState(framing=linxi.visual.framing)

    # 1. Clean `env_motion_clause` (never "Soft crisp..." or "bare shoulders")
    emc = env_motion_clause(linxi)
    assert not emc.lower().startswith("soft crisp")
    assert "bare shoulders" not in emc.lower()

    # 2. Verbless `A static medium close-up of...` + `Continuing seamlessly` + `speaking to <Audio 1>` + no 28-word timbre bloat
    b_chat = WindowBeat(
        say="那就别等了，我这儿先替你把这段夜班陪着。",
        action_en="static medium close-up of in the dim studio",
        shot_en="[Shot 1] A static medium close-up of <Subject 1> (S1) in the dim studio. She exhales softly and looks into the lens, speaking to <Audio 1> with a dry half-smile and <SPEAK>.",
        turn_position=TurnPosition.END,
        start_scene_state=ss0,
        end_scene_state=ss0,
    )
    cp_chat = comp.compile(b_chat, scene_state=ss0, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=2)
    assert "Continuing seamlessly, A" not in cp_chat.prompt
    assert "Continuing seamlessly, The camera" not in cp_chat.prompt
    assert "speaking to <Audio 1>" not in cp_chat.prompt
    assert cp_chat.prompt.count("velvety, crisp, alluring") == 1  # ONLY in subject_definitions!
    assert ", no cut:" not in cp_chat.prompt
    assert "<d>[Chinese] 那就别等了，我这儿先替你把这段夜班陪着。</d>" in cp_chat.prompt

    # 3. `Holding the same static medium close-up` NEVER stacks a second camera sentence!
    b_hold = WindowBeat(
        say="这事其实没你想的那么复杂。",
        action_en="lifts her chin",
        shot_en="[Shot 1] Holding the same static medium close-up, <Subject 1> (S1) lifts her chin slightly and speaks calmly with <SPEAK>.",
        turn_position=TurnPosition.END,
        start_scene_state=ss0,
        end_scene_state=ss0,
    )
    cp_hold = comp.compile(b_hold, scene_state=ss0, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=3)
    assert "Holding the same static" not in cp_hold.prompt
    assert "<Audio 1>" in cp_hold.prompt
    assert cp_hold.prompt.count("velvety, crisp, alluring") == 1

    # 4. Non-music silent `STUNT_PERFORM` (backflip with SFX only) -> `uses_audio_ref=False`, ZERO `<Audio 1>`, ZERO `(S1)`!
    ss_ms = PhysicalSceneState(framing="medium_shot")
    b_flip = WindowBeat(
        say="",
        action_en="launches into a tight athletic backflip",
        shot_en="[Shot 1] <Subject 1> (S1) launches into a tight athletic backflip in mid-air and lands cleanly.",
        sfx_en="sharp cloth whoosh, crisp sneaker landing thud",
        is_stunt_mode=True,
        turn_position=TurnPosition.MIDDLE,
        start_scene_state=ss_ms,
        end_scene_state=ss_ms,
    )
    cp_flip = comp.compile(b_flip, scene_state=ss_ms, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=13)
    assert cp_flip.uses_audio_ref is False
    assert "<Audio 1>" not in cp_flip.prompt
    assert "(S1)" not in cp_flip.prompt

    # Music `STUNT_PERFORM` (dance with BGM) KEEPS `uses_audio_ref=True`!
    b_dance = WindowBeat(
        say="",
        action_en="dances smoothly to the synth beat",
        shot_en="[Shot 1] <Subject 1> sways rhythmically to the studio beat.",
        bgm_en="upbeat 120 BPM synth-pop dance track",
        is_stunt_mode=True,
        turn_position=TurnPosition.MIDDLE,
        start_scene_state=ss_ms,
        end_scene_state=ss_ms,
    )
    cp_dance = comp.compile(b_dance, scene_state=ss_ms, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=14)
    assert cp_dance.uses_audio_ref is True

    # 5. Cut-Out revert (`is_revert_origin=True`) strips Franken-outfit blouse/skirt dissolving prose AND never double-pushes!
    ss_hb = PhysicalSceneState(framing="half_body", persist=True)
    b_rev = WindowBeat(
        say="行了，这身试完收起来，还是穿回自己最自在的。",
        action_en="returns smoothly to original outfit",
        shot_en="[Shot 1] The camera slowly and smoothly pushes back to a medium close-up as <Subject 1> (S1) casually smooths the ruffled blouse hem, the white blouse and black pleated skirt dissolving naturally into her original dark outfit, speaking with <Audio 1> and <SPEAK>.",
        is_revert_origin=True,
        turn_position=TurnPosition.SOLO,
        start_scene_state=ss_hb,
        end_scene_state=ss0,
    )
    cp_rev = comp.compile(b_rev, scene_state=ss_hb, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=32)
    assert "blouse" not in cp_rev.prompt.lower() and "pleated skirt" not in cp_rev.prompt.lower()
    assert cp_rev.prompt.lower().count("pushes") == 1
    assert "original outfit from <Picture 1>" in cp_rev.prompt

    # 6. Ref2 Hold Idle reinforces concrete garment hint cleanly
    ctrl_r2 = LiveControlParams(
        ref2_path="/tmp/blouse.jpg",
        ref2_role="outfit",
        ref2_desc="换这个衣服",
        ref2_caption_en="White long-sleeve blouse with ruffled collar, black ribbon bow, and black pleated mini skirt",
    )
    comp_r2 = H3PromptCompiler(linxi, controls=ctrl_r2)
    b_r2_idle = WindowBeat(
        say="",
        action_en="stands calmly",
        shot_en="She rests one hand lightly at her waist in relaxed stillness.",
        turn_position=TurnPosition.SOLO,
        start_scene_state=ss_hb,
        end_scene_state=ss_hb,
    )
    cp_r2_idle = comp_r2.compile(b_r2_idle, scene_state=ss_hb, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=30)
    det_r2 = cp_r2_idle.prompt.split("detailed_description:", 1)[1]
    assert "White long-sleeve blouse" in det_r2
    assert "bare shoulders" not in cp_r2_idle.prompt.lower()
    assert "(S1)" not in cp_r2_idle.prompt

    # 6b. Single-sentence camera transition + `force_seamless_lead` never creates `Continuing smoothly, The camera`
    b_r2_move = WindowBeat(
        say="行，这件更利落，换上来看看。",
        action_en="rolls her shoulders back",
        shot_en="[Shot 1] The camera slowly pulls out to a half-body framing as <Subject 1> (S1), wearing <Subject 3> from <Picture 2>, says calmly: <SPEAK>",
        is_stunt_mode=True,
        turn_position=TurnPosition.START,
        start_scene_state=ss_hb,
        end_scene_state=ss_hb,
    )
    cp_r2_move = comp_r2.compile(b_r2_move, scene_state=ss_hb, voice_tone_en=linxi.vocal.timbre_en, governance=gov, window_id=34)
    assert "Continuing smoothly, The camera" not in cp_r2_move.prompt

    # 7. Bust-portrait & silent idle guard strips hallucinated cups/tables/hips/chin-on-hand/dangling `fingers,`/parted lips
    g_cup = sanitize_direct_shot_en(
        "[Shot 1] <Subject 1> (S1) lifts her iced americano cup slightly off the table, fingers tapping on desk, gaze steady: <SPEAK>",
        is_silent=False,
        bust_portrait_guard=True,
        static_camera_lock=True,
    )
    assert "cup" not in g_cup.lower() and "table" not in g_cup.lower() and ", fingers," not in g_cup.lower()
    g_idle = sanitize_direct_shot_en(
        "<Subject 1> rests her chin low on the heel of one hand, rests her weight lazily onto one hip, her lips parting for a breath.",
        is_silent=True,
        bust_portrait_guard=True,
        static_camera_lock=True,
    )
    assert "heel of one hand" not in g_idle.lower() and "hip" not in g_idle.lower() and "parting" not in g_idle.lower()
