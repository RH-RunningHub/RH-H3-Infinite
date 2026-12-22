"""CPU unit tests for the Unified Bilingual Demo Web Studio API (`rh_infinite/demo_web/`)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from rh_infinite.demo_web.app import build_app


def _make_client(tmp_path: Path, *, default_engine: str = "h3", default_gpus: int = 8) -> TestClient:
    app = build_app(
        tmp_path / "live_run",
        cinema_root=tmp_path / "cinema_projects",
        realita_root=tmp_path / "realita_outputs",
        default_engine=default_engine,
        default_gpus=default_gpus,
    )
    return TestClient(app)


def test_index_static_assets_and_zero_cdn(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    r = client.get("/")
    assert r.status_code == 200
    assert "/static/studio.css" in r.text
    assert "/static/studio.js" in r.text
    assert "/static/vendor/hls.min.js" in r.text
    assert "cdn.jsdelivr.net" not in r.text
    assert "unpkg.com" not in r.text

    css = client.get("/static/studio.css")
    assert css.status_code == 200
    assert "object-fit: contain !important" in css.text

    hls = client.get("/static/vendor/hls.min.js")
    assert hls.status_code == 200 and len(hls.content) > 10_000


def test_health_and_dual_engine_switcher(tmp_path: Path) -> None:
    client = _make_client(tmp_path, default_engine="h3", default_gpus=8)

    h = client.get("/api/v1/health")
    assert h.status_code == 200
    hb = h.json()
    assert hb["ok"] is True and hb["engine"] == "h3" and hb["gpus"] == 8

    eng0 = client.get("/api/v1/engine")
    assert eng0.status_code == 200
    assert eng0.json()["engine"] == "h3"

    sw = client.post("/api/v1/engine", json={"engine": "realita", "gpus": 4})
    assert sw.status_code == 200
    swb = sw.json()
    assert swb["ok"] is True and swb["engine"] == "realita" and swb["gpus"] == 4

    h2 = client.get("/api/v1/health").json()
    assert h2["engine"] == "realita" and h2["gpus"] == 4

    ctrl = [
        json.loads(line)
        for line in (tmp_path / "live_run" / "session_control.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert ctrl[-1]["action"] == "switch_engine" and ctrl[-1]["engine"] == "realita"

    # Reject unsupported engine or GPU count
    assert client.post("/api/v1/engine", json={"engine": "unknown"}).status_code == 422
    assert client.post("/api/v1/engine", json={"engine": "h3", "gpus": 3}).status_code == 422


def test_live_hosts_chat_mode_persona_switch_and_egress_redaction(tmp_path: Path) -> None:
    run_dir = tmp_path / "live_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ready.json").write_text(
        json.dumps(
            {
                "ready": True,
                "width": 768,
                "height": 1344,
                "host_id": "chloe_neon_en_female",
                "host_name": "Chloe",
                "language": "en",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "effective_config.json").write_text(json.dumps({"engine": {"width": 768}}), encoding="utf-8")

    client = _make_client(tmp_path)

    st = client.get("/api/v1/status")
    assert st.status_code == 200 and st.json()["host_id"] == "chloe_neon_en_female"
    assert client.get("/api/status").json()["host_id"] == "chloe_neon_en_female"
    assert client.get("/api/v1/config").json()["engine"]["width"] == 768

    hosts = client.get("/api/v1/hosts")
    assert hosts.status_code == 200
    ids = {h["host_id"] for h in hosts.json()["hosts"]}
    assert {"chloe_neon_en_female", "xiaoman_beach_9x16"}.issubset(ids)

    # Chat & mode queues
    assert client.post("/api/v1/chat", json={"type": "chat", "text": "Hi!", "nickname": "Sam"}).status_code == 200
    assert client.post("/api/v1/mode", json={"mode": "proactive"}).status_code == 200
    assert client.post("/api/v1/mode", json={"mode": "invalid"}).status_code == 400

    # Persona & session switch validation
    assert client.post("/api/v1/session/persona", json={}).status_code == 400
    assert client.post("/api/v1/session/persona", json={"name": "Chloe V2"}).status_code == 200
    assert client.post("/api/v1/session/switch", json={"width": 770, "height": 1344}).status_code == 400
    assert client.post("/api/v1/session/switch", json={"host": "xiaoman_beach_9x16", "width": 768, "height": 1344}).status_code == 200

    # Upload validation
    assert (
        client.post(
            "/api/v1/session/upload?kind=image",
            files={"file": ("bad.exe", b"nope", "application/octet-stream")},
        ).status_code
        == 400
    )
    r_up = client.post(
        "/api/v1/session/upload?kind=image",
        files={"file": ("ref.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
    )
    assert r_up.status_code == 200 and Path(r_up.json()["path"]).is_file()

    # Egress sink validation & secret redaction
    assert client.post("/api/v1/egress/sinks", json={"protocol": "rtmp", "url": "http://bad"}).status_code == 400
    r_rtmp = client.post(
        "/api/v1/egress/sinks",
        json={"protocol": "rtmp", "url": "rtmp://live.example.com/app/secret_stream_key_999"},
    )
    assert r_rtmp.status_code == 200
    body = r_rtmp.json()
    assert "secret_stream_key_999" not in body["target"] and "***" in body["target"]
    assert client.delete(f"/api/v1/egress/sinks/{body['sink_id']}").status_code == 200
    assert client.post("/api/v1/egress/record", json={"action": "start"}).status_code == 200


def test_realita_and_cinema_subrouters(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Realita presets, jobs & upload
    r_pre = client.get("/api/v1/realita/presets")
    assert r_pre.status_code == 200
    pb = r_pre.json()
    assert pb["engine"] == "realita"
    assert pb["durations_s"] == [5, 15, 30, 60]
    assert pb["max_ref_images"] == 6

    r_jobs = client.get("/api/v1/realita/jobs")
    assert r_jobs.status_code == 200 and r_jobs.json()["jobs"] == []

    r_up_r = client.post(
        "/api/v1/realita/upload?kind=image",
        files={"file": ("portrait.jpg", b"\xff\xd8\xff\xe0fake", "image/jpeg")},
    )
    assert r_up_r.status_code == 200 and r_up_r.json()["ok"] is True

    # Cinema projects & upload
    r_cp = client.get("/api/v1/cinema/projects")
    assert r_cp.status_code == 200 and r_cp.json()["projects"] == []

    r_up_c = client.post(
        "/api/v1/cinema/upload?kind=image",
        files={"file": ("hero.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
    )
    assert r_up_c.status_code == 200 and r_up_c.json()["ok"] is True


def test_tail_jsonl_o1_large_log_and_utf8_boundary(tmp_path: Path) -> None:
    from rh_infinite.demo_web.app import _tail_jsonl

    log_p = tmp_path / "live_log.jsonl"
    # Write ~300 KB of multi-byte UTF-8 JSONL lines (> default 64 KiB tail chunk)
    with log_p.open("w", encoding="utf-8") as f:
        for i in range(1500):
            f.write(json.dumps({"window": i, "thought": f"霜璃第{i}帧在场微光" * 4}, ensure_ascii=False) + "\n")

    tail = _tail_jsonl(log_p, max_lines=35, chunk_bytes=16384)
    assert len(tail) == 35
    assert [r["window"] for r in tail] == list(range(1465, 1500))
    assert "霜璃第1499帧" in tail[-1]["thought"]


def test_governance_session_api(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r_get = client.get("/api/v1/session/governance")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["ok"] is True
    assert "open_creative" in body["presets"]
    assert "cn_live_strict" in body["presets"]
    assert "douyin_live" in body["presets"]
    assert body["active"]["preset_id"] == "douyin_live"

    # Reject empty body & unknown preset
    assert client.post("/api/v1/session/governance", json={}).status_code == 400
    assert client.post("/api/v1/session/governance", json={"preset": "nonexistent_preset"}).status_code == 400

    # Queue preset + runtime patch into session_control.jsonl
    r_post = client.post(
        "/api/v1/session/governance",
        json={
            "preset": "cn_live_strict",
            "patch": {"compliance": {"add_banned_speech_terms": ["测试违禁词"]}},
        },
    )
    assert r_post.status_code == 200
    assert r_post.json()["queued"] == "set_governance"

    ctrl = [
        json.loads(line)
        for line in (tmp_path / "live_run" / "session_control.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert ctrl[-1]["action"] == "set_governance"
    assert ctrl[-1]["preset"] == "cn_live_strict"
    assert ctrl[-1]["patch"]["compliance"]["add_banned_speech_terms"] == ["测试违禁词"]

    # Invalid regex inside governance patch must be rejected upfront with HTTP 422!
    r_bad = client.post(
        "/api/v1/session/governance",
        json={"preset": "douyin_live", "patch": {"compliance": {"add_banned_speech_regex": ["[unclosed"]}}},
    )
    assert r_bad.status_code == 422


def test_host_library_crud_agent_config_and_trace_api(tmp_path: Path, monkeypatch) -> None:
    from rh_infinite.agent.grounding.registry import HostRegistry

    # Isolate registry to tmp_path so tests never mutate repo configs/hosts!
    hosts_dir = tmp_path / "hosts"
    src_reg = HostRegistry()
    tmp_reg = HostRegistry(hosts_dir=hosts_dir, repo_root=src_reg.repo_root)
    tmp_reg.save(src_reg.load("chloe_neon_en_female"), overwrite=True)

    monkeypatch.setattr("rh_infinite.demo_web.app.get_default_registry", lambda: tmp_reg)

    run_dir = tmp_path / "live_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ready.json").write_text(
        json.dumps({"ready": True, "host_id": "chloe_neon_en_female"}),
        encoding="utf-8",
    )
    (run_dir / "agent_trace.jsonl").write_text(
        json.dumps({"window_id": 1, "broadcast_state": "audience_reply", "spoken_line": "Hi!"}) + "\n",
        encoding="utf-8",
    )

    client = _make_client(tmp_path)

    # Validate & show
    rv = client.post("/api/v1/hosts/validate", json={})
    assert rv.status_code == 200 and rv.json()["all_valid"] is True and rv.json()["total"] == 1
    rd = client.get("/api/v1/hosts/chloe_neon_en_female")
    assert rd.status_code == 200 and rd.json()["host"]["schema_version"] == 2
    assert client.get("/api/v1/hosts/does_not_exist").status_code == 404

    # Clone -> Patch -> Delete
    rc = client.post(
        "/api/v1/hosts/chloe_neon_en_female/clone",
        json={"new_host_id": "chloe_test_clone", "overrides": {"display_title": "Chloe Test Clone"}},
    )
    assert rc.status_code == 201 and rc.json()["host_id"] == "chloe_test_clone"
    assert client.post("/api/v1/hosts/chloe_neon_en_female/clone", json={"new_host_id": "chloe_test_clone"}).status_code == 409

    rp = client.patch(
        "/api/v1/hosts/chloe_test_clone",
        json={"patch": {"persona": {"name": "Chloe Prime"}}, "persist": True},
    )
    assert rp.status_code == 200 and rp.json()["host"]["persona"]["name"] == "Chloe Prime"

    # Refuse invalid dimensions on PATCH (422)
    assert (
        client.patch(
            "/api/v1/hosts/chloe_test_clone",
            json={"patch": {"visual": {"width": 770}}, "persist": False},
        ).status_code
        == 422
    )

    # Refuse deleting active live host (409), allow deleting cloned host (200)
    assert client.delete("/api/v1/hosts/chloe_neon_en_female").status_code == 409
    assert client.delete("/api/v1/hosts/chloe_test_clone").status_code == 200
    assert client.delete("/api/v1/hosts/chloe_test_clone").status_code == 404

    # Agent Hyperparams GET/POST + validation (422 on invalid range)
    r_cfg = client.get("/api/v1/agent/config")
    assert r_cfg.status_code == 200 and "llm" in r_cfg.json()["active"]
    r_cfg_ok = client.post("/api/v1/agent/config", json={"patch": {"llm": {"temp_onset": 0.9}}})
    assert r_cfg_ok.status_code == 200 and r_cfg_ok.json()["active"]["llm"]["temp_onset"] == 0.9
    r_cfg_bad = client.post("/api/v1/agent/config", json={"patch": {"llm": {"temp_onset": 9.9}}})
    assert r_cfg_bad.status_code == 422

    # Agent Trace GET
    r_tr = client.get("/api/v1/agent/trace?limit=10")
    assert r_tr.status_code == 200 and r_tr.json()["count"] == 1
    assert r_tr.json()["traces"][0]["spoken_line"] == "Hi!"


def test_quick_cast_and_at_mention_rewriting(tmp_path: Path, monkeypatch) -> None:
    from rh_infinite.agent.grounding.registry import HostRegistry
    from rh_infinite.demo_web.cinema_api import _extract_dialogue_line, _rewrite_at_mentions

    # Isolate host registry so quick_cast writes only under tmp_path
    hosts_dir = tmp_path / "hosts"
    src_reg = HostRegistry()
    tmp_reg = HostRegistry(hosts_dir=hosts_dir, repo_root=src_reg.repo_root)
    tmp_reg.save(src_reg.load("chloe_neon_en_female"), overwrite=True)
    monkeypatch.setattr("rh_infinite.demo_web.app.get_default_registry", lambda: tmp_reg)

    client = _make_client(tmp_path)

    # Upload portrait via /api/v1/session/upload and fetch it back via preview URL
    r_up = client.post(
        "/api/v1/session/upload?kind=image",
        files={"file": ("new_host.png", b"\x89PNG\r\n\x1a\nfakebytes", "image/png")},
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert up_body["url"].startswith("/api/v1/session/uploads/")
    assert client.get(up_body["url"]).status_code == 200

    # Quick-cast with just image + Chinese persona text (no voice needed!)
    r_qc = client.post(
        "/api/v1/hosts/quick_cast",
        json={
            "ref_image": up_body["path"],
            "name": "阿梨",
            "persona_text": "毒舌幽默的深夜电台主播，爱聊电影和咖啡",
            "go_live": False,
        },
    )
    assert r_qc.status_code == 201
    qc = r_qc.json()
    assert qc["ok"] is True
    assert qc["name"] == "阿梨"
    assert qc["action_taken"] == "saved"
    assert qc["validation"]["valid"] is True
    assert qc["host_id"].startswith("custom_")

    # Verify @mention rewriting honors P0-3 video-audio offset
    rewritten = _rewrite_at_mentions(
        "@图1 在 @图2 中微笑，动作参考 @视频1，用 @音频1 说话",
        n_img=2,
        n_vid=1,
        video_include_audio=[True],
        n_aud=1,
    )
    assert "<Subject 1>" in rewritten and "<Subject 2>" in rewritten
    assert "<Video 1>" in rewritten and "<Audio 2>" in rewritten

    assert _extract_dialogue_line('@图1 笑着说：“今晚吃什么呀”') == "今晚吃什么呀"
    assert _extract_dialogue_line("@图1 笑着说：欢迎来到我的直播间") == "欢迎来到我的直播间"

    # Regression: build_system_prompt must succeed for ALL hosts (both zh and en!)
    from rh_infinite.agent.prompts.templates import build_system_prompt
    from rh_infinite.agent.schema.governance import load_governance_policy

    gov = load_governance_policy("douyin_live")
    for hid in src_reg.list_ids():
        pkg = src_reg.load(hid)
        sp = build_system_prompt(pkg, gov, onset_units=(8, 12), cont_units=(8, 13), window_s=2.83)
        assert pkg.persona.name in sp and len(sp) > 100


def test_live_controls_ref2_upload_and_h3_compiler(tmp_path: Path) -> None:
    import io
    from PIL import Image

    from rh_infinite.agent import H3PromptCompiler, LiveAgentRuntime, LiveControlParams, load_host_package
    from rh_infinite.agent.schema.governance import load_governance_policy
    from rh_infinite.agent.schema.window import PhysicalSceneState, WindowBeat

    client = _make_client(tmp_path)

    # 1. Verify HTML stays clean & chat-first (Ref2 click-to-trigger + Reset Origin + Chat + optional emotion drawer; ZERO manual form bloat!)
    html = client.get("/").text
    for dom_id in ("ref2Drop", "lcRef2Desc", "btnTriggerRef2", "btnResetOrigin", "chatForm", "emoDrawer", "slGentle", "slDark", "slCute"):
        assert dom_id in html, f"missing essential element {dom_id}"
    for bloated_id in ("lcLightingPreset", "lcWeatherFx", "lcAudioMode", "lcSpeechRate", "lcCustomOutfit", "lcCustomProp"):
        assert bloated_id not in html, f"bloated manual form knob {bloated_id} must be owned by Agent, not UI!"

    # 2. Upload arbitrary landscape image to /api/v1/session/ref2_upload -> auto-padded to 384x512
    buf = io.BytesIO()
    Image.new("RGB", (1200, 800), (180, 40, 90)).save(buf, format="PNG")
    r_up = client.post(
        "/api/v1/session/ref2_upload",
        files={"file": ("outfit_wide.png", buf.getvalue(), "image/png")},
    )
    assert r_up.status_code == 200
    up = r_up.json()
    assert up["ok"] is True and up["width"] == 384 and up["height"] == 512
    with Image.open(up["path"]) as im_chk:
        assert im_chk.size == (384, 512)
    assert client.get(up["url"]).status_code == 200

    # 3. GET & POST /api/v1/session/live_controls (minimal human inputs: Ref2 + emotion sliders)
    r_get = client.get("/api/v1/session/live_controls")
    assert r_get.status_code == 200 and r_get.json()["ok"] is True

    r_set = client.post(
        "/api/v1/session/live_controls",
        json={
            "ref2_path": up["path"],
            "ref2_url": up["url"],
            "ref2_role": "auto",
            "ref2_desc": "gothic black lace dress",
            "emotion_sliders": {"dark": 100},
        },
    )
    assert r_set.status_code == 200
    act = r_set.json()["active"]
    assert act["ref2_path"] == up["path"]
    assert act["emotion_sliders"]["dark"] == 100

    st = client.get("/api/v1/status").json()
    assert st["live_controls"]["ref2_path"] == up["path"]

    r_rst = client.post("/api/v1/session/live_controls", json={"reset_all": True})
    assert r_rst.status_code == 200
    assert r_rst.json()["active"]["ref2_path"] == ""
    assert r_rst.json()["active"]["emotion_sliders"]["dark"] == 0

    # 4. Autonomous Agent Intelligence: LLM decides French, slow speech, ASMR raw audio, stage_bg, skin_makeup, persist=True!
    pkg = load_host_package("linxi_glasses_zh_3dcg")
    mock_llm_json = json.dumps(
        {
            "mode": "stunt",
            "style_en": "",
            "env_ret_en": "",
            "sfx_en": "crisp caramelized strawberry shell cracking softly",
            "bgm_en": "",
            "state": {
                "framing": "macro_tabletop",
                "orientation": "front",
                "outfit": "barista apron",
                "prop": "crispy glazed strawberry",
                "wearables": "",
                "stage_bg": "cozy Paris street cafe counter",
                "skin_makeup": "warm light-medium skin with dusty-rose lipstick",
                "lighting": "soft warm afternoon cafe sunlight",
                "lang": "fr",
                "speech_rate": "slow",
                "audio_mode": "asmr_raw",
                "persist": True,
                "hold": True,
            },
            "beats": [
                {
                    "say": "Bonjour, écoute ce bruit croustillant.",
                    "framing": "macro_tabletop",
                    "shot_en": "[Shot 1] Static macro tabletop close-up. <Subject 1> (S1), referencing <Audio 1>, gently presses the crispy glazed strawberry and whispers <SPEAK>.",
                }
            ],
        },
        ensure_ascii=False,
    )
    rt = LiveAgentRuntime(pkg, start_workers=False, llm_messages_fn=lambda *a, **k: mock_llm_json)
    try:
        rt.set_live_controls({"ref2_path": up["path"], "ref2_role": "auto", "ref2_desc": "gothic black lace dress"})
        rt.push_raw_event({"type": "chat", "nickname": "阿哲", "text": "去巴黎咖啡馆法语慢速ASMR捏脆皮草莓"})
        plan = rt.next_plan(max_wait_s=0.0)
        assert "<Subject 3>" in plan.prompt and "<Picture 2>" in plan.prompt
        assert "<d>[French] Bonjour, écoute ce bruit croustillant.</d>" in plan.prompt
        assert "speaking slowly" in plan.prompt
        assert "ASMR" in plan.prompt
        assert plan.engine_extra.get("audio_mode") == "asmr_raw"
        assert plan.end_scene_state["persist"] is True
        assert plan.end_scene_state["stage_bg"] == "cozy Paris street cafe counter"
        assert plan.end_scene_state["skin_makeup"] == "warm light-medium skin with dusty-rose lipstick"

        # Emotion slider change actively notifies Agent via StageCmdEvent!
        rt.set_live_controls({"emotion_sliders": {"dark": 100}})
        assert rt.has_urgent_event() is True
    finally:
        rt.close()

    # 5. Multi-scenario isolation (ZERO Frankenstein pile-up!), truncated JSON salvage, Director Ref2 trigger & Smooth Revert!
    from rh_infinite.agent.cognition.brain import _extract_json_object

    # 5a. Truncated JSON salvage prevents "行，咱们接着聊。" fallback
    trunc = (
        '{"mode":"stunt","style_en":"","env_ret_en":"","sfx_en":"","bgm_en":"",'
        '"state":{"framing":"medium_shot","orientation":"front","outfit":"","prop":"","wearables":"",'
        '"stage_bg":"","skin_makeup":"","lighting":"","lang":"","speech_rate":"normal","audio_mode":"standard","persist":false,"hold":false},'
        '"beats":[{"say":"后空翻？那你看好了。","framing":"medium_shot","shot_en":"[Shot 1] <Subject 1> (S1), referencing <Audio 1>, smirks: <SPEAK>"},'
        '{"say":"这一跳够稳吧。","framing":"medium_shot","shot_en":"[Shot 1] <Subject 1> (S1) lands crisply'
    )
    salvaged = _extract_json_object(trunc)
    assert salvaged is not None and salvaged["mode"] == "stunt" and len(salvaged["beats"]) == 1
    assert salvaged["beats"][0]["say"] == "后空翻？那你看好了。"

    # 5b. Sequential unrelated demos must NOT accumulate suit + lipstick + strawberry + Paris together!
    responses = iter(
        [
            json.dumps(
                {
                    "mode": "stunt",
                    "state": {
                        "framing": "medium_shot",
                        "outfit": "black tailored three-piece suit",
                        "stage_bg": "dark rainy stage",
                        "skin_makeup": "half-lip bean-paste lipstick",
                        "prop": "glossy crisp strawberry",
                        "audio_mode": "asmr_raw",
                        "persist": True,
                    },
                    "beats": [
                        {
                            "say": "暴雨黑西装配草莓。",
                            "framing": "medium_shot",
                            "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, speaks <SPEAK>.",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            # Next unrelated scenario: Paris French lesson (omits outfit/prop/skin_makeup/audio_mode!)
            json.dumps(
                {
                    "mode": "stunt",
                    "state": {
                        "framing": "medium_close_up",
                        "stage_bg": "sunny Parisian street cafe",
                        "lang": "fr",
                        "speech_rate": "slow",
                        "persist": True,
                    },
                    "beats": [
                        {
                            "say": "Bonjour, on marche ?",
                            "framing": "medium_close_up",
                            "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, smiles warmly <SPEAK>.",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            # Director Ref2 trigger response (lipstick promotion)
            json.dumps(
                {
                    "mode": "stunt",
                    "state": {"framing": "medium_close_up", "prop": "lipstick from Picture 2", "persist": True},
                    "beats": [
                        {
                            "say": "这支口红显白又高级。",
                            "framing": "medium_close_up",
                            "shot_en": "[Shot 1] <Subject 1> (S1), referencing <Audio 1>, showcases <Subject 3> from <Picture 2>: <SPEAK>.",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        ]
    )
    rt2 = LiveAgentRuntime(pkg, start_workers=False, llm_messages_fn=lambda *a, **k: next(responses))
    try:
        rt2.push_raw_event({"type": "chat", "nickname": "阿哲", "text": "穿黑西装暴雨舞台捏草莓"})
        p1 = rt2.next_plan(max_wait_s=0.0)
        assert p1.end_scene_state["outfit"] == "black tailored three-piece suit"
        assert p1.end_scene_state["held_prop"] == "glossy crisp strawberry"
        assert p1.engine_extra.get("audio_mode") == "asmr_raw"

        # Unrelated switch -> MUST clear suit, lipstick, strawberry, asmr_raw AND never inject discarded tokens into H3 prompt!
        rt2.push_raw_event({"type": "chat", "nickname": "阿哲", "text": "带我去巴黎街头学法语，语速慢一点"})
        p2 = rt2.next_plan(max_wait_s=0.0)
        assert p2.end_scene_state["stage_bg"] == "sunny Parisian street cafe"
        assert p2.end_scene_state["language"] == "fr"
        assert p2.end_scene_state["outfit"] == ""
        assert p2.end_scene_state["held_prop"] == ""
        assert p2.end_scene_state["skin_makeup"] == ""
        assert p2.engine_extra.get("audio_mode") == "standard"
        assert "strawberry" not in p2.prompt.lower()
        assert "three-piece suit" not in p2.prompt.lower()
        assert "bean-paste" not in p2.prompt.lower()
        assert "original outfit from <Picture 1>" in p2.prompt

        # Director clicks ⚡ 触发 on Ref2 -> clears Paris/French & wakes Agent with director_ref2 StageCmdEvent!
        rt2.set_live_controls(
            {
                "ref2_path": up["path"],
                "ref2_url": up["url"],
                "ref2_role": "auto",
                "ref2_desc": "宣传这个口红",
                "trigger_agent": True,
            }
        )
        assert rt2.has_urgent_event() is True
        p3 = rt2.next_plan(max_wait_s=0.0)
        assert "这支口红显白又高级" in p3.spoken_line
        assert "<Subject 3>" in p3.prompt and "<Picture 2>" in p3.prompt
        assert p3.end_scene_state["language"] == ""

        # Director clicks 移除 (clear_ref2) -> smooth STUNT_EXIT revert back to <Picture 1> original look!
        rt2.set_live_controls({"clear_ref2": True, "revert_to_origin": True})
        p4 = rt2.next_plan(max_wait_s=0.0)
        assert p4.prompt_state == "STUNT_EXIT"
        assert p4.engine_extra.get("stabilize_profile") == "stunt_exit"
        assert p4.engine_extra.get("audio_mode") == "standard"
        assert "<Picture 2>" not in p4.prompt
        assert "exact original outfit from <Picture 1>" in p4.prompt
        assert p4.end_scene_state["outfit"] == ""
        assert p4.end_scene_state["held_prop"] == ""
        assert p4.end_scene_state["stage_bg"] == ""
        assert p4.end_scene_state["persist"] is False
    finally:
        rt2.close()
