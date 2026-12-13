"""CPU unit tests for MasterDirector v4.1, 9+3 Reference Compiler, Deterministic Firewall & Storyboard JSON."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rh_infinite.common.env_loader import resolve_repo_root
from rh_infinite.demo_web.app import build_app
from rh_infinite.h3_infinite.cinema.compiler import compile_window_prompt_and_refs
from rh_infinite.h3_infinite.cinema.director import CinemaLLMClient, detect_prompt_language, route_genre_and_skill
from rh_infinite.h3_infinite.cinema.schema import (
    AssetRecord,
    AssetRegistry,
    AudioRefBinding,
    DialogueTurn,
    ProjectSpec,
    SceneOutline,
    StoryboardPlan,
    VideoRefBinding,
    VisualRefBinding,
    WindowPlan,
    WindowRefManifest,
)


def test_genre_skill_routing_and_language_detection() -> None:
    avail = [
        "3d-animation-short-generator",
        "papercraft-stop-motion-explainer",
        "minimalist-product-ad-generator",
    ]
    _, s1 = route_genre_and_skill("用折纸定格动画科普黑洞是怎么形成的", avail)
    assert s1 == "papercraft-stop-motion-explainer"
    assert detect_prompt_language("用折纸定格动画科普黑洞是怎么形成的") == "zh"

    _, s2 = route_genre_and_skill("A minimalist perfume commercial on dark obsidian water", avail)
    assert s2 == "minimalist-product-ad-generator"
    assert detect_prompt_language("A minimalist perfume commercial") == "en"


def test_0ref_bootstrap_then_9plus3_locked_compilation_and_firewall(tmp_path: Path) -> None:
    p_lin = tmp_path / "lin.png"
    p_maya = tmp_path / "maya.png"
    p_case = tmp_path / "case.png"
    p_vid = tmp_path / "cam.mp4"
    a_lin = tmp_path / "lin.wav"
    a_maya = tmp_path / "maya.wav"
    for p in (p_lin, p_maya, p_case, p_vid, a_lin, a_maya):
        p.write_bytes(f"stub-content-{p.name}".encode("utf-8"))

    reg = AssetRegistry()
    reg.add(
        AssetRecord(
            asset_id="char_lin",
            name="Lin",
            kind="image",
            category="character",
            desc_en="female astronaut in white EVA suit",
            voice_desc_en="warm alto",
            linked_voice_asset_id="voice_lin",
        )
    )
    reg.add(
        AssetRecord(
            asset_id="char_maya",
            name="Maya",
            kind="image",
            category="character",
            desc_en="engineer in orange parka",
            voice_desc_en="calm mezzo",
            linked_voice_asset_id="voice_maya",
        )
    )
    reg.add(
        AssetRecord(
            asset_id="prop_case",
            name="Orchid Case",
            kind="image",
            category="prop",
            desc_en="glowing blue orchid cylinder",
        )
    )
    reg.add(AssetRecord(asset_id="vid_cam", name="PushIn Cam", kind="video", category="motion", desc_en="slow push-in"))
    reg.add(AssetRecord(asset_id="voice_lin", name="Lin Voice", kind="audio", category="voice", desc_en="warm alto", voice_desc_en="warm alto"))
    reg.add(AssetRecord(asset_id="voice_maya", name="Maya Voice", kind="audio", category="voice", desc_en="calm mezzo", voice_desc_en="calm mezzo"))

    spec = ProjectSpec(project_id="p1", prompt="Mars orchid", title="Mars Orchid", lang="en")
    win = WindowPlan(
        window_id=0,
        scene_id="scene_01",
        shot_id="s01_sh01",
        transition_in="CUT",
        latent_frames=37,
        audio_mode="on_screen_speech",
        visual_beat="Lin holds the Orchid Case toward Maya inside the airlock.",
        camera_motion="Smooth eye-level dolly tracking forward at natural conversational pace.",
        dialogue_turns=[
            DialogueTurn(speaker_id="S1", speaker_asset_id="char_lin", lang="en", line="Hold on to this~!!"),
            DialogueTurn(speaker_id="S2", speaker_asset_id="char_maya", lang="en", line="Got it, step inside"),
        ],
        soundscape="Airlock hydraulic hiss and distant sandstorm.",
        refs=WindowRefManifest(
            visuals=[
                VisualRefBinding(asset_id="char_lin", role="subject", retention="fully_preserved", priority="hero"),
                VisualRefBinding(asset_id="char_maya", role="subject", retention="fully_preserved", priority="hero"),
                VisualRefBinding(asset_id="prop_case", role="prop", retention="fully_preserved", priority="aux"),
            ],
            videos=[VideoRefBinding(asset_id="vid_cam", role="motion")],
            audios=[
                AudioRefBinding(asset_id="voice_lin", speaker_id="S1", subject_asset_id="char_lin"),
                AudioRefBinding(asset_id="voice_maya", speaker_id="S2", subject_asset_id="char_maya"),
            ],
        ),
    )

    # 1) Debut before AnchorHarvester: all pending_bootstrap -> clean 0-Ref base-en format
    cw0 = compile_window_prompt_and_refs(win, registry=reg, spec=spec)
    assert cw0.is_valid, cw0.errors
    assert cw0.is_zero_ref is True
    assert len(cw0.ref_specs) == 0
    assert "subject_definitions:" not in cw0.prompt
    assert "<Picture 1>" not in cw0.prompt
    assert "~" not in cw0.prompt

    # 2) After AnchorHarvester locks all assets -> full 6-section ref-en format with 1-to-1 slots
    for aid, path in (
        ("char_lin", p_lin),
        ("char_maya", p_maya),
        ("prop_case", p_case),
        ("vid_cam", p_vid),
        ("voice_lin", a_lin),
        ("voice_maya", a_maya),
    ):
        reg.mark_ready(aid, path)

    t0 = time.perf_counter()
    cw1 = compile_window_prompt_and_refs(win, registry=reg, spec=spec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert cw1.is_valid, cw1.errors
    assert cw1.is_zero_ref is False
    assert len(cw1.ref_specs) == 6  # 3 img + 1 vid + 2 aud
    assert elapsed_ms < 50.0  # deterministic firewall stays sub-millisecond in practice
    for tag in (
        "<Picture 1>",
        "<Picture 2>",
        "<Picture 3>",
        "<Video 1>",
        "<Audio 1>",
        "<Audio 2>",
        "<Subject 1>",
        "<Subject 2>",
        "<Subject 3>",
        "(S1)",
        "(S2)",
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:\nN/A",
        "<d>[English]",
    ):
        assert tag in cw1.prompt

    # 3) Audio buzz/drone hygiene sanitizer strips metallic-drone triggers while keeping natural foley
    win.soundscape = "Deep sub-bass drone, gentle water ripples, low ventilation hum, soft footsteps"
    win.music = "Single sustained cello note rising in pitch."
    cw_aud = compile_window_prompt_and_refs(win, registry=reg, spec=spec)
    assert "non_diegetic_music:\nN/A" in cw_aud.prompt
    assert "cello" not in cw_aud.prompt.lower()
    assert "sub-bass" not in cw_aud.prompt.lower()
    assert "gentle water ripples" in cw_aud.prompt.lower()

    # 4) Firewall blocks hallucinated out-of-bounds <Picture 9>, open <cutoff> before CUT & slow-mo slop
    win.custom_prompt_override = "Show <Picture 1> and <Picture 9> talking with <cutoff>"
    cw_bad = compile_window_prompt_and_refs(win, registry=reg, spec=spec, next_window_transition="CUT")
    assert not cw_bad.is_valid
    assert any("out_of_bounds_picture_slot" in e for e in cw_bad.errors)
    assert any("open_cutoff_before_CUT" in e for e in cw_bad.errors)

    win.custom_prompt_override = ""
    win.camera_motion = "Push In with small amplitude at slow speed."
    cw_slowmo = compile_window_prompt_and_refs(win, registry=reg, spec=spec)
    assert not cw_slowmo.is_valid
    assert any("slowmo_anti_pattern" in e for e in cw_slowmo.errors)


def test_bundled_zero_api_key_cinema_tiger_storyboard_compiles() -> None:
    sb_path = resolve_repo_root() / "examples" / "prompts" / "cinema_tiger.json"
    assert sb_path.is_file(), f"Missing bundled storyboard: {sb_path}"

    plan = StoryboardPlan.load(sb_path)
    assert plan.spec.enable_vlm_guard is False
    assert len(plan.windows) == 3

    for idx, win in enumerate(plan.windows):
        next_trans = plan.windows[idx + 1].transition_in if idx + 1 < len(plan.windows) else None
        cw = compile_window_prompt_and_refs(win, registry=plan.registry, spec=plan.spec, next_window_transition=next_trans)
        assert cw.is_valid, f"Window {idx} failed firewall: {cw.errors}"
        assert cw.prompt.strip()


def test_cinema_llm_client_reads_unified_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("H3_LLM_API_KEY", "test-placeholder-token")
    monkeypatch.setenv("H3_LLM_MODEL", "gpt-4o-mini")
    client = CinemaLLMClient()
    assert client.api_base == "https://example.invalid/v1"
    assert client.api_key == "test-placeholder-token"
    assert client.model == "gpt-4o-mini"


def test_cinema_web_api_window_edit_and_firewall_rejection(tmp_path: Path) -> None:
    cinema_root = tmp_path / "cinema_projects"
    app = build_app(tmp_path / "live_run", cinema_root=cinema_root)
    client = TestClient(app)

    pdir = cinema_root / "film_test01"
    pdir.mkdir(parents=True, exist_ok=True)
    img_p = pdir / "hero.png"
    img_p.write_bytes(b"pngdata")

    reg = AssetRegistry()
    reg.add(
        AssetRecord(
            asset_id="char_a",
            name="Lin",
            kind="image",
            category="character",
            desc_en="astronaut",
            path=str(img_p),
            status="ready",
        )
    )
    plan = StoryboardPlan(
        spec=ProjectSpec(project_id="film_test01", prompt="Mars orchid", title="Mars Orchid"),
        registry=reg,
        scenes=[SceneOutline(scene_id="s1", title="Greenhouse", location_asset_id="loc1", character_asset_ids=["char_a"])],
        windows=[
            WindowPlan(
                window_id=0,
                scene_id="s1",
                shot_id="s1_sh01",
                transition_in="CUT",
                latent_frames=32,
                audio_mode="silent_or_foley",
                visual_beat="Lin inspects the glass cylinder.",
                refs=WindowRefManifest(visuals=[VisualRefBinding(asset_id="char_a", role="subject", retention="fully_preserved")]),
            )
        ],
    )
    plan.save(pdir / "storyboard.json")

    assert client.get("/api/v1/cinema/projects").json()["projects"][0]["project_id"] == "film_test01"
    assert client.get("/api/v1/cinema/projects/film_test01").json()["storyboard"]["spec"]["title"] == "Mars Orchid"

    r_put = client.put(
        "/api/v1/cinema/projects/film_test01/windows/0",
        json={"visual_beat": "Lin smiles warmly beside the orchid.", "latent_frames": 27},
    )
    assert r_put.status_code == 200
    w_upd = r_put.json()["window"]
    assert w_upd["latent_frames"] == 27
    assert "<Picture 1>" in w_upd["compiled_prompt"] and "<Subject 1>" in w_upd["compiled_prompt"]

    r_bad = client.put(
        "/api/v1/cinema/projects/film_test01/windows/0",
        json={"custom_prompt_override": "Show <Picture 1> and <Picture 8>"},
    )
    assert r_bad.status_code == 400
