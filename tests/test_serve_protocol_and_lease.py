"""CPU unit tests for Unified Model Server protocol, zero-copy SHM, HandleStore & Cooperative Lease."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from rh_infinite.serve.handle_store import HandleStore
from rh_infinite.serve.lease import LeaseManager
from rh_infinite.serve.protocol import (
    HealthResponse,
    PrefixEncodeRequest,
    RefSpec,
    ShmRingPool,
    ShmZeroCopyReader,
    WindowGenerateRequest,
    read_shm_array,
    validate_9plus3_refs,
    write_shm_array,
)


def test_shm_ring_pool_roundtrip_and_oversize_fallback() -> None:
    pool = ShmRingPool(slot_bytes=64 * 1024, num_slots=2, prefix="rhtest_")
    try:
        a1 = np.random.randint(0, 256, size=(16, 32, 3), dtype=np.uint8)
        a2 = np.random.randint(0, 256, size=(8, 16, 3), dtype=np.uint8)
        a3 = np.random.randint(0, 256, size=(12, 24, 3), dtype=np.uint8)

        r1 = pool.write(a1)
        r2 = pool.write(a2)
        assert r1.pooled and r2.pooled
        assert r1.name != r2.name

        # Pooled slots must stay alive after reader calls read_shm_array(..., unlink=True)
        assert np.array_equal(read_shm_array(r1, unlink=True), a1)
        assert np.array_equal(read_shm_array(r2, unlink=True), a2)

        # Third write wraps cleanly to slot 0
        r3 = pool.write(a3)
        assert r3.pooled and r3.name == r1.name
        assert np.array_equal(read_shm_array(r3, unlink=True), a3)

        # Oversized array falls back cleanly to one-shot non-pooled SHM
        big = np.zeros((256, 256, 3), dtype=np.uint8)
        r_big = pool.write(big)
        assert not r_big.pooled
        got_big = read_shm_array(r_big, unlink=True)
        assert got_big.shape == big.shape
    finally:
        pool.close()


def test_shm_zero_copy_rgb_and_wav_roundtrip() -> None:
    rgb = np.random.randint(0, 256, size=(8, 64, 96, 3), dtype=np.uint8)
    wav = np.random.randn(2, 3200).astype(np.float32)

    ref_rgb = write_shm_array(rgb)
    ref_wav = write_shm_array(wav)

    got_rgb = read_shm_array(ref_rgb, unlink=True)
    got_wav = read_shm_array(ref_wav, unlink=True)

    assert got_rgb.dtype == np.uint8 and got_rgb.shape == rgb.shape and np.array_equal(got_rgb, rgb)
    assert got_wav.dtype == np.float32 and got_wav.shape == wav.shape and np.allclose(got_wav, wav)

    with pytest.raises(FileNotFoundError):
        read_shm_array(ref_rgb, unlink=True)


def test_validate_9plus3_quotas_and_request_schemas() -> None:
    assert validate_9plus3_refs([]) == {"images": 0, "videos": 0, "audios": 0, "video_audios": 0, "total": 0}

    refs_9_3 = [RefSpec(kind="image", path=f"img_{i}.png") for i in range(9)] + [
        RefSpec(kind="audio", path=f"aud_{j}.wav") for j in range(3)
    ]
    counts = validate_9plus3_refs(refs_9_3)
    assert counts["images"] == 9 and counts["audios"] == 3 and counts["total"] == 12

    with pytest.raises(ValueError, match="image"):
        validate_9plus3_refs([RefSpec(kind="image", path=f"i{i}.png") for i in range(10)])

    with pytest.raises(ValueError, match="video"):
        validate_9plus3_refs([RefSpec(kind="video", path=f"v{i}.mp4") for i in range(4)])

    with pytest.raises(ValueError, match="audio"):
        validate_9plus3_refs(
            [RefSpec(kind="video", path="v0.mp4", include_video_audio=True)]
            + [RefSpec(kind="audio", path=f"a{i}.wav") for i in range(3)]
        )

    with pytest.raises(ValueError, match="total"):
        validate_9plus3_refs(
            [RefSpec(kind="image", path=f"i{i}.png") for i in range(9)]
            + [RefSpec(kind="video", path=f"v{i}.mp4") for i in range(3)]
            + [RefSpec(kind="audio", path="a0.wav")]
        )

    with pytest.raises(ValueError, match="32-aligned"):
        PrefixEncodeRequest(width=770, height=1344)

    with pytest.raises(ValueError, match="latent_frames"):
        WindowGenerateRequest(prefix_id="p0", prompt="hello", latent_frames=25)

    req = WindowGenerateRequest(prefix_id="p0", prompt="hello", latent_frames=37, mode="refa2va", n_chunks=7)
    assert req.mode == "refa2va" and req.n_chunks == 7

    health = HealthResponse(ready=True, engine="realita", topology="4gpu_tp4_cp1", n_gpus=4)
    assert health.engine == "realita" and health.n_gpus == 4


def test_handle_store_immutability_and_branching() -> None:
    store = HandleStore(max_handles=16)
    v_hist = np.random.randn(1, 24, 7, 12, 16).astype(np.float32)
    a_hist = np.random.randn(2, 32, 150).astype(np.float32)
    tail = np.full((5, 32, 32, 3), 128.0, dtype=np.float32)

    h0 = store.put(
        owner="cinema_1",
        parent_handle_id=None,
        width=256,
        height=256,
        latent_frames=27,
        history_video_dit=v_hist,
        history_video_pub=v_hist,
        history_audio_raw=a_hist,
        vae_tail_rgb=tail,
    )
    h1a = store.put(
        owner="cinema_1",
        parent_handle_id=h0.handle_id,
        width=256,
        height=256,
        latent_frames=27,
        history_video_dit=v_hist + 1.0,
        history_video_pub=v_hist + 1.0,
        history_audio_raw=a_hist,
        vae_tail_rgb=tail + 1.0,
    )
    h1b = store.put(
        owner="cinema_1",
        parent_handle_id=h0.handle_id,
        width=256,
        height=256,
        latent_frames=27,
        history_video_dit=v_hist + 2.0,
        history_video_pub=v_hist + 2.0,
        history_audio_raw=a_hist,
        vae_tail_rgb=tail + 2.0,
    )
    assert store.get(h0.handle_id) is not None
    assert store.get(h1a.handle_id).parent_handle_id == h0.handle_id
    assert store.get(h1b.handle_id).parent_handle_id == h0.handle_id
    assert store.stats()["ram_mb"] > 0.0

    assert store.release([h1a.handle_id]) == 1
    assert store.get(h1a.handle_id) is None
    assert store.get(h1b.handle_id) is not None
    assert store.release_owner("cinema_1") == 2
    assert store.stats()["count"] == 0


def test_lease_cooperative_preemption_and_dead_pid_reaping() -> None:
    lm = LeaseManager(lease_ttl_s=60.0)
    ok, st = lm.acquire(owner="live_driver", role="live", preempt=False)
    assert ok and st.holder == "live_driver"

    ok_np, _ = lm.acquire(owner="eval_job", role="eval", preempt=False)
    assert not ok_np

    cinema_got: dict[str, bool] = {"ok": False}

    def _cinema_worker() -> None:
        got, _ = lm.acquire(owner="cinema_job", role="cinema", preempt=True, timeout_s=5.0)
        cinema_got["ok"] = got

    t = threading.Thread(target=_cinema_worker)
    t.start()

    deadline = time.monotonic() + 2.0
    while not lm.is_preempted("live_driver") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert lm.is_preempted("live_driver")

    rel_ok, _ = lm.release("live_driver")
    assert rel_ok
    t.join(timeout=2.0)
    assert cinema_got["ok"]

    st_now, _ = lm.status()
    assert st_now.holder == "cinema_job" and st_now.role == "cinema"

    # Reap dead local PID cleanly
    lm2 = LeaseManager(lease_ttl_s=300.0)
    assert lm2.acquire(owner="live_99999991", role="live", preempt=False)[0]
    ok2, st2 = lm2.acquire(owner="live_driver_new", role="live", preempt=False)
    assert ok2 and st2.holder == "live_driver_new"


def test_shm_zero_copy_reader_pooled_views_and_fallback() -> None:
    pool = ShmRingPool(slot_bytes=64 * 1024, num_slots=6, prefix="rhzc_")
    reader = ShmZeroCopyReader()
    try:
        a1 = np.random.randint(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
        a2 = np.random.randint(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
        r1 = pool.write(a1)
        r2 = pool.write(a2)
        v1 = reader.read(r1, unlink=True)
        v2 = reader.read(r2, unlink=True)
        assert np.array_equal(v1, a1)
        assert np.array_equal(v2, a2)
        # In-place mutation (e.g., Causal17fDeflicker) must succeed without corrupting other slots
        v1[0, 0, 0, 0] = (int(v1[0, 0, 0, 0]) + 1) % 256
        assert np.array_equal(v2, a2)

        # Oversize non-pooled fallback
        big = np.full((64, 64, 24), 7, dtype=np.uint8)
        r_big = pool.write(big)
        assert not r_big.pooled
        got_big = reader.read(r_big, unlink=True)
        assert np.array_equal(got_big, big)
    finally:
        reader.close()
        pool.close()


def test_window_generate_request_release_handle_ids_and_nonblocking_agent() -> None:
    req = WindowGenerateRequest(
        prefix_id="p0",
        prompt="hello",
        latent_frames=37,
        release_handle_ids=["h_prev_1"],
    )
    assert req.release_handle_ids == ["h_prev_1"]

    from rh_infinite.agent import LiveAgentRuntime, load_host_package

    host = load_host_package("xiaoman_beach_9x16")

    def _slow_llm(messages, **kwargs):
        time.sleep(1.5)
        return "SAY: 哈哈稍微等了我一下\nACT: smiles warmly\nSTATE: framing=medium_close_up|head_yaw=0|body_pose=neutral\nCONT: no"

    rt = LiveAgentRuntime(host, mode="passive", llm_messages_fn=_slow_llm, start_workers=True)
    try:
        rt.push_raw_event({"type": "chat", "text": "慢速LLM测试", "nickname": "测试观众", "user_id": "u_slow"})
        time.sleep(0.05)  # let reply worker pick up the event

        t0 = time.perf_counter()
        plan = rt.next_plan(max_wait_s=0.05)
        dt = time.perf_counter() - t0
        # Must NOT block 1.5s-4.5s on the live render loop!
        assert dt < 0.35, f"next_plan(max_wait_s=0.05) blocked for {dt:.2f}s!"
        assert plan.audio_mode == "silent_or_foley"
    finally:
        rt.close()


def test_omni_ref_fast_layout_signature_and_qwen_lcp_helper() -> None:
    import torch

    from rh_infinite.h3_infinite.core.qwen_live_encoder import _lcp_len
    from rh_infinite.serve.omni_ref_setup import OmniRefSlotSetup

    assert _lcp_len([1, 2, 3, 4], [1, 2, 9, 4], 3) == 2
    assert _lcp_len([1, 2, 3, 4], [1, 2, 3, 4], 3) == 3

    tags = torch.ones(1536, dtype=torch.long)
    vis = [torch.zeros((1, 24, 1, 84, 48), dtype=torch.bfloat16)]
    aud = [torch.zeros((320, 32), dtype=torch.bfloat16)]

    sig_sp = OmniRefSlotSetup.compute_layout_signature(
        text_token_tags=tags,
        condition_latents=vis,
        audio_condition_latents=aud,
        width=768,
        height=1344,
        latent_frames=37,
        uses_audio_ref=True,
    )
    sig_si = OmniRefSlotSetup.compute_layout_signature(
        text_token_tags=tags,
        condition_latents=vis,
        audio_condition_latents=aud,
        width=768,
        height=1344,
        latent_frames=37,
        uses_audio_ref=False,
    )
    assert sig_sp[:8] == (768, 1344, 37, 1536, 1008, 320, ((1, 24, 1, 84, 48),), ((320, 32),))
    assert sig_si[:8] == (768, 1344, 37, 1536, 1008, 0, ((1, 24, 1, 84, 48),), ())

    # Collision-freedom guard (P0-4): differing `text_token_tags` or reordered refs MUST produce distinct signatures!
    tags_shifted = tags.clone()
    tags_shifted[:64] = 0
    sig_shifted = OmniRefSlotSetup.compute_layout_signature(
        text_token_tags=tags_shifted,
        condition_latents=vis,
        audio_condition_latents=aud,
        width=768,
        height=1344,
        latent_frames=37,
        uses_audio_ref=True,
    )
    assert sig_shifted != sig_sp

    refs_ab = [{"kind": "image", "has_audio": False}, {"kind": "audio", "has_audio": True}]
    refs_ba = [{"kind": "audio", "has_audio": True}, {"kind": "image", "has_audio": False}]
    sig_ab = OmniRefSlotSetup.compute_layout_signature(
        text_token_tags=tags,
        condition_latents=vis,
        audio_condition_latents=aud,
        width=768,
        height=1344,
        latent_frames=37,
        uses_audio_ref=True,
        references=refs_ab,
    )
    sig_ba = OmniRefSlotSetup.compute_layout_signature(
        text_token_tags=tags,
        condition_latents=vis,
        audio_condition_latents=aud,
        width=768,
        height=1344,
        latent_frames=37,
        uses_audio_ref=True,
        references=refs_ba,
    )
    assert sig_ab != sig_ba


def test_embodied_presence_arc_continuity_and_preemption() -> None:
    from rh_infinite.agent import LiveAgentRuntime, load_host_package

    host = load_host_package("xiaoman_beach_9x16")

    def _fake_llm(messages, **kwargs):
        user_p = messages[-1]["content"] if messages else ""
        if "[活人静默3拍]" in user_p or "[IDLE_ARC]" in user_p or "IDLE1:" in user_p:
            return (
                "IDLE1: blinks cleanly and turns her head gently right toward the sunlit horizon while her smile eases into candid curiosity\n"
                "IDLE2: stays angled right squinting lightly in daylight, tucks a loose strand of hair behind her ear, and drops her hand casually\n"
                "IDLE3: turns her head gently back forward, blinks once, and lets a candid closed-lip half-smile warm her cheeks"
            )
        return (
            "SAY: 阿杰来啦！刚才正看海发呆呢！\n"
            "ACT: turns back forward cheerfully and waves with a bright smile\n"
            "STATE: framing=medium_close_up|head_yaw=0|body_pose=neutral\n"
            "CONT: no"
        )

    rt = LiveAgentRuntime(host, mode="passive", llm_messages_fn=_fake_llm, start_workers=True)
    try:
        # Wait briefly for async living presence worker to pre-plan its first 3-beat arc
        deadline = time.monotonic() + 2.0
        while not rt._presence_queue and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(rt._presence_queue) >= 3

        p0 = rt.next_plan(max_wait_s=0.05)
        p1 = rt.next_plan(max_wait_s=0.05)
        assert p0.audio_mode == "silent_or_foley" and p1.audio_mode == "silent_or_foley"
        assert "sunlit horizon" in p0.prompt
        assert "tucks a loose strand" in p1.prompt
        assert "smoothly" not in p0.prompt.lower()
        assert "smoothly" not in p1.prompt.lower()

        # Now send a live viewer danmaku -> queued silent Beat 2 must be instantly preempted!
        rt.push_raw_event({"type": "chat", "text": "在看啥呢", "nickname": "阿杰", "user_id": "u_ajie"})
        deadline = time.monotonic() + 2.0
        while not rt.has_ready_audience_speech() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rt.has_ready_audience_speech()
        assert len(rt._presence_queue) == 0

        p2 = rt.next_plan(max_wait_s=0.05)
        assert p2.audio_mode == "on_screen_speech"
        assert "阿杰" in p2.spoken_line
    finally:
        rt.close()


def test_stunt_aware_stabilizer_preserves_color_and_compiler_routes_profiles() -> None:
    import torch

    from rh_infinite.agent import load_host_package
    from rh_infinite.agent.compilers.h3 import H3PromptCompiler
    from rh_infinite.agent.schema.governance import GovernancePolicy
    from rh_infinite.agent.schema.window import PhysicalSceneState, TurnPosition, WindowBeat
    from rh_infinite.common.physics import (
        apply_spectral_cov_stabilizer,
        compute_ref_stats,
        stabilizer_kwargs_for_profile,
    )
    from rh_infinite.serve.handle_store import HandleStore
    from rh_infinite.serve.protocol import StabilizeConfig

    # 1. Protocol & HandleStore defaults and stunt fields
    assert StabilizeConfig().profile == "baseline"
    assert StabilizeConfig(profile="stunt").profile == "stunt"
    assert StabilizeConfig(profile="stunt_exit").profile == "stunt_exit"
    store = HandleStore()
    h = store.put(owner="live", parent_handle_id=None, width=640, height=1152, latent_frames=27, was_stunt=True)
    assert h.was_stunt is True

    # 2. Physics verification: synthetic dark baseline W0 vs vivid shifted stunt latent
    g = torch.Generator().manual_seed(7)
    z0 = torch.randn((1, 24, 7, 24, 16), generator=g) * 0.5
    ref = compute_ref_stats(z0)
    # Simulate vivid red hair / floral stunt: +0.60 global DC color shift & 1.25x contrast
    z_stunt = z0 * 1.25 + 0.60

    z_base_out = apply_spectral_cov_stabilizer(
        z_stunt, ref, **stabilizer_kwargs_for_profile("baseline", for_history=False, spectral_blend=0.60)
    )
    z_stunt_out = apply_spectral_cov_stabilizer(
        z_stunt, ref, **stabilizer_kwargs_for_profile("stunt", for_history=False, spectral_blend=0.60)
    )
    z_exit_hist = apply_spectral_cov_stabilizer(
        z_stunt, ref, **stabilizer_kwargs_for_profile("stunt_exit", for_history=True)
    )

    mean_in = float(z_stunt.mean().item())
    mean_base = float(z_base_out.mean().item())
    mean_stunt = float(z_stunt_out.mean().item())
    mean_exit_hist = float(z_exit_hist.mean().item())
    # Baseline crushes ~83% of the global color shift (causing graying); stunt preserves 100%!
    assert abs(mean_base - float(z0.mean().item())) < 0.15
    assert abs(mean_stunt - mean_in) < 1e-4
    assert abs(mean_exit_hist - mean_in) < 1e-4
    # Baseline compresses contrast std back near 1.02x; stunt preserves contrast cleanly!
    assert float(z_stunt_out.std().item()) > float(z_base_out.std().item()) * 1.12

    # 3. H3PromptCompiler routes `baseline`, `stunt`, and `stunt_exit` semantically
    host = load_host_package("linxi_glasses_zh_3dcg")
    comp = H3PromptCompiler(host)
    gov = GovernancePolicy(preset_id="test")
    ss_def = PhysicalSceneState(framing=host.visual.framing)
    ss_dress = PhysicalSceneState(framing=host.visual.framing, outfit="draped crimson evening dress", outfit_ttl=4)

    c_base = comp.compile(
        WindowBeat(say="聊会儿天吧。", action_en="smiles softly", turn_position=TurnPosition.SOLO),
        scene_state=ss_def,
        voice_tone_en="warm",
        governance=gov,
        window_id=1,
    )
    assert c_base.engine_extra["stabilize_profile"] == "baseline"

    c_stunt = comp.compile(
        WindowBeat(
            say="红裙子换好了。",
            action_en="shows crimson dress",
            is_stunt_mode=True,
            start_scene_state=ss_def,
            end_scene_state=ss_dress,
        ),
        scene_state=ss_def,
        voice_tone_en="warm",
        governance=gov,
        window_id=2,
    )
    assert c_stunt.engine_extra["stabilize_profile"] == "stunt"

    # Quiet idle window WHILE still wearing crimson dress must STAY in `stunt` profile!
    c_idle_dress = comp.compile(
        WindowBeat(
            say="",
            action_en="holds poise quietly",
            start_scene_state=ss_dress,
            end_scene_state=ss_dress,
        ),
        scene_state=ss_dress,
        voice_tone_en="warm",
        governance=gov,
        window_id=3,
    )
    assert c_idle_dress.engine_extra["stabilize_profile"] == "stunt"

    # Reverting outfit back to `<Picture 1>` emits `stunt_exit`!
    c_revert = comp.compile(
        WindowBeat(
            say="换回来了。",
            action_en="returns to baseline outfit",
            start_scene_state=ss_dress,
            end_scene_state=ss_def,
        ),
        scene_state=ss_dress,
        voice_tone_en="warm",
        governance=gov,
        window_id=4,
    )
    assert c_revert.engine_extra["stabilize_profile"] == "stunt_exit"


def test_9plus3_video_audio_slot_alignment_music_and_ref_budgets(tmp_path: Path) -> None:
    from rh_infinite.h3_infinite.cinema.compiler import compile_window_prompt_and_refs
    from rh_infinite.h3_infinite.cinema.schema import (
        AssetRecord,
        AssetRegistry,
        AudioRefBinding,
        DialogueTurn,
        ProjectSpec,
        VideoRefBinding,
        VisualRefBinding,
        WindowPlan,
        WindowRefManifest,
    )
    from rh_infinite.serve.omni_ref_prefix import plan_ref_resolutions
    from rh_infinite.serve.protocol import RefSpec

    img_p = tmp_path / "hero.png"
    vid_p = tmp_path / "motion.mp4"
    aud_p = tmp_path / "voice.wav"
    img_p.write_bytes(b"fake-img-1")
    vid_p.write_bytes(b"fake-vid-1")
    aud_p.write_bytes(b"fake-aud-1")

    reg = AssetRegistry()
    reg.add(AssetRecord(asset_id="hero", name="Lin", kind="image", category="character", desc_en="a young woman", path=str(img_p), status="user_locked"))
    reg.add(AssetRecord(asset_id="vid1", name="DanceClip", kind="video", category="motion", desc_en="dynamic dolly orbit", path=str(vid_p), status="user_locked"))
    reg.add(AssetRecord(asset_id="aud1", name="LinVoice", kind="audio", category="voice", desc_en="warm crisp voice", voice_desc_en="warm crisp voice", path=str(aud_p), status="user_locked"))

    spec = ProjectSpec(project_id="t9p3", prompt="Lin dances and speaks with music", width=1344, height=768)
    win = WindowPlan(
        window_id=0,
        scene_id="s1",
        shot_id="sh1",
        transition_in="CUT",
        latent_frames=37,
        audio_mode="on_screen_speech",
        visual_beat="Lin walks forward across the neon rain street following <Video 1>.",
        dialogue_turns=[DialogueTurn(speaker_id="S1", speaker_asset_id="hero", lang="en", line="Let us go.")],
        music="Upbeat warm acoustic pop guitar groove.",
        refs=WindowRefManifest(
            visuals=[VisualRefBinding(asset_id="hero", role="subject", subject_name="Lin", retention="fully_preserved")],
            videos=[VideoRefBinding(asset_id="vid1", role="motion", include_audio=True)],
            audios=[AudioRefBinding(asset_id="aud1", speaker_id="S1", subject_asset_id="hero")],
        ),
    )
    cw = compile_window_prompt_and_refs(win, registry=reg, spec=spec)
    assert cw.is_valid, f"Firewall errors: {cw.errors}"
    # Video embedded soundtrack MUST occupy <Audio 1>, shifting standalone voice audio cleanly to <Audio 2>!
    assert "<Video 1> (with soundtrack <Audio 1>)" in cw.prompt
    assert "<Audio 2> is the voice-timbre reference" in cw.prompt
    assert "referenced from <Audio 2>" in cw.prompt
    assert "non_diegetic_music:\nUpbeat warm acoustic pop guitar groove." in cw.prompt

    # Verify upgraded 9+3 ref resolution budgets
    refs_heavy = [RefSpec(kind="image", path=str(img_p), priority="hero") for _ in range(4)] + [
        RefSpec(kind="video", path=str(vid_p), priority="hero", include_video_audio=True)
    ]
    plan = plan_ref_resolutions(refs_heavy, canvas_w=1344, canvas_h=768)
    assert plan[0] == (640, 896)
    assert plan[-1] == (448, 768)
