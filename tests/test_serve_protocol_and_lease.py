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
