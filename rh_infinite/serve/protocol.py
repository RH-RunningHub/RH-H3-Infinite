"""RPC Protocol Schemas, Official 9+3 Validation, and Zero-Copy `/dev/shm` IPC (`rh_infinite/serve/protocol.py`)."""

from __future__ import annotations

import mmap
import os
import sys
import time
import uuid
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

_LINUX_DEV_SHM = Path("/dev/shm") if (sys.platform.startswith("linux") and Path("/dev/shm").is_dir()) else None
_INPROC_POOLED_SHM: set[str] = set()

# Official MiniMax-H3 Ref2VA limits (unified with `rh_infinite.h3_infinite.core.omni_ref`)
MAX_IMAGE_REFS: int = 9
MAX_VIDEO_REFS: int = 3
MAX_AUDIO_REFS: int = 3
MAX_TOTAL_REFS: int = 12
VALID_LATENT_FRAMES: tuple[int, ...] = (17, 22, 27, 32, 37, 42)

DEFAULT_MODEL_SERVER_HOST: str = "127.0.0.1"
DEFAULT_MODEL_SERVER_PORT: int = 7870
DEFAULT_ENGINE: str = "h3"


# ---------------------------------------------------------------------------
# Zero-Copy POSIX Shared Memory Helpers (`/dev/shm` on Linux, POSIX shm on macOS)
# ---------------------------------------------------------------------------


class ShmArrayRef(BaseModel):
    """Descriptor for a zero-copy NumPy array stored in POSIX shared memory."""

    name: str
    shape: list[int]
    dtype: str
    nbytes: int
    pooled: bool = False


class ShmRingPool:
    """Pre-faulted `/dev/shm` ring buffer eliminating 4KB page-faults per 768p frame batch.

    Uses direct `mmap` on Linux `/dev/shm` (bypassing `multiprocessing.resource_tracker` completely
    so exiting clients never unlink the persistent Model Server's ring slots).
    """

    def __init__(self, *, num_slots: int = 4, slot_bytes: int = 400 * 1024 * 1024, prefix: str = "h3rng_") -> None:
        self._slot_bytes = int(slot_bytes)
        self._linux_slots: list[tuple[str, Path, int, mmap.mmap]] = []
        self._posix_slots: list[shared_memory.SharedMemory] = []
        self._idx = 0
        tag = uuid.uuid4().hex[:8]
        for i in range(max(2, int(num_slots))):
            name = f"{prefix}{tag}_{i}"
            if _LINUX_DEV_SHM is not None:
                p = _LINUX_DEV_SHM / name
                fd = os.open(str(p), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                os.ftruncate(fd, self._slot_bytes)
                mm = mmap.mmap(fd, self._slot_bytes, access=mmap.ACCESS_WRITE)
                view = np.ndarray((self._slot_bytes,), dtype=np.uint8, buffer=mm)
                view[::4096] = 0
                self._linux_slots.append((name, p, fd, mm))
            else:
                shm = shared_memory.SharedMemory(name=name, create=True, size=self._slot_bytes)
                view = np.ndarray((self._slot_bytes,), dtype=np.uint8, buffer=shm.buf)
                view[::4096] = 0
                _INPROC_POOLED_SHM.add(shm.name)
                self._posix_slots.append(shm)

    def write(self, arr: np.ndarray) -> ShmArrayRef:
        c_arr = arr if arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr)
        nbytes = int(c_arr.nbytes)
        if nbytes > self._slot_bytes:
            return write_shm_array(c_arr)
        if self._linux_slots:
            name, _, _, mm = self._linux_slots[self._idx % len(self._linux_slots)]
            self._idx += 1
            if nbytes > 0:
                mm[:nbytes] = memoryview(c_arr).cast("B")
            return ShmArrayRef(
                name=name,
                shape=[int(x) for x in c_arr.shape],
                dtype=str(c_arr.dtype),
                nbytes=nbytes,
                pooled=True,
            )
        shm = self._posix_slots[self._idx % len(self._posix_slots)]
        self._idx += 1
        if nbytes > 0:
            shm.buf[:nbytes] = memoryview(c_arr).cast("B")
        return ShmArrayRef(
            name=shm.name,
            shape=[int(x) for x in c_arr.shape],
            dtype=str(c_arr.dtype),
            nbytes=nbytes,
            pooled=True,
        )

    def close(self) -> None:
        for _, p, fd, mm in self._linux_slots:
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        self._linux_slots.clear()
        for shm in self._posix_slots:
            _INPROC_POOLED_SHM.discard(shm.name)
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._posix_slots.clear()


def write_shm_array(arr: np.ndarray, *, prefix: str = "h3shm_") -> ShmArrayRef:
    """Copy a NumPy array into a newly allocated POSIX shared memory segment (single memcpy)."""
    c_arr = arr if arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr)
    # POSIX shm names on macOS are limited to 31 chars including leading '/'; keep <= 24 chars.
    name = f"{prefix}{uuid.uuid4().hex[:14]}"
    nbytes = max(1, int(c_arr.nbytes))
    if _LINUX_DEV_SHM is not None:
        p = _LINUX_DEV_SHM / name
        fd = os.open(str(p), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, nbytes)
            if c_arr.nbytes > 0:
                mm = mmap.mmap(fd, nbytes, access=mmap.ACCESS_WRITE)
                try:
                    mm[: c_arr.nbytes] = memoryview(c_arr).cast("B")
                finally:
                    mm.close()
        finally:
            os.close(fd)
    else:
        shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)
        try:
            if c_arr.nbytes > 0:
                shm.buf[: c_arr.nbytes] = memoryview(c_arr).cast("B")
        finally:
            shm.close()
    return ShmArrayRef(
        name=name,
        shape=[int(x) for x in c_arr.shape],
        dtype=str(c_arr.dtype),
        nbytes=int(c_arr.nbytes),
        pooled=False,
    )


def read_shm_array(ref: ShmArrayRef | dict[str, Any], *, unlink: bool = True) -> np.ndarray:
    """Attach to POSIX shared memory, materialize a local NumPy array, and unlink only if unpooled."""
    spec = ref if isinstance(ref, ShmArrayRef) else ShmArrayRef(**ref)
    if _LINUX_DEV_SHM is not None:
        p = _LINUX_DEV_SHM / spec.name
        if not p.exists():
            raise FileNotFoundError(f"Shared memory segment not found: {p}")
        fd = os.open(str(p), os.O_RDONLY)
        try:
            if spec.nbytes == 0:
                out = np.empty(tuple(spec.shape), dtype=np.dtype(spec.dtype))
            else:
                mm = mmap.mmap(fd, spec.nbytes, access=mmap.ACCESS_READ)
                try:
                    out = np.empty(tuple(spec.shape), dtype=np.dtype(spec.dtype))
                    memoryview(out).cast("B")[:] = mm[: spec.nbytes]
                finally:
                    mm.close()
        finally:
            os.close(fd)
            if unlink and not spec.pooled:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        return out

    shm = shared_memory.SharedMemory(name=spec.name, create=False)
    try:
        if spec.pooled and spec.name not in _INPROC_POOLED_SHM:
            try:
                from multiprocessing import resource_tracker

                resource_tracker.unregister(shm._name, "shared_memory")
            except Exception:
                pass
        if spec.nbytes == 0:
            out = np.empty(tuple(spec.shape), dtype=np.dtype(spec.dtype))
        else:
            out = np.empty(tuple(spec.shape), dtype=np.dtype(spec.dtype))
            memoryview(out).cast("B")[:] = shm.buf[: spec.nbytes]
    finally:
        shm.close()
        if unlink and not spec.pooled:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
    return out


class ShmZeroCopyReader:
    """Persistent mmap reader returning zero-copy NumPy views into server-pooled `/dev/shm` ring slots.

    Eliminates ~280 ms/window of 4KB minor page faults + 316 MB memcpy on 768p Live streams
    (read drops to ~0.016 ms!). Only safe for consumers that process each window within the
    server's ring wrap window (e.g. `H3LiveDriver` -> `EgressManager` with `num_slots=6`).
    Non-pooled segments fall back transparently to `read_shm_array()`.
    """

    def __init__(self) -> None:
        self._linux_views: dict[str, tuple[int, int, mmap.mmap]] = {}  # name -> (ino, fd, mm)
        self._posix_views: dict[str, shared_memory.SharedMemory] = {}

    def read(self, ref: ShmArrayRef | dict[str, Any], *, unlink: bool = True) -> np.ndarray:
        spec = ref if isinstance(ref, ShmArrayRef) else ShmArrayRef(**ref)
        if not spec.pooled or spec.nbytes <= 0:
            return read_shm_array(spec, unlink=unlink)

        if _LINUX_DEV_SHM is not None:
            p = _LINUX_DEV_SHM / spec.name
            if not p.exists():
                raise FileNotFoundError(f"Shared memory segment not found: {p}")
            st = p.stat()
            cached = self._linux_views.get(spec.name)
            if cached is not None and (cached[0] != st.st_ino or len(cached[2]) < spec.nbytes):
                _, old_fd, old_mm = self._linux_views.pop(spec.name)
                try:
                    old_mm.close()
                except Exception:
                    pass
                try:
                    os.close(old_fd)
                except Exception:
                    pass
                cached = None
            if cached is None:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    mm = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_READ)
                except Exception:
                    os.close(fd)
                    raise
                cached = (st.st_ino, fd, mm)
                self._linux_views[spec.name] = cached
                # Evict stale views from prior server epochs so unlinked SHM pages never accumulate.
                if len(self._linux_views) > 16:
                    for old_name in list(self._linux_views.keys()):
                        if len(self._linux_views) <= 16:
                            break
                        if old_name != spec.name and not (_LINUX_DEV_SHM / old_name).exists():
                            _, old_fd, old_mm = self._linux_views.pop(old_name)
                            try:
                                old_mm.close()
                            except Exception:
                                pass
                            try:
                                os.close(old_fd)
                            except Exception:
                                pass
            _, _, mm = cached
            return np.ndarray(tuple(spec.shape), dtype=np.dtype(spec.dtype), buffer=mm, offset=0)

        shm = self._posix_views.get(spec.name)
        if shm is None:
            shm = shared_memory.SharedMemory(name=spec.name, create=False)
            if spec.name not in _INPROC_POOLED_SHM:
                try:
                    from multiprocessing import resource_tracker

                    resource_tracker.unregister(shm._name, "shared_memory")
                except Exception:
                    pass
            self._posix_views[spec.name] = shm
        return np.ndarray(tuple(spec.shape), dtype=np.dtype(spec.dtype), buffer=shm.buf, offset=0)

    def close(self) -> None:
        for _, fd, mm in self._linux_views.values():
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass
        self._linux_views.clear()
        for shm in self._posix_views.values():
            try:
                shm.close()
            except Exception:
                pass
        self._posix_views.clear()


def unlink_shm_name(name: str) -> None:
    """Best-effort unlink of a POSIX shared memory segment."""
    if _LINUX_DEV_SHM is not None:
        try:
            (_LINUX_DEV_SHM / name).unlink(missing_ok=True)
        except Exception:
            pass
        return
    try:
        shm = shared_memory.SharedMemory(name=name, create=False)
        shm.close()
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Official MiniMax-H3 9+3 Reference Schema & Validator
# ---------------------------------------------------------------------------


class RefSpec(BaseModel):
    """Single multimodal reference item in official packed order."""

    kind: Literal["image", "video", "audio"]
    path: str
    role: str = "subject"
    priority: Literal["hero", "aux"] = "hero"
    asset_id: str = ""
    slot_label: str = ""
    max_audio_sec: float = Field(default=4.0, ge=0.5, le=15.0)
    video_fps: float = Field(default=24.0, ge=1.0, le=60.0)
    include_video_audio: bool = False
    target_short_edge: int | None = None


def validate_9plus3_refs(refs: list[RefSpec]) -> dict[str, int]:
    """Validate official MiniMax-H3 9+3 reference quotas (<=9 img, <=3 vid, <=3 aud, <=12 total)."""
    n_img = sum(1 for r in refs if r.kind == "image")
    n_vid = sum(1 for r in refs if r.kind == "video")
    n_aud = sum(1 for r in refs if r.kind == "audio")
    n_vid_aud = sum(1 for r in refs if r.kind == "video" and r.include_video_audio)
    total = len(refs)

    if n_img > MAX_IMAGE_REFS:
        raise ValueError(f"Too many image references: {n_img} > official max {MAX_IMAGE_REFS}")
    if n_vid > MAX_VIDEO_REFS:
        raise ValueError(f"Too many video references: {n_vid} > official max {MAX_VIDEO_REFS}")
    if (n_aud + n_vid_aud) > MAX_AUDIO_REFS:
        raise ValueError(
            f"Too many audio-bearing references: {n_aud + n_vid_aud} > official max {MAX_AUDIO_REFS}"
        )
    if total > MAX_TOTAL_REFS:
        raise ValueError(f"Too many total references: {total} > official max {MAX_TOTAL_REFS}")

    return {"images": n_img, "videos": n_vid, "audios": n_aud, "video_audios": n_vid_aud, "total": total}


# ---------------------------------------------------------------------------
# RPC Request / Response Payloads
# ---------------------------------------------------------------------------


class LeaseAcquireRequest(BaseModel):
    owner: str = Field(..., min_length=1, max_length=64)
    role: Literal["live", "cinema", "eval", "admin"] = "live"
    preempt: bool = True
    timeout_s: float = Field(default=20.0, ge=0.1, le=120.0)


class LeaseReleaseRequest(BaseModel):
    owner: str = Field(..., min_length=1, max_length=64)


class LeaseStatusResponse(BaseModel):
    ok: bool = True
    holder: str | None = None
    role: str | None = None
    acquired_at: float | None = None
    preempt_requested_by: str | None = None
    preempt_requested_role: str | None = None
    is_preempted: bool = False


class PrefixEncodeRequest(BaseModel):
    owner: str = "default"
    references: list[RefSpec] = Field(default_factory=list)
    width: int = Field(default=1344, ge=256, le=2048)
    height: int = Field(default=768, ge=256, le=2048)
    target_t: int = Field(default=1536, ge=256, le=6144)
    base_prompt: str = ""
    cache_namespace: str = "omni"
    explicit_prefix_pt: str | None = None

    @field_validator("width", "height")
    @classmethod
    def _must_be_32_aligned(cls, v: int) -> int:
        if v % 32 != 0:
            raise ValueError(f"Dimension {v} must be 32-aligned")
        return v


class PrefixEncodeResponse(BaseModel):
    ok: bool = True
    prefix_id: str
    cache_hit: bool
    counts: dict[str, int]
    offset: int
    target_t: int
    ncv: int
    nca: int
    ref_resolutions: list[list[int]] = Field(default_factory=list)
    seconds: float


class StabilizeConfig(BaseModel):
    enable_spectral_cov: bool = False
    spectral_blend: float = 0.0
    is_idle: bool = False
    is_quiet_hold: bool = False
    profile: Literal["baseline", "stunt", "stunt_exit", "ref2_steady"] = "baseline"
    apply_deflicker: bool = True
    deflicker_reset: bool = False


class WindowGenerateRequest(BaseModel):
    owner: str = "default"
    prefix_id: str
    prompt: str
    width: int = Field(default=1344, ge=256, le=2048)
    height: int = Field(default=768, ge=256, le=2048)
    latent_frames: int = Field(default=37)
    seed: int = 42
    transition: Literal["CUT", "CONTINUE"] = "CUT"
    parent_handle_id: str | None = None
    is_last: bool = False
    uses_audio_ref: bool = True
    sparse_mode: Literal["auto", "on", "off"] = "auto"
    steps: int = Field(default=4, ge=4, le=8)
    stabilize: StabilizeConfig = Field(default_factory=StabilizeConfig)
    abort_id: str | None = None
    release_handle_ids: list[str] = Field(default_factory=list)
    # Optional dual-engine extensions (ignored by H3 when unset; used by Realita adapter)
    mode: Literal["ref2va", "refa2v", "refa2va"] = "ref2va"
    n_chunks: int | None = Field(default=None, ge=1, le=256)
    motion_text: str = ""
    engine_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("latent_frames")
    @classmethod
    def _valid_t(cls, v: int) -> int:
        if v not in VALID_LATENT_FRAMES:
            raise ValueError(f"latent_frames={v} must be one of {VALID_LATENT_FRAMES}")
        return v


class WindowGenerateResponse(BaseModel):
    ok: bool = True
    aborted: bool = False
    handle_id: str | None = None
    parent_handle_id: str | None = None
    width: int = 0
    height: int = 0
    latent_frames: int = 37
    emit_frames: int = 0
    window_s: float = 0.0
    rgb_shm: ShmArrayRef | None = None
    wav_shm: ShmArrayRef | None = None
    sample_rate: int = 32000
    timing: dict[str, float] = Field(default_factory=dict)
    spectral: dict[str, Any] = Field(default_factory=dict)
    vram_max_gb: float = 0.0
    lease_preempted: bool = False
    engine: str = DEFAULT_ENGINE


class WindowAbortRequest(BaseModel):
    abort_id: str


class HandlesReleaseRequest(BaseModel):
    handle_ids: list[str] = Field(default_factory=list)
    owner: str | None = None


class HealthResponse(BaseModel):
    ok: bool = True
    ready: bool = False
    engine: str = DEFAULT_ENGINE
    topology: str = "8gpu_tp4_cp2"
    capabilities: dict[str, Any] = Field(default_factory=dict)
    uptime_s: float = 0.0
    pid: int = 0
    qwen_max_len: int = 6144
    n_gpus: int = 8
    vram_allocated_gb: list[float] = Field(default_factory=list)
    vram_total_gb: list[float] = Field(default_factory=list)
    active_canvases: list[str] = Field(default_factory=list)
    cached_prefixes: int = 0
    active_handles: int = 0
    handle_ram_mb: float = 0.0
    lease: LeaseStatusResponse = Field(default_factory=LeaseStatusResponse)
    server_time: float = Field(default_factory=time.time)
