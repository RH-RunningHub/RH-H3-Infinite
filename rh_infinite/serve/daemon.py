"""Unified Persistent Dual-Engine Model Server Daemon (`rh_infinite/serve/daemon.py`).

Holds heavy GPU model weights ONCE (`--engine h3|realita --gpus 8|4|1`) and serves thin
0.5s-startup clients (Live Studio Driver, Cinema Long-Video Engine, Demo Web Studio, CLI)
over localhost HTTP + zero-copy POSIX `/dev/shm` + `HandleStore` + `CooperativeLease`.

Endpoints:
  GET  /v1/health
  POST /v1/lease/acquire
  POST /v1/lease/release
  GET  /v1/lease/status
  POST /v1/prefix/encode
  POST /v1/window/generate
  POST /v1/window/abort
  POST /v1/handles/release
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .adapters import EngineAdapter, create_engine_adapter, normalize_engine_name
from .handle_store import HandleStore
from .lease import LeaseManager
from .protocol import (
    DEFAULT_MODEL_SERVER_HOST,
    DEFAULT_MODEL_SERVER_PORT,
    HandlesReleaseRequest,
    HealthResponse,
    LeaseAcquireRequest,
    LeaseReleaseRequest,
    LeaseStatusResponse,
    PrefixEncodeRequest,
    PrefixEncodeResponse,
    ShmArrayRef,
    ShmRingPool,
    WindowAbortRequest,
    WindowGenerateRequest,
    WindowGenerateResponse,
    unlink_shm_name,
)


class ResidentModelServer:
    """Unified daemon coordinator wrapping any `EngineAdapter` + Lease + HandleStore + `/dev/shm` pools."""

    def __init__(
        self,
        adapter: EngineAdapter,
        *,
        max_handles: int = 256,
        lease_ttl_s: float = 300.0,
        init_shm_pools: bool = True,
    ) -> None:
        self.adapter = adapter
        self.started_at = time.time()
        self.lease = LeaseManager(lease_ttl_s=lease_ttl_s)
        self.handles = HandleStore(max_handles=max_handles)

        self._gpu_lock = threading.Lock()
        # Pin ALL CUDA operations onto ONE dedicated OS thread so thread-local CUDA context /
        # cuBLAS / CUDAGraph / P2P IPC state never migrates across FastAPI worker threads.
        self._gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rh-gpu-main")
        self._abort_lock = threading.Lock()
        self._abort_ids: dict[str, float] = {}
        self._shm_gc_lock = threading.Lock()
        self._shm_issued: deque[tuple[float, str]] = deque()

        self._rgb_shm_pool: ShmRingPool | None = None
        self._wav_shm_pool: ShmRingPool | None = None
        if init_shm_pools:
            # 6 pre-faulted 560 MiB ring slots guarantee zero overwrite and zero page-faults
            # up to 1080x1920 85f RGB24 (~529 MiB) for live zero-copy mmap readers.
            self._rgb_shm_pool = ShmRingPool(num_slots=6, slot_bytes=560 * 1024 * 1024, prefix="h3rgb_")
            self._wav_shm_pool = ShmRingPool(num_slots=6, slot_bytes=4 * 1024 * 1024, prefix="h3wav_")

    @property
    def ready(self) -> bool:
        return bool(self.adapter.ready)

    def run_on_gpu_thread(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute a GPU-bound method strictly on the dedicated single CUDA OS thread."""
        return self._gpu_exec.submit(fn, *args, **kwargs).result()

    def load_models(self) -> None:
        self.adapter.load_models()

    def _write_rgb_shm(self, arr: np.ndarray) -> ShmArrayRef:
        if self._rgb_shm_pool is None:
            self._rgb_shm_pool = ShmRingPool(num_slots=6, slot_bytes=560 * 1024 * 1024, prefix="h3rgb_")
        ref = self._rgb_shm_pool.write(arr)
        if not ref.pooled:
            self._record_shm(ref.name)
        return ref

    def _write_wav_shm(self, arr: np.ndarray) -> ShmArrayRef:
        if self._wav_shm_pool is None:
            self._wav_shm_pool = ShmRingPool(num_slots=6, slot_bytes=4 * 1024 * 1024, prefix="h3wav_")
        ref = self._wav_shm_pool.write(arr)
        if not ref.pooled:
            self._record_shm(ref.name)
        return ref

    def _vram_allocated_gb(self) -> list[float]:
        try:
            import torch

            if not torch.cuda.is_available():
                return []
            return [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in range(torch.cuda.device_count())]
        except Exception:
            return []

    def _vram_total_gb(self) -> list[float]:
        try:
            import torch

            if not torch.cuda.is_available():
                return []
            return [
                round(torch.cuda.get_device_properties(d).total_memory / (1024**3), 2)
                for d in range(torch.cuda.device_count())
            ]
        except Exception:
            return []

    def _reap_stale_shm(self, *, ttl_s: float = 120.0) -> None:
        cutoff = time.time() - ttl_s
        with self._shm_gc_lock:
            while self._shm_issued and self._shm_issued[0][0] < cutoff:
                _, nm = self._shm_issued.popleft()
                unlink_shm_name(nm)

    def _record_shm(self, name: str) -> None:
        with self._shm_gc_lock:
            self._shm_issued.append((time.time(), name))

    def request_abort(self, abort_id: str) -> None:
        now = time.monotonic()
        with self._abort_lock:
            # Reap any stale abort IDs older than 60s so post-finish abort races never leak memory
            if len(self._abort_ids) > 32:
                cutoff = now - 60.0
                self._abort_ids = {k: ts for k, ts in self._abort_ids.items() if ts >= cutoff}
            self._abort_ids[abort_id] = now

    def _is_aborted(self, abort_id: str | None) -> bool:
        if not abort_id:
            return False
        with self._abort_lock:
            return abort_id in self._abort_ids

    def _clear_abort(self, abort_id: str | None) -> None:
        if not abort_id:
            return
        with self._abort_lock:
            self._abort_ids.pop(abort_id, None)

    def health_payload(self) -> HealthResponse:
        st, _ = self.lease.status()
        h_stats = self.handles.stats()
        return HealthResponse(
            ok=True,
            ready=self.ready,
            engine=self.adapter.engine_name,
            topology=self.adapter.topology,
            capabilities=self.adapter.capabilities(),
            uptime_s=round(time.time() - self.started_at, 2),
            pid=os.getpid(),
            qwen_max_len=self.adapter.qwen_max_len,
            n_gpus=self.adapter.n_gpus,
            vram_allocated_gb=self._vram_allocated_gb(),
            vram_total_gb=self._vram_total_gb(),
            active_canvases=self.adapter.active_canvases(),
            cached_prefixes=self.adapter.cached_prefixes(),
            active_handles=h_stats["count"],
            handle_ram_mb=h_stats["ram_mb"],
            lease=LeaseStatusResponse(
                ok=True,
                holder=st.holder,
                role=st.role,
                acquired_at=st.acquired_at,
                preempt_requested_by=st.preempt_requested_by,
                preempt_requested_role=st.preempt_requested_role,
                is_preempted=bool(st.preempt_requested_by and st.preempt_requested_by != st.holder),
            ),
        )

    def encode_prefix(self, req: PrefixEncodeRequest, *, prepared: dict[str, Any] | None = None) -> PrefixEncodeResponse:
        if not self.ready:
            raise HTTPException(status_code=503, detail=f"Model Server ({self.adapter.engine_name}) still loading weights")
        if not self.lease.check_owner(req.owner):
            st, _ = self.lease.status()
            raise HTTPException(
                status_code=409,
                detail=f"GPU lease currently held by {st.holder!r} ({st.role}); acquire lease first",
            )
        with self._gpu_lock:
            if prepared is not None:
                return self.adapter.encode_prefix(req, prepared=prepared)
            return self.adapter.encode_prefix(req)

    def encode_prefix_offload(self, req: PrefixEncodeRequest) -> PrefixEncodeResponse:
        """Run CPU/Disk prefix resolution & media prep OFF the GPU thread before acquiring `_gpu_lock`."""
        if not self.ready:
            raise HTTPException(status_code=503, detail=f"Model Server ({self.adapter.engine_name}) still loading weights")
        if not self.lease.check_owner(req.owner):
            st, _ = self.lease.status()
            raise HTTPException(
                status_code=409,
                detail=f"GPU lease currently held by {st.holder!r} ({st.role}); acquire lease first",
            )
        prep_fn = getattr(self.adapter, "prepare_prefix_cpu", None)
        prepared = prep_fn(req) if callable(prep_fn) else None
        if prepared is not None and prepared.get("resolved"):
            # RAM / disk / 0-Ref cache hit: return immediately without blocking GPU thread!
            build_fn = getattr(self.adapter, "_build_prefix_response", None)
            if callable(build_fn):
                dt = round(time.perf_counter() - float(prepared["t0"]), 4)
                return build_fn(req, prepared["prefix_id"], prepared["pre"], bool(prepared["cache_hit"]), dt)
        if prepared is not None and not prepared.get("resolved"):
            media_fn = getattr(self.adapter, "prepare_prefix_media_off_lock", None)
            if callable(media_fn):
                prepared = media_fn(req, prepared)
                if prepared is not None and prepared.get("resolved"):
                    build_fn = getattr(self.adapter, "_build_prefix_response", None)
                    if callable(build_fn):
                        dt = round(time.perf_counter() - float(prepared["t0"]), 4)
                        return build_fn(req, prepared["prefix_id"], prepared["pre"], bool(prepared["cache_hit"]), dt)
        return self.run_on_gpu_thread(self.encode_prefix, req, prepared=prepared)

    def generate_window(self, req: WindowGenerateRequest) -> WindowGenerateResponse:
        if not self.ready:
            raise HTTPException(status_code=503, detail=f"Model Server ({self.adapter.engine_name}) still loading weights")
        if not self.lease.check_owner(req.owner):
            st, _ = self.lease.status()
            raise HTTPException(
                status_code=409,
                detail=f"GPU lease currently held by {st.holder!r} ({st.role}); acquire lease first",
            )
        self._reap_stale_shm()
        abort_fn = None
        if req.abort_id:
            aid = req.abort_id

            def abort_fn(step_i: int) -> bool:
                return step_i <= 1 and self._is_aborted(aid)
        with self._gpu_lock:
            try:
                resp = self.adapter.generate_window(
                    req,
                    handles=self.handles,
                    lease=self.lease,
                    write_rgb_shm=self._write_rgb_shm,
                    write_wav_shm=self._write_wav_shm,
                    abort_check=abort_fn,
                )
                if req.release_handle_ids and resp.ok and (not resp.aborted):
                    self.handles.release(req.release_handle_ids)
                return resp
            finally:
                self._clear_abort(req.abort_id)

    def close(self) -> None:
        self.adapter.shutdown()
        if self._rgb_shm_pool is not None:
            self._rgb_shm_pool.close()
        if self._wav_shm_pool is not None:
            self._wav_shm_pool.close()
        self._gpu_exec.shutdown(wait=False)


# Backward-compatible factory class alias for callers migrating from `h3_server.daemon.H3ResidentModelEngine`
class H3ResidentModelEngine(ResidentModelServer):
    """Convenience subclass defaulting to `H3EngineAdapter`."""

    def __init__(
        self,
        cfg: Any,
        *,
        n_gpus: int = 8,
        qwen_max_len: int = 6144,
        init_width: int = 768,
        init_height: int = 1344,
        max_handles: int = 256,
        max_cached_stacks: int = 2,
    ) -> None:
        adapter = create_engine_adapter(
            "h3",
            cfg=cfg,
            n_gpus=n_gpus,
            qwen_max_len=qwen_max_len,
            init_width=init_width,
            init_height=init_height,
            max_cached_stacks=max_cached_stacks,
        )
        super().__init__(adapter, max_handles=max_handles)


def build_model_server_app(engine: ResidentModelServer) -> FastAPI:
    """Create the FastAPI ASGI app exposing the unified Model Server `/v1/*` RPC contract."""
    app = FastAPI(title="RH-H3 Infinite Unified Model Server", version="1.0.0")

    @app.on_event("shutdown")
    def _cleanup_pools() -> None:
        engine.close()

    @app.get("/v1/health")
    def health() -> JSONResponse:
        return JSONResponse(engine.health_payload().model_dump())

    @app.post("/v1/lease/acquire")
    def lease_acquire(req: LeaseAcquireRequest) -> JSONResponse:
        ok, st = engine.lease.acquire(
            owner=req.owner,
            role=req.role,
            preempt=req.preempt,
            timeout_s=req.timeout_s,
        )
        payload = LeaseStatusResponse(
            ok=ok,
            holder=st.holder,
            role=st.role,
            acquired_at=st.acquired_at,
            preempt_requested_by=st.preempt_requested_by,
            preempt_requested_role=st.preempt_requested_role,
            is_preempted=bool(st.preempt_requested_by and st.preempt_requested_by != st.holder),
        ).model_dump()
        return JSONResponse(payload, status_code=200 if ok else 409)

    @app.post("/v1/lease/release")
    def lease_release(req: LeaseReleaseRequest) -> JSONResponse:
        ok, st = engine.lease.release(req.owner)
        return JSONResponse(
            LeaseStatusResponse(
                ok=ok,
                holder=st.holder,
                role=st.role,
                acquired_at=st.acquired_at,
                preempt_requested_by=st.preempt_requested_by,
                preempt_requested_role=st.preempt_requested_role,
                is_preempted=False,
            ).model_dump()
        )

    @app.get("/v1/lease/status")
    def lease_status(owner: str | None = None) -> JSONResponse:
        st, preempted = engine.lease.status(owner=owner)
        return JSONResponse(
            LeaseStatusResponse(
                ok=True,
                holder=st.holder,
                role=st.role,
                acquired_at=st.acquired_at,
                preempt_requested_by=st.preempt_requested_by,
                preempt_requested_role=st.preempt_requested_role,
                is_preempted=preempted,
            ).model_dump()
        )

    @app.post("/v1/prefix/encode")
    def prefix_encode(req: PrefixEncodeRequest) -> JSONResponse:
        return JSONResponse(engine.encode_prefix_offload(req).model_dump())

    @app.post("/v1/window/generate")
    def window_generate(req: WindowGenerateRequest) -> JSONResponse:
        return JSONResponse(engine.run_on_gpu_thread(engine.generate_window, req).model_dump())

    @app.post("/v1/window/abort")
    def window_abort(req: WindowAbortRequest) -> JSONResponse:
        engine.request_abort(req.abort_id)
        return JSONResponse({"ok": True, "abort_id": req.abort_id})

    @app.post("/v1/handles/release")
    def handles_release(req: HandlesReleaseRequest) -> JSONResponse:
        removed = 0
        if req.handle_ids:
            removed += engine.handles.release(req.handle_ids)
        if req.owner:
            removed += engine.handles.release_owner(req.owner)
        return JSONResponse({"ok": True, "released": removed, "stats": engine.handles.stats()})

    return app


def run_serve_daemon(
    *,
    engine: str = "h3",
    gpus: int = 8,
    host: str = DEFAULT_MODEL_SERVER_HOST,
    port: int = DEFAULT_MODEL_SERVER_PORT,
    config_path: str | None = None,
    qwen_max_len: int = 6144,
    init_width: int = 768,
    init_height: int = 1344,
    eager_load: bool = True,
) -> None:
    """Boot the unified persistent Model Server daemon and serve `/v1/*` via Uvicorn."""
    import uvicorn
    from rh_infinite.common.config import load_studio_config
    from rh_infinite.common.env_loader import load_dotenv_if_present

    load_dotenv_if_present()
    norm_engine = normalize_engine_name(engine)
    cfg = load_studio_config(config_path=config_path)

    adapter = create_engine_adapter(
        norm_engine,
        cfg=cfg,
        n_gpus=int(gpus),
        qwen_max_len=int(qwen_max_len),
        init_width=int(init_width),
        init_height=int(init_height),
    )
    server = ResidentModelServer(adapter)
    app = build_model_server_app(server)

    if eager_load:
        # Load resident weights strictly on the dedicated single CUDA OS thread before serving
        def _boot() -> None:
            try:
                server.run_on_gpu_thread(server.load_models)
            except Exception as exc:
                print(f"[RH-Serve:{norm_engine}] FATAL model load failure: {exc}", flush=True)
                raise

        threading.Thread(target=_boot, daemon=True, name=f"rh-boot-{norm_engine}").start()

    fp4_preview = cfg.paths.h3_nvfp4_file() if norm_engine == "h3" else cfg.paths.realita_nvfp4_file()
    fp4_tag = f"single_nvfp4={fp4_preview.name}" if fp4_preview.is_file() else "legacy_fallback"
    print(
        f"[RH-Serve:{norm_engine}] Listening on http://{host}:{int(port)} "
        f"(topology={adapter.topology}, gpus={gpus}, {fp4_tag})",
        flush=True,
    )
    uvicorn.run(app, host=host, port=int(port), log_level="warning")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RH-H3 Infinite Unified Persistent Model Server")
    ap.add_argument("--engine", default="h3", choices=["h3", "realita"])
    ap.add_argument("--gpus", type=int, default=8, choices=[1, 4, 8])
    ap.add_argument("--host", default=DEFAULT_MODEL_SERVER_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_MODEL_SERVER_PORT)
    ap.add_argument("--config", default=None)
    ap.add_argument("--qwen-max-len", type=int, default=6144)
    ap.add_argument("--init-width", type=int, default=768)
    ap.add_argument("--init-height", type=int, default=1344)
    args = ap.parse_args(argv)
    run_serve_daemon(
        engine=args.engine,
        gpus=args.gpus,
        host=args.host,
        port=args.port,
        config_path=args.config,
        qwen_max_len=args.qwen_max_len,
        init_width=args.init_width,
        init_height=args.init_height,
    )


if __name__ == "__main__":
    main()
