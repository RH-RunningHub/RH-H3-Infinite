"""Thin Zero-Copy Client SDK for the Persistent Dual-Engine Model Server (`rh_infinite/serve/client.py`).

Used by ALL thin generation drivers (H3 Live Driver, Realita Live Driver, Cinema Long-Video Engine,
Demo Web Studio, and Evaluation scripts) so clients start in `~0.5s` with ZERO GPU model reloads.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from .protocol import (
    DEFAULT_MODEL_SERVER_HOST,
    DEFAULT_MODEL_SERVER_PORT,
    RefSpec,
    ShmZeroCopyReader,
    read_shm_array,
)


class H3ModelServerError(RuntimeError):
    """Raised when the persistent Model Server returns an error or cannot be reached."""

    def __init__(self, message: str, *, status_code: int = 0, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.payload = payload or {}


ModelServerError = H3ModelServerError


@dataclass
class WindowResult:
    """Zero-copy materialized output of one rendered window/chunk."""

    aborted: bool
    handle_id: str | None
    parent_handle_id: str | None
    width: int
    height: int
    latent_frames: int
    emit_frames: int
    window_s: float
    rgb: np.ndarray | None  # (F, H, W, 3) uint8
    wav: np.ndarray | None  # (C, N) float32
    sample_rate: int
    timing: dict[str, float]
    spectral: dict[str, Any]
    vram_max_gb: float
    lease_preempted: bool
    engine: str = "h3"


class H3ServerClient:
    """Synchronous localhost RPC + POSIX `/dev/shm` zero-copy client for the Unified Model Server."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        host: str = DEFAULT_MODEL_SERVER_HOST,
        port: int = DEFAULT_MODEL_SERVER_PORT,
        timeout_s: float = 180.0,
    ) -> None:
        if base_url:
            self.base_url = base_url.rstrip("/")
        else:
            env_url = os.environ.get("H3_SERVER_URL", "").strip()
            if env_url and host == DEFAULT_MODEL_SERVER_HOST and port == DEFAULT_MODEL_SERVER_PORT:
                self.base_url = env_url.rstrip("/")
            else:
                self.base_url = f"http://{host}:{int(port)}"
        self.timeout_s = float(timeout_s)
        self._parsed = urllib.parse.urlsplit(self.base_url)
        self._tls = threading.local()
        self._all_conns_lock = threading.Lock()
        self._all_conns: list[http.client.HTTPConnection] = []
        self._shm_reader = ShmZeroCopyReader()

    def close(self) -> None:
        self._shm_reader.close()
        with self._all_conns_lock:
            for c in self._all_conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._all_conns.clear()
        self._tls = threading.local()

    @classmethod
    def from_env(cls, *, timeout_s: float = 180.0) -> "H3ServerClient":
        try:
            from rh_infinite.common.env_loader import load_dotenv_if_present

            load_dotenv_if_present()
        except Exception:
            pass
        url = os.environ.get("H3_SERVER_URL", "").strip()
        return cls(base_url=url or None, timeout_s=timeout_s)

    def _request_keepalive(
        self,
        method: str,
        path: str,
        data: bytes | None,
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, bytes]:
        """Thread-local HTTP/1.1 keep-alive RPC (concurrent `abort_window` never blocks on `generate_window`)."""
        host = self._parsed.hostname or DEFAULT_MODEL_SERVER_HOST
        port = self._parsed.port or (443 if self._parsed.scheme == "https" else 80)
        full_path = f"{self._parsed.path.rstrip('/')}{path}"
        req_headers = {"Connection": "keep-alive", **headers}
        if data is not None:
            req_headers["Content-Length"] = str(len(data))

        for attempt in range(2):
            conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
            try:
                if conn is None:
                    cls = http.client.HTTPSConnection if self._parsed.scheme == "https" else http.client.HTTPConnection
                    conn = cls(host, port, timeout=timeout_s)
                    self._tls.conn = conn
                    with self._all_conns_lock:
                        self._all_conns.append(conn)
                else:
                    conn.timeout = timeout_s
                    if conn.sock is not None:
                        conn.sock.settimeout(timeout_s)
                conn.request(method, full_path, body=data, headers=req_headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                if resp.will_close:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    with self._all_conns_lock:
                        if conn in self._all_conns:
                            self._all_conns.remove(conn)
                    self._tls.conn = None
                return status, raw
            except (http.client.HTTPException, ConnectionError, BrokenPipeError, OSError):
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    with self._all_conns_lock:
                        if conn in self._all_conns:
                            self._all_conns.remove(conn)
                self._tls.conn = None
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        eff_timeout = float(timeout_s or self.timeout_s)
        try:
            status, raw_bytes = self._request_keepalive(method, path, data, headers, eff_timeout)
        except (http.client.HTTPException, TimeoutError, OSError) as exc:
            raise H3ModelServerError(f"{method} {path} connection error: {exc}", status_code=0) from exc

        raw = raw_bytes.decode("utf-8", errors="ignore")
        if status >= 400:
            try:
                body = json.loads(raw)
            except Exception:
                body = {"detail": raw}
            raise H3ModelServerError(
                f"{method} {path} failed ({status}): {body.get('detail') or body}",
                status_code=status,
                payload=body,
            )
        return json.loads(raw) if raw else {}

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        return self._request("GET", "/v1/health", timeout_s=timeout_s)

    def is_alive(self) -> bool:
        try:
            h = self.health(timeout_s=2.0)
            return bool(h.get("ok"))
        except H3ModelServerError:
            return False

    def wait_ready(self, *, timeout_s: float = 360.0, poll_s: float = 1.0) -> dict[str, Any]:
        deadline = time.monotonic() + float(timeout_s)
        last_err: str = ""
        while time.monotonic() < deadline:
            try:
                h = self.health(timeout_s=3.0)
                if h.get("ready"):
                    return h
                last_err = "server booting (ready=False)"
            except H3ModelServerError as exc:
                last_err = str(exc)
            time.sleep(poll_s)
        raise H3ModelServerError(f"Model Server not ready within {timeout_s}s: {last_err}")

    def acquire_lease(
        self,
        *,
        owner: str,
        role: str = "live",
        preempt: bool = True,
        timeout_s: float = 25.0,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/lease/acquire",
            {"owner": owner, "role": role, "preempt": bool(preempt), "timeout_s": float(timeout_s)},
            timeout_s=float(timeout_s) + 5.0,
        )

    def release_lease(self, *, owner: str) -> dict[str, Any]:
        return self._request("POST", "/v1/lease/release", {"owner": owner}, timeout_s=10.0)

    def lease_status(self, *, owner: str | None = None) -> dict[str, Any]:
        q = f"?owner={urllib.parse.quote(owner)}" if owner else ""
        return self._request("GET", f"/v1/lease/status{q}", timeout_s=5.0)

    def encode_prefix(
        self,
        *,
        references: list[RefSpec | dict[str, Any]],
        width: int,
        height: int,
        target_t: int = 1536,
        base_prompt: str = "",
        owner: str = "default",
        cache_namespace: str = "omni",
        explicit_prefix_pt: str | None = None,
    ) -> dict[str, Any]:
        ref_dicts = [r.model_dump() if isinstance(r, RefSpec) else dict(r) for r in references]
        payload = {
            "owner": owner,
            "references": ref_dicts,
            "width": int(width),
            "height": int(height),
            "target_t": int(target_t),
            "base_prompt": base_prompt,
            "cache_namespace": cache_namespace,
            "explicit_prefix_pt": explicit_prefix_pt,
        }
        return self._request("POST", "/v1/prefix/encode", payload, timeout_s=120.0)

    def generate_window(
        self,
        *,
        owner: str,
        prefix_id: str,
        prompt: str,
        width: int,
        height: int,
        latent_frames: int = 37,
        seed: int = 42,
        transition: str = "CUT",
        parent_handle_id: str | None = None,
        is_last: bool = False,
        uses_audio_ref: bool = True,
        sparse_mode: str = "auto",
        steps: int = 4,
        stabilize: dict[str, Any] | None = None,
        abort_id: str | None = None,
        release_handle_ids: list[str] | None = None,
        mode: str = "ref2va",
        n_chunks: int | None = None,
        motion_text: str = "",
        engine_kwargs: dict[str, Any] | None = None,
        unlink_shm: bool = True,
        zero_copy_pooled: bool = False,
    ) -> WindowResult:
        payload: dict[str, Any] = {
            "owner": owner,
            "prefix_id": prefix_id,
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "latent_frames": int(latent_frames),
            "seed": int(seed),
            "transition": transition,
            "parent_handle_id": parent_handle_id,
            "is_last": bool(is_last),
            "uses_audio_ref": bool(uses_audio_ref),
            "sparse_mode": sparse_mode,
            "steps": int(steps),
            "stabilize": stabilize or {},
            "abort_id": abort_id,
            "release_handle_ids": list(release_handle_ids or []),
            "mode": mode,
            "n_chunks": n_chunks,
            "motion_text": motion_text,
            "engine_kwargs": dict(engine_kwargs or {}),
        }
        resp = self._request("POST", "/v1/window/generate", payload, timeout_s=180.0)
        if resp.get("aborted"):
            return WindowResult(
                aborted=True,
                handle_id=None,
                parent_handle_id=parent_handle_id,
                width=int(width),
                height=int(height),
                latent_frames=int(latent_frames),
                emit_frames=0,
                window_s=0.0,
                rgb=None,
                wav=None,
                sample_rate=int(resp.get("sample_rate", 32000)),
                timing=dict(resp.get("timing") or {}),
                spectral=dict(resp.get("spectral") or {}),
                vram_max_gb=float(resp.get("vram_max_gb", 0.0)),
                lease_preempted=bool(resp.get("lease_preempted", False)),
                engine=str(resp.get("engine", "h3")),
            )

        reader = self._shm_reader.read if zero_copy_pooled else read_shm_array
        rgb = reader(resp["rgb_shm"], unlink=unlink_shm) if resp.get("rgb_shm") else None
        wav = reader(resp["wav_shm"], unlink=unlink_shm) if resp.get("wav_shm") else None
        return WindowResult(
            aborted=False,
            handle_id=resp.get("handle_id"),
            parent_handle_id=resp.get("parent_handle_id"),
            width=int(resp.get("width", width)),
            height=int(resp.get("height", height)),
            latent_frames=int(resp.get("latent_frames", latent_frames)),
            emit_frames=int(resp.get("emit_frames", 0)),
            window_s=float(resp.get("window_s", 0.0)),
            rgb=rgb,
            wav=wav,
            sample_rate=int(resp.get("sample_rate", 32000)),
            timing=dict(resp.get("timing") or {}),
            spectral=dict(resp.get("spectral") or {}),
            vram_max_gb=float(resp.get("vram_max_gb", 0.0)),
            lease_preempted=bool(resp.get("lease_preempted", False)),
            engine=str(resp.get("engine", "h3")),
        )

    def abort_window(self, abort_id: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
        return self._request("POST", "/v1/window/abort", {"abort_id": abort_id}, timeout_s=timeout_s)

    def release_handles(self, handle_ids: list[str] | None = None, *, owner: str | None = None) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/handles/release",
            {"handle_ids": list(handle_ids or []), "owner": owner},
            timeout_s=10.0,
        )


ServeClient = H3ServerClient
