"""Shared Web API utilities for `rh_infinite.demo_web` (safe IDs/paths, atomic writes, chunked uploads, TTL caches, monotonic SSE ring)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import UploadFile

SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_CACHED_JOBS = 64
MAX_SSE_EVENTS = 200


def validate_safe_id(raw_id: str, *, label: str = "id") -> str:
    """Validate single path-segment identifier and reject `.`, `..`, slashes, and control chars."""
    if not raw_id or raw_id in (".", ".."):
        raise ValueError(f"Invalid {label}={raw_id!r}")
    if ".." in raw_id or "/" in raw_id or "\\" in raw_id:
        raise ValueError(f"Invalid {label}={raw_id!r}")
    cleaned = SAFE_ID_RE.sub("", raw_id)
    if not cleaned or cleaned != raw_id:
        raise ValueError(f"Invalid {label}={raw_id!r}")
    return cleaned


def resolve_child_path(root: Path, *parts: str) -> Path | None:
    """Resolve `root / parts...` and return it strictly if inside `root` (and not equal to `root`)."""
    base = root.resolve()
    target = base.joinpath(*parts).resolve()
    if target == base or not target.is_relative_to(base):
        return None
    return target


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Write JSON atomically using a unique sibling temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def read_json_safe(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {} if default is None else default


async def read_upload_capped(upload: UploadFile, *, max_bytes: int, chunk_size: int = 1024 * 1024) -> bytes | None:
    """Stream upload body in bounded chunks; returns `None` immediately once `max_bytes` is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


class TTLCache:
    """Thread-safe micro TTL cache for expensive polling probes (model-server health, host catalog)."""

    def __init__(self, ttl_s: float = 2.0) -> None:
        self.ttl_s = max(0.1, float(ttl_s))
        self._lock = threading.Lock()
        self._ts: float = 0.0
        self._value: Any = None
        self._has_value: bool = False

    def get(self, loader: Any) -> Any:
        now = time.monotonic()
        with self._lock:
            if self._has_value and (now - self._ts) < self.ttl_s:
                return self._value
        val = loader()
        with self._lock:
            self._value = val
            self._ts = time.monotonic()
            self._has_value = True
        return val

    def invalidate(self) -> None:
        with self._lock:
            self._has_value = False
            self._ts = 0.0


class MonotonicEventRing:
    """Bounded deque of `(seq, event)` pairs so SSE clients never stall or drop silently after truncation."""

    def __init__(self, maxlen: int = MAX_SSE_EVENTS) -> None:
        self._buf: deque[tuple[int, dict[str, Any]]] = deque(maxlen=max(1, int(maxlen)))
        self._next_seq: int = 1

    def __len__(self) -> int:
        return len(self._buf)

    def __getitem__(self, idx: int) -> tuple[int, dict[str, Any]]:
        return self._buf[idx]

    def __bool__(self) -> bool:
        return bool(self._buf)

    def push(self, ev: dict[str, Any]) -> int:
        seq = self._next_seq
        self._next_seq += 1
        item = {**ev, "seq": seq, "ts": time.time()}
        self._buf.append((seq, item))
        return seq

    def clear(self) -> None:
        # Keep `_next_seq` monotonically increasing across restarts so active SSE cursors never stall.
        self._buf.clear()

    def read_since(self, cursor: int) -> tuple[int, int, list[dict[str, Any]]]:
        """Returns `(gap_before_seq, new_cursor, events)` (gap_before_seq > 0 if events were dropped)."""
        if not self._buf:
            return 0, cursor, []
        oldest_seq = self._buf[0][0]
        gap_before = 0
        eff_cursor = cursor
        if eff_cursor < oldest_seq - 1:
            gap_before = oldest_seq
            eff_cursor = oldest_seq - 1
        batch: list[dict[str, Any]] = []
        for seq, ev in self._buf:
            if seq > eff_cursor:
                batch.append(ev)
                eff_cursor = seq
        return gap_before, eff_cursor, batch
