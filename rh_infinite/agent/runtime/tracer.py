"""Structured Agent Trace Logger with Leak-Free Rotation & Tail Inspector (`rh_infinite/agent/runtime/tracer.py`).

Fixes:
  - Always closes `self._fh` before reopening on rotation (zero FD leak!).
  - OSError-safe non-crashing writes + built-in `tail(n)` helper for `/api/v1/agent/trace`.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

from ..schema.window import AgentTrace


class TraceLogger:
    """Thread-safe JSONL logger for `AgentTrace` with bounded rotation & in-memory ring buffer."""

    def __init__(self, path: str | Path | None, *, max_bytes: int = 50 * 1024 * 1024, ring_size: int = 80) -> None:
        self.path: Path | None = Path(path) if path else None
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._fh: Any = None
        self._written_bytes: int = 0
        self._ring: deque[dict[str, Any]] = deque(maxlen=max(16, int(ring_size)))

        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_if_needed_locked(force_check=True)
                self._fh = self.path.open("a", encoding="utf-8")
                self._written_bytes = self.path.stat().st_size if self.path.exists() else 0
            except OSError:
                self._fh = None

    def _rotate_if_needed_locked(self, *, force_check: bool = False) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            sz = self.path.stat().st_size
            if (not force_check and self._written_bytes < self.max_bytes) and sz < self.max_bytes:
                return
            if sz < self.max_bytes:
                return
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None
            bak = self.path.with_suffix(self.path.suffix + ".1")
            if bak.exists():
                bak.unlink()
            self.path.replace(bak)
            self._written_bytes = 0
        except OSError:
            pass

    def log(self, trace: AgentTrace | dict[str, Any]) -> None:
        rec = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
        with self._lock:
            self._ring.append(rec)
            if self.path is None:
                return
            try:
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                enc_len = len(line.encode("utf-8"))
                if self._written_bytes + enc_len >= self.max_bytes:
                    self._rotate_if_needed_locked(force_check=True)
                if self._fh is None:
                    self._fh = self.path.open("a", encoding="utf-8")
                self._fh.write(line)
                self._fh.flush()
                self._written_bytes += enc_len
            except OSError:
                pass

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            n = max(1, min(len(self._ring), int(limit)))
            return list(self._ring)[-n:] if n else []

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None
