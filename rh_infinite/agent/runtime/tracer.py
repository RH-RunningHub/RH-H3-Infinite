"""Structured per-window observability trace writer (`rh_infinite/agent/runtime/tracer.py`)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ..schema.plan import AgentTrace


class TraceLogger:
    """Thread-safe append-only JSONL tracer recording full cognitive/timeline/compiler decisions."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")

    def log(self, trace: AgentTrace) -> None:
        if self._fh is None:
            return
        line = json.dumps(trace.to_dict(), ensure_ascii=False)
        with self._lock:
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                finally:
                    self._fh = None
