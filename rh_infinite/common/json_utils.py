"""Shared Resilient JSON Extractor (`rh_infinite/common/json_utils.py`).

Used by Cinema Director and tools; removes Cinema's dependency on legacy `agent/llm_client.py`.
"""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def extract_json_object(raw: str | None) -> dict[str, Any] | None:
    """Extract the first valid JSON object from an LLM reply (tolerates `<think>` tags and markdown fences)."""
    if not raw:
        return None
    txt = _THINK_TAG_RE.sub("", raw).strip()
    m_fence = _FENCE_RE.search(txt)
    if m_fence:
        txt = m_fence.group(1).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None
