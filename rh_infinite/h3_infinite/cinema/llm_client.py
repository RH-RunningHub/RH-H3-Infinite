"""Zero-dependency OpenAI-compatible text + multimodal VLM client (`llm_client.py`)."""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present
from rh_infinite.common.json_utils import extract_json_object

def detect_prompt_language(prompt: str) -> str:
    cjk = sum(1 for ch in prompt if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk >= 4 else "en"


class CinemaLLMClient:
    """Zero-dependency OpenAI-compatible text + multimodal VLM client configured via `H3_LLM_*`."""

    def __init__(
        self,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
        require_api_key: bool = True,
    ) -> None:
        load_dotenv_if_present()
        env = get_llm_env()
        base = (api_base or env["base_url"]).rstrip("/")
        if base.endswith("/chat/completions"):
            base = base[: -len("/chat/completions")]
        self.api_base = base
        raw_key = (api_key if api_key is not None else env["api_key"]).strip()
        if raw_key == "your-openai-compatible-api-key":
            raw_key = ""
        self.api_key = raw_key
        self.model = (model or env["model"]).strip()
        self.timeout_s = float(timeout_s)

        is_local = self.api_base.startswith(("http://127.0.0.1", "http://localhost"))
        if require_api_key and not self.api_key and not is_local:
            raise ValueError(
                "H3_LLM_API_KEY is not set. Export H3_LLM_API_KEY in `.env` (or point H3_LLM_BASE_URL to a local "
                "OpenAI-compatible server), or run offline with `--storyboard <json> --no-vlm-guard`."
            )

    def _post(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.35,
        max_tokens: int = 2400,
        timeout_s: float | None = None,
    ) -> tuple[str, float]:
        url = f"{self.api_base}/chat/completions"
        base_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Disable hidden reasoning tokens on SGLang/vLLM/DeepSeek endpoints (with automatic fallback if unsupported)
        payload: dict[str, Any] = {
            **base_payload,
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        eff_timeout = float(timeout_s) if timeout_s is not None else self.timeout_s
        last_err: Exception | None = None
        for attempt in range(3):
            t0 = time.perf_counter()
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                msg = body["choices"][0]["message"]
                txt = str(msg.get("content") or "")
                if not txt.strip():
                    txt = str(msg.get("reasoning_content") or "")
                return txt, time.perf_counter() - t0
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (400, 422) and "chat_template_kwargs" in payload:
                    payload = dict(base_payload)
                    continue
                time.sleep(0.4 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
                last_err = exc
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"CinemaLLMClient failed ({url}): {last_err}")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.3,
        max_tokens: int = 4800,
    ) -> tuple[Any, float]:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        raw, dt = self._post(msgs, temperature=temperature, max_tokens=max_tokens)
        parsed = extract_json_object(raw)
        if parsed is not None:
            return parsed, dt
        msgs.extend(
            [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Return ONLY valid raw JSON matching the exact schema, with zero commentary."},
            ]
        )
        raw2, dt2 = self._post(msgs, temperature=0.05, max_tokens=max_tokens)
        parsed2 = extract_json_object(raw2)
        if parsed2 is None:
            raise ValueError(f"CinemaLLMClient returned unparseable JSON after retry: {raw2[:200]!r}")
        return parsed2, dt + dt2

    def vision_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str | Path],
        *,
        temperature: float = 0.15,
        max_tokens: int = 700,
        timeout_s: float | None = None,
    ) -> tuple[Any, float]:
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for p_raw in image_paths:
            p = Path(p_raw)
            if not p.is_file():
                continue
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": parts}]
        raw, dt = self._post(msgs, temperature=temperature, max_tokens=max_tokens, timeout_s=timeout_s)
        return extract_json_object(raw), dt


# =============================================================================
# 1. SINGLE-PASS ATOMIC MASTER DIRECTOR (`<= 30s` / `<= 6` windows)
# =============================================================================
