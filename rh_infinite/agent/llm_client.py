"""Low-latency OpenAI-compatible LLM & VLM Client for RH-H3-Infinite Agents (`rh_infinite/agent/llm_client.py`).

Configured via environment variables or a local `.env` file (via `rh_infinite.common.env_loader`):
  - `H3_LLM_BASE_URL` (default: `https://api.openai.com/v1`)
  - `H3_LLM_API_KEY`  (required for remote API calls unless using an unauthenticated local endpoint)
  - `H3_LLM_MODEL`    (default: `gpt-4o-mini`)

Zero external dependencies (pure Python stdlib `urllib` + `asyncio.to_thread`)
so it runs cleanly anywhere (macOS, Linux GPU nodes, CPU CI).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present


def extract_json_object(text: str) -> Any:
    """Robustly parse JSON (object or array) from LLM output, handling reasoning tags & code fences."""
    s = text.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    start_obj = s.find("{")
    start_arr = s.find("[")
    starts = [x for x in (start_obj, start_arr) if x != -1]
    if not starts:
        raise ValueError(f"No JSON object or array found in LLM output: {text[:300]!r}")
    start = min(starts)
    opener = s[start]
    closer = "}" if opener == "{" else "]"
    end = s.rfind(closer)
    if end == -1 or end <= start:
        raise ValueError(f"Unclosed JSON in LLM output: {text[:300]!r}")
    return json.loads(s[start : end + 1])


@dataclass
class LLMConfig:
    api_base: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout_s: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        load_dotenv_if_present()
        env = get_llm_env()
        return cls(
            api_base=env["base_url"].rstrip("/"),
            api_key=env["api_key"],
            model=env["model"],
            timeout_s=float(os.environ.get("H3_LLM_TIMEOUT_S", "30")),
        )


@dataclass
class LLMCallResult:
    content: str
    parsed_json: Any
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class H3LLMClient:
    """OpenAI-compatible LLM/VLM client configured via `H3_LLM_*` environment variables."""

    def __init__(self, config: LLMConfig | None = None, *, require_api_key: bool = True) -> None:
        self.config = config or LLMConfig.from_env()
        is_local = self.config.api_base.startswith(("http://127.0.0.1", "http://localhost"))
        if require_api_key and not self.config.api_key and not is_local:
            raise ValueError(
                "H3_LLM_API_KEY is not set. Export H3_LLM_API_KEY (or set it in `.env`) "
                "or point H3_LLM_BASE_URL to a local OpenAI-compatible server."
            )

    def _chat_url(self) -> str:
        base = self.config.api_base.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _post_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[str, float, int, int]:
        url = self._chat_url()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        last_err: Exception | None = None
        eff_timeout = timeout_s or self.config.timeout_s
        for attempt in range(self.config.max_retries + 1):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                choice = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                return (
                    choice or "",
                    dt,
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                if attempt < self.config.max_retries:
                    time.sleep(0.35 * (attempt + 1))
        raise RuntimeError(f"LLM API call failed after retries: {last_err}")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.35,
        max_tokens: int = 1200,
        enable_thinking: bool = False,
        timeout_s: float | None = None,
    ) -> LLMCallResult:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        raw, dt, pt, ct = self._post_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            timeout_s=timeout_s,
        )
        try:
            parsed = extract_json_object(raw)
        except ValueError:
            repair_msgs = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "Your previous reply was not valid JSON. Return ONLY valid raw JSON matching the requested schema, with no commentary.",
                },
            ]
            raw, dt2, pt2, ct2 = self._post_chat(
                repair_msgs,
                temperature=0.05,
                max_tokens=max_tokens,
                enable_thinking=False,
                timeout_s=timeout_s,
            )
            dt += dt2
            pt += pt2
            ct += ct2
            parsed = extract_json_object(raw)
        return LLMCallResult(
            content=raw,
            parsed_json=parsed,
            latency_s=dt,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    def vision_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str],
        *,
        temperature: float = 0.15,
        max_tokens: int = 512,
        timeout_s: float | None = None,
    ) -> LLMCallResult:
        """Multimodal keyframe inspection returning structured JSON."""
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for path in image_paths:
            p = Path(path)
            if not p.is_file():
                continue
            ext = p.suffix.lower().lstrip(".")
            mime = "image/png" if ext == "png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_parts},
        ]
        raw, dt, pt, ct = self._post_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=False,
            timeout_s=timeout_s,
        )
        parsed = extract_json_object(raw)
        return LLMCallResult(
            content=raw,
            parsed_json=parsed,
            latency_s=dt,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    async def achat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.35,
        max_tokens: int = 1200,
        enable_thinking: bool = False,
        timeout_s: float | None = None,
    ) -> LLMCallResult:
        return await asyncio.to_thread(
            self.chat_json,
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            timeout_s=timeout_s,
        )

    async def avision_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str],
        *,
        temperature: float = 0.15,
        max_tokens: int = 512,
        timeout_s: float | None = None,
    ) -> LLMCallResult:
        return await asyncio.to_thread(
            self.vision_json,
            system_prompt,
            user_prompt,
            image_paths,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
