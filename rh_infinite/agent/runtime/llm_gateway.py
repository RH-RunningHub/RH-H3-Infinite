"""Unified low-latency persistent HTTP/1.1 gateway for OpenAI-compatible LLM calls (`rh_infinite/agent/runtime/llm_gateway.py`)."""

from __future__ import annotations

import http.client
import json
import queue
import ssl
import threading
import time
import urllib.parse
from typing import Any

from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present


class LLMGateway:
    """Thread-safe keep-alive OpenAI-compatible HTTP client configured via `H3_LLM_*` env vars."""

    def __init__(
        self,
        relay_url: str | None = None,
        *,
        model: str | None = None,
        api_key: str | None = None,
        default_retries: int = 2,
    ) -> None:
        load_dotenv_if_present()
        env = get_llm_env()
        eff_url = (relay_url or env["base_url"]).strip().rstrip("/")
        if not eff_url.endswith("/chat/completions"):
            eff_url = f"{eff_url}/chat/completions"

        self.relay_url = eff_url
        self.model = model if model is not None else env["model"]
        self.api_key = api_key if api_key is not None else env["api_key"]
        self.default_retries = max(1, int(default_retries))

        parsed = urllib.parse.urlsplit(eff_url)
        self._scheme = parsed.scheme.lower()
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        self._ssl_ctx = ssl.create_default_context() if self._scheme == "https" else None
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=6)
        self._lock = threading.Lock()
        self._calls = 0
        self._errors = 0
        self._total_s = 0.0
        self._last_error = ""

    def _new_conn(self, timeout_s: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=timeout_s, context=self._ssl_ctx)
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout_s)

    def __call__(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.84,
        max_tokens: int = 320,
        timeout_s: float = 11.0,
    ) -> str | None:
        return self.chat(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.84,
        max_tokens: int = 320,
        timeout_s: float = 11.0,
        retries: int | None = None,
    ) -> str | None:
        req_obj: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if self.model:
            req_obj["model"] = self.model
        payload = json.dumps(req_obj).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        attempts = self.default_retries if retries is None else max(1, int(retries))
        for attempt in range(attempts):
            t0 = time.perf_counter()
            conn: http.client.HTTPConnection | None = None
            if attempt == 0:
                try:
                    conn = self._pool.get_nowait()
                except queue.Empty:
                    conn = None
            if conn is None:
                conn = self._new_conn(timeout_s)
            try:
                conn.timeout = timeout_s
                if conn.sock is not None:
                    conn.sock.settimeout(timeout_s)
                conn.request("POST", self._path, body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.getheader("Connection", "").lower() != "close":
                    try:
                        self._pool.put_nowait(conn)
                    except queue.Full:
                        conn.close()
                else:
                    conn.close()
                if resp.status >= 400:
                    raise OSError(f"HTTP {resp.status}: {raw[:160]!r}")
                body = json.loads(raw.decode("utf-8"))
                msg = body["choices"][0]["message"]
                content = msg.get("content") or msg.get("reasoning_content") or ""
                dt = time.perf_counter() - t0
                with self._lock:
                    self._calls += 1
                    self._total_s += dt
                return str(content)
            except (http.client.HTTPException, TimeoutError, KeyError, IndexError, json.JSONDecodeError, OSError) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                with self._lock:
                    self._errors += 1
                    self._last_error = repr(exc)
                if attempt + 1 < attempts:
                    time.sleep(0.15 * (attempt + 1))
        return None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_s = self._total_s / self._calls if self._calls else 0.0
            return {
                "calls": self._calls,
                "errors": self._errors,
                "avg_s": round(avg_s, 3),
                "last_error": self._last_error,
            }
