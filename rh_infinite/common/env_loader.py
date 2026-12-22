"""Zero-dependency `.env` loader and repository root resolver (`rh_infinite/common/env_loader.py`)."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_repo_root(start_dir: str | Path | None = None) -> Path:
    """Resolve repository root honoring `RH_REPO_ROOT` / `H3_REPO_ROOT` -> upward `pyproject.toml`."""
    for key in ("RH_REPO_ROOT", "H3_REPO_ROOT"):
        env = os.environ.get(key, "").strip()
        if env:
            return Path(env).expanduser().resolve()

    cur = Path(start_dir).expanduser().resolve() if start_dir is not None else Path(__file__).resolve().parent
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / "pyproject.toml").is_file():
            return cand
    return Path(__file__).resolve().parents[2]


def _parse_dotenv_line(raw_line: str) -> tuple[str, str] | None:
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[7:].strip()
    if "=" not in line:
        return None
    key, val = line.split("=", 1)
    key = key.strip()
    if not key or not (key[0].isalpha() or key[0] == "_"):
        return None
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1]
    elif " #" in val:
        val = val.split(" #", 1)[0].strip()
    return key, val


def load_dotenv_if_present(
    start_dir: str | Path | None = None,
    *,
    override: bool = False,
) -> Path | None:
    """Load the first `.env` file found near `start_dir`, CWD, or repo root without extra deps.

    Existing process environment variables win unless `override=True`.
    """
    candidates: list[Path] = []
    if start_dir is not None:
        sd = Path(start_dir).expanduser().resolve()
        candidates.append(sd if sd.is_file() else (sd / ".env"))
    candidates.append(Path.cwd() / ".env")
    candidates.append(resolve_repo_root(start_dir) / ".env")

    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = _parse_dotenv_line(raw_line)
            if parsed is None:
                continue
            k, v = parsed
            if override or k not in os.environ:
                os.environ[k] = v
        return path
    return None


def get_llm_env() -> dict[str, str]:
    """Read unified OpenAI-compatible LLM credentials matching `.env.example`."""
    api_key = (
        os.environ.get("H3_LLM_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    base_url = (
        os.environ.get("H3_LLM_BASE_URL")
        or os.environ.get("LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    model = (
        os.environ.get("H3_LLM_MODEL")
        or os.environ.get("LLM_MODEL")
        or "gpt-4o-mini"
    ).strip()
    thinking = (
        os.environ.get("H3_LLM_THINKING")
        or os.environ.get("LLM_THINKING")
        or "off"
    ).strip().lower()
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "thinking": thinking,
    }


__all__ = [
    "get_llm_env",
    "load_dotenv_if_present",
    "resolve_repo_root",
]
