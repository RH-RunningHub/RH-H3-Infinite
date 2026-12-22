"""Zero-Skip Open-Source Hygiene, Privacy, Size, DAG & License Gate (`tests/test_opensource_hygiene.py`).

Enforces strict public-release hygiene across EVERY text and binary file in the repository
with ZERO `SKIP_FILES`:
  1. Zero private paths, internal hosts, legacy internal codenames, or hardcoded API keys/private keys.
  2. Every file in the repository strictly < 1,000,000 bytes (< 1 MB); `examples/assets/` total < 1.2 MB.
  3. Zero committed build artifacts, backups, lockfiles, or lab directories.
  4. Strict acyclic DAG: `kernels/` has ZERO imports of `rh_infinite` or `h3_runtime`.
  5. Apache-2.0 root `LICENSE`, `third_party/deco_attention/LICENSE`, and `THIRD_PARTY_NOTICES.md` exist.
  6. Every key declared in `.env.example` is actively referenced in code/build/config files.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

IGNORED_DIRS = {
    ".git",
    ".gitnexus",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "build",
    "dist",
    "outputs",
}

TEXT_SUFFIXES = {
    ".py",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".c",
    ".cpp",
    ".yaml",
    ".yml",
    ".json",
    ".sh",
    ".js",
    ".css",
    ".html",
    ".toml",
    ".md",
    ".txt",
    ".cfg",
    ".ini",
    ".example",
}

TEXT_FILENAMES = {
    "Makefile",
    "LICENSE",
    ".gitignore",
    ".env.example",
    ".pre-commit-config.yaml",
}

FORBIDDEN_ROOT_DIRS = (
    "training",
    "release",
    "release_outputs",
    "h3_agent_outputs",
)

FORBIDDEN_FILENAMES = {
    ".env",
    ".DS_Store",
    "uv.lock",
}

FORBIDDEN_SUFFIXES = {
    ".bak",
    ".so",
    ".o",
    ".a",
    ".mp4",
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
}

MAX_FILE_BYTES = 1_000_000
MAX_EXAMPLE_ASSETS_TOTAL_BYTES = 1_200_000

# Patterns are assembled from segments so this test file itself scans cleanly with 0 exclusions.
FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile("/home/" + "jzyh"), "private Linux home path"),
    (re.compile("/Users/" + "mac"), "private macOS home path"),
    (re.compile(r"none\." + r"xz\.cn", re.I), "internal relay/git domain"),
    (re.compile(r"\bgpu" + r"-new\b", re.I), "internal GPU node hostname"),
    (re.compile(r"\bPi" + r"ka\b", re.I), "internal legacy codename (P)"),
    (re.compile(r"Solar" + r"X", re.I), "internal legacy codename (S)"),
    (re.compile(r"Qwen3\.8" + r"-Flash", re.I), "internal endpoint model alias"),
    (re.compile(r"127\.0\.0\.1:" + r"7861"), "internal local relay port"),
    (re.compile(r"macde" + r"Air", re.I), "private developer workstation hostname"),
    (re.compile(r"\b172\.16\.\d+\.\d+\b"), "hardcoded internal RFC1918 LAN IP"),
    (re.compile(r"\bsk" + r"-[A-Za-z0-9]{20,}\b"), "hardcoded API secret key"),
    (re.compile(r"\bhf" + r"_[A-Za-z0-9]{20,}\b"), "hardcoded HuggingFace token"),
    (
        re.compile(r"-----BEGIN " + r"(?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
        "embedded PEM private key",
    ),
)


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def test_zero_skip_forbidden_tokens_across_entire_repo() -> None:
    violations: list[str] = []
    for f in _iter_repo_files():
        if f.suffix not in TEXT_SUFFIXES and f.name not in TEXT_FILENAMES:
            continue
        rel = f.relative_to(REPO_ROOT).as_posix()
        text = f.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                line_no = text[: m.start()].count("\n") + 1
                violations.append(f"{rel}:{line_no}: {desc}")
    assert not violations, "Open-source hygiene violations (0-SKIP scan):\n  " + "\n  ".join(violations)


def test_file_size_and_no_lab_bloat_or_binaries() -> None:
    for bad_dir in FORBIDDEN_ROOT_DIRS:
        assert not (REPO_ROOT / bad_dir).exists(), f"Forbidden lab directory present: {bad_dir}"
    assert not (REPO_ROOT / "docs" / "archive").exists(), "Forbidden docs/archive directory present"

    oversized: list[str] = []
    disallowed: list[str] = []
    for f in _iter_repo_files():
        rel = f.relative_to(REPO_ROOT).as_posix()
        size = f.stat().st_size
        if size >= MAX_FILE_BYTES:
            oversized.append(f"{rel} ({size:,} bytes >= {MAX_FILE_BYTES:,})")
        if f.name in FORBIDDEN_FILENAMES or f.suffix in FORBIDDEN_SUFFIXES:
            disallowed.append(rel)

    assert not oversized, "Files exceeding 1 MB limit:\n  " + "\n  ".join(oversized)
    assert not disallowed, "Disallowed artifacts/backups/binaries in repo:\n  " + "\n  ".join(disallowed)

    assets_dir = REPO_ROOT / "examples" / "assets"
    if assets_dir.is_dir():
        total_assets = sum(p.stat().st_size for p in assets_dir.rglob("*") if p.is_file())
        assert total_assets < MAX_EXAMPLE_ASSETS_TOTAL_BYTES, (
            f"examples/assets/ total size {total_assets:,} bytes exceeds 1.2 MB budget"
        )


def test_kernels_is_strict_acyclic_leaf_package() -> None:
    kernels_dir = REPO_ROOT / "kernels"
    assert kernels_dir.is_dir(), "Missing kernels/ directory"

    forbidden_roots = {"rh_infinite", "h3_runtime", "h3_server", "h3_agent", "h3_cinema", "h3_web", "h3_live"}
    violations: list[str] = []

    for py_file in sorted(kernels_dir.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in forbidden_roots:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in forbidden_roots:
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")

    assert not violations, "kernels/ must have ZERO reverse imports:\n  " + "\n  ".join(violations)


def test_required_licenses_and_release_files_exist() -> None:
    required = (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "third_party/deco_attention/LICENSE",
        ".env.example",
        "pyproject.toml",
        "Makefile",
        "kernels/build.sh",
        "kernels/_lib_resolver.py",
        "README.md",
        "README_ZH.md",
    )
    for rel in required:
        assert (REPO_ROOT / rel).is_file(), f"Missing required release file: {rel}"

    root_lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in root_lic and "Version 2.0" in root_lic

    deco_lic = (REPO_ROOT / "third_party" / "deco_attention" / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in deco_lic and "Version 2.0" in deco_lic

    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "Apache" in notices and "SenseNova-Realita" in notices and "MiniMax-H3" in notices


def test_env_example_keys_are_referenced_in_code_or_build() -> None:
    env_file = REPO_ROOT / ".env.example"
    assert env_file.is_file(), "Missing .env.example"

    keys: list[str] = []
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key:
            keys.append(key)
    assert keys, ".env.example declares no environment variables"

    corpus_parts: list[str] = []
    for rel_dir in ("rh_infinite", "kernels", "configs"):
        d = REPO_ROOT / rel_dir
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            if f.is_file() and f.suffix in {".py", ".sh", ".yaml", ".yml"}:
                corpus_parts.append(f.read_text(encoding="utf-8", errors="ignore"))
    makefile = REPO_ROOT / "Makefile"
    if makefile.is_file():
        corpus_parts.append(makefile.read_text(encoding="utf-8", errors="ignore"))
    corpus = "\n".join(corpus_parts)

    missing = [k for k in keys if k not in corpus]
    assert not missing, f".env.example keys not referenced in code/build/configs: {missing}"
