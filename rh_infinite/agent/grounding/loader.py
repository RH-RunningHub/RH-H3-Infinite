"""Compatibility Facade delegating cleanly to `HostRegistry` (`rh_infinite/agent/grounding/loader.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema.host import HostPackage
from .registry import (
    ASSETS_INSTALL_HINT,
    HOST_ALIASES,
    HOSTS_DIR,
    HostRegistry,
    HostValidationReport,
    get_default_registry,
)


def resolve_host_asset(rel_or_abs: str) -> Path:
    return get_default_registry().resolve_asset(rel_or_abs)


def check_host_assets(host: HostPackage) -> dict[str, Any]:
    return get_default_registry().check_assets(host)


def load_host_package(host_or_path: str | Path | HostPackage, *, strict: bool = False) -> HostPackage:
    return get_default_registry().load(host_or_path, strict=strict)


def list_hosts() -> list[str]:
    return get_default_registry().list_ids()


def list_hosts_metadata(*, include_invalid: bool = False) -> list[dict[str, Any]]:
    return get_default_registry().list_metadata(include_invalid=include_invalid)


def verify_prefix_parity(
    host: HostPackage,
    stored_meta: dict[str, Any],
    *,
    expected_geometry: tuple[int, int] | None = None,
) -> tuple[bool, str]:
    return get_default_registry().verify_prefix_parity(
        host, stored_meta, expected_geometry=expected_geometry
    )


__all__ = [
    "ASSETS_INSTALL_HINT",
    "HOSTS_DIR",
    "HOST_ALIASES",
    "HostRegistry",
    "HostValidationReport",
    "get_default_registry",
    "resolve_host_asset",
    "check_host_assets",
    "load_host_package",
    "list_hosts",
    "list_hosts_metadata",
    "verify_prefix_parity",
]
