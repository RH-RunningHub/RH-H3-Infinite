"""Multimodal host grounding: HostPackage loader, asset resolver, VLM visual analyzer, and vocal calibrator."""

from .audio_calibrator import calibrate_vocal_profile, inspect_voice_ref_wav
from .loader import (
    ASSETS_INSTALL_HINT,
    HOST_ALIASES,
    check_host_assets,
    list_hosts,
    list_hosts_metadata,
    load_host_package,
    resolve_host_asset,
    verify_prefix_parity,
)
from .visual_analyzer import analyze_image_to_visual_anchor, scaffold_host_yaml

__all__ = [
    "ASSETS_INSTALL_HINT",
    "HOST_ALIASES",
    "analyze_image_to_visual_anchor",
    "calibrate_vocal_profile",
    "check_host_assets",
    "inspect_voice_ref_wav",
    "list_hosts",
    "list_hosts_metadata",
    "load_host_package",
    "resolve_host_asset",
    "scaffold_host_yaml",
    "verify_prefix_parity",
]
