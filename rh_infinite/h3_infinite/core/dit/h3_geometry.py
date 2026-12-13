"""Canonical canvas geometries for H3 generation and resident decoding (`h3_geometry.py`)."""

from __future__ import annotations

CANVASES = {
    480: {
        "16:9": (832, 480),
        "9:16": (480, 832),
        "4:3": (640, 480),
        "3:4": (480, 640),
        "1:1": (480, 480),
        "21:9": (1120, 480),
    },
    768: {
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "4:3": (1024, 768),
        "3:4": (768, 1024),
        "1:1": (768, 768),
        "21:9": (1792, 768),
    },
    1080: {
        "16:9": (1920, 1056),
        "9:16": (1056, 1920),
    },
}
RATIOS = CANVASES[480]
GEOMETRIES = {(h, w) for options in CANVASES.values() for w, h in options.values()}


def canvas(resolution, ratio: str) -> tuple[int, int]:
    try:
        res_int = int(str(resolution).removesuffix("p"))
    except (ValueError, TypeError):
        raise ValueError("Resolution must be 480p, 768p, or 1080p") from None
    if res_int not in CANVASES or ratio not in CANVASES[res_int]:
        raise ValueError(f"Unsupported canvas: {res_int}p {ratio}")
    return CANVASES[res_int][ratio]


def latent_geometry(video_shape) -> tuple[int, int]:
    if len(video_shape) != 5 or tuple(video_shape[:3]) != (1, 24, 37):
        raise ValueError(f"Expected 5s video latent (1,24,37,H/16,W/16), got {tuple(video_shape)}")
    key = (video_shape[3] * 16, video_shape[4] * 16)
    if key not in GEOMETRIES:
        raise ValueError(f"Unsupported decode canvas {key[1]}x{key[0]}")
    return key
