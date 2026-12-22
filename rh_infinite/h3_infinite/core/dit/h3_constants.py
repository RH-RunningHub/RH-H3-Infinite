"""Dependency-free MiniMax-H3 schedule & seam constants (breaks `live_engine_helpers <-> omni_ref` cycle)."""

from __future__ import annotations

DECODE_CUT: int = 17

# Verified H2 dual-sigma seam continuity ramps (zero jump-cut + zero waffle eigenmode)
SEAM_GRAD_BASE: tuple[float, ...] = (0.50, 0.45, 0.38, 0.30, 0.24, 0.14, 0.06)
SEAM_H2_ACTUAL: tuple[float, ...] = (0.50, 0.45, 0.38, 0.30, 0.26, 0.16, 0.09)
SEAM_H2_DECLARED: tuple[float, ...] = (0.50, 0.45, 0.38, 0.34, 0.32, 0.20, 0.11)
HIST_STAB_RAMP: tuple[float, ...] = (1.00, 1.00, 0.88, 0.72, 0.55, 0.35, 0.20)

KNOTS_4STEP: tuple[int, ...] = (1000, 500, 150, 50, 0)
KNOTS_6STEP: tuple[int, ...] = (1000, 750, 500, 250, 100, 40, 0)
KNOTS_8STEP: tuple[int, ...] = (1000, 850, 700, 500, 350, 200, 100, 40, 0)
