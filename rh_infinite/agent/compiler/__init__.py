"""Pure H3 Ref2VA visual compiler: dual-track UI-purity firewall + cross-window posture tracker."""

from .choreographer import genderize_en
from .firewall import sanitize_spoken_zh, sanitize_visual_intent
from .h3_compiler import H3PromptCompiler
from .posture import VisualPostureTracker

__all__ = [
    "H3PromptCompiler",
    "VisualPostureTracker",
    "genderize_en",
    "sanitize_spoken_zh",
    "sanitize_visual_intent",
]
