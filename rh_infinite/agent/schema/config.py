"""Single Typed Controllable Hyperparameter Tree (`rh_infinite/agent/schema/config.py`).

Consolidates ALL runtime, LLM, window-rhythm, KV-compaction, arbiter-scoring, and scheduling
hyperparameters into one inspectable, validated, hot-patchable dataclass hierarchy.
Zero hidden magic numbers scattered across cognition / runtime / arbiter modules.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any


def _parse_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        lo = val.strip().lower()
        if lo in ("1", "true", "yes", "on"):
            return True
        if lo in ("0", "false", "no", "off"):
            return False
    return default


@dataclass(frozen=True)
class LLMHyperparams:
    """LLM gateway connectivity, thinking profile, and per-task sampling controls."""

    thinking_mode: str = "off"          # "off" | "on" | "auto"
    timeout_s: float = 8.5
    idle_arc_timeout_s: float = 7.0
    max_retries: int = 2
    pool_size: int = 6

    temp_onset: float = 0.78
    temp_continue: float = 0.80
    temp_idle_talk: float = 0.86
    temp_idle_arc: float = 0.84

    max_tokens_onset: int = 1280
    max_tokens_continue: int = 420
    max_tokens_idle_talk: int = 960
    max_tokens_idle_arc: int = 420


@dataclass(frozen=True)
class RhythmHyperparams:
    """Window-native speech budget & conversational depth controls (auto-scales to any `window_s`)."""

    # Fraction of active speech window filled per beat (calibrated for zero H3 tail clipping & zero dead-air babble!)
    onset_fill_ratio: float = 0.85
    cont_fill_ratio: float = 0.87
    min_chars_zh: int = 10
    max_chars_zh_cap: int = 26
    min_words_en: int = 7
    max_words_en_cap: int = 24

    max_windows_quick: int = 2
    max_windows_casual: int = 4
    max_windows_deep: int = 6
    max_windows_gift_small: int = 2
    max_windows_gift_high: int = 3

    # Suppress repetitive full-name callouts when the same viewer speaks again within this window
    same_user_no_name_s: float = 45.0


@dataclass(frozen=True)
class MemoryHyperparams:
    """Block-epoch KV history compaction & transactional memory controls."""

    # Block compaction preserves SGLang RadixAttention prefix cache (~88% hit rate vs 0% sliding window!)
    history_max_msgs: int = 20          # 10 user/assistant pairs before compacting
    history_compact_drop: int = 8       # Drop oldest 4 pairs at once -> stays aligned for next 4 turns
    enable_viewer_ctx: bool = True      # Inject compact 1-line `[ViewerCtx]` for returning fans/gifters
    anti_repeat_window: int = 60        # Recent host utterances scanned for repetition
    max_committed_lines: int = 240
    max_episodes: int = 120


@dataclass(frozen=True)
class ScoringHyperparams:
    """Spotlight danmaku ranking weights & anti-spam coalescing thresholds."""

    base_score: float = 30.0
    action_bonus: float = 26.0
    question_bonus: float = 24.0
    emotion_bonus: float = 18.0
    tease_bonus: float = 12.0
    continuity_bonus: float = 16.0
    info_density_cap: float = 12.0
    age_decay_per_s: float = 1.2
    user_cd_penalty: float = 35.0
    user_cd_solo_penalty: float = 6.0
    dup_penalty: float = 45.0
    same_user_merge_s: float = 4.0
    answered_dedup_s: float = 25.0
    vibe_min_count: int = 3
    joins_pool_max: int = 24


@dataclass(frozen=True)
class RuntimeHyperparams:
    """Orchestrator scheduling, prefetch, feedback adaptation, and trace rotation."""

    max_event_age_s: float = 90.0
    audience_wait_budget_s: float = 4.0
    presence_prefetch_depth: int = 2
    presence_arc_beats: int = 3
    presence_fail_backoff_s: float = 4.0
    adaptive_speech_pace: bool = True
    trace_max_mb: int = 50
    seed: int = 20261219


@dataclass(frozen=True)
class AgentHyperparams:
    """Root controllable hyperparameter bundle for `LiveAgentRuntime`."""

    llm: LLMHyperparams = field(default_factory=LLMHyperparams)
    rhythm: RhythmHyperparams = field(default_factory=RhythmHyperparams)
    memory: MemoryHyperparams = field(default_factory=MemoryHyperparams)
    scoring: ScoringHyperparams = field(default_factory=ScoringHyperparams)
    runtime: RuntimeHyperparams = field(default_factory=RuntimeHyperparams)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.llm.thinking_mode not in ("off", "on", "auto"):
            raise ValueError(f"Invalid llm.thinking_mode: {self.llm.thinking_mode!r}")
        if self.llm.timeout_s <= 0.5:
            raise ValueError(f"llm.timeout_s must be > 0.5, got {self.llm.timeout_s}")
        if self.llm.pool_size < 1:
            raise ValueError("llm.pool_size must be >= 1")
        for attr in ("temp_onset", "temp_continue", "temp_idle_talk", "temp_idle_arc"):
            val = float(getattr(self.llm, attr))
            if not (0.0 <= val <= 2.0):
                raise ValueError(f"llm.{attr} must be in [0.0, 2.0], got {val}")
        for attr in ("max_tokens_onset", "max_tokens_continue", "max_tokens_idle_talk", "max_tokens_idle_arc"):
            val = int(getattr(self.llm, attr))
            if val < 16 or val > 4096:
                raise ValueError(f"llm.{attr} must be in [16, 4096], got {val}")
        if self.memory.history_max_msgs < 4 or self.memory.history_max_msgs % 2 != 0:
            raise ValueError("memory.history_max_msgs must be an even int >= 4")
        if self.memory.history_compact_drop < 2 or self.memory.history_compact_drop % 2 != 0:
            raise ValueError("memory.history_compact_drop must be an even int >= 2")
        if self.memory.history_compact_drop >= self.memory.history_max_msgs:
            raise ValueError("memory.history_compact_drop must be < history_max_msgs")
        if not (0.4 <= self.rhythm.onset_fill_ratio <= 1.05):
            raise ValueError("rhythm.onset_fill_ratio must be in [0.4, 1.05]")
        if self.runtime.presence_arc_beats < 1 or self.runtime.presence_arc_beats > 5:
            raise ValueError("runtime.presence_arc_beats must be in [1, 5]")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "AgentHyperparams":
        if not raw:
            obj = cls()
            obj.validate()
            return obj
        if not isinstance(raw, dict):
            raise ValueError("AgentHyperparams payload must be a dict")

        def _build(dc_cls: type, data: Any) -> Any:
            if not isinstance(data, dict):
                return dc_cls()
            base = asdict(dc_cls())
            unknown = set(data.keys()) - set(base.keys())
            if unknown:
                raise ValueError(f"Unknown keys in {dc_cls.__name__}: {sorted(unknown)}")
            kwargs: dict[str, Any] = {}
            for k, dv in base.items():
                if k not in data or data[k] is None:
                    kwargs[k] = dv
                elif isinstance(dv, bool):
                    kwargs[k] = _parse_bool(data[k], dv)
                elif isinstance(dv, int):
                    kwargs[k] = int(data[k])
                elif isinstance(dv, float):
                    kwargs[k] = float(data[k])
                else:
                    kwargs[k] = str(data[k]).strip()
            return dc_cls(**kwargs)

        allowed_sections = {"llm", "rhythm", "memory", "scoring", "runtime"}
        unknown_top = set(raw.keys()) - allowed_sections
        if unknown_top:
            raise ValueError(f"Unknown AgentHyperparams sections: {sorted(unknown_top)}")

        obj = cls(
            llm=_build(LLMHyperparams, raw.get("llm")),
            rhythm=_build(RhythmHyperparams, raw.get("rhythm")),
            memory=_build(MemoryHyperparams, raw.get("memory")),
            scoring=_build(ScoringHyperparams, raw.get("scoring")),
            runtime=_build(RuntimeHyperparams, raw.get("runtime")),
        )
        obj.validate()
        return obj

    def merge_patch(self, patch: dict[str, Any] | None) -> "AgentHyperparams":
        if not patch:
            return self
        base = copy.deepcopy(self.to_dict())
        for sec, val in patch.items():
            if sec not in base:
                raise ValueError(f"Unknown AgentHyperparams section: {sec!r}")
            if isinstance(val, dict) and isinstance(base[sec], dict):
                base[sec].update(val)
            else:
                base[sec] = val
        return AgentHyperparams.from_dict(base)
