"""Acoustic timing & Log-Normal pause model calibrated to a host's `VocalProfile` & `AffectState`."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from ..schema.events import PerceivedBundle
from ..schema.host import VocalProfile
from ..schema.plan import AffectState, Boundary, BroadcastState, TimelineUnit, UtteranceDraft
from .prosody import count_speech_chars, split_phrases


@dataclass(frozen=True)
class PauseDist:
    median: float
    sigma: float
    lo: float
    hi: float


@dataclass
class TimelineConfig:
    window_s: float = 4.25
    language: str = "zh"                 # "zh" | "en" (controls word-boundary splitting & spacing)
    speech_onset_s: float = 0.25
    soft_onset_s: float = 0.40           # Physical lip-opening ramp ONLY when waking from a true silent window!
    soft_onset_max_chars: int = 22       # 0.40 + 22*0.168 = 4.10s <= 4.25s (never strands 12+10 into 3 choppy windows!)
    speech_overhead_s: float = 0.06
    speech_s_per_char: float = 0.168     # Empirically calibrated to live H3 Mandarin rate (~5.95 chars/sec)
    safe_finish_chars: int = 22
    max_window_chars: int = 24           # Clean `<cutoff>` continuous flow fits 22-24 chars smoothly in 4.25s
    max_phrase_chars: int = 9
    min_window_speech_s: float = 0.80
    min_tail_s: float = 0.15
    resume_gap_s: float = 0.18           # True continuous mid-sentence flow across 4.25s boundary
    max_carry_slack_s: float = 1.25      # Allow natural comma `<cutoff>` without trapping 10-13 char clauses!
    min_cued_lead_s: float = 0.85        # Faithfully express natural ~0.9-1.8s human pauses
    quiet_window_min_s: float = 3.50
    pauses: dict[Boundary, PauseDist] = field(
        default_factory=lambda: {
            Boundary.MINOR: PauseDist(0.05, 0.25, 0.00, 0.16),
            Boundary.PHRASE: PauseDist(0.20, 0.30, 0.10, 0.42),
            Boundary.CLAUSE: PauseDist(0.32, 0.30, 0.16, 0.65),
            Boundary.SENTENCE: PauseDist(0.42, 0.32, 0.22, 0.90),
            Boundary.QUESTION: PauseDist(0.95, 0.32, 0.55, 1.75),
            Boundary.THOUGHT: PauseDist(0.75, 0.35, 0.40, 1.55),
            Boundary.TOPIC: PauseDist(1.15, 0.32, 0.70, 1.95),
        }
    )
    hesitate_p: float = 0.06
    hesitate_extra: tuple[float, float] = (0.35, 0.85)
    breath_every: int = 3
    breath_min: float = 0.30

    @classmethod
    def from_vocal(cls, vocal: VocalProfile, *, window_s: float = 4.25, language: str = "zh") -> TimelineConfig:
        # Respect host vocal calibration while scaling cleanly to shorter H3 horizons (e.g. T=27 / 2.83s, T=22 / 2.125s)!
        w = max(1.4, float(window_s))
        s_per_ch = min(vocal.speech_s_per_char, 0.168)
        overhead = min(vocal.speech_overhead_s, 0.07)
        if abs(w - 4.25) < 0.05:
            return cls(
                window_s=4.25,
                language=language,
                speech_overhead_s=overhead,
                speech_s_per_char=s_per_ch,
                safe_finish_chars=max(vocal.safe_max_chars_finish, 22),
                max_window_chars=max(vocal.safe_max_chars_cutoff, 24),
                soft_onset_max_chars=max(vocal.safe_max_chars_finish, 22),
            )
        soft_max = max(8, int((w - 0.40 - overhead) / s_per_ch))
        safe_max = max(8, int((w - 0.25 - overhead) / s_per_ch))
        cut_max = max(safe_max + 1, int((w - 0.16 - overhead) / s_per_ch))
        return cls(
            window_s=w,
            language=language,
            speech_overhead_s=overhead,
            speech_s_per_char=s_per_ch,
            safe_finish_chars=safe_max,
            max_window_chars=cut_max,
            soft_onset_max_chars=soft_max,
            max_carry_slack_s=round(w * 0.30, 2),
            quiet_window_min_s=round(w * 0.82, 2),
        )

    def speech_s(self, chars: int) -> float:
        return 0.0 if chars <= 0 else (self.speech_overhead_s + chars * self.speech_s_per_char)

    def natural_internal_gap(self, after: Boundary) -> float:
        if after == Boundary.MINOR:
            return 0.0
        if after == Boundary.PHRASE:
            return 0.12
        if after == Boundary.CLAUSE:
            return 0.20
        if after == Boundary.SENTENCE:
            return 0.30
        return 0.42


def sample_human_pause(
    boundary: Boundary,
    cfg: TimelineConfig,
    rng: random.Random,
    *,
    rhythm: str = "flow",
    pause_scale: float = 1.0,
) -> float:
    d = cfg.pauses[boundary]
    med, lo, hi = d.median, d.lo, d.hi
    if boundary == Boundary.THOUGHT:
        if rhythm == "expectant":
            med, lo, hi = 1.25, 0.85, 1.85
        elif rhythm == "beat":
            med, lo, hi = 0.72, 0.42, 1.15
        else:
            med, lo, hi = 0.36, 0.20, 0.65
    val = rng.lognormvariate(math.log(max(1e-3, med * pause_scale)), d.sigma)
    val = max(lo, min(hi, val))
    if boundary >= Boundary.SENTENCE and rng.random() < cfg.hesitate_p:
        val += rng.uniform(*cfg.hesitate_extra)
    return round(val, 2)


def build_turn_units(
    draft: UtteranceDraft,
    *,
    turn_id: int,
    start_sentence_id: int,
    epoch: int,
    broadcast_state: BroadcastState,
    affect: AffectState,
    cfg: TimelineConfig,
    rng: random.Random,
    is_new_arc: bool,
    bundle: PerceivedBundle | None = None,
) -> tuple[list[TimelineUnit], int]:
    """Convert one realized `UtteranceDraft` into continuous window-agnostic `TimelineUnit`s."""
    raw_say = draft.speech.strip()
    units: list[TimelineUnit] = []
    sid = start_sentence_id
    p_scale = affect.pause_scale()
    v_tone = affect.voice_tone_en()

    if not raw_say:
        q_dur = round(rng.uniform(3.8, 4.35), 2)
        q_expr = draft.visual_intent_en or "relaxes with lips closed in a gentle warm smile, listening softly"
        units.append(
            TimelineUnit(
                kind="quiet",
                turn_id=turn_id,
                sentence_id=sid,
                epoch=epoch,
                dur=q_dur,
                after=Boundary.TOPIC,
                gap=0.0,
                is_turn_start=True,
                is_new_arc=is_new_arc,
                broadcast_state=broadcast_state.value,
                mood=draft.mood,
                expr_state=draft.expr_state,
                voice_tone_en=v_tone,
                visual_intent_en=q_expr,
                thought=draft.thought,
                topic=draft.topic,
                anecdote_tag=draft.anecdote_tag,
                bundle=bundle,
                llm_s=draft.llm_s,
                quiet_why=q_expr,
            )
        )
        return units, sid + 1

    phrases = split_phrases(raw_say, cfg.max_phrase_chars, language=cfg.language)
    since_breath = 0
    for idx, (ptxt, bnd) in enumerate(phrases):
        ch = count_speech_chars(ptxt, language=cfg.language)
        is_last = idx == len(phrases) - 1
        eff_bnd = bnd
        if not is_last and bnd == Boundary.QUESTION:
            # Short rhetorical echo question ("阿杰问晒不晒？") flows right into the answer instead of stranding alone!
            eff_bnd = Boundary.CLAUSE if (idx == 0 and ch <= 9) else Boundary.SENTENCE
        elif is_last:
            if bnd == Boundary.QUESTION:
                eff_bnd = Boundary.QUESTION
            elif draft.rhythm in ("beat", "expectant"):
                eff_bnd = Boundary.THOUGHT
            elif bnd.inside_sentence:
                eff_bnd = Boundary.SENTENCE if draft.rhythm != "flow" else Boundary.PHRASE

        gap = sample_human_pause(eff_bnd, cfg, rng, rhythm=draft.rhythm, pause_scale=p_scale)
        since_breath += 1
        if eff_bnd > Boundary.MINOR and since_breath >= cfg.breath_every and gap < cfg.breath_min:
            gap = cfg.breath_min
        if gap >= cfg.breath_min:
            since_breath = 0

        units.append(
            TimelineUnit(
                kind="speak",
                turn_id=turn_id,
                sentence_id=sid,
                epoch=epoch,
                text=ptxt,
                chars=ch,
                dur=round(cfg.speech_s(ch), 3),
                after=eff_bnd,
                gap=gap,
                is_turn_start=(idx == 0),
                is_new_arc=(is_new_arc and idx == 0),
                broadcast_state=broadcast_state.value,
                mood=draft.mood,
                expr_state=draft.expr_state,
                voice_tone_en=v_tone,
                visual_intent_en=draft.visual_intent_en if idx == 0 else "",
                thought=draft.thought,
                topic=draft.topic,
                anecdote_tag=draft.anecdote_tag if idx == 0 else "",
                bundle=bundle if idx == 0 else None,
                llm_s=draft.llm_s if idx == 0 else 0.0,
            )
        )
        if bnd >= Boundary.SENTENCE:
            sid += 1

    if draft.rhythm == "quiet" and units and units[-1].after >= Boundary.SENTENCE:
        units.append(
            TimelineUnit(
                kind="quiet",
                turn_id=turn_id,
                sentence_id=sid,
                epoch=epoch,
                dur=round(rng.uniform(3.8, 4.3), 2),
                after=Boundary.TOPIC,
                gap=0.0,
                is_turn_start=False,
                is_new_arc=False,
                broadcast_state=BroadcastState.VIBE_QUIET.value,
                mood=draft.mood,
                voice_tone_en=v_tone,
                visual_intent_en="relaxes with lips closed in an easy warm smile, listening softly",
                thought=draft.thought,
                topic=draft.topic,
                quiet_why="relaxes with lips closed in an easy warm smile, listening softly",
            )
        )
        sid += 1
    elif phrases and not phrases[-1][1] >= Boundary.SENTENCE:
        sid += 1
    return units, sid
