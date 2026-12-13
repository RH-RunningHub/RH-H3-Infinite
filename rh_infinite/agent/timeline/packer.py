"""Cross-window DP `RollingWindowPacker`: packs exactly 1 window AT AIR TIME from a continuous timeline."""

from __future__ import annotations

from dataclasses import dataclass

from ..schema.plan import Boundary, BroadcastState, CarryState, PackedWindow, TimelineUnit
from .acoustic import TimelineConfig


def _gap_cost(realised: float, target: float, kind: Boundary | None) -> float:
    if kind is None:
        return 0.0
    d = realised - target
    if kind.inside_sentence:
        over = max(0.0, d)
        c = 4.5 * over * over + 0.4 * (min(0.0, d) ** 2)
        if realised > 1.05:
            c += 3.5
        if kind == Boundary.MINOR and realised > 0.45:
            c += 2.5
        return c
    if kind == Boundary.TOPIC:
        return 0.55 * d * d
    return 0.9 * d * d


@dataclass
class _PhraseItem:
    unit_idx: int
    unit: TimelineUnit
    gap_before: float
    kind_before: Boundary | None
    why_before: str
    unit_end: int


class RollingWindowPacker:
    """DP cross-window packer with strict lip-sync & seam invariants.

    Hard invariants:
      - `<cutoff>` ONLY at real comma/clause boundaries (`>= PHRASE`) with `>= 15` chars (NEVER 6-char `<cutoff>` or mid-word chop!).
      - Non-cutoff windows softly cap at `cfg.safe_finish_chars` (20) so lips always finish cleanly before seam.
      - Never glues a brand-new turn right after a question (`Boundary.QUESTION`) or topic pivot.
    """

    STEP = 0.25

    def __init__(self, cfg: TimelineConfig) -> None:
        self.cfg = cfg

    def pack_first_window(
        self,
        units: list[TimelineUnit],
        carry: CarryState,
    ) -> tuple[PackedWindow, CarryState]:
        cfg = self.cfg
        W = cfg.window_s
        if not units:
            win = PackedWindow(
                audio_mode="silent_or_foley",
                say="",
                chars=0,
                pred_speech_s=0.0,
                lead_s=W,
                tail_s=0.0,
                resumes=False,
                continues=False,
                crosses_turns=False,
                broadcast_state=BroadcastState.VIBE_QUIET.value,
                mood="calm_warm",
                voice_tone_en="warm, relaxed, and conversational",
                visual_intent_en="relaxes with lips closed in a gentle warm smile, listening softly",
                lead_why="",
                tail_why="",
                thought="",
                topic="片刻微笑",
                consumed_units=0,
            )
            return win, CarryState(silence_s=carry.silence_s + W, target_gap_s=carry.target_gap_s, after=carry.after, prev_continued=False)

        ps: list[_PhraseItem] = []
        pend_gap = 0.0
        pend_kind: Boundary | None = None
        pend_why = ""
        first_quiet: TimelineUnit | None = None
        leading_quiet_count = 0

        for ui, u in enumerate(units):
            if u.kind == "quiet":
                if not ps and first_quiet is None:
                    first_quiet = u
                if not ps:
                    leading_quiet_count += 1
                pend_gap += u.dur
                if pend_kind is None or u.after > pend_kind:
                    pend_kind = u.after
                if u.quiet_why and not pend_why:
                    pend_why = u.quiet_why
                continue

            if ps and u.is_new_arc and (pend_kind is None or pend_kind < Boundary.TOPIC):
                pend_kind = Boundary.TOPIC
                pend_gap = max(pend_gap, cfg.pauses[Boundary.TOPIC].median)

            ps.append(_PhraseItem(ui, u, pend_gap, pend_kind, pend_why, ui + 1))
            pend_gap = u.gap
            pend_kind = u.after
            pend_why = ""

        if not ps:
            qu = first_quiet or units[0]
            rem_dur = max(0.0, qu.dur - W)
            win = PackedWindow(
                audio_mode="silent_or_foley",
                say="",
                chars=0,
                pred_speech_s=0.0,
                lead_s=W,
                tail_s=0.0,
                resumes=False,
                continues=False,
                crosses_turns=False,
                broadcast_state=qu.broadcast_state,
                mood=qu.mood,
                voice_tone_en=qu.voice_tone_en,
                visual_intent_en=qu.visual_intent_en or qu.quiet_why,
                lead_why=qu.quiet_why,
                tail_why="",
                thought=qu.thought,
                topic=qu.topic,
                anecdote_tag=qu.anecdote_tag,
                bundle=qu.bundle,
                llm_s=qu.llm_s,
                consumed_units=1,
            )
            return win, CarryState(silence_s=carry.silence_s + W, target_gap_s=max(carry.target_gap_s, rem_dur), after=qu.after, prev_continued=False)

        if carry.prev_continued:
            ps[0].gap_before = cfg.resume_gap_s
            ps[0].kind_before = Boundary.PHRASE
        else:
            if ps[0].kind_before is None:
                ps[0].kind_before = carry.after
            ps[0].gap_before += carry.target_gap_s
            if carry.after is not None and ps[0].unit.is_new_arc and (ps[0].kind_before is None or ps[0].kind_before < Boundary.TOPIC):
                ps[0].kind_before = Boundary.TOPIC
                ps[0].gap_before = max(ps[0].gap_before, cfg.pauses[Boundary.TOPIC].median)

        if (not carry.prev_continued) and first_quiet is not None and first_quiet.dur >= cfg.quiet_window_min_s:
            qu = first_quiet
            win = PackedWindow(
                audio_mode="silent_or_foley",
                say="",
                chars=0,
                pred_speech_s=0.0,
                lead_s=W,
                tail_s=0.0,
                resumes=False,
                continues=False,
                crosses_turns=False,
                broadcast_state=qu.broadcast_state,
                mood=qu.mood,
                voice_tone_en=qu.voice_tone_en,
                visual_intent_en=qu.visual_intent_en or qu.quiet_why,
                lead_why=qu.quiet_why,
                tail_why="",
                thought=qu.thought,
                topic=qu.topic,
                anecdote_tag=qu.anecdote_tag,
                bundle=qu.bundle,
                llm_s=qu.llm_s,
                consumed_units=1,
            )
            return win, CarryState(silence_s=carry.silence_s + W, target_gap_s=max(0.0, carry.target_gap_s + qu.dur - W), after=qu.after, prev_continued=False)

        tail_gap, tail_kind = pend_gap, pend_kind
        n_ps = len(ps)

        def _internal(i: int, j: int) -> tuple[float, float, int]:
            chars = sum(ps[k].unit.chars for k in range(i, j + 1))
            nat_pauses = 0.0
            pen = 0.0
            for k in range(i, j):
                nat = cfg.natural_internal_gap(ps[k].unit.after)
                nat_pauses += nat
                pen += _gap_cost(nat, ps[k + 1].gap_before, ps[k + 1].kind_before)
                if ps[k + 1].unit.turn_id != ps[k].unit.turn_id and (
                    ps[k].unit.after >= Boundary.QUESTION or ps[k + 1].unit.is_new_arc
                ):
                    # Exception: when resuming a short <cutoff> tail right into a live audience reply/gift,
                    # let the host finish her half-sentence and immediately react in the same 4.25s window
                    # instead of stalling for 2.5s of dead air!
                    if not (carry.prev_continued and i == 0 and ps[k + 1].unit.bundle is not None):
                        pen += 120.0
            return cfg.speech_s(chars) + nat_pauses, pen, chars

        def _can_carry(j: int, chars: int) -> bool:
            # HARD INVARIANT: NEVER allow `<cutoff>` on `Boundary.MINOR` (eliminates mid-word splits!).
            # Also require `>= 15` acoustic units (~2.6s+) so `<cutoff>` speech actually nears the 4.25s edge
            # instead of leaving 1.8s+ of empty tail that H3 fills with hallucinated syllables!
            if j + 1 >= n_ps or ps[j + 1].gap_before > 0.85:
                return False
            return ps[j].unit.after >= Boundary.PHRASE and ps[j].unit.after.inside_sentence and chars >= 15

        # True resting closed-lip onset ONLY when waking from an actual silent window (PRESENCE_IDLE / VIBE_QUIET,
        # silence_s >= 3.0s) or stream start — NEVER between consecutive speech windows of the SAME reply!
        prev_closed_lip = (not carry.prev_continued) and (carry.silence_s >= 3.00 or carry.after is None)
        memo: dict[tuple[int, int, bool], tuple[float, tuple[int, float, int, bool]]] = {}

        def _solve(i: int, sil_q: int, resumed: bool) -> tuple[float, tuple[int, float, int, bool]]:
            if i >= n_ps:
                return 0.0, (i, 0.0, 0, False)
            key = (i, sil_q, resumed)
            if key in memo:
                return memo[key]

            silence = sil_q * self.STEP
            g, kind = ps[i].gap_before, ps[i].kind_before
            is_closed_onset = (i == 0) and prev_closed_lip and (not resumed)
            base_onset = cfg.soft_onset_s if is_closed_onset else (cfg.resume_gap_s if resumed else cfg.speech_onset_s)
            char_cap = cfg.soft_onset_max_chars if is_closed_onset else cfg.max_window_chars

            best_cost = 1e18
            best_choice = (i + 1, base_onset, 0, False)

            for j in range(i, min(n_ps, i + 8)):
                s_act, inner_pen, chars = _internal(i, j)
                if chars > char_cap and j > i:
                    break
                can_c = _can_carry(j, chars)
                room = W - s_act - (0.0 if can_c else cfg.min_tail_s)
                if s_act + base_onset > W + 0.22 and j > i:
                    break

                pen = inner_pen
                if s_act < cfg.min_window_speech_s:
                    pen += 8.0
                min_nonfinal_chars = 15 if cfg.language == "en" else 10
                target_fill_s = 3.15 if cfg.language == "en" else 2.80
                if chars < min_nonfinal_chars and (j + 1 < n_ps):
                    pen += 8.0 + 1.6 * ((min_nonfinal_chars - chars) ** 2)
                elif s_act < target_fill_s and (j + 1 < n_ps):
                    # Strongly prefer full, natural flowing windows over choppy half-empty fragments!
                    pen += 1.8 * ((target_fill_s - s_act) ** 2)
                if chars > char_cap:
                    pen += 14.0

                last_quiet = 0 if resumed else (1 if g >= 2.8 else 0)
                for q_cnt in range(0, last_quiet + 1):
                    if resumed:
                        leads = [cfg.resume_gap_s]
                    else:
                        leads = [base_onset]
                        need_more = (g - (silence + q_cnt * W)) if kind is not None else 0.0
                        if kind is not None and need_more >= 0.70:
                            ld = max(cfg.min_cued_lead_s, base_onset)
                            ld_cap = min(room, 1.85)
                            while ld <= ld_cap + 1e-4:
                                leads.append(round(ld, 2))
                                ld += self.STEP

                    for lead in leads:
                        realised = cfg.resume_gap_s if resumed else (silence + q_cnt * W + lead)
                        base = pen + _gap_cost(realised, g, kind) + 0.55 * q_cnt
                        tiny_tail_opener = (j > i and ps[j].unit.sentence_id != ps[j - 1].unit.sentence_id and ps[j].unit.chars < 4)

                        # Option A: Clean cross-window `<cutoff>` at natural comma/clause boundary (>= 10 chars)
                        slack_cap = cfg.max_carry_slack_s
                        if can_c and (not tiny_tail_opener) and s_act <= (W - lead + 0.22) and (W - lead - s_act) <= slack_cap:
                            nxt_cost, _ = _solve(j + 1, 0, True)
                            # Reward full-density continuous flow; lightly prefer larger carry over tiny 10ch carry
                            carry_bonus = -0.85 if chars >= 15 else -0.10
                            c_carry = base + carry_bonus + nxt_cost
                            if c_carry < best_cost:
                                best_cost = c_carry
                                best_choice = (j + 1, lead, q_cnt, True)

                        # Option B: Clean in-window finish
                        # HARD LAW: NEVER stop mid-sentence on a comma/clause (fake period!) when the sentence continues!
                        is_minor_mid = ps[j].unit.after == Boundary.MINOR and (j + 1 < n_ps)
                        is_comma_mid = ps[j].unit.after.inside_sentence and (j + 1 < n_ps) and (ps[j + 1].unit.sentence_id == ps[j].unit.sentence_id)
                        if (not is_minor_mid) and ((not is_comma_mid) or (not can_c)) and ((s_act + lead <= W + 0.20) or (j == i)):
                            tail = max(0.0, W - s_act - lead)
                            mid_pen = 0.0
                            if chars > cfg.safe_finish_chars:
                                mid_pen += 2.5 * (chars - cfg.safe_finish_chars)
                            if is_comma_mid:
                                # Emergency fallback only if a single massive comma clause couldn't carry — still huge penalty!
                                mid_pen += 240.0 + 10.0 * (tail ** 2)
                            # Heavily penalize leaving >1.15s dead air inside the SAME spoken turn (prevents 3-window chop!)
                            if (j + 1 < n_ps) and ps[j + 1].unit.turn_id == ps[j].unit.turn_id and tail > 1.15:
                                mid_pen += 28.0 * ((tail - 1.0) ** 2)
                            if tiny_tail_opener:
                                mid_pen += 10.0
                            if j + 1 >= n_ps:
                                end_pen = 0.5 * _gap_cost(tail + cfg.speech_onset_s, tail_gap, tail_kind) if tail_gap < W else 0.0
                                c_fin = base + mid_pen + end_pen
                            else:
                                nxt_cost, _ = _solve(j + 1, int(round(tail / self.STEP)), False)
                                c_fin = base + mid_pen + nxt_cost
                            if c_fin < best_cost:
                                best_cost = c_fin
                                best_choice = (j + 1, lead, q_cnt, False)

            if best_cost >= 1e17:
                fb_j = i
                tot_c = ps[i].unit.chars
                while fb_j + 1 < n_ps and ps[fb_j].unit.after == Boundary.MINOR and (tot_c + ps[fb_j + 1].unit.chars) <= cfg.max_window_chars:
                    fb_j += 1
                    tot_c += ps[fb_j].unit.chars
                fb_carry = _can_carry(fb_j, tot_c)
                best_choice = (fb_j + 1, base_onset, 0, fb_carry)
                best_cost = 100.0 + _solve(fb_j + 1, 0, fb_carry)[0]
            memo[key] = (best_cost, best_choice)
            return best_cost, best_choice

        _, (end_j, lead_s, quiet_cnt, continues) = _solve(0, int(round(carry.silence_s / self.STEP)), carry.prev_continued)

        if quiet_cnt > 0 and not carry.prev_continued:
            u0 = ps[0].unit
            win = PackedWindow(
                audio_mode="silent_or_foley",
                say="",
                chars=0,
                pred_speech_s=0.0,
                lead_s=W,
                tail_s=0.0,
                resumes=False,
                continues=False,
                crosses_turns=False,
                broadcast_state=BroadcastState.VIBE_QUIET.value,
                mood=u0.mood,
                voice_tone_en=u0.voice_tone_en,
                visual_intent_en=ps[0].why_before or "relaxes with lips closed in a gentle warm smile, listening softly",
                lead_why=ps[0].why_before,
                tail_why="",
                thought=u0.thought,
                topic=u0.topic,
                consumed_units=leading_quiet_count,
            )
            return win, CarryState(silence_s=carry.silence_s + W, target_gap_s=ps[0].gap_before, after=ps[0].kind_before, prev_continued=False)

        chosen = ps[:end_j]
        sep = " " if cfg.language == "en" else ""
        raw_text = sep.join(p.unit.text.strip() for p in chosen).strip()
        # Only terminate a trailing comma at the VERY END of a finished utterance (never mid-sentence!)
        has_more_in_same_sentence = (
            end_j < n_ps and ps[end_j].unit.sentence_id == chosen[-1].unit.sentence_id
        )
        if (not continues) and (not has_more_in_same_sentence) and raw_text and raw_text[-1] in "，、；：,;:":
            raw_text = raw_text.rstrip("，、；：,;:") + ("." if cfg.language == "en" else "。")

        active_s, _, total_chars = _internal(0, end_j - 1)
        tail_s = 0.0 if continues else round(max(0.0, W - lead_s - active_s), 2)
        consumed_units = chosen[-1].unit_end
        turn_ids = {p.unit.turn_id for p in chosen}
        vis = next((p.unit.visual_intent_en for p in chosen if p.unit.visual_intent_en), "")
        bndl = next((p.unit.bundle for p in chosen if p.unit.bundle is not None), None)
        anec = next((p.unit.anecdote_tag for p in chosen if p.unit.anecdote_tag), "")
        llm_s = sum(p.unit.llm_s for p in chosen)
        dom = next((p.unit for p in reversed(chosen) if p.unit.is_turn_start), chosen[-1].unit)

        last_u = chosen[-1].unit
        new_carry = CarryState(
            silence_s=0.0 if continues else tail_s,
            target_gap_s=0.0 if continues else last_u.gap,
            after=last_u.after,
            prev_continued=continues,
        )
        win = PackedWindow(
            audio_mode="on_screen_speech",
            say=raw_text,
            chars=total_chars,
            pred_speech_s=round(active_s, 2),
            lead_s=round(lead_s, 2),
            tail_s=tail_s,
            resumes=carry.prev_continued,
            continues=continues,
            crosses_turns=len(turn_ids) > 1,
            broadcast_state=dom.broadcast_state,
            mood=dom.mood,
            expr_state=dom.expr_state,
            voice_tone_en=dom.voice_tone_en,
            visual_intent_en=vis,
            lead_why=ps[0].why_before,
            tail_why="",
            thought=dom.thought,
            topic=dom.topic,
            prev_closed_lip=prev_closed_lip,
            anecdote_tag=anec,
            bundle=bndl,
            llm_s=round(llm_s, 3),
            consumed_units=consumed_units,
        )
        return win, new_carry
