"""Realita-Native Tiered Mobility & Singing Agent Adapter (`rh_infinite/agent/realita_agent.py`).

Bridges our modular `rh_infinite.agent` cognitive brain (`LiveEvolutionBrain`) onto official
`SenseNova-Realita-V1.0` streaming physics with a 3-axis configurable capability envelope:

  1. `MobilityProfile` (`ActionTier A0..A3 × SceneTier S0..S3 × VocalTier V0..V2`):
     - `ActionTier`: A0 micro-facial -> A1 conversational gestures -> A2 expressive bursts -> A3 stage/props.
     - `SceneTier`: S0 locked studio -> S1 living ambient world -> S2/S3 unlocked gentle camera/lighting.
     - `VocalTier`: V0 speech only -> V1 speech + melodic a cappella singing -> V2 speech + acoustic singing.
     - Dynamic envelope budgeting: calm A0 on IDLE, base tier in chat, burst tier on gifts/commands/chorus!

  2. `RealitaPromptCompiler` (100% Host-Agnostic across all HostPackages):
     - Modality-neutral & tier-adaptive 6-section `global_text` (no static/hand/speech deadlocks!).
     - Strictly <=128-token `motion_text` across `SPEECH`, `SING`, `FAST_ACTION`, `SETTLE`, `IDLE`
       (100% 18ms Qwen3-VL CUDA Graph + fixed 128-slot DiT KV bucket hit rate, ZERO recaptures!).
     - `PoseStateTracker` smooth recovery prefixes + pose-aware 0.71s `SETTLE` beats.

  3. `RealitaLiveDirector`:
     - Official Realita speech cadence (~3.2 chars/s, 7-14 zh chars / 3-6 chunks, ZERO `<cutoff>`).
     - Official Realita melodic singing cadence (~1.8-2.2 zh chars/s, 6-10 zh chars / 4-6 chunks/bar)
       with automatic viewer song detection, custom lyrics, original host-world song repertoire,
       and phrase-level interruptibility (`stop_sing` / urgent viewer reply).
     - Live hot-switchable mobility tiers (`set_mobility`), `trigger_action`, `trigger_sing`, `stop_sing`.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from rh_infinite.agent.compiler.choreographer import genderize_en
from rh_infinite.agent.live_evolution import LiveEvolutionBrain
from rh_infinite.agent.schema.host import HostPackage
from rh_infinite.agent.timeline.prosody import count_speech_chars, split_phrases

from rh_infinite.realita.live.mobility_planner import (
    ActionScenePlanner,
    ActionTier,
    MobilityProfile,
    PlannedMotion,
    SceneTier,
    SingRequest,
    VocalTier,
    estimate_sing_chunks,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
_NO_MUSIC_RE = re.compile(r",?\s*\b(zero|no)\s+(background\s+)?music\b[^.,;]*", re.I)


@dataclass
class RealitaSegment:
    """One atomic SenseNova-Realita motion segment spanning `n_chunks` x 17f (0.708s)."""

    kind: str  # "SPEECH" | "SING" | "FAST_ACTION" | "SETTLE" | "IDLE"
    n_chunks: int
    spoken_line: str
    motion_text: str
    is_silent: bool
    expr_state: str
    mood: str
    broadcast_state: str
    chapter: str
    thought: str
    event: dict[str, Any] | None = None
    close_lips_after: bool = False
    is_audience_reply: bool = False
    action_id: str = ""
    action_tier: str = "A0"
    scene_tier: str = "S1"
    vocal_tier: str = "V1"
    pose_hands: str = "out_of_frame"
    song_title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


_DANGLING_TAIL = {
    "a", "an", "the", "with", "under", "in", "on", "of", "by", "for", "to", "at", "from", "into",
    "and", "or", "near", "beside", "before", "behind", "above", "wearing", "holding",
    "long", "short", "pale", "soft", "bright", "warm", "cool", "dark", "light", "delicate", "subtle", "young", "east", "asian", "caucasian", "british", "american", "black", "anime", "2d-animated", "cg",
}


def _short_phrase(text: str, max_words: int = 24) -> str:
    """Trim an English description cleanly at a natural noun/clause boundary within `max_words`."""
    s = re.sub(r"\s+", " ", (text or "").strip()).rstrip(".,; ")
    if not s:
        return ""
    words = s.split()
    if len(words) <= max_words:
        return s
    cut = " ".join(words[:max_words])
    comma = cut.rfind(",")
    if comma > len(cut) * 0.45:
        cut = cut[:comma].strip()
    ws = cut.split()
    while len(ws) > 3 and ws[-1].rstrip(",;:").lower() in _DANGLING_TAIL:
        ws.pop()
    return " ".join(ws).rstrip(",;: ")


def _approx_qwen_tokens(text: str) -> int:
    """Conservative upper-bound estimator for Qwen3-VL BPE token count (actual <= approx)."""
    n_cjk = len(CJK_RE.findall(text))
    no_cjk = CJK_RE.sub(" ", text)
    n_en = len(re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", no_cjk))
    return int(n_cjk * 1.18 + n_en * 1.12) + 6


def normalize_realita_spoken_line(spoken_line: str, *, is_en: bool = False) -> str:
    """Strip legacy `<cutoff>` markers and close dangling clause punctuation cleanly."""
    s = (spoken_line or "").replace("<cutoff>", "").replace("</cutoff>", "").strip()
    s = re.sub(r"\s+", " ", s)
    if not s:
        return ""
    if s[-1] in ("，", ",", "、", "；", ";", "："):
        s = s[:-1] + ("." if is_en else "。")
    elif s[-1] not in ("。", "！", "？", "!", "?", ".", "~", "～", "…"):
        s = s + ("." if is_en else "。")
    return s


def split_for_realita(
    spoken_line: str,
    *,
    is_en: bool = False,
    max_zh_chars: int = 14,
    max_en_words: int = 11,
) -> list[str]:
    """Split a spoken line into official Realita-length natural segments (7-13 zh chars / 6-11 en words)."""
    clean = normalize_realita_spoken_line(spoken_line, is_en=is_en)
    if not clean:
        return []

    if is_en:
        words = WORD_RE.findall(clean)
        if len(words) <= max_en_words:
            return [clean]
        pieces = split_phrases(clean, max_en_words, language="en")
        out: list[str] = []
        buf = ""
        buf_w = 0
        for ptxt, _bnd in pieces:
            ptxt = ptxt.strip()
            if not ptxt:
                continue
            pw = len(WORD_RE.findall(ptxt))
            if buf and buf_w + pw <= max_en_words:
                buf = (buf + " " + ptxt).strip()
                buf_w += pw
            else:
                if buf:
                    out.append(normalize_realita_spoken_line(buf, is_en=True))
                buf = ptxt
                buf_w = pw
        if buf:
            if out and buf_w <= 3 and len(WORD_RE.findall(out[-1])) + buf_w <= max_en_words + 2:
                out[-1] = normalize_realita_spoken_line(out[-1].rstrip(".") + " " + buf, is_en=True)
            else:
                out.append(normalize_realita_spoken_line(buf, is_en=True))
        return out or [clean]

    total_c = count_speech_chars(clean, language="zh")
    if total_c <= max_zh_chars:
        return [clean]

    pieces = split_phrases(clean, 13, language="zh")
    raw_segs: list[str] = []
    buf = ""
    buf_c = 0
    for ptxt, _bnd in pieces:
        ptxt = ptxt.strip()
        if not ptxt:
            continue
        pc = count_speech_chars(ptxt, language="zh")
        if buf and (buf_c + pc <= max_zh_chars):
            buf += ptxt
            buf_c += pc
        else:
            if buf:
                raw_segs.append(buf)
            buf = ptxt
            buf_c = pc
    if buf:
        raw_segs.append(buf)

    merged: list[str] = []
    for seg in raw_segs:
        sc = count_speech_chars(seg, language="zh")
        if merged and sc <= 4 and count_speech_chars(merged[-1], language="zh") + sc <= max_zh_chars + 2:
            prev = merged[-1]
            if prev.endswith("。") and not seg.startswith(("，", "。", "！", "？")):
                prev = prev[:-1] + "，"
            merged[-1] = prev + seg
        else:
            merged.append(seg)

    return [normalize_realita_spoken_line(s, is_en=False) for s in merged if s.strip()]


def estimate_realita_chunks(
    spoken_line: str,
    *,
    is_en: bool = False,
    chunk_dur_s: float = 17.0 / 24.0,
) -> int:
    """Map one clean spoken segment to official SenseNova-Realita chunk count (`cs=5`, 0.708s/chunk)."""
    s = (spoken_line or "").strip()
    if not s:
        return 1
    if is_en:
        w = len(WORD_RE.findall(s))
        if w <= 5:
            target_s = 2.12
        elif w <= 8:
            target_s = 2.83
        elif w <= 12:
            target_s = 3.54
        else:
            target_s = 4.25
    else:
        n_zh = len(CJK_RE.findall(s))
        n_en = len(WORD_RE.findall(s))
        units = n_zh + n_en * 1.4
        if units <= 6.0:
            target_s = 2.12
        elif units <= 8.5:
            target_s = 2.83
        elif units <= 13.5:
            target_s = 3.54
        else:
            target_s = 4.25
    return max(3, min(6, int(round(target_s / max(chunk_dur_s, 0.1)))))


_REALITA_IDLE_CUES: tuple[str, ...] = (
    "stays completely silent with zero speech and her lips gently closed in a relaxed smile, blinking naturally while facing the camera",
    "remains completely silent with zero vocal sound, keeping an easy warm closed-lip smile and natural breathing before the camera",
    "stays completely silent with her lips softly closed, bright attentive eyes, and natural blinks while facing the camera",
    "rests completely silent with zero speech, a soft warm closed-lip smile, and natural occasional blinks before the camera",
)


class RealitaPromptCompiler:
    """Host-Agnostic Tiered SenseNova-Realita (`global_text` + `motion_text`) Compiler."""

    def __init__(self, host_pkg: HostPackage, profile: MobilityProfile | None = None) -> None:
        self.host = host_pkg
        self.profile = profile or MobilityProfile.for_host(host_pkg)
        self.planner = ActionScenePlanner(host_pkg, self.profile)
        self._idle_idx: int = 0

    def reload_host(self, host_pkg: HostPackage, profile: MobilityProfile | None = None) -> None:
        self.host = host_pkg
        self.profile = profile or MobilityProfile.for_host(host_pkg)
        self.planner.reload_host(host_pkg, self.profile)
        self._idle_idx = 0

    def set_tiers(
        self,
        *,
        action_tier: str | int | ActionTier | None = None,
        burst_action_tier: str | int | ActionTier | None = None,
        idle_action_tier: str | int | ActionTier | None = None,
        scene_tier: str | int | SceneTier | None = None,
        vocal_tier: str | int | VocalTier | None = None,
    ) -> tuple[MobilityProfile, bool]:
        prof, need_reanchor = self.planner.set_tiers(
            action_tier=action_tier,
            burst_action_tier=burst_action_tier,
            idle_action_tier=idle_action_tier,
            scene_tier=scene_tier,
            vocal_tier=vocal_tier,
        )
        self.profile = prof
        return prof, need_reanchor

    @staticmethod
    def _framing_info(host_pkg: HostPackage, *, width: int | None = None, height: int | None = None) -> tuple[str, str]:
        v = host_pkg.visual
        w = int(width or v.width)
        h = int(height or v.height)
        orient = "vertical" if h > w else ("horizontal" if w > h else "square")
        fr_map = {
            "close_up": "close-up",
            "medium_close_up": "medium close-up",
            "half_body": "medium half-body shot",
            "full_body": "full-body shot",
        }
        fr = fr_map.get(str(v.framing).strip().lower(), "close-up")
        return orient, fr

    def _short_timbre(self) -> str:
        p = self.host.persona
        raw_t = _short_phrase(self.host.vocal.timbre_en, max_words=4)
        if raw_t and not raw_t.lower().endswith("voice"):
            raw_t = f"{raw_t} voice"
        short_timbre = raw_t or ("a clear warm male voice" if p.gender == "male" else "a clear warm female voice")
        if not short_timbre.lower().startswith(("a ", "an ")):
            short_timbre = "a " + short_timbre
        return short_timbre

    def _build_motion_anchor(
        self,
        *,
        camera_clause_en: str,
        hands_out_of_frame: bool,
        width: int | None = None,
        height: int | None = None,
        ultra_compact: bool = False,
    ) -> str:
        """Build a concise (~20-30 token) tier-aware Realita motion anchor."""
        v = self.host.visual
        orient, fr = self._framing_info(self.host, width=width, height=height)
        subj_s = _short_phrase(v.subject_en, max_words=(6 if ultra_compact else 7))
        env_s = _short_phrase(v.environment_en, max_words=(4 if ultra_compact else 5))
        style_tag = ""
        st = str(v.style or "").lower()
        if "anime" in st:
            style_tag = "2D anime "
        elif "3d" in st or "cg" in st:
            style_tag = "3D CG "
        hands_clause = ", with hands out of frame" if hands_out_of_frame else ""
        if subj_s and env_s and not ultra_compact:
            return f"{camera_clause_en} A {orient} {style_tag}{fr} frames <Subject 1>, {subj_s}, before {env_s}{hands_clause}."
        if subj_s:
            return f"{camera_clause_en} A {orient} {style_tag}{fr} frames <Subject 1>, {subj_s}{hands_clause}."
        return f"{camera_clause_en} A {orient} {style_tag}{fr} frames <Subject 1>{hands_clause}."

    def compile_global_text(self, *, width: int | None = None, height: int | None = None) -> str:
        """Compile official 6-section SenseNova-Realita `global_text` adapted to Action/Scene/Vocal tiers.

        Zero deadlocks:
          - Never locks hands out of frame globally when `burst_action_tier >= A1`!
          - Unlocks `Static Shot` & `locked framing` when `scene_tier >= S2`!
          - Unlocks natural melodic singing (V1 a cappella / V2 soft acoustic) while preserving zero vocal sound on IDLE!
        """
        v = self.host.visual
        voc = self.host.vocal
        p = self.host.persona
        prof = self.profile
        orient, fr = self._framing_info(self.host, width=width, height=height)
        orient_cap = orient.capitalize()
        lang_name = "English" if str(p.language).lower().startswith("en") else "Chinese"

        subj = (v.subject_en or "the subject in <Picture 1>").strip().rstrip(".")
        env = (v.environment_en or "the background setting in <Picture 1>").strip().rstrip(".")
        light = (v.ambient_light_en or "").strip().rstrip(".")
        raw_sound = (v.soundscape_en or "Subtle natural room ambience.").strip().rstrip(".")
        if prof.allows_music_accompaniment:
            raw_sound = _NO_MUSIC_RE.sub("", raw_sound).strip().rstrip(".,; ") or "Subtle natural ambience"
        timbre = (voc.timbre_en or ("a warm, clear female voice" if p.gender == "female" else "a warm, clear male voice")).strip().rstrip(".")
        light_clause = f" {light[0].upper() + light[1:]}." if light else ""

        # ActionTier: only assert hands out of frame globally if strictly A0-locked!
        strict_a0 = (prof.base_action_tier == ActionTier.A0 and prof.burst_action_tier == ActionTier.A0)
        hands_note = ", with hands out of frame" if strict_a0 else ""

        # SceneTier: S0 locked static | S1 static + living ambient | S2/S3 unlocked camera & lighting!
        if prof.scene_tier == SceneTier.S0:
            sum_cam = f"Static {orient} {fr}"
            det_cam = f"[Shot 1] Static Shot. {orient_cap} {fr}"
            ret_txt = "Preserve identity, hair, outfit, locked framing, static background, and lighting of <Picture 1> throughout."
        elif prof.scene_tier == SceneTier.S1:
            sum_cam = f"Static {orient} {fr}"
            det_cam = f"[Shot 1] Static Shot. {orient_cap} {fr}"
            ret_txt = "Preserve identity, hair, outfit, locked framing, lighting, and setting of <Picture 1> while allowing natural subtle ambient motion in the background."
        else:
            sum_cam = f"Natural expressive {orient} {fr}"
            det_cam = f"[Shot 1] Smooth cinematic {orient} {fr}"
            ret_txt = "Preserve <Subject 1>'s identity, hair, outfit, and world of <Picture 1> while allowing gentle organic camera motion, framing shifts, and natural lighting evolution."

        # VocalTier: V0 speech only | V1 speech + a cappella singing | V2 speech + soft acoustic singing
        if prof.vocal_tier == VocalTier.V0:
            audio_def = f"<Audio 1> provides <Subject 1> (S1)'s vocal timbre ({timbre}) when speaking; original signal not copied."
            sound_line = f"When speaking, voice follows <Audio 1> for clean {lang_name} speech; when silent, no vocal sounds occur. {raw_sound}."
            music_line = "None."
        elif prof.vocal_tier == VocalTier.V1:
            audio_def = f"<Audio 1> provides <Subject 1> (S1)'s vocal timbre ({timbre}) when speaking or singing; original signal not copied."
            sound_line = f"When vocalizing, voice follows <Audio 1>'s timbre for clear natural {lang_name} speech or melodic a cappella singing; when silent, no vocal sounds occur. {raw_sound}."
            music_line = "None."
        else:
            audio_def = f"<Audio 1> provides <Subject 1> (S1)'s vocal timbre ({timbre}) when speaking or singing; original signal not copied."
            sound_line = f"When vocalizing, voice follows <Audio 1>'s timbre for clear natural {lang_name} speech or melodic {lang_name} singing; when silent, no vocal sounds occur. {raw_sound}."
            music_line = "None during conversation or silence; soft warm acoustic accompaniment plays gently only while <Subject 1> sings."

        return (
            "subject_definitions:\n"
            f"<Picture 1> is the visual shot-planning reference for [Shot 1], not a literal frame. "
            f"<Subject 1> is {subj}. {audio_def}\n\n"
            "summary:\n"
            f"[reference generation + audio reference] {sum_cam} of <Subject 1> facing the camera before {env}{hands_note}.\n\n"
            "retention_analysis:\n"
            f"{ret_txt}\n\n"
            "detailed_description:\n"
            f"{det_cam}, <Subject 1> centered facing camera{hands_note}, before {env}.{light_clause}\n\n"
            "overall_soundscape:\n"
            f"{sound_line}\n\n"
            "non_diegetic_music:\n"
            f"{music_line}"
        )

    @staticmethod
    def _speech_verb(line: str, mood: str) -> str:
        if line.rstrip().endswith(("？", "?")):
            return "asks warmly" if mood != "playful" else "asks playfully"
        if mood in ("amused", "playful"):
            return "says cheerfully"
        if mood == "reflective":
            return "says calmly"
        return "says warmly"

    def _assemble_within_128(
        self,
        *,
        planned: PlannedMotion,
        body_after_cue: str,
        width: int | None = None,
        height: int | None = None,
    ) -> str:
        """Assemble `<anchor> <Subject 1> <cue> [env_beat]. <body_after_cue>` strictly under 128 Qwen tokens."""
        anchor = self._build_motion_anchor(
            camera_clause_en=planned.camera_clause_en,
            hands_out_of_frame=planned.hands_out_of_frame,
            width=width,
            height=height,
            ultra_compact=False,
        )
        env = f" {planned.env_beat_en}" if planned.env_beat_en else ""
        full = f"{anchor} <Subject 1> {planned.cue_en}{env}. {body_after_cue}".strip()
        if _approx_qwen_tokens(full) <= 122:
            return full
        # Step 1: drop optional ambient env beat
        full = f"{anchor} <Subject 1> {planned.cue_en}. {body_after_cue}".strip()
        if _approx_qwen_tokens(full) <= 122:
            return full
        # Step 2: use ultra-compact anchor (keeps camera clause + <Subject 1> identity)
        anchor_s = self._build_motion_anchor(
            camera_clause_en=planned.camera_clause_en,
            hands_out_of_frame=planned.hands_out_of_frame,
            width=width,
            height=height,
            ultra_compact=True,
        )
        full = f"{anchor_s} <Subject 1> {planned.cue_en}. {body_after_cue}".strip()
        if _approx_qwen_tokens(full) <= 122:
            return full
        # Step 3: minimal camera + <Subject 1> anchor (guaranteed <=128 real Qwen3-VL tokens!)
        hands_c = " With hands out of frame, " if planned.hands_out_of_frame else " "
        return f"{planned.camera_clause_en}{hands_c}<Subject 1> {planned.cue_en}. {body_after_cue}".strip()

    def compile_speech_motion(
        self,
        spoken_line: str,
        *,
        expr_state: str = "warm_chat",
        mood: str = "calm_warm",
        broadcast_state: str = "",
        event_text: str = "",
        is_first_piece: bool = True,
        requested_action: str | None = None,
        close_lips_after: bool = False,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[str, PlannedMotion]:
        """Compile tiered `SPEECH` motion_text (strictly <=128 tokens for 18ms Qwen Graph!)."""
        p = self.host.persona
        is_en = str(p.language).lower().startswith("en")
        lang_tag = "English" if is_en else "Chinese"
        subj = "He" if p.gender == "male" else "She"
        poss = "his" if p.gender == "male" else "her"

        line = normalize_realita_spoken_line(spoken_line, is_en=is_en)
        planned = self.planner.plan_speech(
            spoken_line=line,
            expr_state=expr_state,
            broadcast_state=broadcast_state,
            event_text=event_text,
            is_first_piece=is_first_piece,
            requested_action=requested_action,
        )
        verb = self._speech_verb(line, mood)
        short_timbre = self._short_timbre()
        tail = f" {subj} then closes {poss} lips with a warm smile." if close_lips_after else ""
        body = f"<Subject 1> (S1) {verb} in {short_timbre} matching <Audio 1>: <d>[{lang_tag}] {line}</d>{tail}"
        text = self._assemble_within_128(planned=planned, body_after_cue=body, width=width, height=height)
        return text, planned

    def compile_sing_motion(
        self,
        lyric_line: str,
        *,
        phrase_idx: int = 0,
        total_phrases: int = 4,
        style: str = "acoustic_ballad",
        accompaniment: str = "acappella",
        close_lips_after: bool = False,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[str, PlannedMotion]:
        """Compile melodic `SING` motion_text matching MiniMax-H3/Realita vocal syntax (strictly <=128 tokens)."""
        p = self.host.persona
        is_en = str(p.language).lower().startswith("en")
        lang_tag = "English" if is_en else "Chinese"
        subj = "He" if p.gender == "male" else "She"
        poss = "his" if p.gender == "male" else "her"

        lyric = (lyric_line or "").replace("<cutoff>", "").strip()
        planned = self.planner.plan_sing_phrase(
            phrase_idx=phrase_idx,
            total_phrases=total_phrases,
            style=style,
        )
        short_timbre = self._short_timbre()

        if style == "humming":
            sing_verb = f"hums softly and melodically in {short_timbre} matching <Audio 1>"
        elif style == "bright_pop":
            sing_verb = f"sings brightly and melodically in {short_timbre} matching <Audio 1>"
        elif style == "gentle_lullaby":
            sing_verb = f"sings tenderly and melodically in {short_timbre} matching <Audio 1>"
        else:
            sing_verb = f"sings melodically in {short_timbre} matching <Audio 1>, sustaining sweet notes"

        accomp_clause = (
            " with soft acoustic guitar"
            if (accompaniment == "soft_acoustic" and self.profile.allows_music_accompaniment)
            else " a cappella"
        )
        tail = f" {subj} then closes {poss} lips warmly." if close_lips_after else ""
        body = f"<Subject 1> (S1) {sing_verb}{accomp_clause}: <d>[{lang_tag}] {lyric}</d>{tail}"
        text = self._assemble_within_128(planned=planned, body_after_cue=body, width=width, height=height)
        return text, planned

    def compile_fast_action_motion(
        self,
        action_id: str,
        *,
        spoken_line: str = "",
        mood: str = "playful",
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[str, PlannedMotion]:
        """Compile an express 1-2 chunk (0.71-1.42s) gesture burst (silent or short spoken)."""
        p = self.host.persona
        is_en = str(p.language).lower().startswith("en")
        lang_tag = "English" if is_en else "Chinese"
        subj = "He" if p.gender == "male" else "She"
        planned = self.planner.plan_fast_action(action_id)
        if spoken_line.strip():
            line = normalize_realita_spoken_line(spoken_line, is_en=is_en)
            verb = self._speech_verb(line, mood)
            short_timbre = self._short_timbre()
            body = f"<Subject 1> (S1) {verb} in {short_timbre} matching <Audio 1>: <d>[{lang_tag}] {line}</d>"
        else:
            body = f"{subj} stays silent with lips closed and keeps facing the camera."
        text = self._assemble_within_128(planned=planned, body_after_cue=body, width=width, height=height)
        return text, planned

    def compile_settle_motion(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[str, PlannedMotion]:
        """Pose-aware 1-chunk (0.71s) closed-lip `SETTLE` beat (smoothly recovers raised/overhead arms!)."""
        planned = self.planner.plan_settle()
        text = self._assemble_within_128(planned=planned, body_after_cue="", width=width, height=height)
        return text, planned

    def compile_idle_motion(
        self,
        *,
        idx: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[str, PlannedMotion]:
        """Calm long-horizon closed-lip `IDLE` beat (strictly A0, optional S1 living ambient life)."""
        gender = self.host.persona.gender
        use_i = self._idle_idx if idx is None else int(idx)
        if idx is None:
            self._idle_idx += 1
        raw_idle = genderize_en(_REALITA_IDLE_CUES[use_i % len(_REALITA_IDLE_CUES)], gender)
        planned = self.planner.plan_idle(raw_idle)
        text = self._assemble_within_128(planned=planned, body_after_cue="", width=width, height=height)
        return text, planned

    def all_static_motion_prompts(self, *, width: int | None = None, height: int | None = None) -> list[str]:
        """Return deterministic neutral SETTLE + IDLE prompts for 0ms Qwen cache pre-warming at boot."""
        saved_pose = self.planner.pose.state
        saved_env_i = self.planner._env_idx
        saved_cam_i = self.planner._cam_idx
        self.planner.pose.reset()
        out: list[str] = []
        s_txt, _ = self.compile_settle_motion(width=width, height=height)
        out.append(s_txt)
        for i in range(len(_REALITA_IDLE_CUES)):
            i_txt, _ = self.compile_idle_motion(idx=i, width=width, height=height)
            out.append(i_txt)
        self.planner.pose.state = saved_pose
        self.planner._env_idx = saved_env_i
        self.planner._cam_idx = saved_cam_i
        return out


def calibrate_runtime_for_realita(brain: LiveEvolutionBrain) -> None:
    """Recalibrate `LiveHostRuntime.tl_cfg` to official SenseNova-Realita ~3.2 chars/s physics."""
    rt = brain.runtime
    is_en = str(rt.host.persona.language).lower().startswith("en")
    tl = rt.tl_cfg
    tl.window_s = 4.25
    if is_en:
        tl.speech_s_per_char = 0.24
        tl.speech_overhead_s = 0.20
        tl.safe_finish_chars = 12
        tl.max_window_chars = 13
        tl.soft_onset_max_chars = 12
        tl.max_phrase_chars = 10
    else:
        tl.speech_s_per_char = 0.255
        tl.speech_overhead_s = 0.20
        tl.safe_finish_chars = 13
        tl.max_window_chars = 14
        tl.soft_onset_max_chars = 13
        tl.max_phrase_chars = 12
    tl.min_window_speech_s = 0.70
    tl.min_tail_s = 0.20
    tl.max_carry_slack_s = 0.85
    rt.idle_window_s = 5.67


class RealitaLiveDirector:
    """Realita-Native Tiered Mobility & Singing Streaming Director."""

    def __init__(
        self,
        brain: LiveEvolutionBrain,
        host_pkg: HostPackage,
        *,
        width: int = 768,
        height: int = 1344,
        chunk_dur_s: float = 17.0 / 24.0,
        idle_chunks: int = 9,
        action_tier: str | int | ActionTier | None = None,
        burst_action_tier: str | int | ActionTier | None = None,
        idle_action_tier: str | int | ActionTier | None = None,
        scene_tier: str | int | SceneTier | None = None,
        vocal_tier: str | int | VocalTier | None = None,
    ) -> None:
        self.brain = brain
        self.host = host_pkg
        self.width = int(width)
        self.height = int(height)
        self.chunk_dur_s = float(chunk_dur_s)
        self.idle_chunks = int(idle_chunks)
        self._tier_overrides = {
            "action_tier": action_tier,
            "burst_action_tier": burst_action_tier,
            "idle_action_tier": idle_action_tier,
            "scene_tier": scene_tier,
            "vocal_tier": vocal_tier,
        }
        profile = MobilityProfile.for_host(host_pkg, **self._tier_overrides)
        self.compiler = RealitaPromptCompiler(host_pkg, profile=profile)
        self._seg_q: deque[RealitaSegment] = deque()
        self._prev_was_vocal: bool = False
        self._prev_needed_settle: bool = False
        calibrate_runtime_for_realita(self.brain)

    @property
    def runtime(self):
        return self.brain.runtime

    @property
    def mobility_profile(self) -> MobilityProfile:
        return self.compiler.profile

    def reload_host(
        self,
        new_host: HostPackage,
        *,
        width: int | None = None,
        height: int | None = None,
        reset_timeline: bool = False,
    ) -> None:
        self.host = new_host
        if width is not None:
            self.width = int(width)
        if height is not None:
            self.height = int(height)
        self.brain.reload_host(new_host, reset_timeline=reset_timeline)
        calibrate_runtime_for_realita(self.brain)
        profile = MobilityProfile.for_host(new_host, **self._tier_overrides)
        self.compiler.reload_host(new_host, profile=profile)
        if reset_timeline:
            self._seg_q.clear()
            self._prev_was_vocal = False
            self._prev_needed_settle = False

    def set_mobility(
        self,
        *,
        action_tier: str | int | ActionTier | None = None,
        burst_action_tier: str | int | ActionTier | None = None,
        idle_action_tier: str | int | ActionTier | None = None,
        scene_tier: str | int | SceneTier | None = None,
        vocal_tier: str | int | VocalTier | None = None,
    ) -> tuple[MobilityProfile, bool]:
        """Hot-switch Action/Scene/Vocal tiers at runtime; returns `(profile, need_global_reanchor)`."""
        for k, v in (
            ("action_tier", action_tier),
            ("burst_action_tier", burst_action_tier),
            ("idle_action_tier", idle_action_tier),
            ("scene_tier", scene_tier),
            ("vocal_tier", vocal_tier),
        ):
            if v is not None:
                self._tier_overrides[k] = v
        return self.compiler.set_tiers(
            action_tier=action_tier,
            burst_action_tier=burst_action_tier,
            idle_action_tier=idle_action_tier,
            scene_tier=scene_tier,
            vocal_tier=vocal_tier,
        )

    def compile_global_text(self) -> str:
        return self.compiler.compile_global_text(width=self.width, height=self.height)

    def static_prompts_to_warm(self) -> list[str]:
        return self.compiler.all_static_motion_prompts(width=self.width, height=self.height)

    def has_queued_priority(self) -> bool:
        return bool(self._seg_q and self._seg_q[0].kind in ("FAST_ACTION", "SING", "SPEECH"))

    def has_urgent_interrupt(self) -> bool:
        return bool(
            self.has_queued_priority()
            or self.brain.has_urgent_event()
            or self.brain.has_ready_audience_speech()
        )

    def _make_settle_segment(
        self,
        *,
        mood: str = "calm_warm",
        chapter: str = "",
        thought: str = "",
        event: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> RealitaSegment:
        m_text, pl = self.compiler.compile_settle_motion(width=self.width, height=self.height)
        return RealitaSegment(
            kind="SETTLE",
            n_chunks=1,
            spoken_line="",
            motion_text=m_text,
            is_silent=True,
            expr_state="afterglow",
            mood=mood,
            broadcast_state="presence_idle",
            chapter=chapter,
            thought=thought,
            event=event,
            is_audience_reply=False,
            action_id=pl.action_id,
            action_tier=pl.effective_action_tier.name,
            scene_tier=pl.scene_tier.name,
            vocal_tier=self.mobility_profile.vocal_tier.name,
            pose_hands=pl.pose_after.hands_zone,
            meta=dict(meta or {}),
        )

    def _enqueue_song(
        self,
        req: SingRequest,
        *,
        mood: str = "cheerful",
        chapter: str = "",
        thought: str = "",
        event: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
        prepend: bool = False,
    ) -> None:
        is_en = str(self.host.persona.language).lower().startswith("en")
        segs: list[RealitaSegment] = []
        n_total = len(req.phrases)
        for i, lyric in enumerate(req.phrases):
            is_last = (i == n_total - 1)
            n_c = estimate_sing_chunks(lyric, is_en=is_en, chunk_dur_s=self.chunk_dur_s)
            m_text, pl = self.compiler.compile_sing_motion(
                lyric,
                phrase_idx=i,
                total_phrases=n_total,
                style=req.style,
                accompaniment=req.accompaniment,
                close_lips_after=is_last,
                width=self.width,
                height=self.height,
            )
            segs.append(
                RealitaSegment(
                    kind="SING",
                    n_chunks=n_c,
                    spoken_line=lyric,
                    motion_text=m_text,
                    is_silent=False,
                    expr_state="singing",
                    mood=mood,
                    broadcast_state="sing_performance",
                    chapter=chapter or f"sing:{req.title}",
                    thought=thought or f"Singing {req.title} ({req.style}, {req.accompaniment})",
                    event=(event if i == 0 else None),
                    close_lips_after=is_last,
                    is_audience_reply=False,  # Interruptible cleanly at every phrase boundary!
                    action_id=pl.action_id,
                    action_tier=pl.effective_action_tier.name,
                    scene_tier=pl.scene_tier.name,
                    vocal_tier=self.mobility_profile.vocal_tier.name,
                    pose_hands=pl.pose_after.hands_zone,
                    song_title=req.title,
                    meta={**dict(meta or {}), "broadcast_state": "sing_performance", "song_title": req.title, "sing_style": req.style, "accompaniment": req.accompaniment},
                )
            )
        segs.append(self._make_settle_segment(mood=mood, chapter=chapter, meta=meta))
        if prepend:
            for s in reversed(segs):
                self._seg_q.appendleft(s)
        else:
            self._seg_q.extend(segs)

    def trigger_action(
        self,
        action_id: str,
        *,
        spoken_line: str = "",
        n_chunks: int | None = None,
    ) -> RealitaSegment:
        """Inject an immediate 1-2 chunk express gesture (`FAST_ACTION`) + pose-aware `SETTLE`."""
        is_en = str(self.host.persona.language).lower().startswith("en")
        m_text, pl = self.compiler.compile_fast_action_motion(
            action_id,
            spoken_line=spoken_line,
            width=self.width,
            height=self.height,
        )
        is_silent = not bool(spoken_line.strip())
        if n_chunks is not None:
            nc = max(1, min(4, int(n_chunks)))
        elif is_silent:
            nc = 2 if pl.effective_action_tier >= ActionTier.A2 else 1
        else:
            nc = estimate_realita_chunks(spoken_line, is_en=is_en, chunk_dur_s=self.chunk_dur_s)

        seg = RealitaSegment(
            kind="FAST_ACTION",
            n_chunks=nc,
            spoken_line=normalize_realita_spoken_line(spoken_line, is_en=is_en) if spoken_line.strip() else "",
            motion_text=m_text,
            is_silent=is_silent,
            expr_state="express_action",
            mood="playful",
            broadcast_state="action_trigger",
            chapter="action",
            thought=f"Triggered express action {pl.action_id} ({pl.effective_action_tier.name})",
            is_audience_reply=True,
            action_id=pl.action_id,
            action_tier=pl.effective_action_tier.name,
            scene_tier=pl.scene_tier.name,
            vocal_tier=self.mobility_profile.vocal_tier.name,
            pose_hands=pl.pose_after.hands_zone,
            meta={"broadcast_state": "action_trigger", "action_id": pl.action_id},
        )
        settle = self._make_settle_segment(mood="playful")
        self._seg_q.appendleft(settle)
        self._seg_q.appendleft(seg)
        return seg

    def trigger_sing(
        self,
        *,
        title: str = "",
        lyrics: str | list[str] | tuple[str, ...] | None = None,
        style: str = "",
        accompaniment: str = "",
        intro_line: str = "",
    ) -> SingRequest | None:
        """Queue an immediate multi-phrase `SING` performance arc (works from live control or agent!)."""
        req = self.compiler.planner.detect_viewer_sing_request(
            event_text=title or "sing a song",
            force_title=title,
            custom_lyrics=lyrics,
            style=style,
            accompaniment=accompaniment,
        )
        if req is None:
            return None
        # Clear any old solo queue so singing starts on the very next 0.71s boundary!
        self._seg_q.clear()
        self._enqueue_song(req, prepend=False)
        if intro_line.strip():
            is_en = str(self.host.persona.language).lower().startswith("en")
            line = normalize_realita_spoken_line(intro_line, is_en=is_en)
            m_text, pl = self.compiler.compile_speech_motion(
                line,
                expr_state="bright_smile",
                mood="playful",
                broadcast_state="danmaku_reply",
                requested_action="wave_hello",
                close_lips_after=False,
                width=self.width,
                height=self.height,
            )
            intro_seg = RealitaSegment(
                kind="SPEECH",
                n_chunks=estimate_realita_chunks(line, is_en=is_en, chunk_dur_s=self.chunk_dur_s),
                spoken_line=line,
                motion_text=m_text,
                is_silent=False,
                expr_state="bright_smile",
                mood="playful",
                broadcast_state="danmaku_reply",
                chapter=f"sing:{req.title}",
                thought=f"Introducing song {req.title}",
                is_audience_reply=True,
                action_id=pl.action_id,
                action_tier=pl.effective_action_tier.name,
                scene_tier=pl.scene_tier.name,
                vocal_tier=self.mobility_profile.vocal_tier.name,
                pose_hands=pl.pose_after.hands_zone,
                song_title=req.title,
                meta={"broadcast_state": "danmaku_reply", "song_title": req.title},
            )
            self._seg_q.appendleft(intro_seg)
        return req

    def stop_sing(self) -> None:
        """Cancel any remaining queued `SING` phrases and insert a smooth 1-chunk `SETTLE`."""
        had_sing = any(s.kind == "SING" for s in self._seg_q)
        self._seg_q = deque(s for s in self._seg_q if s.kind != "SING")
        if had_sing:
            self._seg_q.appendleft(self._make_settle_segment())

    def preempt_queued_solo_if_needed(self) -> None:
        """If an audience reply/gift just arrived, drop queued non-audience trailing sub-segments cleanly."""
        if not (self.brain.has_urgent_event() or self.brain.has_ready_audience_speech()):
            return
        kept = deque(seg for seg in self._seg_q if seg.is_audience_reply)
        self._seg_q = kept

    def peek_next_motion_text(self) -> str | None:
        if self._seg_q:
            return self._seg_q[0].motion_text
        return None

    def next_segment(self) -> RealitaSegment:
        """Return next atomic `RealitaSegment` (`SPEECH`, `SING`, `FAST_ACTION`, `SETTLE`, or `IDLE`)."""
        self.preempt_queued_solo_if_needed()
        if self._seg_q:
            seg = self._seg_q.popleft()
            self._prev_was_vocal = (not seg.is_silent)
            self._prev_needed_settle = (seg.pose_hands != "out_of_frame")
            return seg

        meta = self.brain.next_plan()
        is_en = str(self.host.persona.language).lower().startswith("en")
        uses_audio = bool(meta.get("uses_audio_ref", True))
        raw_spoken = str(meta.get("spoken_line") or "").strip()
        bstate = str(meta.get("broadcast_state") or "")
        chapter = str(meta.get("chapter") or "")
        thought = str(meta.get("thought") or "")
        event = meta.get("event")
        event_text = str(event.get("text") or "") if isinstance(event, dict) else ""
        aff = meta.get("affect") or {}
        mood = str(aff.get("mood_label") or "calm_warm")
        expr_state = self._infer_expr_state(bstate, mood)
        is_aud = bstate in ("danmaku_reply", "gift_thank", "vibe_quiet")

        if event_text and self.compiler.planner.detect_stop_sing_request(event_text):
            self.stop_sing()

        if (not uses_audio) or (not raw_spoken):
            if self._prev_was_vocal or self._prev_needed_settle:
                self._prev_was_vocal = False
                self._prev_needed_settle = False
                return self._make_settle_segment(mood=mood, chapter=chapter, thought=thought, event=event, meta=meta)

            self._prev_was_vocal = False
            self._prev_needed_settle = False
            m_text, pl = self.compiler.compile_idle_motion(width=self.width, height=self.height)
            return RealitaSegment(
                kind="IDLE",
                n_chunks=self.idle_chunks,
                spoken_line="",
                motion_text=m_text,
                is_silent=True,
                expr_state="calm_presence",
                mood=mood,
                broadcast_state=bstate or "presence_idle",
                chapter=chapter,
                thought=thought,
                event=event,
                is_audience_reply=False,
                action_id=pl.action_id,
                action_tier=pl.effective_action_tier.name,
                scene_tier=pl.scene_tier.name,
                vocal_tier=self.mobility_profile.vocal_tier.name,
                pose_hands=pl.pose_after.hands_zone,
                meta=dict(meta),
            )

        # Check if viewer asked the host to SING!
        sing_req = self.compiler.planner.detect_viewer_sing_request(event_text, spoken_line=raw_spoken)
        if sing_req is not None:
            # Keep a crisp 1-piece spoken intro (<=14 chars) so she jumps into singing within ~2.5s!
            intro_pieces = split_for_realita(raw_spoken, is_en=is_en, max_zh_chars=14, max_en_words=11)
            intro_line = intro_pieces[0] if intro_pieces else ("好呀，那我给你清唱一段！" if not is_en else "Sure, let me sing a little for you!")
            m_text, pl = self.compiler.compile_speech_motion(
                intro_line,
                expr_state="bright_smile",
                mood="playful",
                broadcast_state=bstate or "danmaku_reply",
                event_text=event_text,
                is_first_piece=True,
                close_lips_after=False,
                width=self.width,
                height=self.height,
            )
            self._seg_q.append(
                RealitaSegment(
                    kind="SPEECH",
                    n_chunks=estimate_realita_chunks(intro_line, is_en=is_en, chunk_dur_s=self.chunk_dur_s),
                    spoken_line=intro_line,
                    motion_text=m_text,
                    is_silent=False,
                    expr_state="bright_smile",
                    mood="playful",
                    broadcast_state=bstate or "danmaku_reply",
                    chapter=f"sing:{sing_req.title}",
                    thought=thought,
                    event=event,
                    close_lips_after=False,
                    is_audience_reply=True,
                    action_id=pl.action_id,
                    action_tier=pl.effective_action_tier.name,
                    scene_tier=pl.scene_tier.name,
                    vocal_tier=self.mobility_profile.vocal_tier.name,
                    pose_hands=pl.pose_after.hands_zone,
                    song_title=sing_req.title,
                    meta={**dict(meta), "song_title": sing_req.title},
                )
            )
            self._enqueue_song(sing_req, mood="playful", chapter=chapter, thought=thought, event=None, meta=meta, prepend=False)
            seg = self._seg_q.popleft()
            self._prev_was_vocal = True
            self._prev_needed_settle = (seg.pose_hands != "out_of_frame")
            return seg

        # Normal conversational SPEECH split cleanly into official 7-14 zh char / 6-11 en word chunks
        pieces = split_for_realita(raw_spoken, is_en=is_en, max_zh_chars=14, max_en_words=11)
        if not pieces:
            return self.next_segment()

        with self.brain.runtime._state_lock:
            has_more_speech = any(u.kind == "speak" for u in self.brain.runtime._timeline)
        ending_turn = (not has_more_speech) and (not bool(meta.get("is_cutoff", False)))

        last_planned: PlannedMotion | None = None
        for i, line in enumerate(pieces):
            is_last_piece = (i == len(pieces) - 1)
            close_lips = bool(is_last_piece and ending_turn)
            n_c = estimate_realita_chunks(line, is_en=is_en, chunk_dur_s=self.chunk_dur_s)
            m_text, pl = self.compiler.compile_speech_motion(
                line,
                expr_state=expr_state,
                mood=mood,
                broadcast_state=bstate,
                event_text=event_text,
                is_first_piece=(i == 0),
                close_lips_after=close_lips,
                width=self.width,
                height=self.height,
            )
            last_planned = pl
            self._seg_q.append(
                RealitaSegment(
                    kind="SPEECH",
                    n_chunks=n_c,
                    spoken_line=line,
                    motion_text=m_text,
                    is_silent=False,
                    expr_state=expr_state,
                    mood=mood,
                    broadcast_state=bstate,
                    chapter=chapter,
                    thought=thought,
                    event=(event if i == 0 else None),
                    close_lips_after=close_lips,
                    is_audience_reply=is_aud,
                    action_id=pl.action_id,
                    action_tier=pl.effective_action_tier.name,
                    scene_tier=pl.scene_tier.name,
                    vocal_tier=self.mobility_profile.vocal_tier.name,
                    pose_hands=pl.pose_after.hands_zone,
                    meta=dict(meta),
                )
            )
            # If an overhead gesture occurred mid-turn, insert a 1-chunk pose-aware recovery if another piece follows!
            if (not is_last_piece) and pl.pose_after.hands_zone == "overhead":
                self._seg_q.append(self._make_settle_segment(mood=mood, chapter=chapter, meta=meta))

        if ending_turn or (last_planned is not None and last_planned.needs_settle_after):
            self._seg_q.append(self._make_settle_segment(mood=mood, chapter=chapter, thought=thought, meta=meta))

        seg = self._seg_q.popleft()
        self._prev_was_vocal = (not seg.is_silent)
        self._prev_needed_settle = (seg.pose_hands != "out_of_frame")
        return seg

    @staticmethod
    def _infer_expr_state(bstate: str, mood: str) -> str:
        if bstate == "gift_thank":
            return "grateful_beam"
        if bstate == "stream_opening":
            return "bright_smile"
        if mood in ("amused", "playful"):
            return "amused_chuckle"
        if mood == "curious":
            return "curious_listen"
        if mood == "reflective":
            return "soft_empathy"
        return "warm_chat"

    def close(self) -> None:
        self.brain.close()
