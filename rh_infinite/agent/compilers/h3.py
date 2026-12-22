"""Clean Single-Track Official MiniMax-H3 Ref2VA Prompt Compiler (`rh_infinite/agent/compilers/h3.py`).

Implements 100% Official `skills/h3-prompt-writing/references/{ref-en.txt, base-en.txt}` 6-section output:
  1. Preserves immutable `subject_definitions:` prefix (`<Subject 1>`, `<Subject 2>`, `<Audio 1>`)
     for 100% Qwen LCP prefix-cache hits.
  2. Supports **S4+ Direct-Author Fast Path** (`beat.shot_en`): ZERO Python boilerplate string-glue!
     Deterministically injects/verifies `<Subject 1> (S1)`, `<Audio 1>`, and `<d>[Lang] {say}</d>`
     at `<SPEAK>` (or existing `<d>`), adds official pre-`[Shot 1]` style opening (`ref-en.txt` §5.2),
     and unlocks `partially_preserved` environment retention + `non_diegetic_music` during stunts.
  3. Converts camera directions into natural English prose (`base-en.txt` §4.3 — NEVER `[Push In]` brackets!).
  4. Honors `TurnPosition` (`SOLO | START | MIDDLE | END`) so multi-window long-form replies flow
     smoothly across window boundaries without premature mid-thought lip closures.
  5. Smoothly exits any non-default stunt state (`framing`, `orientation`, `held_prop`, `wearables`,
     `lighting_fx`) on Beat 1 of silent living idle arcs.
"""

from __future__ import annotations

import re

from ..prompts.guard import (
    compose_subject_clause,
    sanitize_camera_en,
    sanitize_direct_shot_en,
    sanitize_sfx_en,
    sanitize_spoken_text,
    sanitize_visual_intent,
)
from ..schema.governance import GovernancePolicy
from ..schema.host import HostPackage
from ..schema.window import (
    FRAMING_LABELS,
    LANGUAGE_TAG_MAP,
    BroadcastState,
    LiveControlParams,
    PhysicalSceneState,
    TurnPosition,
    VisualExprState,
    WindowBeat,
)
from .base import CompiledPrompt, env_motion_clause, genderize_en

from .h3_prose import (
    _FRAMING_SCALE,
    _ISOLATED_STATIC_CAM_SENT_RE,
    _LEAD_CAM_MOVE_RE,
    _LEAD_CAM_PREFIX_RE,
    _LEAD_STATIC_CAM_RE,
    _OLD_OUTFIT_REVERT_RE,
    _build_clean_restoration_clause,
    _build_exit_clause,
    _camera_to_official_prose,
    _clean_summary_action,
    _concise_ref2_garment_en,
    _default_style_opening,
    _framing_bridge_prose,
    _normalize_shot_camera_prefix,
    _resolve_env_profile,
    _shared_continuity_anchor_en,
    _strip_outfit_anatomy_en,
    extract_prompt_sections,
)


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_CHAR_RE = re.compile(r"[\u3040-\u30ff]")
_FRENCH_ACCENT_RE = re.compile(r"[àâçéèêëîïôùûüÿœæ]", re.I)
_FRENCH_WORD_RE = re.compile(r"\b(?:bonjour|salut|merci|vous|avec|pour|dans|c['’]est|tres|très|bien|oui|non|paris|doucement|joli|repeter|répétez|ecoutez|écoutez|promene|promène|petit|cafe|café)\b", re.I)
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+(?:'[A-Za-zÀ-ÿ]+)?")


def _infer_spoken_lang_tag(say_clean: str, declared_lang: str, fallback_lang: str) -> tuple[str, bool]:
    """Infer true spoken language tag from actual dialogue script.

    Returns `(lang_code, matched_declared)` so compiler NEVER wraps Chinese dialogue in `[French]`
    and resets stale teaching `slow` pace when dialogue reverts to native language.
    """
    txt = (say_clean or "").strip()
    decl = (declared_lang or "").strip().lower()
    fb = (fallback_lang or "zh").strip().lower() or "zh"
    if not txt:
        eff = decl or fb
        return eff, True
    if _KANA_CHAR_RE.search(txt):
        return "ja", (decl == "ja")
    cjk_n = len(_CJK_CHAR_RE.findall(txt))
    latin_n = len(_LATIN_WORD_RE.findall(txt))
    if cjk_n > 0 and (latin_n == 0 or cjk_n >= latin_n * 2):
        return "zh", (not decl or decl == "zh")
    if latin_n > 0 and cjk_n == 0:
        if decl == "fr" or _FRENCH_ACCENT_RE.search(txt) or len(_FRENCH_WORD_RE.findall(txt)) >= 1:
            return "fr", (not decl or decl == "fr")
        if decl == "en" or fb == "en":
            return "en", (not decl or decl == "en")
        return "en", (decl in ("", "en"))
    eff = decl or fb
    return eff, True


def _trait_present(val_s: str, body_s: str) -> bool:
    """True when `body_s` already contains the key phrase/tokens of `val_s` (prevents 2x verbatim pasting!)."""
    toks = [t for t in re.findall(r"[a-z0-9]+", (val_s or "").lower()) if t not in ("a", "an", "the", "with", "and", "in", "of", "at", "to", "for")]
    if not toks:
        return False
    lo_b = (body_s or "").lower()
    if len(toks) >= 2:
        if f"{toks[0]} {toks[1]}" in lo_b:
            return True
        check_n = min(4, len(toks))
        hits = sum(1 for t in toks[:check_n] if re.search(rf"\b{re.escape(t)}\b", lo_b))
        return hits >= max(2, check_n - 1)
    return bool(re.search(rf"\b{re.escape(toks[0])}\b", lo_b))

def _bind_direct_shot_speech(
    shot_clean: str,
    *,
    say_clean: str,
    lang_tag: str,
    delivery_cue: str,
    turn_position: TurnPosition,
    start_ss: PhysicalSceneState,
    end_ss: PhysicalSceneState,
    def_fr: str,
    gender: str,
    hold_end_state: bool,
    force_seamless_lead: bool = False,
    ref2_active: bool = False,
) -> str:
    """Deterministically bind verified `<d>[Lang] {say_clean}</d>`, `<Subject 1> (S1)`, and `<Audio 1>`
    into Official H3 `[Shot 1]` prose cleanly — ZERO mid-sentence timbre bloat, ZERO broken `Continuing seamlessly, A...`!"""
    subj_lo = "he" if gender == "male" else "she"
    subj_hi = "He" if gender == "male" else "She"
    poss = "his" if gender == "male" else "her"
    # Guarantee strictly ONE `[Shot 1]` marker (strip any LLM-emitted `[Shot 2]`/`[Shot 3]` mid-window cut tags!)
    s = re.sub(r"\[Shot\s*\d+\]\s*", "", shot_clean.strip(), flags=re.I).strip()
    s = "[Shot 1] " + s

    d_tag = f"<d>[{lang_tag}] {say_clean}</d>"

    # 1. Bind dialogue cleanly at `<SPEAK>` placeholder or replace existing `<d>...</d>`
    if "<SPEAK>" in s:
        s = s.replace("<SPEAK>", d_tag, 1)
        s = s.replace("<SPEAK>", "")
    elif re.search(r"<d>.*?</d>", s, re.S):
        s = re.sub(r"<d>.*?</d>", d_tag, s, count=1, flags=re.S)
    elif re.search(r":\s*[—–\-,.]*$", s):
        s = re.sub(r":\s*[—–\-,.]*$", ":", s) + f" {d_tag}"
    elif "<Audio 1>" in s:
        s = s.rstrip(". ") + f", saying: {d_tag}"
    else:
        cue_tail = f" ({delivery_cue})" if delivery_cue else ""
        s = s.rstrip(". ") + f". <Subject 1> (S1), using the voice referenced from <Audio 1>{cue_tail}, says: {d_tag}"

    # 2. Repair malformed LLM `<Audio 1>` prepositions (`speaking to <Audio 1>` -> `speaking with the voice referenced from <Audio 1>`)
    s = re.sub(r"\b(?:speaking|talking)\s+to\s+<Audio\s*1>", "speaking with the voice referenced from <Audio 1>", s, flags=re.I)
    s = re.sub(
        r"\b(speaks?|speaking)\s+with\s+<Audio\s*1>\s*(?:and\s+)?(?=<d>)",
        "using the voice referenced from <Audio 1>, says: ",
        s,
        flags=re.I,
    )
    s = re.sub(
        r",\s*<Audio\s*1>\s+and\s+(?=<d>)",
        ", using the voice referenced from <Audio 1>, saying: ",
        s,
        flags=re.I,
    )

    # 3. Guarantee `<Subject 1> (S1)` speaker identity (`ref-en.txt` §5.4)
    if "<Subject 1> (S1)" not in s:
        if "<Subject 1>" in s:
            s = s.replace("<Subject 1>", "<Subject 1> (S1)", 1)
        else:
            s = s.replace("[Shot 1] ", "[Shot 1] <Subject 1> (S1) ", 1)

    # 4. Guarantee `<Audio 1>` voice-timbre citation (`ref-en.txt` §5.3) WITHOUT duplicating subject_definitions' 28-word timbre!
    cue_paren = f" ({delivery_cue})" if delivery_cue else ""
    if "<Audio 1>" not in s:
        if re.search(r"\b(?:speaks?|speaking|says?|saying)\b[^.<]{0,48}<d>", s, re.I):
            s = re.sub(
                r"(\b(?:speaks?|speaking|says?|saying)\b)",
                rf"using the voice referenced from <Audio 1>{cue_paren}, \1",
                s,
                count=1,
                flags=re.I,
            )
        else:
            s = s.replace("<Subject 1> (S1)", f"<Subject 1> (S1), using the voice referenced from <Audio 1>{cue_paren},", 1)
    elif delivery_cue and not any(k in s.lower() for k in ("speaking slowly", "slowly", "asmr whisper", "brisk")):
        s = s.replace("<Audio 1>", f"<Audio 1> ({delivery_cue})", 1)

    # 5. Insert Frame-0 continuity lead AFTER any opening camera sentence (NEVER `Continuing seamlessly, The camera...`!)
    shared_anchor = _shared_continuity_anchor_en(start_ss, end_ss, def_fr, gender)
    if shared_anchor:
        s_lo_chk = s.lower()
        if any(k in s_lo_chk for k in ("half-body", "medium shot", "medium close-up", "close-up", "macro", "stage")):
            shared_anchor = re.sub(
                r"^(?:already positioned very close in a tight close-up|framed in a [^,]+)(?:,\s*)?",
                "",
                shared_anchor,
                flags=re.I,
            ).strip(" ,")
    if ref2_active and "<Subject 3>" in s and ("<Subject 3>" in shared_anchor or "<Picture 2>" in shared_anchor):
        shared_anchor = ""

    lead_insert = ""
    if "continuing" not in s.lower():
        if shared_anchor:
            lead_insert = f"Continuing smoothly, {shared_anchor}, "
        elif turn_position in (TurnPosition.MIDDLE, TurnPosition.END) or force_seamless_lead:
            lead_insert = "Continuing smoothly, "
    if lead_insert:
        m_cam_sent = re.match(r"^(\[Shot\s*1\]\s*(?:The\s+)?camera\s+(?:(?!<d>).)+?\.\s*)(.*)$", s, flags=re.I | re.S)
        if m_cam_sent:
            s = m_cam_sent.group(1) + lead_insert + m_cam_sent.group(2)
        elif re.match(r"^\[Shot\s*1\]\s*The\s+camera\b", s, flags=re.I):
            # Single-sentence camera transition (`[Shot 1] The camera slowly pulls out ... as <Subject 1>...`) -> lowercase `the` cleanly!
            s = re.sub(r"^\[Shot\s*1\]\s*The\s+camera\b", f"[Shot 1] {lead_insert}the camera", s, count=1)
        else:
            s = s.replace("[Shot 1] ", f"[Shot 1] {lead_insert}", 1)

    # 6. Honor TurnPosition ending (keep engaged open flow on START/MIDDLE; clean lip closure on END/SOLO)
    lo = s.lower()
    if turn_position in (TurnPosition.START, TurnPosition.MIDDLE):
        if "ready to continue" not in lo and "continues" not in lo and "to continue" not in lo:
            s = s.rstrip(". ") + f". {subj_hi} stays engaged to continue smoothly."
    elif hold_end_state and end_ss.is_non_default(def_fr):
        if "lips" not in lo:
            s = s.rstrip(". ") + f". {subj_hi} holds steady as {poss} lips close naturally."
    else:
        if "lips" not in lo and "mouth" not in lo:
            s = s.rstrip(". ") + f". {subj_hi} finishes cleanly as {poss} lips close softly."

    s = re.sub(r"</d>\s*\.", "</d>", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\.\s*\.", ".", s)
    return re.sub(r"\s{2,}", " ", s).strip()


class H3PromptCompiler:
    """Compiles structured or direct-authored `WindowBeat` into official 6-section MiniMax-H3 Ref2VA prompts."""

    engine_name: str = "h3"

    def __init__(self, host: HostPackage, *, controls: LiveControlParams | None = None) -> None:
        self.host = host
        self.controls: LiveControlParams = controls.copy() if controls is not None else LiveControlParams()

    def reload_host(self, host: HostPackage) -> None:
        self.host = host

    def set_controls(self, controls: LiveControlParams) -> None:
        self.controls = controls.copy()

    def compile(
        self,
        beat: WindowBeat,
        *,
        scene_state: PhysicalSceneState,
        voice_tone_en: str,
        governance: GovernancePolicy,
        window_id: int,
    ) -> CompiledPrompt:
        h = self.host
        ctrl = self.controls
        gender = h.persona.gender
        subj_lo = "he" if gender == "male" else "she"
        subj_hi = "He" if gender == "male" else "She"
        poss = "his" if gender == "male" else "her"
        def_fr = h.visual.framing

        start_ss = beat.start_scene_state.copy() if beat.start_scene_state is not None else scene_state.copy()
        end_ss = beat.end_scene_state.copy() if beat.end_scene_state is not None else start_ss.copy()
        is_origin_revert = bool(getattr(beat, "is_revert_origin", False))

        # Agent-owned autonomous decisions — `end_ss` is STRICTLY authoritative,
        # while actual dialogue script strictly guards `[Lang]` tags against stale leaks!
        say_clean = sanitize_spoken_text(beat.say)
        is_speech = bool(say_clean)
        decl_lang = (end_ss.language or "").strip().lower()
        eff_lang, lang_matched = _infer_spoken_lang_tag(say_clean, decl_lang, h.persona.language)
        lang_tag = LANGUAGE_TAG_MAP.get(eff_lang, "Chinese")
        eff_rate = (end_ss.speech_rate or "normal") if (lang_matched or not is_speech) else "normal"
        eff_audio_mode = "asmr_raw" if end_ss.audio_mode == "asmr_raw" else "standard"
        active_stage_bg = "" if is_origin_revert else end_ss.stage_bg
        active_makeup = "" if is_origin_revert else end_ss.skin_makeup
        env_profile = _resolve_env_profile(h, active_stage_bg)

        # Minimal human-UI inputs (<Picture 2> + optional emotion sliders)
        ref2_role = "" if is_origin_revert else ctrl.inferred_ref2_role()
        # Use VLM factual English caption (or ASCII user desc) — NEVER leak raw Chinese into English H3 prose!
        ref2_desc = ctrl.effective_ref2_desc_en() if (ctrl.has_ref2() and not is_origin_revert) else ""
        emo_act_en, emo_light_en, emo_wear_en, emo_tone_en = (
            ("", "", "", "")
            if is_origin_revert
            else ctrl.emotion_visual_cues_en(gender, style=h.visual.style)
        )
        ctrl_visual_active = False if is_origin_revert else (ctrl.has_ref2() or ctrl.has_dramatic_emotion())

        allow_push = governance.motion.camera_mode == "expressive_push"
        allow_sfx = governance.creative.allow_dynamic_sfx or eff_audio_mode == "asmr_raw"

        if not allow_push and end_ss.framing not in ("macro_tabletop", "stage_medium"):
            end_ss.framing = def_fr

        # Bust portrait anatomy guard applies ONLY on calm baseline portrait chat (NEVER during stunts/ASMR/stage/POV)
        env_lo = (h.visual.environment_en or "").lower()
        has_furniture = any(w in env_lo for w in ("desk", "table", "counter", "bar ", "podium", "chair"))
        stunt_active = (not is_origin_revert) and (
            bool(beat.is_stunt_mode)
            or end_ss.is_non_default(def_fr)
            or bool(beat.bgm_en.strip() or beat.env_retention_en.strip())
            or ctrl_visual_active
            or eff_audio_mode == "asmr_raw"
        )
        bust_guard = (
            (not stunt_active)
            and (not is_origin_revert)
            and (def_fr in ("close_up", "tight_close_up", "extreme_close_up", "medium_close_up"))
            and (not has_furniture)
        )

        clean_cam = sanitize_camera_en(beat.camera_en, allow_camera_move=allow_push)
        clean_sfx = sanitize_sfx_en(beat.sfx_en, allow_sfx=allow_sfx)
        clean_soundscape = sanitize_sfx_en(beat.soundscape_en, allow_sfx=allow_sfx, max_words=45)
        raw_bgm = beat.bgm_en.strip()
        clean_bgm = ""
        if (not is_origin_revert) and eff_audio_mode != "asmr_raw" and raw_bgm and raw_bgm.lower() not in ("n/a", "none", "no"):
            if not governance.creative.find_banned_visual(raw_bgm):
                clean_bgm = sanitize_sfx_en(raw_bgm, allow_sfx=True, max_words=38)

        active_fr = def_fr if is_origin_revert else end_ss.framing
        active_ori = "front" if is_origin_revert else end_ss.orientation
        active_prop = "" if is_origin_revert else end_ss.held_prop
        active_wear = "" if is_origin_revert else (end_ss.wearables or emo_wear_en)
        active_light = "" if is_origin_revert else (end_ss.lighting_fx or emo_light_en)
        is_outfit_revert = is_origin_revert or bool(start_ss.outfit and not end_ss.outfit and ref2_role != "outfit")
        active_outfit = "" if is_outfit_revert else end_ss.outfit
        restoration_clause = _build_clean_restoration_clause(
            start_ss, end_ss, gender, full_origin_revert=is_origin_revert, ref2_role=ref2_role
        )

        if (not is_speech) and start_ss.framing != def_fr and end_ss.framing == def_fr:
            if allow_push and not clean_cam:
                clean_cam = (
                    "Pull Out with small amplitude"
                    if start_ss.framing in ("tight_close_up", "extreme_close_up", "close_up")
                    else "Push In with small amplitude"
                )

        eff_fr = active_fr if (stunt_active and (allow_push or active_fr in ("macro_tabletop", "stage_medium"))) else def_fr
        fr_label = FRAMING_LABELS.get(eff_fr, "Medium close-up").lower()
        base_tone = (voice_tone_en or h.vocal.timbre_en or "warm, crisp, and natural").strip().rstrip(".")
        if emo_tone_en:
            head_tone = f"{base_tone}, delivered {emo_tone_en}" if (h.vocal.timbre_en and base_tone == h.vocal.timbre_en.strip().rstrip(".")) else emo_tone_en
        else:
            head_tone = base_tone
        tone_parts: list[str] = [head_tone]
        delivery_parts: list[str] = []
        if emo_tone_en:
            delivery_parts.append(emo_tone_en)
        if eff_rate == "slow":
            tone_parts.append("speaking slowly, clearly, and distinctly with unhurried articulation")
            delivery_parts.append("speaking slowly and clearly")
        elif eff_rate == "fast":
            tone_parts.append("at a brisk, lively, energetic pace")
            delivery_parts.append("at a brisk, lively pace")
        if eff_audio_mode == "asmr_raw":
            tone_parts.append("in a soft, intimate, soothing close-mic ASMR whisper")
            delivery_parts.append("in a soft close-mic ASMR whisper")
        tone_str = ", ".join(p.strip().rstrip(".") for p in tone_parts if p.strip())
        delivery_cue = ", ".join(p.strip().rstrip(".") for p in delivery_parts if p.strip())

        # Official pre-`[Shot 1]` style opening (`ref-en.txt` §5.2)
        is_stunt_exit = is_origin_revert or (
            (not is_speech)
            and (not ctrl_visual_active)
            and (not end_ss.persist)
            and start_ss.is_non_default(def_fr)
            and (not end_ss.is_non_default(def_fr))
        )
        is_perf_beat = (
            (not is_speech)
            and (not is_stunt_exit)
            and (bool(beat.is_stunt_mode) or bool(clean_bgm))
        )
        is_ref2_steady = (
            bool(ref2_role)
            and (not is_origin_revert)
            and (not is_stunt_exit)
            and (not is_perf_beat)
            and ((not is_speech) or (not bool(beat.is_stunt_mode)))
        )
        stab_profile = (
            "stunt_exit"
            if (is_stunt_exit or is_outfit_revert or bool(restoration_clause))
            else (
                "ref2_steady"
                if is_ref2_steady
                else ("stunt" if (stunt_active or bool(active_outfit) or bool(ref2_role)) else "baseline")
            )
        )
        has_outfit_ov = (ref2_role == "outfit") or bool(active_outfit)
        style_open = (beat.style_en or "").strip()
        if style_open and (governance.creative.find_banned_visual(style_open) or not style_open.isascii()):
            style_open = ""
        if style_open and has_outfit_ov:
            # Never allow LLM's "same color palette as the default look" to overwrite a bright Ref2 garment!
            style_open = re.sub(r",?\s*same\s+color\s+palette\s+as\s+(?:the\s+)?(?:default|original)\s+look\.?", "", style_open, flags=re.I).strip(" ,")
            style_open = _strip_outfit_anatomy_en(style_open)
        if style_open:
            style_open = style_open[0].upper() + style_open[1:]
            if not style_open.endswith("."):
                style_open += "."
        if not style_open:
            style_open = _default_style_opening(
                h,
                lighting_fx="" if is_stunt_exit else (active_light if stunt_active else ""),
                has_outfit_override=has_outfit_ov,
                ref2_active=bool(ref2_role),
                active_stage_bg="" if is_stunt_exit else active_stage_bg,
            )

        # Enforce 100% STATIC CAMERA LOCK on all idle windows (non-exit) and all non-stunt baseline chat!
        static_cam_lock = (not is_speech and not is_stunt_exit and not is_perf_beat) or (is_speech and not stunt_active)

        # Check S4+ Direct-Author Fast Path (`beat.shot_en`)
        direct_shot = sanitize_direct_shot_en(
            beat.shot_en,
            is_silent=(not is_speech and not is_perf_beat),
            bust_portrait_guard=bust_guard,
            static_camera_lock=static_cam_lock,
            max_words=125 if stunt_active else 85,
        )
        if direct_shot and governance.creative.find_banned_visual(direct_shot):
            direct_shot = ""

        # Fallback concise action description for summary & telemetry
        clean_act = sanitize_visual_intent(
            beat.action_en,
            envelope=h.visual.motion_envelope,
            is_silent=(not is_speech),
            max_words=44,
            bust_portrait_guard=bust_guard,
        )
        if not clean_act:
            if direct_shot:
                plain_s = re.sub(r"\[Shot\s*\d+\]|<[^>]+>|\(S\d+\)", "", direct_shot).strip()
                clean_act = " ".join(plain_s.split()[:18]).rstrip(" .,;")
            else:
                clean_act = (
                    "maintains crisp eye contact with a warm natural expression"
                    if is_speech
                    else "relaxes with closed lips and steady composed gaze"
                )
        clean_act = genderize_en(clean_act, gender)

        # Synthesize concise active `<Picture 2>/<Subject 3>` + persistent Agent state + fallback emotion clause
        ctrl_clause_parts: list[str] = []
        if ref2_role == "outfit":
            short_r2 = _concise_ref2_garment_en(ref2_desc, max_words=14)
            shot_has_garment = bool(
                direct_shot
                and any(w in direct_shot.lower() for w in ("blouse", "skirt", "dress", "shirt", "jacket", "coat", "sweater", "outfit", "gown", "suit"))
            )
            if short_r2 and (not is_speech) and (not shot_has_garment):
                # Reinforce concrete Ref2 garment on silent hold/idle windows when LLM omitted garment details!
                ctrl_clause_parts.append(f"wearing <Subject 3> from <Picture 2> ({short_r2})")
            else:
                ctrl_clause_parts.append("wearing <Subject 3> from <Picture 2>")
        elif active_outfit:
            ctrl_clause_parts.append(f"wearing {active_outfit}")
        if ref2_role == "makeup":
            ctrl_clause_parts.append("wearing the cosmetic shade <Subject 3> from <Picture 2>")
        if active_makeup:
            ctrl_clause_parts.append(f"displaying {active_makeup}")
        if ref2_role == "prop":
            ctrl_clause_parts.append("holding and interacting naturally with <Subject 3> from <Picture 2>")
        elif active_prop and not direct_shot:
            ctrl_clause_parts.append(f"holding {active_prop} clearly in frame")
        if ref2_role == "stage":
            ctrl_clause_parts.append("framed seamlessly inside <Subject 3> from <Picture 2>")
        elif active_stage_bg and not direct_shot:
            ctrl_clause_parts.append(f"inside {active_stage_bg}")
        if ref2_role == "general":
            ctrl_clause_parts.append("integrating <Subject 3> from <Picture 2> naturally into frame")
        if emo_act_en and not direct_shot:
            ctrl_clause_parts.append(emo_act_en)
        elif active_wear and not direct_shot:
            ctrl_clause_parts.append(f"with {active_wear}")
        if active_light and not direct_shot:
            ctrl_clause_parts.append(f"illuminated by {active_light}")
        ctrl_visual_clause = ", ".join(ctrl_clause_parts)

        # NEVER inject `<Audio 1>` human voice-cloning reference on silent non-music physical stunts (e.g. backflip SFX)!
        # Keep `uses_audio_ref=True` on non-speech ONLY for continuous music (`clean_bgm`) or tactile ASMR (`asmr_raw`).
        eff_audio_ref = is_speech or (is_perf_beat and bool(clean_bgm or eff_audio_mode == "asmr_raw"))
        eff_instrumental = (not is_speech) and eff_audio_ref

        # Keep `summary:` strictly consistent with `[Shot 1]` (never describe `emo_act_en` in summary if `direct_shot` replaced it!)
        emo_act_in_shot = emo_act_en if (emo_act_en and not direct_shot) else ""
        sum_act = _clean_summary_action(emo_act_in_shot or clean_act, is_speech=is_speech)
        # Align `summary:` camera cue when framing transitions so summary NEVER contradicts `[Shot 1]`!
        hdr_cam = clean_cam
        if is_speech and window_id > 0 and start_ss.framing != eff_fr and not hdr_cam:
            s_rk = _FRAMING_SCALE.get(start_ss.framing, 3)
            e_rk = _FRAMING_SCALE.get(eff_fr, 3)
            hdr_cam = "Slow pull-out to" if e_rk > s_rk else "Slow push-in to"
        header = h.dynamic_header(
            uses_audio_ref=eff_audio_ref,
            instrumental_only=eff_instrumental,
            framing=eff_fr,
            orientation=active_ori if stunt_active else "front",
            held_prop=active_prop if (stunt_active or active_prop) else "",
            wearables=active_wear if (stunt_active or active_wear) else "",
            lighting_fx=active_light if (stunt_active and not is_stunt_exit) else "",
            outfit=active_outfit,
            skin_makeup=active_makeup,
            stage_bg=active_stage_bg,
            env_retention_en=(beat.env_retention_en if (stunt_active and not is_stunt_exit) else ""),
            camera_en=hdr_cam,
            summary_action_en=sum_act,
            ref2_role=ref2_role,
            ref2_desc=ref2_desc,
        )
        env_line = env_motion_clause(h)
        if has_outfit_ov:
            env_line = _strip_outfit_anatomy_en(env_line)

        # -- Case 1: Active On-Screen Speech ---------------------------------
        if is_speech:
            # Smooth single-sentence camera bridge ONLY when framing actually changes AND LLM hasn't written one!
            fr_bridge = _framing_bridge_prose(start_ss.framing, eff_fr) if (window_id > 0 and start_ss.framing != eff_fr) else ""
            # On origin revert (`is_origin_revert=True`), NEVER allow lingering old-outfit words ("blouse", "pleated skirt",
            # "dissolving") that create Franken-outfit top+skirt hybrids on Cut-Out!
            if is_origin_revert and direct_shot and _OLD_OUTFIT_REVERT_RE.search(direct_shot):
                direct_shot = (
                    f"[Shot 1] <Subject 1> (S1), {restoration_clause}, meets the lens with a relaxed composed expression, "
                    f"using the voice referenced from <Audio 1>, and says: <SPEAK>"
                )
            if direct_shot:
                # Normalize camera clause BEFORE binding dialogue (EXACTLY ONE camera sentence, ZERO double camera or verbless fragments!)
                if fr_bridge:
                    cam_sentence = fr_bridge
                elif clean_cam and stunt_active:
                    cam_sentence = _camera_to_official_prose(clean_cam, fr_label, is_default_framing=(eff_fr == def_fr and not bool(ref2_role)))
                else:
                    cam_sentence = _camera_to_official_prose(
                        "", fr_label, is_default_framing=(eff_fr == def_fr and not bool(ref2_role))
                    )
                pre_shot = _normalize_shot_camera_prefix(
                    direct_shot,
                    cam_sentence=cam_sentence,
                    allow_llm_move=(not static_cam_lock) and (bool(fr_bridge) or stunt_active or is_origin_revert),
                )

                shot_body = _bind_direct_shot_speech(
                    pre_shot,
                    say_clean=say_clean,
                    lang_tag=lang_tag,
                    delivery_cue=delivery_cue,
                    turn_position=beat.turn_position,
                    start_ss=start_ss,
                    end_ss=end_ss,
                    def_fr=def_fr,
                    gender=gender,
                    hold_end_state=beat.hold_end_state,
                    force_seamless_lead=(window_id > 0 and bool(ref2_role) and not fr_bridge),
                    ref2_active=bool(ref2_role),
                )
                # Deduplicate per trait so `shared_anchor` (`showing <skin_makeup>`, `bathed in <lighting_fx>`, etc.)
                # and `ctrl_clause_parts` NEVER paste the exact same makeup/outfit/stage/light twice in `[Shot 1]`!
                filtered_ctrl_parts: list[str] = []
                for part in ctrl_clause_parts:
                    if "<Subject 3>" in part and ref2_role and "<Subject 3>" in shot_body:
                        continue
                    if active_outfit and part.startswith("wearing ") and "<Subject 3>" not in part and _trait_present(active_outfit, shot_body):
                        continue
                    if active_makeup and part.startswith("displaying ") and _trait_present(active_makeup, shot_body):
                        continue
                    if active_prop and part.startswith("holding ") and "<Subject 3>" not in part and _trait_present(active_prop, shot_body):
                        continue
                    if active_stage_bg and part.startswith("inside ") and _trait_present(active_stage_bg, shot_body):
                        continue
                    if active_light and part.startswith("illuminated by ") and _trait_present(active_light, shot_body):
                        continue
                    filtered_ctrl_parts.append(part)
                dedup_ctrl_clause = ", ".join(filtered_ctrl_parts)
                need_ctrl = bool(dedup_ctrl_clause)
                need_restore = bool(restoration_clause) and ("original outfit from <Picture 1>" not in shot_body) and ("original <Subject 2> setting" not in shot_body)
                if need_restore and need_ctrl:
                    shot_body = shot_body.replace(
                        "<Subject 1> (S1)",
                        f"<Subject 1> (S1), {restoration_clause}, {dedup_ctrl_clause},",
                        1,
                    )
                elif need_restore:
                    shot_body = shot_body.replace(
                        "<Subject 1> (S1)",
                        f"<Subject 1> (S1), {restoration_clause},",
                        1,
                    )
                elif need_ctrl:
                    shot_body = shot_body.replace(
                        "<Subject 1> (S1)",
                        f"<Subject 1> (S1), {dedup_ctrl_clause},",
                        1,
                    )
                elif active_outfit and not _trait_present(active_outfit, shot_body):
                    shot_body = shot_body.replace("<Subject 1> (S1)", f"<Subject 1> (S1), wearing {active_outfit},", 1)

                # UNCONDITIONAL POST-COMPILE DIALOGUE INVARIANT: `<Subject 1> (S1)`, `<Audio 1>`, and `<d>...</d>` MUST survive!
                d_expect = f"<d>[{lang_tag}] {say_clean}</d>"
                if d_expect not in shot_body:
                    shot_body = shot_body.rstrip(". ") + f". <Subject 1> (S1), using the voice referenced from <Audio 1>, says: {d_expect}."
                if "<Subject 1> (S1)" not in shot_body:
                    shot_body = shot_body.replace("[Shot 1] ", "[Shot 1] <Subject 1> (S1) ", 1)
                if "<Audio 1>" not in shot_body:
                    shot_body = shot_body.replace("<Subject 1> (S1)", "<Subject 1> (S1), using the voice referenced from <Audio 1>,", 1)
                shot_body = re.sub(r"</d>\s*\.", "</d>", shot_body)
                shot_body = re.sub(r",\s*,+", ",", shot_body)
                shot_body = re.sub(r"\.\s*\.", ".", shot_body)
            else:
                cam_prose = fr_bridge or _camera_to_official_prose(
                    clean_cam, fr_label, is_default_framing=(eff_fr == def_fr and not bool(ref2_role))
                )
                clauses: list[str] = [f"[Shot 1] {cam_prose}"]
                shared_a = _shared_continuity_anchor_en(start_ss, end_ss, def_fr, gender)
                if shared_a:
                    lead_phrase = f"Continuing seamlessly from {shared_a}, "
                elif beat.turn_position in (TurnPosition.MIDDLE, TurnPosition.END):
                    lead_phrase = "Continuing mid-thought without interruption, "
                elif not start_ss.prev_was_speech:
                    lead_phrase = f"From {poss} relaxed closed-lip poise, "
                else:
                    lead_phrase = "Continuing naturally after a quick breath, "
                comb_vis = ", ".join(x for x in (restoration_clause, ctrl_visual_clause) if x)
                ctrl_tag = f", {comb_vis}" if comb_vis else ""
                cue_tail = f" ({delivery_cue})" if delivery_cue else ""
                clauses.append(
                    f"{lead_phrase}<Subject 1> (S1){ctrl_tag}, using the voice referenced from <Audio 1>{cue_tail}, "
                    f"says: <d>[{lang_tag}] {say_clean}</d>"
                )
                act_clause = compose_subject_clause(subj_lo, clean_act)
                clauses.append(f"While speaking, {act_clause}.")
                if clean_sfx:
                    clauses.append(f"In crisp sync with the gesture, {clean_sfx} sounds clearly.")
                if beat.turn_position in (TurnPosition.START, TurnPosition.MIDDLE):
                    clauses.append(f"{subj_hi} keeps an engaged, attentive expression ready to continue.")
                elif beat.hold_end_state and end_ss.is_non_default(def_fr):
                    hold_a = end_ss.to_anchor_en(def_fr, gender=gender)
                    clauses.append(f"Finishing clearly, {subj_lo} holds briefly ({hold_a}) with lips closing naturally.")
                else:
                    clauses.append(f"Then {subj_lo} closes {poss} lips softly with zero extra speech.")
                clauses.append(env_line)
                shot_body = " ".join(clauses)

            if eff_audio_mode == "asmr_raw":
                asmr_extra = f" {clean_soundscape.rstrip('.')}." if clean_soundscape else (f" {clean_sfx.rstrip('.')}." if clean_sfx else "")
                soundscape = f"{env_profile['asmr_prefix']}{asmr_extra}".strip()
            elif clean_bgm:
                # Reinforce music as audible diegetic speaker playback alongside voice so 4-step DiT renders real music!
                sfx_tail = f" {clean_soundscape.rstrip('.')}." if clean_soundscape else (f" {clean_sfx.rstrip('.')}." if clean_sfx else "")
                soundscape = (
                    f"Clear voice over audible rhythmic music playing from speakers ({clean_bgm.rstrip('.')}).{sfx_tail}"
                ).strip()
            elif clean_soundscape:
                soundscape = clean_soundscape.rstrip(".") + "."
            elif clean_sfx:
                soundscape = f"Clear, crisp voice ambience accompanied by distinct {clean_sfx}."
            else:
                soundscape = env_profile["speech_soundscape"]

            music_line = clean_bgm.rstrip(".") + "." if clean_bgm else "N/A"
            prompt_state = (
                "FLOW_CONTINUE"
                if beat.turn_position in (TurnPosition.MIDDLE, TurnPosition.END)
                else (
                    "GIFT_REACT"
                    if beat.broadcast_state == BroadcastState.GIFT_THANK.value
                    else ("STUNT_ONSET" if beat.is_stunt_mode else "SPEECH_ONSET")
                )
            )
            end_ss.prev_was_speech = True
            return CompiledPrompt(
                prompt=(
                    f"{header}{style_open}\n{shot_body}\n\n"
                    f"overall_soundscape:\n{soundscape}\n\n"
                    f"non_diegetic_music:\n{music_line}"
                ),
                body_en=f"[{prompt_state}] {clean_act}",
                camera_en=clean_cam,
                sfx_en=clean_sfx or clean_soundscape or clean_bgm,
                prompt_state=prompt_state,
                route_tag="speech",
                has_sfx=bool(clean_sfx or clean_soundscape or clean_bgm),
                uses_audio_ref=True,
                audio_mode="on_screen_speech",
                end_scene_state=end_ss,
                engine_extra={"stabilize_profile": stab_profile, "audio_mode": eff_audio_mode},
            )

        # -- Case 2: Active Non-Speech Performance Beat (Dance / Music / Action) --
        if is_perf_beat:
            cam_prose = _camera_to_official_prose(clean_cam, fr_label, is_default_framing=(eff_fr == def_fr))
            if direct_shot:
                s_body = direct_shot if direct_shot.startswith("[Shot 1]") else f"[Shot 1] {cam_prose} {direct_shot}"
                if "<Subject 1>" not in s_body:
                    s_body = s_body.replace("[Shot 1]", "[Shot 1] <Subject 1>", 1)
                if not eff_audio_ref:
                    # Official `ref-en.txt` §5.4: non-speaking characters must NEVER carry speaker ID `(S1)`!
                    s_body = re.sub(r"\s*\(S\d+\)", "", s_body)
                comb_vis = ", ".join(x for x in (restoration_clause, ctrl_visual_clause) if x)
                if comb_vis:
                    # Preserve `<Subject 1> (S1)` intact when present (never split `(S1)` off `<Subject 1>`!)
                    s_body = re.sub(r"<Subject 1>(?:\s*\(S1\))?", lambda m: f"{m.group(0)}, {comb_vis},", s_body, count=1)
                if clean_bgm and ("music" not in s_body.lower() and "beat" not in s_body.lower()):
                    s_body = s_body.rstrip(". ") + f", moving crisply in sync with the loud studio music ({clean_bgm.rstrip('.')})."
                if "zero speech" not in s_body.lower():
                    s_body = s_body.rstrip(". ") + ", keeping lips softly closed with zero speech."
                shot_body = s_body
            else:
                act_clause = compose_subject_clause(subj_lo, emo_act_en or clean_act)
                shared_a = _shared_continuity_anchor_en(start_ss, end_ss, def_fr, gender)
                lead_perf = f"Continuing seamlessly from {shared_a}, " if shared_a else ""
                comb_vis = ", ".join(x for x in (restoration_clause, ctrl_visual_clause) if x)
                ctrl_tag = f", {comb_vis}," if comb_vis else ""
                music_cue = f" in tight rhythm with loud studio speaker music ({clean_bgm.rstrip('.')})" if clean_bgm else ""
                shot_body = (
                    f"[Shot 1] {cam_prose} {lead_perf}<Subject 1>{ctrl_tag} {act_clause}{music_cue}, "
                    f"keeping lips softly closed with zero speech."
                )

            if eff_audio_mode == "asmr_raw":
                soundscape = "Ultra-crisp close-mic binaural ASMR foley capturing clear tactile crunching, squeezing, and delicate physical textures with zero human speech and zero background music."
            elif clean_bgm:
                sfx_tail = f" {clean_soundscape.rstrip('.')}." if clean_soundscape else (f" {clean_sfx.rstrip('.')}." if clean_sfx else "")
                soundscape = (
                    f"Loud, punchy, crystal-clear music playing continuously from speakers ({clean_bgm.rstrip('.')}) with zero human speech.{sfx_tail}"
                ).strip()
            elif clean_soundscape:
                soundscape = f"{clean_soundscape.rstrip('.')}, with zero human speech."
            elif clean_sfx:
                soundscape = f"Clear physical foley featuring {clean_sfx}, with zero human speech."
            else:
                soundscape = env_profile["perf_soundscape"]

            music_line = clean_bgm.rstrip(".") + "." if clean_bgm else "N/A"
            end_ss.prev_was_speech = False
            return CompiledPrompt(
                prompt=(
                    f"{header}{style_open}\n{shot_body}\n\n"
                    f"overall_soundscape:\n{soundscape}\n\n"
                    f"non_diegetic_music:\n{music_line}"
                ),
                body_en=f"[STUNT_PERFORM] {clean_act}",
                camera_en=clean_cam,
                sfx_en=clean_bgm or clean_soundscape or clean_sfx,
                prompt_state="STUNT_PERFORM",
                route_tag="performance",
                has_sfx=True,
                uses_audio_ref=eff_audio_ref,
                audio_mode="music_or_foley",
                end_scene_state=end_ss,
                engine_extra={"stabilize_profile": stab_profile, "audio_mode": eff_audio_mode},
            )

        # -- Case 3: Living Silent Idle / Smooth Revert to Origin / Stunt Exit --
        cam_prose = _camera_to_official_prose(
            clean_cam, fr_label, is_default_framing=(eff_fr == def_fr and not bool(ref2_role))
        )
        if is_origin_revert:
            shot_body = (
                f"[Shot 1] {cam_prose} Transitioning smoothly back to <Picture 1>'s exact original appearance, "
                f"<Subject 1>, {restoration_clause}, settles into {poss} relaxed composed front-facing portrait poise "
                f"with a calm natural gaze and softly closed lips with zero speech. {env_line}"
            )
            prompt_state = "STUNT_EXIT"
        elif start_ss.is_non_default(def_fr) and (not end_ss.is_non_default(def_fr)):
            anchor = start_ss.to_anchor_en(def_fr, gender=gender)
            exit_steps = _build_exit_clause(start_ss, def_fr, gender)
            if direct_shot:
                s_body = direct_shot if direct_shot.startswith("[Shot 1]") else f"[Shot 1] {cam_prose} {direct_shot}"
                if "continuing" not in s_body.lower():
                    s_body = s_body.replace("[Shot 1] ", f"[Shot 1] Continuing seamlessly from {anchor}, ", 1)
                if "lips" not in s_body.lower():
                    s_body = s_body.rstrip(". ") + " with lips softly closed and zero speech."
                shot_body = s_body
            else:
                shot_body = (
                    f"[Shot 1] {cam_prose} Continuing seamlessly from {anchor}, "
                    f"<Subject 1> {exit_steps} with lips softly closed. {env_line}"
                )
            prompt_state = "STUNT_EXIT"
        else:
            if beat.expr_state == VisualExprState.AFTERGLOW.value:
                lead = "Continuing seamlessly in warm silent afterglow with lips softly closed,"
                prompt_state = "PRESENCE_AFTERGLOW"
            elif beat.broadcast_state == BroadcastState.VIBE_QUIET.value:
                lead = "Continuing seamlessly in a peaceful silent moment with lips gently closed,"
                prompt_state = "VIBE_QUIET"
            else:
                lead = "Continuing seamlessly in the exact same relaxed poise with lips relaxed and completely closed,"
                prompt_state = "PRESENCE_IDLE"

            if direct_shot:
                # Always wrap idle subject-only beats with ONE locked static camera sentence (zero sway, zero `(S1)` on silent beats!)
                s_inner = re.sub(r"\[Shot\s*\d+\]\s*", "", direct_shot, flags=re.I).strip()
                s_inner = re.sub(r"\s*\(S\d+\)", "", s_inner)
                def _outfit_in_idle(outfit_s: str, body_s: str) -> bool:
                    toks = [t for t in re.findall(r"[a-z0-9]+", outfit_s.lower()) if t not in ("a", "an", "the", "with", "and", "in", "of")]
                    if not toks:
                        return False
                    lo_b = body_s.lower()
                    if len(toks) >= 2:
                        return f"{toks[0]} {toks[1]}" in lo_b or all(t in lo_b for t in toks[:3])
                    return bool(re.search(rf"\b{re.escape(toks[0])}\b", lo_b))

                extra_s = (
                    f", {ctrl_visual_clause},"
                    if ctrl_visual_clause
                    else (f", wearing {active_outfit}," if (active_outfit and not _outfit_in_idle(active_outfit, s_inner)) else "")
                )
                if "<Subject 1>" not in s_inner:
                    # Avoid `<Subject 1> She holds...` double-subject grammar!
                    s_pred = re.sub(r"^(?:she|he)\s+", "", s_inner, flags=re.I).strip()
                    if s_pred and s_pred != s_inner:
                        s_pred = s_pred[0].lower() + s_pred[1:]
                        s_body = f"[Shot 1] {cam_prose} {lead} <Subject 1>{extra_s} {s_pred}"
                    else:
                        s_body = f"[Shot 1] {cam_prose} {lead} <Subject 1>{extra_s} stays composed as {s_inner[0].lower() + s_inner[1:]}"
                else:
                    s_body = f"[Shot 1] {cam_prose} {lead} {s_inner}"
                    if extra_s:
                        s_body = s_body.replace("<Subject 1>", f"<Subject 1>{extra_s}", 1)
                if eff_fr in ("half_body", "medium_shot", "stage_medium") and "head to waist" not in s_body.lower():
                    # Positive half-body anchor ONLY (ZERO pink-elephant 'zoom-in' word!)
                    s_body = s_body.rstrip(". ") + ", framed steadily from head to waist"
                if "zero speech" not in s_body.lower():
                    s_body = s_body.rstrip(". ") + ", maintaining steady quiet breathing with zero speech."
                shot_body = s_body
            else:
                act_clause = compose_subject_clause(subj_lo, emo_act_en or clean_act)
                wide_lock = (
                    ", framed steadily from head to waist"
                    if eff_fr in ("half_body", "medium_shot", "stage_medium")
                    else ""
                )
                if ctrl_visual_clause:
                    shot_body = (
                        f"[Shot 1] {cam_prose} {lead} <Subject 1>, {ctrl_visual_clause}{wide_lock}, "
                        f"maintaining steady natural breathing with zero speech. {env_line}"
                    )
                else:
                    shot_body = (
                        f"[Shot 1] {cam_prose} {lead} {act_clause}{wide_lock}, maintaining steady natural breathing with zero speech. "
                        f"{env_line}"
                    )

        if eff_audio_mode == "asmr_raw":
            soundscape = "Ultra-crisp close-mic binaural ASMR foley capturing clear tactile squeezing, crackling, and subtle handling sounds with zero human speech and zero background music."
        elif clean_soundscape:
            soundscape = clean_soundscape.rstrip(".") + "."
        elif clean_sfx:
            soundscape = f"Quiet natural ambience featuring {clean_sfx}, with zero human speech."
        else:
            soundscape = env_profile["idle_soundscape"]

        end_ss.prev_was_speech = False
        return CompiledPrompt(
            prompt=(
                f"{header}{style_open}\n{shot_body}\n\n"
                f"overall_soundscape:\n{soundscape}\n\n"
                f"non_diegetic_music:\nN/A"
            ),
            body_en=f"[{prompt_state}] {clean_act}",
            camera_en=clean_cam,
            sfx_en=clean_sfx,
            prompt_state=prompt_state,
            route_tag="silent",
            has_sfx=bool(clean_sfx),
            uses_audio_ref=False,
            audio_mode="silent_or_foley",
            end_scene_state=end_ss,
            engine_extra={"stabilize_profile": stab_profile, "audio_mode": eff_audio_mode},
        )


def compile_warmup_h3_prompt(
    host: HostPackage,
    *,
    spoken_line: str = "",
    visual_cue: str = "",
    is_silent: bool = False,
    controls: LiveControlParams | None = None,
) -> str:
    """Clean one-shot H3 prompt compiler for boot warmup & OnlinePrefixEngine calibration."""
    compiler = H3PromptCompiler(host, controls=controls)
    ss = PhysicalSceneState(framing=host.visual.framing)
    beat = WindowBeat(
        say="" if is_silent else (spoken_line or host.default_opening_line()),
        action_en=visual_cue or "smiles naturally with steady eye contact and relaxed shoulders",
        turn_position=TurnPosition.SOLO,
        start_scene_state=ss,
        end_scene_state=ss,
        broadcast_state=BroadcastState.PRESENCE_IDLE.value if is_silent else BroadcastState.SOLO_TALK.value,
    )
    gov = GovernancePolicy(preset_id="warmup")
    res = compiler.compile(
        beat,
        scene_state=ss,
        voice_tone_en=host.vocal.timbre_en,
        governance=gov,
        window_id=0,
    )
    return res.prompt
