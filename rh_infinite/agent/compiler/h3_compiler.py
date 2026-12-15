"""Unified 4-State Duration-Matched MiniMax-H3 Ref2VA Prompt Compiler (`rh_infinite/agent/compiler/h3_compiler.py`).

Unifies continuous window-agnostic human speech with MiniMax-H3's official static-camera single-take
prompt grammar (`ref-en.txt` + `base-en.txt`) AND Action-Time Conservation (filling all 4.25s cleanly
at natural 1.0x real-time speed so H3 NEVER falls into slow-motion or stiff mannequin posture!):
  1. `SOFT_ONSET`    : Brisk, natural transition from closed lips into lively 1.0x speech + dynamic tail fill.
  2. `FLOW_RESUME`   : Uninterrupted mid-sentence continuation with animated head/eye/shoulder cadence.
  3. `PAUSED_ONSET`  : Concrete multi-beat pre-speech physical reaction filling the 0.85–1.85s pause at 1.0x.
  4. `PRESENCE_IDLE` : 4-beat closed-loop real-time beach/nightmarket micro-choreography filling all 4.25s
                       at natural 1.0x speed (starts & lands upright facing forward for seamless f6->f7!).

Camera vs. Human Decoupling:
  - CAMERA = locked (`static close-up shot with no cut`, exact framing of `<Picture 1>`).
  - HUMAN  = alive at normal 1.0x speed (ZERO `"head and shoulders steady"`, ZERO slow-motion freeze adverbs).
"""

from __future__ import annotations

import re

from ..schema.host import HostPackage
from ..schema.plan import PackedWindow
from .choreographer import MotionChoreographer, genderize_en
from .firewall import sanitize_spoken_zh, sanitize_visual_intent
from .posture import VisualPostureTracker


class H3PromptCompiler:
    """Compiles a `PackedWindow` + `HostPackage` into a 4.25s-matched, real-time H3 Ref2VA prompt."""

    def __init__(self, host: HostPackage, *, idle_window_s: float = 4.25) -> None:
        self.host = host
        self.idle_window_s = float(idle_window_s)
        self.posture = VisualPostureTracker()
        self.choreographer = MotionChoreographer(host)

    def compile(self, win: PackedWindow) -> tuple[str, str]:
        """Backward-compatible helper returning `(prompt, action_summary)`."""
        prompt, action_summary, _ = self.compile_detailed(win)
        return prompt, action_summary

    def compile_detailed(self, win: PackedWindow) -> tuple[str, str, str]:
        """Compile `(prompt, action_summary, prompt_state)` with full duration-matched 1.0x choreography."""
        v = self.host.visual
        lang = self.host.persona.language
        gender = self.host.persona.gender
        lang_tag = "English" if lang == "en" else "Chinese"
        poss = "his" if gender == "male" else "her"
        style_prefix = v.style_prefix_en or "Live-action"
        say = sanitize_spoken_zh(win.say, language=lang)
        is_speech = win.audio_mode == "on_screen_speech" and bool(say)

        # Decouple STATIC CAMERA from EXPRESSIVE SUBJECT (camera stays steady -> zero background warp;
        # subject moves freely & expressively at 1x real-time speed driven by LLM `visual_intent_en` or host YAML!)
        style_lead = "" if style_prefix.lower() == "live-action" else f"{style_prefix}, "
        subj_pron = "He" if gender == "male" else "She"
        subj_lo = "he" if gender == "male" else "she"
        if win.is_first_window:
            shot_anchor = (
                f"[Shot 1] {style_lead}Static medium close-up shot with no cut matching <Picture 1>'s scene and lighting; "
                "<Subject 1> moves naturally and expressively at 1x real-time speed."
            )
        else:
            shot_anchor = (
                f"[Shot 1] {style_lead}Uninterrupted static medium close-up shot matching <Picture 1>'s scene and lighting with no cut; "
                "<Subject 1> moves naturally and expressively at 1x real-time speed."
            )

        # Pure pass-through of LLM / event visual action (enforcing ONLY structural & YAML invariants!)
        custom_action = sanitize_visual_intent(
            win.visual_intent_en,
            envelope=v.motion_envelope,
            is_silent=(not is_speech),
            max_words=52 if (not is_speech) else 38,
        )
        if custom_action.lower().startswith("relaxes with lips"):
            custom_action = ""
        custom_action_g = genderize_en(custom_action, gender) if custom_action else ""

        if is_speech:
            tone = win.voice_tone_en or "warm, lively, and conversational"
            beats = self.choreographer.next_speech_choreography(
                win.expr_state,
                resumes=win.resumes,
                lead_s=win.lead_s,
                tail_s=win.tail_s,
                continues=win.continues,
            )
            onset_g = genderize_en(beats["onset"], gender)
            body_g = genderize_en(beats["body"], gender)
            tail_g = genderize_en(beats["tail"], gender)
            env_g = genderize_en(self.choreographer.env_motion_clause, gender)
            summary_g = custom_action_g if custom_action_g else genderize_en(beats["summary_cue"], gender)
            parts: list[str] = []

            # Select exact physical boundary state: FLOW_RESUME | PAUSED_ONSET | SOFT_ONSET | TURN_FLOW
            prev_pose = (self.posture.state.end_posture_en or "").strip()
            if win.resumes:
                prompt_state = "FLOW_RESUME"
                speak_head = f"Continuing mid-sentence without interruption, directly on the next word with zero filler, <Subject 1> (S1) speaks via <Audio 1> ({tone}): "
            elif win.lead_s >= 0.85:
                prompt_state = "PAUSED_ONSET"
                speak_head = f"{onset_g} <Subject 1> (S1) speaks via <Audio 1> ({tone}): "
            elif win.prev_closed_lip:
                prompt_state = "SOFT_ONSET"
                if prev_pose and ("left" in prev_pose.lower() or "right" in prev_pose.lower() or "down" in prev_pose.lower() or "away" in prev_pose.lower()):
                    speak_head = f"Turning smoothly back forward from {genderize_en(prev_pose, gender)}, {onset_g} <Subject 1> (S1) speaks via <Audio 1> ({tone}): "
                else:
                    speak_head = f"From {poss} closed-lip smile, {onset_g} <Subject 1> (S1) speaks via <Audio 1> ({tone}): "
            else:
                prompt_state = "TURN_FLOW"
                speak_head = f"Continuing naturally after a quick breath, {onset_g} <Subject 1> (S1) speaks via <Audio 1> ({tone}): "

            # Official H3 dialogue tag + continuous `<cutoff>` physics (ONLY at real punctuation!)
            if win.continues:
                parts.append(f"{speak_head}<d>[{lang_tag}] {say}<cutoff></d> Speech continues past the clip.")
            else:
                parts.append(f"{speak_head}<d>[{lang_tag}] {say}</d>")

            # Honor LLM-planned action directly when present; fallback to neutral conversational cadence
            if custom_action_g:
                parts.append(f"While speaking, {subj_lo} {custom_action_g.rstrip('.')}, moving fluidly at 1x real-time pace.")
            else:
                parts.append(f"{body_g}.")

            # Duration-matched post-speech tail choreography + explicit post-speech silence guard (kills tail garble!)
            if tail_g:
                parts.append(tail_g)
            if (not win.continues) and win.tail_s >= 0.65:
                parts.append(f"Then {subj_lo} closes {poss} lips silently with zero extra speech.")

            # Real-time 1.0x background visual anchor
            if env_g:
                parts.append(env_g)

            delivery = " ".join(parts)
            prompt = (
                f"{self.host.shared_prefix_speech()}\n"
                f"summary:\n[reference generation + audio reference] Static medium close-up, no cut: <Subject 1> {summary_g}.\n\n"
                f"retention_analysis:\n"
                f"<Subject 1> ([Shot 1]): fully_preserved.\n"
                f"{v.retention_env_en}\n"
                f"<Audio 1>: reference - timbre for <Subject 1>.\n\n"
                f"detailed_description:\n"
                f"{shot_anchor} {delivery}\n\n"
                f"overall_soundscape:\n"
                f"{v.soundscape_en}\n\n"
                f"non_diegetic_music:\nN/A"
            )
            action_summary = f"[{prompt_state}] {summary_g}"
            self.posture.commit(action_summary, is_speech=True, continues=win.continues)
            self.posture.state.end_posture_en = "facing forward warmly engaged with relaxed shoulders"
            return prompt, action_summary, prompt_state

        # State 4: PRESENCE_IDLE / PRESENCE_AFTERGLOW (Embodied continuous multi-window presence!)
        used_afterglow = bool(win.afterglow or self.posture.prev_was_speech)
        prompt_state = "PRESENCE_AFTERGLOW" if used_afterglow else "PRESENCE_IDLE"
        if custom_action_g:
            start_pose = genderize_en(
                (win.start_posture_en or self.posture.state.end_posture_en or "facing forward comfortably").strip(),
                gender,
            )
            end_pose = genderize_en((win.end_posture_en or "").strip(), gender)
            env_g = genderize_en(self.choreographer.env_motion_clause, gender)
            act_body = custom_action_g.rstrip(".")
            if act_body and act_body[0].isupper() and (len(act_body) == 1 or act_body[1].islower()):
                act_body = act_body[0].lower() + act_body[1:]
            # True cross-window embodiment continuity: NO forced "settles back smiling forward" reset!
            end_clause = f" {subj_pron} finishes {end_pose}." if end_pose else ""
            idle_desc_g = (
                f"Continuing smoothly from {start_pose}, {subj_lo} {act_body} at natural 1x human speed.{end_clause} "
                f"{env_g}"
            ).strip()
            raw_sum = sanitize_visual_intent(
                win.presence_summary_en, envelope=v.motion_envelope, is_silent=True, max_words=18
            )
            if raw_sum and not raw_sum.lower().startswith("relaxes with lips"):
                idle_summary_g = genderize_en(raw_sum, gender)
            else:
                idle_summary_g = " ".join(custom_action_g.split()[:14]).rstrip(" .,;")
            next_end_posture = end_pose or start_pose
        else:
            idle_desc, idle_summary = self.choreographer.next_idle_choreography(
                afterglow=used_afterglow, mood=win.mood, window_s=self.idle_window_s
            )
            idle_desc_g = genderize_en(idle_desc, gender)
            idle_summary_g = genderize_en(idle_summary, gender)
            next_end_posture = self.choreographer.current_posture_desc(gender=gender)
        # Silent-window speech-verb firewall: strip any accidental speaking/talking cues from `scene_desc_en`
        # so MiniMax-H3 NEVER hallucinates off-script babble during PRESENCE_IDLE!
        silent_scene_desc = re.sub(
            r"\b(?:speaking|talking|chatting|saying|conversing)\b[^.,;]*",
            "",
            v.scene_desc_en,
            flags=re.IGNORECASE,
        )
        silent_scene_desc = re.sub(r"\s{2,}", " ", silent_scene_desc).strip(" ,;")
        if silent_scene_desc and not silent_scene_desc.endswith("."):
            silent_scene_desc += "."
        delivery = f"<Subject 1> does not speak and keeps {poss} lips naturally closed. {idle_desc_g}"
        prompt = (
            f"{self.host.shared_prefix_silent()}\n"
            f"summary:\n[reference generation] Static medium close-up, no cut: "
            f"<Subject 1> {idle_summary_g}.\n\n"
            f"retention_analysis:\n"
            f"<Subject 1> ([Shot 1]): fully_preserved - identity, outfit, scene.\n"
            f"{v.retention_env_en}\n\n"
            f"detailed_description:\n"
            f"{style_prefix}, {silent_scene_desc}\n"
            f"{shot_anchor} {delivery}\n\n"
            f"overall_soundscape:\n"
            f"{v.soundscape_en}\n\n"
            f"non_diegetic_music:\nN/A"
        )
        action_summary = f"[{prompt_state}] {idle_summary_g}"
        self.posture.commit(action_summary, is_speech=False, continues=False)
        self.posture.state.end_posture_en = next_end_posture
        return prompt, action_summary, prompt_state
