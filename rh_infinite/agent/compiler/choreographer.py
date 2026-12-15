"""Event-Time Calibrated Real-Streamer Presence & Speech Kinematics (`rh_infinite/agent/compiler/choreographer.py`).

First-Principles Physics of MiniMax-H3 (4.25s Fixed-Horizon Audiovisual Generation):
  1. **Event-Time Conservation (`v_rendered ~ sum(visible_event_durations) / 4.25s`)**:
     - `< 1.5s` of concrete visible transitions (abstract mood prose like "stays at ease / unhurried /
       faintly / almost imperceptibly") forces H3 into **0.25x floating slow-motion**!
     - `> 6.0s` of theatrical stunts crammed into 4.25s produces a **frantic NPC gymnastics loop**!
     - **Golden 1.0x Zone**: EXACTLY **3 ordinary, non-theatrical, visibly observable real-streamer
       micro-transitions** per 4.25s silent window (~1.4s each = 4.2s -> crisp 1.0x everyday speed!).
  2. **Authentic Live-Camera Human Behavior (NOT Gymnastics Loops)**:
     - Eyes dropping slightly to scan the chat area -> smile naturally relaxing to neutral -> looking back
       up to the lens with a crisp blink and warm smile; casual lip press; holding a comfortable slight
       head tilt across consecutive windows (`prev_posture -> end_posture`) instead of snapping upright!
  3. **Strict Dual Ban**:
     - ZERO slow-motion adverbs (`unhurried`, `gently`, `softly`, `faintly`, `imperceptibly`, `slowly`,
       `calm`, `stays at ease`, `remains`, `resting`).
     - ZERO acoustic wind/breath triggers (`breeze`, `wind`, `gust`, `foam`, `exhales`, `sighs`, `laughs audibly`).
"""

from __future__ import annotations

import random
import re

from ..schema.host import HostPackage
from ..schema.plan import VisualExprState

_MALE_PRONOUN_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bShe\b"), "He"),
    (re.compile(r"\bshe\b"), "he"),
    (re.compile(r"\bHer\b"), "His"),
    (re.compile(r"\bher\b"), "his"),
    (re.compile(r"\bHerself\b"), "Himself"),
    (re.compile(r"\bherself\b"), "himself"),
)


def genderize_en(text: str, gender: str) -> str:
    """Adapt choreography pronouns cleanly for male vs female hosts (zero mutation on female hosts)."""
    if not text or str(gender).lower() != "male":
        return text
    out = text
    for pat, repl in _MALE_PRONOUN_SUBS:
        out = pat.sub(repl, out)
    return out


POSTURE_DESC: dict[str, str] = {
    "centered": "facing straight ahead upright",
    "attentive": "facing forward slightly engaged",
    "soft_left": "with her head angled lightly to the left",
    "soft_right": "with her head angled lightly to the right",
}


def _env_visual_only_clause(host: HostPackage) -> str:
    """Short purely VISUAL scene lighting/backdrop detail — ZERO acoustic wind or beach leaks!"""
    if host.visual.ambient_light_en:
        s = host.visual.ambient_light_en.strip().rstrip(".")
        return (s[0].upper() + s[1:] + ".") if s else ""
    if host.visual.time_of_day.startswith("daytime"):
        return "Clean natural daylight holds evenly across the scene."
    return "Warm ambient light holds steadily in the background."


def _bg_visual_tail(host: HostPackage) -> str:
    if host.visual.ambient_light_en:
        s = host.visual.ambient_light_en.strip().rstrip(".")
        return (s[0].lower() + s[1:]) if s else "clean natural lighting holds in the background"
    if host.visual.time_of_day.startswith("daytime"):
        return "clean natural daylight holds evenly in the background"
    return "warm ambient light holds steadily in the background"


class MotionChoreographer:
    """Continuous multi-window 1.0x event-calibrated real-streamer presence & speech planner."""

    def __init__(self, host: HostPackage, *, seed: int = 2026) -> None:
        self.host = host
        self._rng = random.Random(seed)
        self._env_clause = _env_visual_only_clause(host)
        self._posture: str = "centered"
        self._hold_windows: int = 0
        self._since_glance: int = 2
        self._idle_step: int = 0
        self._afterglow_step: int = 0
        self._speech_step: int = 0
        self._cue_bag: list[str] = []
        self._last_cue: str = ""

    @property
    def env_motion_clause(self) -> str:
        return self._env_clause

    @property
    def current_posture(self) -> str:
        return self._posture

    def current_posture_desc(self, *, gender: str = "female") -> str:
        return genderize_en(POSTURE_DESC.get(self._posture, POSTURE_DESC["centered"]), gender)

    def _draw_nonrepeating_cue(self, cues: tuple[str, ...]) -> str:
        if not self._cue_bag:
            bag = list(cues)
            self._rng.shuffle(bag)
            if len(bag) > 1 and bag[-1] == self._last_cue:
                bag[0], bag[-1] = bag[-1], bag[0]
            self._cue_bag = bag
        chosen = self._cue_bag.pop()
        self._last_cue = chosen
        return chosen

    def _choose_next_idle_beat(self) -> tuple[str, str, str]:
        """Choose `(prev_posture, end_posture, real_streamer_behavior)` with cross-window continuity."""
        prev = self._posture
        self._since_glance += 1

        # Rare organic off-side look (~once every 5-7 silent windows, 21-30s)
        if self._since_glance >= 6 and self._rng.random() < 0.50:
            self._since_glance = 0
            end_p = "centered" if prev != "centered" else self._rng.choice(("soft_left", "soft_right"))
            self._posture = end_p
            self._hold_windows = 0
            return prev, end_p, "ambient_glance"

        # If holding a slight head tilt, keep it naturally for 1 more window (~55%) OR shift back!
        if prev in ("soft_left", "soft_right"):
            if self._hold_windows < 1 and self._rng.random() < 0.55:
                self._hold_windows += 1
                kind = self._rng.choice(("scan_chat", "candid_rest", "candid_thought"))
                return prev, prev, kind
            end_p = self._rng.choice(("centered", "attentive"))
            self._posture = end_p
            self._hold_windows = 0
            return prev, end_p, "posture_shift"

        roll = self._rng.random()
        if roll < 0.34:
            end_p = "attentive"
            kind = "scan_chat"
        elif roll < 0.62:
            end_p = "centered"
            kind = "candid_rest"
        elif roll < 0.84:
            end_p = self._rng.choice(("soft_left", "soft_right"))
            kind = "posture_shift"
        else:
            end_p = prev
            kind = "candid_thought"

        self._hold_windows = 0 if end_p != prev else self._hold_windows + 1
        self._posture = end_p
        return prev, end_p, kind

    def next_idle_choreography(self, *, afterglow: bool, mood: str = "calm_warm", window_s: float = 4.25) -> tuple[str, str]:
        """Return `(event-calibrated 1.0x real-streamer description, short summary)` — ZERO slow-mo, ZERO stunts, ZERO wind!

        Scales transition count with `window_s` to conserve 1.0x speed:
          - `window_s >= 3.4s` (T=37 / 4.25s): 3 ordinary micro-transitions (~1.4s each).
          - `window_s < 3.4s`  (T=27 / 2.83s or T=22 / 2.125s): 2 ordinary micro-transitions (~1.1-1.4s each).
        """
        bg = _bg_visual_tail(self.host)
        prev_p = self._posture
        is_short = float(window_s) < 3.4

        if afterglow:
            end_p = "centered" if prev_p != "centered" else self._rng.choice(("centered", "attentive"))
            self._posture = end_p
            self._hold_windows = 0
            self._afterglow_step += 1
            if is_short:
                desc = (
                    f"Right as her last word finishes, she closes her lips cleanly with an ordinary blink at 1x speed. "
                    f"Then her shoulders loosen naturally as she settles into an easy closed-lip smile {POSTURE_DESC[end_p]} as {bg}."
                )
                return desc, "closing her lips cleanly after speaking and settling into an easy smile"
            if mood in ("amused", "grateful", "playful"):
                desc = (
                    f"Right as her final syllable finishes, she closes her lips cleanly into a lingering amused grin "
                    f"and blinks twice at ordinary pace. Next, her eyes drop briefly downward to scan the lower center "
                    f"while her shoulders loosen naturally after speaking. Then she lifts her gaze straight back ahead, "
                    f"blinks once, and settles into a warm closed-lip smile {POSTURE_DESC[end_p]} as {bg}."
                )
            else:
                desc = (
                    f"As her last word finishes, she closes her lips cleanly and blinks once at normal pace. "
                    f"Next, her eyes dip briefly downward across the lower center as if checking for replies while her "
                    f"posture loosens. Then she brings her eyes straight back forward with an ordinary blink and a "
                    f"warm closed-lip smile {POSTURE_DESC[end_p]} as {bg}."
                )
            return desc, "closing her lips after speaking, glancing down to check for replies, and smiling back ahead"

        prev_p, end_p, kind = self._choose_next_idle_beat()
        i = self._idle_step
        self._idle_step += 1
        start_pose = POSTURE_DESC[prev_p]
        end_pose = POSTURE_DESC[end_p]

        # Offline / cold-start fallback ONLY (when async `PresenceArcPlanner` queue is empty):
        # Mix organic unposed human stillness/gaze shifts (~50%) with shuffled non-repeating host cues (~50%)
        # so even without an LLM, passive presence NEVER degenerates into a rigid modulo-N loop!
        yaml_cues = tuple(c.strip().rstrip(".") for c in self.host.visual.motion_envelope.allowed_cues if c.strip())
        if yaml_cues and (i % 2 == 1):
            cue = self._draw_nonrepeating_cue(yaml_cues)
            cue_lc = cue[0].lower() + cue[1:] if cue else cue
            if is_short:
                desc = (
                    f"Continuing from {start_pose}, she {cue_lc} naturally at 1x speed, "
                    f"ending comfortably with closed lips {end_pose} as {bg}."
                )
            else:
                desc = (
                    f"Continuing from {start_pose}, she blinks cleanly and {cue_lc} naturally at 1x speed. "
                    f"Next, her shoulders loosen comfortably as she eases out of the motion with closed lips. "
                    f"Then she blinks once, holding {end_pose} as {bg}."
                )
            return desc, cue_lc

        if is_short:
            # 2 ordinary visible micro-transitions (~1.1-1.4s each -> crisp 1.0x speed on 2.1-2.8s short idle windows!)
            short_variants = (
                (
                    f"Starting {start_pose}, she blinks cleanly and drops her eyes slightly downward to scan across "
                    f"the lower center at normal 1x speed. Then she lifts her eyes straight back ahead with an ordinary "
                    f"blink and a friendly closed-lip smile {end_pose} as {bg}.",
                    "glancing down briefly and looking back ahead with an easy smile",
                ),
                (
                    f"Starting {start_pose}, she blinks naturally and lets her smile relax into an unposed neutral "
                    f"mouth while shifting her shoulders lightly at 1x speed. Then the corners of her closed lips lift "
                    f"cleanly back into a warm smile {end_pose} as {bg}.",
                    "relaxing her smile naturally and warming back into a friendly smile",
                ),
                (
                    f"Starting {start_pose}, she blinks once cleanly and angles her chin lightly with a candid amused "
                    f"expression at normal 1x speed. Then she blinks again and settles into an everyday closed-lip smile "
                    f"{end_pose} as {bg}.",
                    "blinking naturally with a candid expression and settling into an everyday smile",
                ),
            )
            return short_variants[i % len(short_variants)]

        if kind == "scan_chat":
            variants = (
                (
                    f"Starting {start_pose}, she blinks cleanly and drops her eyes slightly downward to scan across "
                    f"the lower center at normal 1x speed. Next, her smile relaxes into a neutral attentive mouth as "
                    f"her eyes track left to right, and her eyebrows lift slightly in ordinary interest. Then she lifts "
                    f"her gaze straight back forward, blinks once crisply, and curves her closed lips into an easy smile "
                    f"{end_pose} as {bg}."
                ),
                (
                    f"Picking up {start_pose}, she lowers her gaze slightly toward the lower foreground as if reading "
                    f"along quietly, blinking once normally. Next, she tilts her chin down a tiny fraction, presses "
                    f"her closed lips together thoughtfully, and scans across with focused eyes. Then she raises her "
                    f"eyes back straight ahead with a natural blink and a friendly closed-lip smile {end_pose} as {bg}."
                ),
            )
            return variants[i % len(variants)], "dropping her eyes to read below, relaxing thoughtfully, and looking back up smiling"

        if kind == "candid_rest":
            variants = (
                (
                    f"Starting {start_pose}, she blinks naturally and lets her polite smile relax into an ordinary "
                    f"unposed neutral mouth at 1x speed. Next, she shifts her shoulder weight slightly, presses her "
                    f"closed lips together briefly, and blinks once while looking ahead. Then the corners of her mouth "
                    f"lift cleanly back into a candid everyday smile {end_pose} as {bg}."
                ),
                (
                    f"From {start_pose}, she blinks cleanly once and relaxes her cheeks from a grin into a natural "
                    f"everyday resting expression. Next, she takes a light ordinary breath that moves her shoulders "
                    f"slightly and flicks her eyes briefly downward then up. Then she blinks again and warms back into "
                    f"an easy closed-lip smile {end_pose} as {bg}."
                ),
            )
            return variants[i % len(variants)], "letting her smile relax to neutral, shifting comfortably, and warming back into a smile"

        if kind == "posture_shift":
            if end_p == "soft_left":
                shift_act = "shifts her shoulder weight and angles her head lightly to the left"
            elif end_p == "soft_right":
                shift_act = "shifts her shoulder weight and angles her head lightly to the right"
            else:
                shift_act = "shifts her shoulders loosely and brings her head comfortably back upright"
            desc = (
                f"Starting {start_pose}, she blinks cleanly and {shift_act} at natural 1x human speed. "
                f"Next, her eyes dip briefly downward to check the lower foreground while her mouth relaxes to a "
                f"candid neutral curve, followed by an ordinary blink. Then she lifts her eyes right back ahead "
                f"with a friendly closed-lip half-smile, keeping {end_pose} as {bg}."
            )
            return desc, "shifting her shoulder and head posture naturally, glancing down briefly, and looking back ahead"

        if kind == "candid_thought":
            desc = (
                f"Starting {start_pose}, she blinks twice cleanly and tips her chin slightly as a passing thought "
                f"crosses her mind at normal 1x speed. Next, a genuine amused grin widens her closed lips and "
                f"crinkles the outer corners of her eyes as she gives one small casual nod. Then her grin eases back "
                f"to an everyday closed-lip smile with a crisp blink {end_pose} as {bg}."
            )
            return desc, "blinking naturally, breaking into a brief amused smile with a small nod, and settling ahead"

        # Rare organic `ambient_glance` (~once every 25s)
        side = "right" if (i % 2 == 0) else "left"
        desc = (
            f"Starting {start_pose}, she blinks once cleanly and shifts her gaze casually off to the {side} past "
            f"the frame at ordinary 1x speed. Next, she watches off to the {side} for a natural beat, squinting "
            f"lightly in the bright sunlight with a relaxed closed-lip half-smile. Then she brings her eyes right "
            f"back ahead, blinks once, and settles {end_pose} as {bg}."
        )
        return desc, "casually looking off to the side for a moment and returning her eyes ahead"

    def next_speech_choreography(
        self,
        expr_state: str,
        *,
        resumes: bool,
        lead_s: float,
        tail_s: float,
        continues: bool,
    ) -> dict[str, str]:
        """Return grounded 1.0x human conversational kinematics + event-calibrated post-speech tail."""
        key = expr_state if expr_state in SPEECH_ONSET_BEATS else VisualExprState.WARM_CHAT.value
        i = self._speech_step
        self._speech_step += 1

        if not continues:
            self._posture = "centered"
            self._hold_windows = 0

        if resumes:
            onset = ""
            body = FLOW_RESUME_BODY_BEATS[i % len(FLOW_RESUME_BODY_BEATS)]
        elif lead_s >= 0.85:
            onset = PAUSED_ONSET_BEATS[i % len(PAUSED_ONSET_BEATS)]
            body = SPEECH_BODY_BEATS[key][i % len(SPEECH_BODY_BEATS[key])]
        else:
            onset = SPEECH_ONSET_BEATS[key][i % len(SPEECH_ONSET_BEATS[key])]
            body = SPEECH_BODY_BEATS[key][i % len(SPEECH_BODY_BEATS[key])]

        tail = "" if continues else build_speech_tail_choreography(tail_s, step_i=i)
        summary_map = {
            VisualExprState.WARM_CHAT.value: "talking at natural 1x conversational speed with lively eyes and organic nods",
            VisualExprState.BRIGHT_SMILE.value: "talking warmly at 1x pace with a bright smile and natural head emphasis",
            VisualExprState.AMUSED_CHUCKLE.value: "speaking playfully at 1x pace with crinkled amused eyes and natural tilts",
            VisualExprState.CURIOUS_LISTEN.value: "talking attentively at 1x pace with lifted brows and engaged eyes",
            VisualExprState.SOFT_EMPATHY.value: "speaking candidly at 1x pace with sincere nods and warm eyes",
            VisualExprState.GRATEFUL_BEAM.value: "talking happily at 1x pace with bright delighted eyes and warm nods",
        }
        return {
            "onset": onset,
            "body": body,
            "tail": tail,
            "summary_cue": summary_map[key],
        }


SPEECH_ONSET_BEATS: dict[str, tuple[str, ...]] = {
    VisualExprState.WARM_CHAT.value: (
        "she blinks cleanly, warms her smile, parts her lips, and",
        "her eyes engage ahead with a quick blink as she parts her lips and",
    ),
    VisualExprState.BRIGHT_SMILE.value: (
        "her eyes brighten with a crisp blink as she parts her lips and",
        "a cheerful smile lifts her cheeks as she parts her lips and",
    ),
    VisualExprState.AMUSED_CHUCKLE.value: (
        "her eyes crinkle with amusement and lifted brows as she parts her lips and",
        "an amused grin curves her lips as she tilts lightly, parts her lips, and",
    ),
    VisualExprState.CURIOUS_LISTEN.value: (
        "her brows lift curiously with bright eyes as she parts her lips and",
        "she blinks attentively ahead, parts her lips cleanly, and",
    ),
    VisualExprState.SOFT_EMPATHY.value: (
        "her eyes warm with a sincere quick nod as she parts her lips and",
        "she angles her head lightly with candid warmth, parts her lips, and",
    ),
    VisualExprState.GRATEFUL_BEAM.value: (
        "her face lights up happily with crinkled eyes as she parts her lips and",
        "a bright delighted smile spreads as she parts her lips and",
    ),
}

PAUSED_ONSET_BEATS: tuple[str, ...] = (
    "She blinks twice, lifts her brows with an amused tilt, then parts her lips and",
    "She gives a quick amused smile and light nod, then parts her lips and",
)

SPEECH_BODY_BEATS: dict[str, tuple[str, ...]] = {
    VisualExprState.WARM_CHAT.value: (
        "She speaks at lively 1x conversational speed with natural nods, crisp blinks, and loose shoulders",
        "Her head and brows move naturally on emphasized words with bright eyes at 1x pace",
    ),
    VisualExprState.BRIGHT_SMILE.value: (
        "She speaks upbeatedly at 1x pace with bright smiles, crisp nods, and ordinary blinks",
        "Her expression stays animated at 1x speed with natural conversational head movement",
    ),
    VisualExprState.AMUSED_CHUCKLE.value: (
        "She speaks playfully at 1x pace with crinkled amused eyes, light tilts, and crisp blinks",
        "Her brows bounce expressively with genuine humor and natural nods at 1x speed",
    ),
    VisualExprState.CURIOUS_LISTEN.value: (
        "She speaks inquisitively at 1x pace with lifted brows, light tilts, and crisp blinks",
        "Her posture stays engaged at 1x speed with natural conversational micro-movements",
    ),
    VisualExprState.SOFT_EMPATHY.value: (
        "She speaks candidly at 1x pace with sincere nods, crisp blinks, and warm eyes",
        "Her brows and shoulders move naturally with genuine warmth at 1x speed",
    ),
    VisualExprState.GRATEFUL_BEAM.value: (
        "She speaks happily at 1x pace with bright delighted eyes, warm smiles, and lively nods",
        "Her face beams expressively with crisp blinks and upbeat conversational rhythm",
    ),
}

FLOW_RESUME_BODY_BEATS: tuple[str, ...] = (
    "Continuing smoothly at 1x conversational cadence, she adds natural nods, crisp blinks, and loose shoulders",
    "Keeping her 1x speaking flow uninterrupted, she accents phrases with light tilts and ordinary blinks",
)


def build_speech_tail_choreography(tail_s: float, *, step_i: int) -> str:
    """Fill post-speech silent tail with exact 1.0x ordinary real-streamer events (ZERO slow-mo freeze!)."""
    if tail_s < 0.45:
        return ""
    if tail_s < 1.15:
        opts = (
            "Finishing cleanly, she closes her lips into a warm smile and blinks once.",
            "Right after her last word, she closes her lips with a light nod and crisp blink.",
        )
        return opts[step_i % len(opts)]
    if tail_s < 1.95:
        opts = (
            "Finishing cleanly, she closes her lips smiling, glances down briefly to check replies, then looks back ahead.",
            "As her line ends, she closes her lips with a light nod, blinks once, shifts comfortably, and smiles ahead.",
        )
        return opts[step_i % len(opts)]
    opts = (
        "Finishing early, she closes her lips smiling and blinks once. Next, her eyes dip down to check replies, then lift back ahead smiling.",
        "Ending early, she closes her lips with a casual nod and blink. Next, she glances down briefly, then looks back ahead smiling.",
    )
    return opts[step_i % len(opts)]
