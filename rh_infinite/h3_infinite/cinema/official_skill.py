"""Official MiniMax-H3 Skill Loader & Rule Distiller (`rh_infinite/h3_infinite/cinema/official_skill.py`).

Loads official prompt & style skills from `<repo_root>/skills/`:
  - Core prompt skill: `h3-prompt-writing` (`SKILL.md`, `references/ref-en.txt`, `references/base-en.txt`)
  - 8 Official style skills:
      * `3d-animation-short-generator`
      * `brand-promo-video-generator`
      * `co-op-game-intro-generator`
      * `handdrawn-live-video-generator`
      * `minimalist-product-ad-generator`
      * `music-video-subtitle-generator`
      * `paper-collage-explainer-generator`
      * `papercraft-stop-motion-explainer`

Provides concise, token-budgeted rule injections for MasterDirector v4.1 and live prompt compilers
so every generated 4.25s window prompt conforms 100% to MiniMax's official H3 specification.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rh_infinite.common.kernel_loader import SKILLS_DIR

DEFAULT_SKILLS_ROOT = SKILLS_DIR

# Official camera vocabulary directly from `h3-prompt-writing/references/base-en.txt` §4.3
OFFICIAL_CAMERA_MOTIONS = (
    "Static Shot",
    "Push In",
    "Pull Out",
    "Zoom In",
    "Zoom Out",
    "Pan Left",
    "Pan Right",
    "Truck Left",
    "Truck Right",
    "Tilt Up",
    "Tilt Down",
    "Pedestal Up",
    "Pedestal Down",
    "Arc Shot",
    "Tracking Shot",
    "Shake Slightly",
    "Shake Strongly",
    "POV",
    "Roll Clockwise",
    "Roll Counterclockwise",
)

OFFICIAL_CAMERA_MODIFIERS = (
    "with small amplitude",
    "with large amplitude",
    "at slow speed",
    "at fast speed",
)

# Official `ref-en.txt` §4.1 visible retention markers
OFFICIAL_RETENTION_MARKERS = (
    "fully_preserved",
    "partially_preserved",
    "attribute_transfer",
    "weak_reference",
)


@dataclass
class OfficialSkillPack:
    skills_root: Path
    available_skills: list[str]
    has_core_prompt_skill: bool

    def get_core_prompt_rules_block(self, *, english_rewrite: bool = True) -> str:
        """Distilled high-signal contract from official `h3-prompt-writing/references/{ref,base}-en.txt`."""
        lang_rule = (
            "Write all descriptive fields in crisp natural English; preserve the original language "
            "ONLY inside `dialogue_text` / `spoken_dialogue` and on-screen signage in double quotes."
            if english_rewrite
            else "Keep all descriptive fields in clean Simplified Chinese matching bilingual training."
        )
        cam_vocab = (
            "Motion = {Static Shot, Push In, Pull Out, Zoom In, Zoom Out, Pan Left/Right, Truck Left/Right, "
            "Tilt Up/Down, Pedestal Up/Down, Arc Shot, Tracking Shot, Shake Slightly, POV}; "
            "Modifiers = {with large amplitude, at fast speed} (use slow/deliberate speed ONLY when the user explicitly requests slow or epic pacing, never as generic filler)."
            if english_rewrite
            else "请严格用自然中文表达官方运镜维度（严禁夹杂英文单词）：运动类型 = {固定镜头、推镜、拉远、左摇、右摇、左移、右移、上仰、下俯、环绕运镜、跟拍镜头、轻微手持晃动、第一视角}；幅度与速度 = {小幅度、大幅度、缓慢、快速}。"
        )
        return (
            "[OFFICIAL MINIMAX-H3 PROMPT SKILL RULES (`h3-prompt-writing`: `base-en.txt` + `ref-en.txt`)]\n"
            f"1. Language Contract: {lang_rule}\n"
            f"2. Official 3D Camera Vocabulary (embed naturally in prose, NEVER stack labels): {cam_vocab} "
            "(Omit medium amplitude / normal speed by default; do NOT default to slow motion unless explicitly requested.)\n"
            "3. Official Shot Cutting (`base-en.txt` §4.2 & `ref-en.txt` §5.1): Editing and shot cuts are NATIVELY supported! "
            "Use inter-window `CUT` for angle/location/wardrobe/editorial cuts, AND use intra-window cuts "
            "`[Shot 2] At 00:02.500, the camera cuts to ...` (or `the shot cuts to / transitions to / switches to`) "
            "whenever a window covers 2 brisk montage or coverage shots. `[Shot 1]` has NO timestamp; `At MM:SS.mmm` "
            "is used ONLY at `[Shot N]` (N>=2) cut headers, NEVER mid-sentence inside a single shot!\n"
            "4. Dialogue, Cross-Cut Audio & Punctuation Hygiene: Use `<d>[English|Chinese] ...</d>` for spoken lines, "
            "preserving exact user dialogue verbatim and ending with basic `.`, `?`, `!` (or `。`, `？`, `！`). "
            "Use `<scenetrans>` + `continues seamlessly across the cut` when speech spans a cut. "
            "Only off-screen voiceover forces closed lips on visible characters; never force closed lips on natural smiling/laughing shots.\n"
            "5. Soundscape & Music Separation: `overall_soundscape` contains ONLY ambient & physical action sounds "
            "(wind, rain, footsteps, fabric, laughter, engine, breathing) — NEVER dialogue. "
            "Set `non_diegetic_music: N/A` when no music is requested (or for distilled 4-8 step DiT runs where score is post-mixed).\n"
            "6. Real-Time 24fps Kinetic Pacing & Spatial Grounding: Fill each window with lively, continuous real-time 24fps "
            "physical motion, tactile material textures, and foreground-to-background parallax. When 2+ subjects appear together, "
            "anchor their screen-left / screen-right / foreground / background positions and 3D facing explicitly to prevent identity duplication or wrong facing.\n"
            "7. Continuity vs Cut Discipline: Inside a `CONTINUE` chain, inherit the exact ending pose, 3D orientation, motion vector, and camera trajectory "
            "from the preceding window (`StartState(W_k) == EndState(W_{k-1})`) with identical lighting/style. "
            "When the user requests an unbroken orbital/push-in/tracking shot, keep `CONTINUE` and progress framing smoothly step-by-step; "
            "when the user requests separate shots, locations, outfits, or abrupt angle/scale jumps, use `CUT`!\n"
        )

    def load_style_skill_excerpt(self, skill_name: str, *, lang: str = "en", max_chars: int = 2400) -> str:
        """Load an official style-specific skill (e.g. `minimalist-product-ad-generator`) if installed."""
        skill_dir = self.skills_root / skill_name
        if not skill_dir.is_dir():
            raise FileNotFoundError(
                f"Official style skill {skill_name!r} not found under {self.skills_root}. "
                f"Available: {self.available_skills}"
            )
        fname = "SKILL.cn.md" if (lang == "zh" and (skill_dir / "SKILL.cn.md").is_file()) else "SKILL.md"
        text = (skill_dir / fname).read_text(encoding="utf-8")
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated official skill excerpt]"
        return f"[OFFICIAL STYLE SKILL: {skill_name}]\n{text}"


def load_official_h3_skills(skills_root: str | Path | None = None) -> OfficialSkillPack:
    """Discover installed official MiniMax-H3 skills."""
    root = Path(skills_root) if skills_root else DEFAULT_SKILLS_ROOT
    if not root.is_dir():
        return OfficialSkillPack(skills_root=root, available_skills=[], has_core_prompt_skill=False)
    names = sorted(
        d.name for d in root.iterdir() if d.is_dir() and ((d / "SKILL.md").is_file() or (d / "SKILL.cn.md").is_file())
    )
    has_core = (root / "h3-prompt-writing" / "references" / "ref-en.txt").is_file()
    return OfficialSkillPack(skills_root=root, available_skills=names, has_core_prompt_skill=has_core)
