"""Single-Track Window-Native Core State & Plan Schema (`rh_infinite/agent/schema/window.py`).

Replaces the bloated v4 `plan.py` (which mixed `TurnDirective`, `BeatSpec`, `UtteranceDraft`,
`Boundary`, `TimelineUnit`, `CarryState`, and 4 dead posture fields). Every dataclass here is
actively read and written by the unified `WindowBrain` + `LiveAgentRuntime` + `EngineCompiler` track.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .events import PerceivedBundle


class BroadcastMode(str, Enum):
    PASSIVE = "passive"      # Living non-looping presence + organic reaction + breathable idle talk
    PROACTIVE = "proactive"  # Continuous host-led broadcast + instant audience pivot


class BroadcastState(str, Enum):
    PRESENCE_IDLE = "presence_idle"
    VIBE_QUIET = "vibe_quiet"
    SOLO_TALK = "solo_talk"
    DANMAKU_REPLY = "danmaku_reply"
    GIFT_THANK = "gift_thank"
    WELCOME_JOIN = "welcome_join"


class VisualExprState(str, Enum):
    CALM_PRESENCE = "CALM_PRESENCE"
    AFTERGLOW = "AFTERGLOW"
    WARM_CHAT = "WARM_CHAT"
    AMUSED = "AMUSED"
    GRATEFUL = "GRATEFUL"


class TurnPosition(str, Enum):
    """Exact window position within a conversational turn (replaces contradictory resumes/continues)."""

    SOLO = "solo"        # 1-window complete turn (fresh start + clean closed-lip finish)
    START = "start"      # Window 0 of a multi-window turn (fresh onset, stays open into next window)
    MIDDLE = "middle"    # Window 1..N-2 (natural continuation, stays open into next window)
    END = "end"          # Final window of a multi-window turn (natural continuation + clean finish)


FRAMING_LABELS: dict[str, str] = {
    "extreme_close_up": "Extreme close-up",
    "tight_close_up": "Tight close-up",
    "close_up": "Close-up",
    "medium_close_up": "Medium close-up",
    "medium_shot": "Medium shot",
    "half_body": "Half-body shot",
    "macro_tabletop": "Macro overhead tabletop close-up",
    "stage_medium": "Medium full-stage performance shot",
}


LIGHTING_PRESETS_EN: dict[str, str] = {
    "warm_soft": "warm golden ambient glow with soft romantic amber rim light",
    "dark_crimson": "dramatic darkened shadow backdrop with intense crimson accent rim light",
    "cyber_neon": "vibrant cyberpunk magenta and cyan neon rim lighting across shoulders and hair",
    "rain_stage": "dramatic concert spotlights cutting through heavy falling rain with glistening wet hair sheen",
    "daylight": "crisp neutral 5500K natural window daylight with accurate true-to-life skin color rendering",
    "office_cool": "clean cool-white 6000K office lighting showing crisp true-tone finish",
    "restaurant_warm": "cozy warm 3000K amber restaurant candlelight glow with soft golden bokeh",
}

WEATHER_FX_EN: dict[str, str] = {
    "rain": "heavy falling rain streaks with glistening droplets on hair and clothes",
    "snow": "gentle drifting snowflakes sparkling softly in the backlight",
    "petals": "soft pink cherry blossom petals drifting gracefully through the air",
    "sparks": "dazzling electric-blue glowing sparks drifting cleanly in the background",
}

LANGUAGE_TAG_MAP: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "fr": "French",
    "ja": "Japanese",
}


EMOTION_ACTIVE_THRESHOLD: int = 25
EMOTION_DRAMATIC_THRESHOLD: int = 65


@dataclass
class LiveControlParams:
    """Minimal irreducible human-UI inputs for the Live Agent Console (First Principles).

    Contains ONLY inputs that natural-language chat alone cannot express cleanly:
      1. Optional Reference Image 2 (`<Picture 2>`) hot-swap (`ref2_path/url/role/desc`)
      2. Optional continuous 5D interactive emotion sliders (`gentle | shy | jealous | dark | cute`, `0..100`)

    All scene semantics (framing/POV, lighting, weather, outfit, prop, stage backdrop, skin/makeup,
    language, speech rate, ASMR raw audio, BGM, persistence) are autonomously decided by the LLM Agent
    inside `PhysicalSceneState`!
    """

    ref2_path: str = ""                    # Active 2nd reference image absolute path on server
    ref2_url: str = ""                     # Web preview URL for 2nd reference image
    ref2_role: str = "auto"                # auto | outfit | prop | stage | makeup | general
    ref2_desc: str = ""                    # Optional short human hint of what <Picture 2> shows
    ref2_caption_en: str = ""              # Auto VLM factual English visual caption of <Picture 2>
    ref2_caption_zh: str = ""              # Auto VLM factual Chinese visual caption of <Picture 2>
    ref2_short_edge: int = 256             # Compact live budget (256x352 = 88 tokens -> RTF<0.94, canvas_hit=1.0)
    emotion_sliders: dict[str, int] = field(
        default_factory=lambda: {"gentle": 0, "shy": 0, "jealous": 0, "dark": 0, "cute": 0}
    )

    def copy(self) -> "LiveControlParams":
        return LiveControlParams(
            ref2_path=self.ref2_path,
            ref2_url=self.ref2_url,
            ref2_role=self.ref2_role,
            ref2_desc=self.ref2_desc,
            ref2_caption_en=self.ref2_caption_en,
            ref2_caption_zh=self.ref2_caption_zh,
            ref2_short_edge=self.ref2_short_edge,
            emotion_sliders=dict(self.emotion_sliders),
        )

    def merge_patch(self, patch: dict[str, Any] | None) -> "LiveControlParams":
        """Return a new validated `LiveControlParams` with partial updates applied."""
        if not patch or not isinstance(patch, dict):
            return self.copy()
        if patch.get("reset_all"):
            return LiveControlParams()
        nxt = self.copy()
        if isinstance(patch.get("emotion_sliders"), dict):
            sl = dict(nxt.emotion_sliders)
            for k in ("gentle", "shy", "jealous", "dark", "cute"):
                if k in patch["emotion_sliders"] and patch["emotion_sliders"][k] is not None:
                    try:
                        sl[k] = max(0, min(100, int(round(float(patch["emotion_sliders"][k])))))
                    except (TypeError, ValueError):
                        pass
            nxt.emotion_sliders = sl
        if patch.get("clear_ref2"):
            nxt.ref2_path = ""
            nxt.ref2_url = ""
            nxt.ref2_desc = ""
            nxt.ref2_caption_en = ""
            nxt.ref2_caption_zh = ""
            nxt.ref2_role = "auto"
        else:
            if "ref2_path" in patch and patch["ref2_path"] is not None:
                new_p = str(patch["ref2_path"]).strip()
                if new_p != nxt.ref2_path:
                    # Clear stale captions whenever a different Ref2 image is mounted
                    nxt.ref2_caption_en = ""
                    nxt.ref2_caption_zh = ""
                nxt.ref2_path = new_p
            if "ref2_url" in patch and patch["ref2_url"] is not None:
                nxt.ref2_url = str(patch["ref2_url"]).strip()
            if "ref2_desc" in patch and patch["ref2_desc"] is not None:
                nxt.ref2_desc = str(patch["ref2_desc"]).strip()[:200]
            if "ref2_caption_en" in patch and patch["ref2_caption_en"] is not None:
                nxt.ref2_caption_en = str(patch["ref2_caption_en"]).strip()[:220]
            if "ref2_caption_zh" in patch and patch["ref2_caption_zh"] is not None:
                nxt.ref2_caption_zh = str(patch["ref2_caption_zh"]).strip()[:200]
        if "ref2_role" in patch and patch["ref2_role"] is not None:
            rr = str(patch["ref2_role"]).strip().lower()
            if rr in ("auto", "outfit", "prop", "stage", "makeup", "general"):
                nxt.ref2_role = rr
        if "ref2_short_edge" in patch and patch["ref2_short_edge"] is not None:
            try:
                se = int(patch["ref2_short_edge"])
                if se in (256, 384, 512):
                    nxt.ref2_short_edge = se
            except (TypeError, ValueError):
                pass
        return nxt

    def has_ref2(self) -> bool:
        return bool(self.ref2_path.strip())

    def effective_ref2_desc_en(self) -> str:
        """Exact factual English description of `<Picture 2>` (prefers VLM caption, falls back to ASCII `ref2_desc`)."""
        c_en = (self.ref2_caption_en or "").strip().rstrip(".")
        if c_en and c_en.isascii():
            return c_en
        raw = (self.ref2_desc or "").strip().rstrip(".")
        return raw if (raw and raw.isascii()) else ""

    def effective_ref2_desc_zh(self) -> str:
        """Exact factual Chinese/display description of `<Picture 2>` for the Agent LLM."""
        c_zh = (self.ref2_caption_zh or "").strip().rstrip("。")
        c_en = (self.ref2_caption_en or "").strip().rstrip(".")
        raw = (self.ref2_desc or "").strip().rstrip("。.")
        if c_zh:
            if raw and raw not in c_zh and c_zh not in raw and len(raw) <= 40:
                return f"{c_zh}（指令：{raw}）"
            return c_zh
        return raw or c_en

    def inferred_ref2_role(self) -> str:
        """Infer semantic role of `<Picture 2>` when set to `auto` from user hint + VLM visual caption."""
        if not self.has_ref2():
            return ""
        if self.ref2_role and self.ref2_role != "auto":
            return self.ref2_role
        d = " ".join(x for x in (self.ref2_desc, self.ref2_caption_en, self.ref2_caption_zh) if x).lower()
        if any(k in d for k in ("stage", "beach", "cafe", "street", "room", "backdrop", "background", "舞台", "背景", "海滩", "咖啡", "场景")):
            return "stage"
        if any(k in d for k in ("lipstick", "makeup", "foundation", "blush", "shade", "口红", "妆", "试色", "粉底", "色号")):
            return "makeup"
        if any(k in d for k in ("strawberry", "grape", "ice", "cake", "cup", "prop", "item", "toy", "草莓", "葡萄", "冰", "蛋糕", "捏捏", "道具", "物品")):
            return "prop"
        if any(k in d for k in ("dress", "suit", "jacket", "gown", "lace", "outfit", "coat", "blouse", "shirt", "skirt", "top", "sweater", "hoodie", "vest", "bow", "衣", "裙", "衬衫", "西装", "礼服", "睡衣", "战甲", "穿搭")):
            return "outfit"
        return "general"

    def active_emotions(self) -> list[tuple[str, int]]:
        """Return all active emotion sliders (`>= EMOTION_ACTIVE_THRESHOLD`), sorted descending."""
        pairs = [(k, int(v)) for k, v in self.emotion_sliders.items() if int(v) >= EMOTION_ACTIVE_THRESHOLD]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        return pairs

    def dominant_emotion(self) -> tuple[str, int]:
        active = self.active_emotions()
        if active:
            return active[0]
        best_k, best_v = "", 0
        for k, v in self.emotion_sliders.items():
            iv = int(v)
            if iv > best_v:
                best_k, best_v = k, iv
        return best_k, best_v

    def is_emotion_active(self) -> bool:
        _, dom_v = self.dominant_emotion()
        return dom_v >= EMOTION_ACTIVE_THRESHOLD

    def has_dramatic_emotion(self) -> bool:
        """True only when emotion is intense enough to relax calm baseline framing/stability guards."""
        _, dom_v = self.dominant_emotion()
        return dom_v >= EMOTION_DRAMATIC_THRESHOLD

    def emotion_affect_bias(self) -> tuple[float, float, float, float, str]:
        """Compute continuous blended 4D affect offsets `(dv, da, dw, dp, mood_hint)` from active sliders."""
        active = self.active_emotions()
        if not active:
            return 0.0, 0.0, 0.0, 0.0, ""
        weights: dict[str, tuple[float, float, float, float]] = {
            "gentle": (+0.12, -0.10, +0.20, -0.05),
            "shy": (+0.06, +0.08, +0.10, +0.04),
            "jealous": (-0.18, +0.12, -0.10, +0.05),
            "dark": (-0.32, -0.08, -0.35, -0.25),
            "cute": (+0.18, +0.14, +0.15, +0.26),
        }
        label_map = {
            "gentle": "tender",
            "shy": "bashful",
            "jealous": "possessive",
            "dark": "intense",
            "cute": "playful",
        }
        dv = da = dw = dp = 0.0
        for k, v in active:
            s = max(0.0, min(1.0, float(v) / 100.0))
            wv, wa, ww, wp = weights.get(k, (0.0, 0.0, 0.0, 0.0))
            dv += wv * s
            da += wa * s
            dw += ww * s
            dp += wp * s
        dom_k, _ = active[0]
        return (
            max(-0.6, min(0.6, dv)),
            max(-0.6, min(0.6, da)),
            max(-0.6, min(0.6, dw)),
            max(-0.6, min(0.6, dp)),
            label_map.get(dom_k, ""),
        )

    def emotion_visual_cues_en(
        self,
        gender: str = "female",
        *,
        style: str = "live_action",
        allow_fantasy_props: bool = False,
    ) -> tuple[str, str, str, str]:
        """Continuous blended visual cues `(action_en, lighting_en, wearable_en, tone_en)` for active sliders.

        Grounded across all host styles (no unrequested wings/animal ears on realistic hosts).
        """
        poss = "his" if gender == "male" else "her"
        active = self.active_emotions()
        if not active:
            return "", "", "", ""

        def _tier(val: int) -> int:
            return 2 if val >= 75 else (1 if val >= 50 else 0)

        primary_map: dict[str, list[tuple[str, str, str]]] = {
            "gentle": [
                ("softens gaze with a faint warm smile", "", "gentle and softly warm"),
                ("smiles gently with warm affectionate eyes and relaxed shoulders", "soft warm golden ambient lighting", "gentle, warm, and softly reassuring"),
                ("leans warmly closer toward the lens with a deeply affectionate, tender gaze", "warm golden ambient glow with soft amber rim light", "soft, deeply tender, reassuring, and warmly intimate"),
            ],
            "shy": [
                ("shows a faint blush and glances briefly away with a small smile", "", "lightly shy and softly hesitant"),
                ("shows a noticeable blush across cheeks with shy glancing eyes and a soft tucked-in smile", "soft rosy warm ambient light", "shy, soft, and sweetly flustered"),
                (f"blushes visibly across cheeks and ear tips, glances shyly aside, and lightly raises one hand near {poss} mouth corner", "soft rosy warm ambient light", "soft, shy, slightly flustered, and bashfully sweet"),
            ],
            "jealous": [
                ("gives a brief wry pout with attentive narrowing eyes", "", "lightly teasing and subtly possessive"),
                ("narrows eyes with a cool wry pout and slightly tilted chin", "cool moody rim lighting", "cool, teasingly possessive, and slightly jealous"),
                ("drops the smile into a slightly furrowed brow and intense possessive gaze, leaning slowly closer toward the lens", "cool dramatic moody rim lighting", "low, cool, teasingly possessive, and slightly jealous"),
            ],
            "dark": [
                ("holds a calm, enigmatic, low-lidded gaze into the lens", "", "low, calm, and subtly enigmatic"),
                ("fixes an intense, darkly charismatic gaze straight into the lens with a faint smirk", "dramatic shadowed high-contrast studio lighting", "low, enigmatic, calm, and magnetic"),
                ("leans close toward the lens with a chillingly calm smirk and sharp steady gaze", "dramatic darkened shadow backdrop with subtle crimson rim glow", "low, hypnotic, intensely magnetic, and dangerously calm"),
            ],
            "cute": [
                ("gives a light playful head tilt with bright eyes", "", "bright, light, and playfully sweet"),
                ("tilts head playfully with sparkling eyes and an endearing grin", "bright soft warm studio glow", "playful, bright, and sweetly endearing"),
                ("tilts head adorably with big sparkling pleading eyes and a sweet playful pout", "bright soft pastel warm studio glow", "adorably soft, playful, sweet, and endearing"),
            ],
        }
        sec_nuance: dict[str, tuple[str, str]] = {
            "gentle": ("with gentle warmth in the eyes", "tender warmth"),
            "shy": ("with a faint shy blush", "a bashful touch"),
            "jealous": ("with a subtle teasing pout", "a teasing possessive edge"),
            "dark": ("with an enigmatic cool undertone", "a calm mysterious undertone"),
            "cute": ("with a playful bright spark", "a playful spark"),
        }

        dom_k, dom_v = active[0]
        rows = primary_map.get(dom_k)
        if not rows:
            return "", "", "", ""
        act_en, light_en, tone_en = rows[_tier(dom_v)]
        wear_en = ""

        # Blend secondary slider naturally whenever >= 40%
        if len(active) >= 2 and active[1][1] >= 40:
            sk = active[1][0]
            if sk in sec_nuance:
                sa, st = sec_nuance[sk]
                act_en = f"{act_en}, {sa}"
                tone_en = f"{tone_en}, with {st}"

        # Optional fantasy accessories ONLY when explicitly enabled on non-live-action hosts
        if allow_fantasy_props and style in ("3d_cg", "anime") and dom_v >= 85:
            if dom_k == "dark":
                wear_en = "shadowy dark feathered wings visible behind shoulders"
            elif dom_k == "cute":
                wear_en = "cute fluffy plush puppy ears atop head"

        return act_en, light_en, wear_en, tone_en

    def is_visual_active(self) -> bool:
        return bool(self.has_ref2() or self.has_dramatic_emotion())

    def to_llm_cue_note(self, *, is_en: bool = False) -> str:
        bits: list[str] = []
        if self.has_ref2():
            role = self.inferred_ref2_role()
            desc_en = self.effective_ref2_desc_en()
            desc_zh = self.effective_ref2_desc_zh()
            if is_en:
                detail = desc_en or self.ref2_desc or role
                bits.append(f"<Picture 2> mounted as <Subject 3> ({role} visual truth: {detail})")
            else:
                if desc_zh and desc_en and desc_en != desc_zh:
                    bits.append(f"<Picture 2> 已挂载为 <Subject 3>（{role}，画面实拍：{desc_zh} | EN: {desc_en}）")
                else:
                    bits.append(f"<Picture 2> 已挂载为 <Subject 3>（{role}：{desc_zh or desc_en or role}）")
        active_emo = [f"{k}={v}%" for k, v in self.active_emotions()]
        if active_emo:
            bits.append("emotion_panel(" + ",".join(active_emo) + ")")
        if not bits:
            return ""
        tag = "[Mounted Context]" if is_en else "[当前挂载上下文]"
        return f"{tag} " + " | ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref2_path": self.ref2_path,
            "ref2_url": self.ref2_url,
            "ref2_role": self.ref2_role,
            "ref2_desc": self.ref2_desc,
            "ref2_caption_en": self.ref2_caption_en,
            "ref2_caption_zh": self.ref2_caption_zh,
            "ref2_short_edge": self.ref2_short_edge,
            "emotion_sliders": dict(self.emotion_sliders),
        }

ORIENTATION_LABELS: dict[str, str] = {
    "front": "facing forward",
    "three_quarter_left": "turned three-quarters to the left",
    "three_quarter_right": "turned three-quarters to the right",
    "profile_left": "turned in a crisp 85-degree left side profile",
    "profile_right": "turned in a crisp 85-degree right side profile",
}

_EYEWEAR_KEYWORDS = ("glass", "sunglass", "shades", "goggle", "visor", "monocle", "spec")
_HEADWEAR_KEYWORDS = ("ear", "hat", "cap", "beret", "crown", "tiara", "headband", "hood", "beanie", "bow")
_NECKWEAR_KEYWORDS = ("scarf", "necklace", "choker", "tie", "collar", "ribbon")


def _describe_wearable(wearables: str, gender: str) -> str:
    """Category- & gender-aware wearable anchor phrase (never says 'wearing cat ears over her eyes'!)."""
    w = wearables.strip()
    lo = w.lower()
    poss = "his" if gender == "male" else "her"
    if any(k in lo for k in _EYEWEAR_KEYWORDS):
        return f"still wearing {w} over {poss} eyes"
    if any(k in lo for k in _HEADWEAR_KEYWORDS):
        return f"still wearing {w} on {poss} head"
    if any(k in lo for k in _NECKWEAR_KEYWORDS):
        return f"still wearing {w} around {poss} neck"
    return f"still wearing {w}"


@dataclass
class AffectState:
    """Continuous 4D emotional state stepped on EVERY aired window (drives voice tone & UI)."""

    valence: float = 0.72
    arousal: float = 0.45
    warmth: float = 0.78
    playfulness: float = 0.65
    mood_label: str = "warm"

    def voice_tone_en(
        self,
        *,
        base_arousal: float = 0.55,
        base_warmth: float = 0.80,
        timbre_en: str = "",
        tone_anchors: dict[str, str] | None = None,
    ) -> str:
        if tone_anchors and self.mood_label in tone_anchors and tone_anchors[self.mood_label].strip():
            return tone_anchors[self.mood_label].strip()
        poised = (base_arousal <= 0.52) or (base_warmth <= 0.75)
        if poised:
            mapping = {
                "playful": "crisp, lightly teasing, and poised at natural pace",
                "bright": "bright, articulate, and effortlessly composed",
                "tender": "low, warm, and unhurriedly calm",
                "reflective": "low, velvety, and composed at steady natural pace",
                "bashful": "soft, slightly shy, and warmly poised",
                "possessive": "low, cool, and teasingly composed",
                "intense": "low, hypnotic, calm, and intensely focused",
                "warm": "warm, crisp, and naturally poised at everyday pace",
            }
        else:
            mapping = {
                "playful": "bright, playful, and lively at natural pace",
                "bright": "warm, upbeat, and genuinely cheerful",
                "tender": "soft, gentle, and heartfelt",
                "reflective": "relaxed, calm, and softly conversational",
                "bashful": "soft, shy, and sweetly hesitant",
                "possessive": "low, cool, teasingly possessive, and attentive",
                "intense": "low, calm, magnetic, and deeply intense",
                "warm": "warm, crisp, and naturally conversational",
            }
        tone = mapping.get(self.mood_label, mapping["warm"])
        if timbre_en and self.mood_label == "warm":
            return f"{timbre_en.strip().rstrip('.')}, at steady natural pace"
        return tone

    def to_dict(self, **tone_kw: Any) -> dict[str, Any]:
        return {
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "warmth": round(self.warmth, 3),
            "playfulness": round(self.playfulness, 3),
            "mood_label": self.mood_label,
            "voice_tone_en": self.voice_tone_en(**tone_kw),
        }


@dataclass
class PhysicalSceneState:
    """Single source of truth for Agent-owned on-screen physical, linguistic & acoustic continuity."""

    framing: str = "medium_close_up"
    orientation: str = "front"
    held_prop: str = ""
    wearables: str = ""
    lighting_fx: str = ""
    outfit: str = ""                # Wardrobe swap (bounded TTL unless Agent sets `persist=True`)
    outfit_ttl: int = 0             # Remaining quiet idle windows before auto-reverting when `persist=False`
    fx_ttl: int = 0                 # Remaining windows for temporary makeup/lighting/close-up/prop FX when not mounted via Ref2
    stage_bg: str = ""              # Agent-driven scene / stage / weather backdrop shift
    skin_makeup: str = ""           # Agent-driven skin tone / cosmetic shade / split-face try-on
    persist: bool = False           # Agent decides whether current look/stage/makeup persists across idle
    language: str = ""              # Agent-driven dynamic spoken language override ("", "zh", "en", "fr", "ja")
    speech_rate: str = "normal"     # Agent-driven vocal pace ("slow" | "normal" | "fast")
    audio_mode: str = "standard"    # Agent-driven audio pipeline mode ("standard" | "asmr_raw")
    posture: str = "facing forward upright with relaxed shoulders"
    prev_was_speech: bool = False

    def copy(self) -> "PhysicalSceneState":
        return PhysicalSceneState(
            framing=self.framing,
            orientation=self.orientation,
            held_prop=self.held_prop,
            wearables=self.wearables,
            lighting_fx=self.lighting_fx,
            outfit=self.outfit,
            outfit_ttl=self.outfit_ttl,
            fx_ttl=self.fx_ttl,
            stage_bg=self.stage_bg,
            skin_makeup=self.skin_makeup,
            persist=self.persist,
            language=self.language,
            speech_rate=self.speech_rate,
            audio_mode=self.audio_mode,
            posture=self.posture,
            prev_was_speech=self.prev_was_speech,
        )

    def has_transient_fx(self, default_framing: str = "medium_close_up") -> bool:
        """True when temporary try-on makeup, lighting override, prop, wearable, or framing override is active."""
        return (
            (self.framing != default_framing)
            or (self.orientation != "front")
            or bool(self.held_prop.strip())
            or bool(self.wearables.strip())
            or bool(self.lighting_fx.strip())
            or bool(self.skin_makeup.strip())
        )

    def baseline(
        self,
        default_framing: str = "medium_close_up",
        *,
        keep_outfit: bool = True,
        keep_voice_mode: bool = False,
    ) -> "PhysicalSceneState":
        keep_persisted = bool(keep_outfit and self.persist)
        keep_o = bool(keep_outfit and self.outfit.strip() and (self.outfit_ttl > 0 or self.persist))
        keep_fx = bool(keep_outfit and (self.persist or self.fx_ttl > 0))
        keep_voice = bool(keep_voice_mode and self.persist)
        return PhysicalSceneState(
            framing=self.framing if keep_fx else default_framing,
            orientation=self.orientation if keep_persisted else "front",
            held_prop=self.held_prop if keep_persisted else "",
            wearables=self.wearables if keep_fx else "",
            lighting_fx=self.lighting_fx if keep_fx else "",
            outfit=self.outfit if keep_o else "",
            outfit_ttl=self.outfit_ttl if keep_o else 0,
            fx_ttl=self.fx_ttl if (keep_fx and not self.persist) else 0,
            stage_bg=self.stage_bg if keep_persisted else "",
            skin_makeup=self.skin_makeup if keep_fx else "",
            persist=self.persist if keep_persisted else False,
            language=self.language if keep_voice else "",
            speech_rate=self.speech_rate if keep_voice else "normal",
            audio_mode=self.audio_mode if keep_voice else "standard",
            posture="facing forward upright with relaxed shoulders",
            prev_was_speech=self.prev_was_speech,
        )

    def is_non_default(self, default_framing: str = "medium_close_up") -> bool:
        """True when a stunt or active scene/makeup/lighting/prop override is on screen."""
        return (
            (self.framing != default_framing)
            or (self.orientation != "front")
            or bool(self.held_prop.strip())
            or bool(self.wearables.strip())
            or bool(self.lighting_fx.strip())
            or bool(self.stage_bg.strip())
            or bool(self.skin_makeup.strip())
        )

    def to_anchor_en(self, default_framing: str = "medium_close_up", *, gender: str = "female") -> str:
        """Frame-0 continuity anchor clause for H3 / Realita compilers (gender- & category-aware)."""
        parts: list[str] = []
        if self.framing != default_framing:
            if self.framing in ("tight_close_up", "extreme_close_up"):
                parts.append("already positioned very close in a tight close-up")
            else:
                parts.append(f"framed in a {FRAMING_LABELS.get(self.framing, 'medium close-up').lower()}")
        if self.orientation != "front":
            parts.append(ORIENTATION_LABELS.get(self.orientation, "facing forward"))
        if self.outfit.strip():
            parts.append(f"wearing {self.outfit.strip()}")
        if self.skin_makeup.strip():
            parts.append(f"showing {self.skin_makeup.strip()}")
        if self.wearables.strip():
            parts.append(_describe_wearable(self.wearables, gender))
        if self.held_prop.strip():
            parts.append(f"still holding {self.held_prop.strip()} in view")
        if self.stage_bg.strip():
            parts.append(f"in {self.stage_bg.strip()}")
        if self.lighting_fx.strip():
            parts.append(f"bathed in {self.lighting_fx.strip()}")
        if not parts:
            return self.posture.strip() or "facing forward upright with relaxed shoulders"
        return ", ".join(parts)

    def to_prompt_summary(self, default_framing: str = "medium_close_up") -> str:
        """Compact state summary passed inside ephemeral UserCue."""
        bits = [f"framing={self.framing}", f"orientation={self.orientation}"]
        if self.outfit.strip():
            bits.append(f"outfit={self.outfit.strip()}")
        if self.skin_makeup.strip():
            bits.append(f"skin_makeup={self.skin_makeup.strip()}")
        if self.held_prop.strip():
            bits.append(f"prop={self.held_prop.strip()}")
        if self.wearables.strip():
            bits.append(f"wearables={self.wearables.strip()}")
        if self.stage_bg.strip():
            bits.append(f"stage_bg={self.stage_bg.strip()}")
        if self.lighting_fx.strip():
            bits.append(f"lighting={self.lighting_fx.strip()}")
        if self.language:
            bits.append(f"lang={self.language}")
        if self.speech_rate != "normal":
            bits.append(f"speech_rate={self.speech_rate}")
        if self.audio_mode != "standard":
            bits.append(f"audio_mode={self.audio_mode}")
        if self.persist:
            bits.append("persist=true")
        if (not self.is_non_default(default_framing)) and (not self.outfit.strip()) and (not self.language) and self.speech_rate == "normal" and self.audio_mode == "standard":
            return "default_portrait"
        return ", ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "framing": self.framing,
            "orientation": self.orientation,
            "held_prop": self.held_prop,
            "wearables": self.wearables,
            "lighting_fx": self.lighting_fx,
            "outfit": self.outfit,
            "outfit_ttl": self.outfit_ttl,
            "fx_ttl": self.fx_ttl,
            "stage_bg": self.stage_bg,
            "skin_makeup": self.skin_makeup,
            "persist": self.persist,
            "language": self.language,
            "speech_rate": self.speech_rate,
            "audio_mode": self.audio_mode,
            "posture": self.posture,
            "prev_was_speech": self.prev_was_speech,
        }


@dataclass
class PresenceBeat:
    """One living non-looping closed-lip idle beat generated on the shared WindowBrain KV prefix."""

    action_en: str
    summary_en: str
    thought: str
    shot_en: str = ""
    expr_state: str = VisualExprState.CALM_PRESENCE.value
    mood: str = "calm_warm"
    epoch: int = 0
    origin_window_id: int = 0
    llm_s: float = 0.0
    start_scene_state: PhysicalSceneState | None = None
    end_scene_state: PhysicalSceneState | None = None
    exits_stunt: bool = False


@dataclass
class WindowBeat:
    """One window-native audiovisual beat (1 beat == 1 rendered video window)."""

    say: str
    action_en: str
    turn_position: TurnPosition = TurnPosition.SOLO
    next_action: str = "pause"               # "continue" | "pause"
    camera_en: str = ""
    sfx_en: str = ""
    # Optional S4+ Official H3 direct-authored audiovisual fields (empty -> legacy compiler path)
    shot_en: str = ""
    style_en: str = ""
    env_retention_en: str = ""
    soundscape_en: str = ""
    bgm_en: str = ""
    is_stunt_mode: bool = False
    is_revert_origin: bool = False
    start_scene_state: PhysicalSceneState | None = None
    end_scene_state: PhysicalSceneState | None = None
    hold_end_state: bool = False
    broadcast_state: str = BroadcastState.DANMAKU_REPLY.value
    expr_state: str = VisualExprState.WARM_CHAT.value
    mood: str = "amused"
    topic: str = ""
    thought: str = ""
    bundle: PerceivedBundle | None = None
    win_in_turn: int = 0
    window_dur_s: float = 2.833
    pred_speech_s: float = 0.0
    lead_s: float = 0.12
    tail_s: float = 0.30
    chars: int = 0
    fast_onset: bool = False
    is_audience: bool = True
    llm_s: float = 0.0
    policy_flag: str = ""
    action_source: str = "window_brain"
    critique_notes: tuple[str, ...] = ()
    # Commit-on-Air payload (committed to WindowBrain._history ONLY when actually aired!)
    pending_history_user: str = ""
    pending_history_assistant: str = ""
    skip_history_commit: bool = False

    @property
    def is_speech(self) -> bool:
        return bool(self.say.strip())

    @property
    def has_more_in_turn(self) -> bool:
        return self.turn_position in (TurnPosition.START, TurnPosition.MIDDLE)


@dataclass
class ActiveTurnContext:
    """Live continuation cursor enabling 0ms hidden parallel window-by-window deepening."""

    turn_id: int
    epoch: int
    host_id: str
    bundle: PerceivedBundle | None
    broadcast_state: str
    depth: str               # "quick" | "casual" | "deep" | "idle_talk"
    max_windows: int
    windows_emitted: int = 0
    spoken_so_far: list[str] = field(default_factory=list)
    policy_flag: str = ""
    policy_note: str = ""
    topic_label: str = ""
    is_audience: bool = True
    done: bool = False
    # Plan-Once Multi-Beat queue: pre-generated beats popped in 0ms by continue_turn_window()
    planned_beats: list[WindowBeat] = field(default_factory=list)


@dataclass
class RenderPlan:
    """Engine-ready audiovisual window plan emitted by `LiveAgentRuntime.next_plan()`."""

    window_id: int
    audio_mode: str                         # "on_screen_speech" | "silent_or_foley"
    uses_audio_ref: bool
    spoken_line: str
    chars: int
    pred_speech_s: float
    lead_s: float
    tail_s: float
    window_s: float
    turn_position: str                      # "solo" | "start" | "middle" | "end"
    has_more_in_turn: bool
    prompt: str                             # Engine-native compiled prompt (H3 Ref2VA or Realita motion_text)
    body_en: str
    camera_en: str
    sfx_en: str
    expr_state: str
    prompt_state: str
    route_tag: str
    broadcast_mode: str
    broadcast_state: str
    chapter: str
    topic_note: str
    thought: str
    affect: dict[str, Any]
    event: dict[str, Any] | None = None
    has_sfx: bool = False
    fast_onset: bool = False
    end_scene_state: dict[str, Any] | None = None
    policy_flag: str = ""
    engine_extra: dict[str, Any] = field(default_factory=dict)

    def to_engine_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "audio_mode": self.audio_mode,
            "uses_audio_ref": self.uses_audio_ref,
            "spoken_line": self.spoken_line,
            "chars": self.chars,
            "pred_speech_s": self.pred_speech_s,
            "lead_s": self.lead_s,
            "tail_s": self.tail_s,
            "window_s": self.window_s,
            "turn_position": self.turn_position,
            "has_more_in_turn": self.has_more_in_turn,
            "resumes": self.turn_position in ("middle", "end"),
            "is_cutoff": False,
            "prompt": self.prompt,
            "body_en": self.body_en,
            "camera_en": self.camera_en,
            "sfx_en": self.sfx_en,
            "expr_state": self.expr_state,
            "prompt_state": self.prompt_state,
            "route_tag": self.route_tag,
            "broadcast_mode": self.broadcast_mode,
            "broadcast_state": self.broadcast_state,
            "chapter": self.chapter,
            "topic_note": self.topic_note,
            "thought": self.thought,
            "affect": self.affect,
            "event": self.event,
            "has_sfx": self.has_sfx,
            "fast_onset": self.fast_onset,
            "end_scene_state": self.end_scene_state,
            "policy_flag": self.policy_flag,
            "engine_extra": self.engine_extra,
        }


@dataclass
class AgentTrace:
    """Structured per-window audit record written to `agent_trace.jsonl` and exposed to Web Studio."""

    ts: float
    window_id: int
    session_version: int
    host_id: str
    engine: str
    broadcast_mode: str
    broadcast_state: str
    prompt_state: str
    route_tag: str
    audio_mode: str
    turn_position: str
    spoken_line: str
    chars: int
    pred_speech_s: float
    lead_s: float
    tail_s: float
    window_s: float
    llm_s: float
    action_source: str
    body_en: str
    camera_en: str
    sfx_en: str
    affect: dict[str, Any]
    end_scene_state: dict[str, Any]
    critique_notes: list[str]
    policy_flag: str
    event_summary: str
    room_silent_s: float
    prompt_preview: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "window_id": self.window_id,
            "session_version": self.session_version,
            "host_id": self.host_id,
            "engine": self.engine,
            "broadcast_mode": self.broadcast_mode,
            "broadcast_state": self.broadcast_state,
            "prompt_state": self.prompt_state,
            "route_tag": self.route_tag,
            "audio_mode": self.audio_mode,
            "turn_position": self.turn_position,
            "spoken_line": self.spoken_line,
            "chars": self.chars,
            "pred_speech_s": round(self.pred_speech_s, 3),
            "lead_s": round(self.lead_s, 3),
            "tail_s": round(self.tail_s, 3),
            "window_s": round(self.window_s, 3),
            "llm_s": round(self.llm_s, 3),
            "action_source": self.action_source,
            "body_en": self.body_en,
            "camera_en": self.camera_en,
            "sfx_en": self.sfx_en,
            "affect": self.affect,
            "end_scene_state": self.end_scene_state,
            "critique_notes": self.critique_notes,
            "policy_flag": self.policy_flag,
            "event_summary": self.event_summary,
            "room_silent_s": round(self.room_silent_s, 2),
            "prompt_preview": self.prompt_preview,
        }
