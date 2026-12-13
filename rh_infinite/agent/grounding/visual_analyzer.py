"""VLM-powered visual grounding analyzer: converts ANY uploaded portrait image into a `VisualAnchor` & `host.yaml`."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from rh_infinite.common.env_loader import get_llm_env, load_dotenv_if_present

from ..schema.host import MotionEnvelope, VisualAnchor

ANALYZER_PROMPT = """Inspect this livestream reference portrait carefully and extract strict grounded visual facts as pure JSON (no markdown fence).
Rules:
- Describe ONLY what is truly visible in the photograph (hair, eyes, outfit, accessories, lighting, time of day, setting).
- NEVER mention phones, cameras, livestream UI, text overlays, or watermarks in `subject_en`, `environment_en`, `scene_desc_en`, or `soundscape_en`.
- `framing` must be one of: "close_up", "medium_close_up", "half_body".
- `time_of_day` must be one of: "daytime_sunny", "daytime_cloudy", "dusk_evening", "night_outdoor", "indoor_warm", "indoor_bright".

Output strict JSON:
{
  "framing": "close_up",
  "time_of_day": "daytime_sunny",
  "subject_en": "concise English description of the person's appearance & outfit (no leading 'a' omitted)",
  "environment_en": "concise English description of the visible environment & lighting",
  "retention_env_en": "<Subject 2> (appears in [Shot 1]): fully_preserved - ...",
  "scene_desc_en": "One concise sentence describing the candid scene.",
  "soundscape_en": "Natural ambient soundscape matching this exact setting.",
  "visible_world_zh": ["4-6 concise Chinese visual facts visibly present"],
  "forbidden_world_zh": ["4-6 concise Chinese elements clearly NOT present (e.g. opposite time of day, non-existent props/outfits)"]
}"""


def analyze_image_to_visual_anchor(
    image_path: str | Path,
    *,
    width: int = 640,
    height: int = 1152,
    relay_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_s: float = 20.0,
) -> VisualAnchor:
    """Analyze a reference portrait via an OpenAI-compatible multimodal VLM into a `VisualAnchor`."""
    load_dotenv_if_present()
    env = get_llm_env()
    eff_url = (relay_url or env["base_url"]).rstrip("/")
    if not eff_url.endswith("/chat/completions"):
        eff_url = f"{eff_url}/chat/completions"
    eff_key = api_key if api_key is not None else env["api_key"]
    eff_model = model if model is not None else env["model"]

    p = Path(image_path)
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    payload: dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ANALYZER_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.2,
        "max_tokens": 550,
    }
    if eff_model:
        payload["model"] = eff_model
    headers = {"Content-Type": "application/json"}
    if eff_key:
        headers["Authorization"] = f"Bearer {eff_key}"

    req = urllib.request.Request(
        eff_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"].strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    s_i, e_i = txt.find("{"), txt.rfind("}")
    obj: dict[str, Any] = json.loads(txt[s_i : e_i + 1])

    framing = str(obj.get("framing", "close_up"))
    shot_prefix = (
        "[Shot 1] Close-up of <Subject 1>."
        if framing == "close_up"
        else "[Shot 1] Medium close-up of <Subject 1>."
    )
    env_deg = 10 if framing == "close_up" else 14
    return VisualAnchor(
        ref_image_path=str(p),
        width=width,
        height=height,
        framing=framing,
        time_of_day=str(obj.get("time_of_day", "daytime_sunny")),
        subject_en=str(obj["subject_en"]).strip().rstrip("."),
        environment_en=str(obj["environment_en"]).strip().rstrip("."),
        retention_env_en=str(
            obj.get("retention_env_en", "<Subject 2> (appears in [Shot 1]): fully_preserved - scene kept crisp.")
        ).strip(),
        scene_desc_en=str(obj.get("scene_desc_en", "Candid portrait in natural light.")).strip(),
        shot_prefix_en=shot_prefix,
        soundscape_en=str(obj.get("soundscape_en", "Natural soft ambient room/outdoor breeze.")).strip(),
        visible_world_zh=tuple(str(x) for x in obj.get("visible_world_zh", ())),
        forbidden_world_zh=tuple(str(x) for x in obj.get("forbidden_world_zh", ())),
        motion_envelope=MotionEnvelope(allow_head_turn_deg=env_deg, allow_hand_near_face=False),
    )


def scaffold_host_yaml(
    host_id: str,
    host_name: str,
    anchor: VisualAnchor,
    ref_audio_path: str,
    *,
    out_path: str | Path,
) -> Path:
    """Emit a clean starter `host.yaml` from a VLM-extracted `VisualAnchor`."""
    doc = {
        "host_id": host_id,
        "display_title": f"{host_name} · {anchor.aspect_label()} Live Studio",
        "prefix_pt_hint": "",
        "persona": {
            "name": host_name,
            "role_summary_zh": "真实松弛、有网感、反应快、擅长接弹幕和给情绪价值的真人陪伴主播",
            "background_zh": f"当前正在现场开启实时聊天直播（画面可见：{'、'.join(anchor.visible_world_zh[:4])}）。",
            "traits_zh": [
                "真诚接地气，像真实头部陪伴主播一样自然唠嗑",
                "看到弹幕立刻点名念昵称正面接梗，收到礼物真心开心致谢",
                "公屏安静时自在暖场，边分享日常趣事边留互动钩子",
            ],
            "base_affect": {"valence": 0.78, "arousal": 0.60, "warmth": 0.82, "playfulness": 0.72},
            "broadcast_style": {
                "viewer_group_terms": ["大家", "刚刷进来的小伙伴", "公屏上的宝"],
                "use_nicknames": True,
                "short_sentence_bias": True,
                "hook_interval_s": 34.0,
            },
            "ambient_cues": [
                ["现场状态", "顺着此刻眼前真实环境聊聊感受，问问公屏大家现在都在哪儿干嘛"],
                ["日常吐槽", "聊一个真实好笑的生活乌龙或小强迫症，看公屏有没有同款"],
            ],
            "fallback_lines": [
                ["暖场招呼", "哈喽刚刷进来的小伙伴，你们这会儿都在干嘛呀？"],
            ],
            "init_thought_zh": "刚开播状态挺好，先笑着跟直播间大家打个招呼暖暖场。",
            "init_log_zh": "[0:00] (刚开启实时互动直播，镜头正对着自然微笑的你)",
        },
        "visual": {
            "ref_image_path": anchor.ref_image_path,
            "width": anchor.width,
            "height": anchor.height,
            "framing": anchor.framing,
            "time_of_day": anchor.time_of_day,
            "subject_en": anchor.subject_en,
            "environment_en": anchor.environment_en,
            "retention_env_en": anchor.retention_env_en,
            "scene_desc_en": anchor.scene_desc_en,
            "shot_prefix_en": anchor.shot_prefix_en,
            "soundscape_en": anchor.soundscape_en,
            "visible_world_zh": list(anchor.visible_world_zh),
            "forbidden_world_zh": list(anchor.forbidden_world_zh),
            "motion_envelope": {
                "allow_head_turn_deg": anchor.motion_envelope.allow_head_turn_deg,
                "allow_hand_near_face": anchor.motion_envelope.allow_hand_near_face,
                "allowed_cues": list(anchor.motion_envelope.allowed_cues),
            },
        },
        "vocal": {
            "ref_audio_path": ref_audio_path,
            "timbre_en": "a clear, warm, natural young female Mandarin voice",
            "speech_s_per_char": 0.174,
            "speech_overhead_s": 0.07,
            "safe_max_chars_finish": 20,
            "safe_max_chars_cutoff": 22,
            "ambient_bed_db": -45.0,
            "ambient_floor_db": -66.0,
        },
    }
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dst
