"""Genre & official MiniMax-H3 style skill routing (`routing.py`)."""

from __future__ import annotations

import re

STYLE_SKILL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("papercraft-stop-motion-explainer", ("papercraft", "stop motion", "stop-motion", "折纸", "纸艺", "定格动画", "剪纸")),
    ("paper-collage-explainer-generator", ("collage", "拼贴", "纸片科普")),
    ("3d-animation-short-generator", ("3d animation", "pixar", "3d animated", "cgi short", "3d动画", "三维动画", "皮克斯", "粘土")),
    ("handdrawn-live-video-generator", ("handdrawn", "hand-drawn", "sketch", "手绘", "漫画风", "水彩动画")),
    ("minimalist-product-ad-generator", ("product ad", "commercial", "perfume", "watch", "sneaker", "earbuds", "产品广告", "极简广告", "商业广告", "发布会")),
    ("brand-promo-video-generator", ("brand promo", "brand film", "宣传片", "品牌片", "企业宣传")),
    ("co-op-game-intro-generator", ("co-op game", "game trailer", "游戏宣传", "联机游戏", "双人游戏")),
    ("music-video-subtitle-generator", ("music video", "mv", "音乐录影带", "歌曲mv")),
)


def route_genre_and_skill(prompt: str, available_skills: list[str]) -> tuple[str, str]:
    """Deterministically route user prompt to `(genre, official_style_skill)`."""
    low = prompt.lower()
    for skill_name, keywords in STYLE_SKILL_RULES:
        if any(kw in low for kw in keywords):
            genre = skill_name.replace("-generator", "").replace("-", "_")
            return genre, (skill_name if skill_name in available_skills else "")
    if any(w in low for w in ("sci-fi", "mars", "cyberpunk", "space", "astronaut", "科幻", "火星", "赛博", "太空", "宇航员")):
        return "scifi_cinema", ""
    if any(w in low for w in ("documentary", "nature", "纪录片", "科普")):
        return "documentary", ""
    return "cinematic_drama", ""


