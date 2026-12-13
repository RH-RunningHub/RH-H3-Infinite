"""Pydantic API Contracts for RH-H3-Infinite Dual-Engine Demo Web Studio (`rh_infinite/demo_web/models.py`)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EngineSelectReq(BaseModel):
    engine: Literal["h3", "realita"] = "h3"
    gpus: Literal[1, 4, 8] | None = None


class SendEventReq(BaseModel):
    type: str = "chat"  # chat | gift | silent | join
    text: str = ""
    nickname: str = ""
    user_id: str = ""
    gift_name: str = ""
    count: int = 1
    note: str = ""
    is_returning_fan: bool = False


class ModeReq(BaseModel):
    mode: str  # passive | proactive


class AddSinkReq(BaseModel):
    protocol: str = "rtmp"  # rtmp | rtmps | srt | hls
    url: str
    sink_id: str | None = None


class RecordReq(BaseModel):
    action: str = "start"  # start | stop
    filename: str | None = None


class PersonaPatchReq(BaseModel):
    name: str | None = None
    display_title: str | None = None
    role_summary: str | None = None
    background: str | None = None
    language: str | None = None
    locale: str | None = None
    scene_tag: str | None = None
    idle_chapter: str | None = None
    idle_thought: str | None = None
    idle_feed_label: str | None = None
    afterglow_feed_label: str | None = None
    input_placeholder: str | None = None


class SwitchSessionReq(BaseModel):
    host: str | None = None
    width: int = Field(default=0, ge=0, le=2048)
    height: int = Field(default=0, ge=0, le=2048)
    ref_image: str | None = None
    ref_audio: str | None = None
    sparse_attn: str | None = None  # auto | on | off
    persona_patch: dict | None = None
