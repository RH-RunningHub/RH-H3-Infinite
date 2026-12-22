"""Pydantic API Contracts for RH-H3-Infinite Dual-Engine Demo Web Studio (`rh_infinite/demo_web/models.py`)."""

from __future__ import annotations

from typing import Any, Literal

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
    value_tier: str = ""  # "" | small | normal | high | super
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
    ref2_image: str | None = None
    ref2_role: str | None = None
    ref2_desc: str | None = None
    sparse_attn: str | None = None  # auto | on | off
    persona_patch: dict | None = None


class LiveControlsReq(BaseModel):
    """Minimal irreducible human-UI controls: Reference Image 2 hot-swap & optional emotion sliders."""

    ref2_path: str | None = None
    ref2_url: str | None = None
    ref2_role: str | None = None  # auto | outfit | prop | stage | makeup | general
    ref2_desc: str | None = None
    ref2_short_edge: int | None = None
    emotion_sliders: dict[str, int] | None = None
    clear_ref2: bool = False
    reset_all: bool = False
    trigger_agent: bool = False
    revert_to_origin: bool = False


class GovernanceUpdateReq(BaseModel):
    preset: str | None = None
    patch: dict[str, Any] | None = None


class AgentConfigPatchReq(BaseModel):
    patch: dict[str, Any]


class HostPatchReq(BaseModel):
    patch: dict[str, Any]
    persist: bool = True


class HostCloneReq(BaseModel):
    new_host_id: str
    overrides: dict[str, Any] | None = None


class HostValidateReq(BaseModel):
    host_id: str | None = None


class LiveStartReq(BaseModel):
    host: str | None = None
    width: int = Field(default=0, ge=0, le=2048)
    height: int = Field(default=0, ge=0, le=2048)
    sparse_attn: str = "auto"  # auto | on | off
    governance_preset: str | None = None


class QuickCastReq(BaseModel):
    ref_image: str = Field(..., min_length=1)
    persona_text: str = Field(default="", max_length=2000)
    name: str = Field(default="", max_length=60)
    ref_audio: str | None = None
    ref2_image: str | None = None
    ref2_role: str | None = None
    ref2_desc: str | None = None
    gender: Literal["female", "male", "neutral"] | None = None
    go_live: bool = False
    width: int = Field(default=0, ge=0, le=2048)
    height: int = Field(default=0, ge=0, le=2048)
