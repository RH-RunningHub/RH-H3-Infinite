"""Production Multi-Sink Video Egress Subsystem (`rh_infinite/common/egress`).

Architecture (Fault-Isolated Single-Encode -> Zero-Re-Encode Fan-Out):
  - Single NVENC H.264 + 48kHz AAC encode into `FMP4HubServer`
  - Non-blocking per-subscriber queues ensure a stalled RTMP/SRT destination NEVER stalls the GPU engine
  - Supports simultaneous Web fMP4/MSE, RTMP/RTMPS push, SRT push, optional HLS, and MP4 recording
  - Supports dynamic resolution reconfiguration (`reconfigure(width, height)`) without restarting the engine!
"""

from .fmp4_hub import (
    FMP4HubServer,
    extract_mp4_codec_string,
    parse_mp4_stream,
    resolve_hub_sock_path,
    stream_fmp4_from_hub,
)
from .manager import EgressManager
from .ofa_interp import HardwareOFAInterpolator, plan_rational_steps
from .sinks import BaseEgressSink, HLSSink, RecordMP4Sink, RTMPSink, SinkSpec, SRTSink

__all__ = [
    "BaseEgressSink",
    "EgressManager",
    "FMP4HubServer",
    "HLSSink",
    "HardwareOFAInterpolator",
    "RTMPSink",
    "RecordMP4Sink",
    "SRTSink",
    "SinkSpec",
    "extract_mp4_codec_string",
    "parse_mp4_stream",
    "plan_rational_steps",
    "resolve_hub_sock_path",
    "stream_fmp4_from_hub",
]
