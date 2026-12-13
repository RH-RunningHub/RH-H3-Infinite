"""Unified Decoupled Dual-Engine Model Server (`rh_infinite.serve`).

Holds resident GPU weights ONCE (`--engine h3|realita --gpus 8|4|1`) in a persistent local daemon,
serving thin clients (Live Studio, Cinema Long-Video Engine, Demo Web Studio, CLI) with ~0.5s
startup and ZERO model reloads over HTTP + POSIX `/dev/shm`.
"""

from .client import H3ModelServerError, H3ServerClient, ModelServerError, ServeClient, WindowResult
from .lease import CooperativeLease, LeaseManager, LeaseState
from .protocol import (
    DEFAULT_ENGINE,
    DEFAULT_MODEL_SERVER_HOST,
    DEFAULT_MODEL_SERVER_PORT,
    MAX_AUDIO_REFS,
    MAX_IMAGE_REFS,
    MAX_TOTAL_REFS,
    MAX_VIDEO_REFS,
    RefSpec,
    ShmArrayRef,
    validate_9plus3_refs,
)


def __getattr__(name: str):
    if name in ("HandleStore", "WindowHandle"):
        from .handle_store import HandleStore, WindowHandle

        return HandleStore if name == "HandleStore" else WindowHandle
    if name in ("ResidentModelServer", "H3ResidentModelEngine", "build_model_server_app", "run_serve_daemon"):
        from . import daemon

        return getattr(daemon, name)
    if name in ("EngineAdapter", "H3EngineAdapter", "RealitaEngineAdapter", "create_engine_adapter"):
        from . import adapters

        return getattr(adapters, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CooperativeLease",
    "DEFAULT_ENGINE",
    "DEFAULT_MODEL_SERVER_HOST",
    "DEFAULT_MODEL_SERVER_PORT",
    "EngineAdapter",
    "H3EngineAdapter",
    "H3ModelServerError",
    "H3ResidentModelEngine",
    "H3ServerClient",
    "HandleStore",
    "LeaseManager",
    "LeaseState",
    "MAX_AUDIO_REFS",
    "MAX_IMAGE_REFS",
    "MAX_TOTAL_REFS",
    "MAX_VIDEO_REFS",
    "ModelServerError",
    "RealitaEngineAdapter",
    "RefSpec",
    "ResidentModelServer",
    "ServeClient",
    "ShmArrayRef",
    "WindowHandle",
    "WindowResult",
    "build_model_server_app",
    "create_engine_adapter",
    "run_serve_daemon",
    "validate_9plus3_refs",
]
