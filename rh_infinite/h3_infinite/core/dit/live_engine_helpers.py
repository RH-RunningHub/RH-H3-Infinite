"""Self-contained H3 Realtime Flow-Matching Helpers & Zero-Recompile `NVFP4CanvasStack` (`live_engine_helpers.py`).

Supports both 8-GPU `TP4xCP2` (with CP2 Ring-Overlap DeCo-FP8 Dense or Block-Sparse attention) and
4-GPU `TP4xCP1` (with zero-ring single-CP `CP1DeCoAttention`), sharing ONE resident `NVFP4WeightStore`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .cp1_deco_attn import CP1DeCoAttention
from .h3_workflow_hot import HotStack

# Official 4-step Ref2VA flow-matching constants
NFE: int = 4
KNOTS: tuple[int, ...] = (1000, 500, 150, 50, 0)
VIDEO_SHIFT: float = 12.0
AUDIO_SHIFT: float = 3.0

HISTORY_VIDEO: int = 7
HISTORY_AUDIO: int = 37
SAMPLE_RATE: int = 32000
DECODE_CUT: int = 17
KEYFRAME_NOISE_AUG: float = 0.999

HSIG: float = 0.15
ACTUAL_SIG: float = 0.28
LABEL_SIG: float = 0.35
STEP_MASK: str = "0110"
GRAD_BASE: tuple[float, ...] = (0.50, 0.45, 0.38, 0.30, 0.24, 0.18, 0.15)
ANCHOR_NOISE_SEED: int = 120_261_127
LORA_RANK: int = 384


def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def model_time_f32(sigma: float) -> float:
    return float(torch.tensor(float(1.0 - torch.tensor(float(sigma), dtype=torch.float32)), dtype=torch.float32))


def shifted_sigmas(shift: float, knots: tuple[int, ...] = KNOTS) -> list[float]:
    ks = [k / 1000.0 for k in knots[:-1]]
    return [f32(shift * k / (1.0 + (shift - 1.0) * k)) for k in ks] + [0.0]


VIDEO_SIGMAS: list[float] = shifted_sigmas(VIDEO_SHIFT)
AUDIO_SIGMAS: list[float] = shifted_sigmas(AUDIO_SHIFT)


def standard_h3_extra_sigmas() -> list[float]:
    """Canonical extra sigma set covering Live H2 seam ramps + 4/6/8-step Cinema schedules."""
    from .h3_constants import KNOTS_6STEP, KNOTS_8STEP, SEAM_GRAD_BASE, SEAM_H2_ACTUAL, SEAM_H2_DECLARED

    return sorted(
        set(
            [
                f32(HSIG),
                f32(LABEL_SIG),
                f32(ACTUAL_SIG),
                *(f32(x) for x in GRAD_BASE),
                *(f32(x) for x in SEAM_GRAD_BASE),
                *(f32(x) for x in SEAM_H2_ACTUAL),
                *(f32(x) for x in SEAM_H2_DECLARED),
                *shifted_sigmas(VIDEO_SHIFT, KNOTS_6STEP)[:-1],
                *shifted_sigmas(AUDIO_SHIFT, KNOTS_6STEP)[:-1],
                *shifted_sigmas(VIDEO_SHIFT, KNOTS_8STEP)[:-1],
                *shifted_sigmas(AUDIO_SHIFT, KNOTS_8STEP)[:-1],
            ]
        )
    )


def sync_all_gpus(n_gpus: int | None = None) -> None:
    if not torch.cuda.is_available():
        return
    avail = torch.cuda.device_count()
    cnt = avail if n_gpus is None else min(int(n_gpus), avail)
    for d in range(cnt):
        torch.cuda.synchronize(d)


def peak_vram_per_gpu(n_gpus: int | None = None) -> list[float]:
    if not torch.cuda.is_available():
        return []
    avail = torch.cuda.device_count()
    cnt = avail if n_gpus is None else min(int(n_gpus), avail)
    return [round(torch.cuda.max_memory_allocated(d) / (1024**3), 2) for d in range(cnt)]


def normalize_history_epsilon(eps_rows: torch.Tensor, frames: int, lh: int, lw: int) -> torch.Tensor:
    """Zero-mean unit-variance per-frame spatial normalization of history noise epsilon."""
    hp, wp = lh // 2, lw // 2
    vol = eps_rows.float().view(frames, hp, wp, 24, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(1, 24, frames, lh, lw)
    vol = vol - vol.mean(dim=(-2, -1), keepdim=True)
    vol = vol / vol.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(1e-6)
    return vol.view(24, frames, hp, 2, wp, 2).permute(1, 2, 4, 0, 3, 5).reshape(frames * hp * wp, 96).contiguous()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_release_adapter(adapter_dir: Path | str) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Load and SHA-256-verify the 624-key release LoRA checkpoint (`adapter.safetensors` + `manifest.json`)."""
    adir = Path(adapter_dir)
    if adir.is_file():
        st_path = adir
        man_path = adir.parent / "manifest.json"
    else:
        st_path = adir / "adapter.safetensors"
        man_path = adir / "manifest.json"
    if not st_path.is_file():
        raise FileNotFoundError(
            f"Missing release LoRA adapter at '{st_path}'. Download via `rh-infinite download --target h3` "
            "or set H3_LORA_PATH."
        )
    manifest: dict[str, Any] = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {}
    actual_sha = _sha256_file(st_path)
    if manifest.get("sha256") and actual_sha != manifest["sha256"]:
        raise RuntimeError(f"Adapter SHA-256 mismatch: {actual_sha} != {manifest['sha256']}")
    manifest.setdefault("sha256", actual_sha)

    raw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.endswith(".lora_A.default.weight"):
                mod = key.removesuffix(".lora_A.default.weight")
                raw[mod] = (f.get_tensor(key).float(), f.get_tensor(mod + ".lora_B.default.weight").float())
    assert len(raw) == 312 and {a.shape[0] for a, _ in raw.values()} == {128}, f"Unexpected LoRA layout: {len(raw)}"

    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _pad(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a2 = torch.cat((a, a.new_zeros(LORA_RANK - a.shape[0], a.shape[1])))
        b2 = torch.cat((b, b.new_zeros(b.shape[0], LORA_RANK - b.shape[1])), dim=1)
        return a2.contiguous(), b2.contiguous()

    groups: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for mod, (a, b) in raw.items():
        head, tail = mod.rsplit(".", 1)
        if head.endswith(".attn") and tail in ("to_q", "to_k", "to_v"):
            groups.setdefault(head, {})[tail] = (a, b)
        else:
            out[mod] = _pad(a, b)

    for head, g in groups.items():
        assert set(g) == {"to_q", "to_k", "to_v"}
        a_cat = torch.cat([g[q][0] for q in ("to_q", "to_k", "to_v")]).contiguous()
        for i, q in enumerate(("to_q", "to_k", "to_v")):
            b = g[q][1]
            z = b.new_zeros(b.shape[0], LORA_RANK)
            z[:, i * 128 : (i + 1) * 128] = b
            out[f"{head}.{q}"] = (a_cat, z.contiguous())

    assert len(out) == 312 and {a.shape[0] for a, _ in out.values()} == {LORA_RANK}
    return out, manifest


def build_minimal_dit_recipe(extra_sigmas: list[float]) -> dict[str, Any]:
    """Self-contained DiT recipe dict using sanitized adapter tag `'ref2va'`."""
    return {
        "schema": "h3.infinite.recipe.v1",
        "base_immutable": True,
        "shifts": {"video": VIDEO_SHIFT, "audio": AUDIO_SHIFT},
        "stages": {
            "coarse": {
                "sigmas": {
                    "video": sorted(set(VIDEO_SIGMAS[:-1] + extra_sigmas), reverse=True) + [0.0],
                    "audio": sorted(set(AUDIO_SIGMAS[:-1] + extra_sigmas), reverse=True) + [0.0],
                    "nfe": NFE,
                },
                "adapters": [
                    {"node": "ref2va", "tag": "ref2va", "filename": "h3-ref2va-lora", "strength": 1.0, "state": "active"},
                    {"node": "x1", "tag": "curve_a", "filename": "curve-only", "strength": 0.0, "state": "active"},
                    {"node": "x2", "tag": "curve_b", "filename": "curve-only", "strength": 0.0, "state": "active"},
                ],
            }
        },
    }


class NVFP4CanvasStack(HotStack):
    """Geometry-reconfigurable NVFP4 + DeCo-FP8 stack supporting both 8-GPU (TP4xCP2) and 4-GPU (TP4xCP1)."""

    def __init__(
        self,
        dit: Any,
        wstore: Any,
        setup: Any,
        *,
        use_sparse_attn: bool = False,
        sparse_dense_layers: set[int] | None = None,
        sparse_win_frames: int = 4,
        sparse_halo_frames: int = 4,
        sparse_anchor_frames: int = 1,
        sparse_sink_video_stride: int = 2,
        use_cuda_graphs: bool = True,
    ) -> None:
        super().__init__(dit)
        self._wstore = wstore
        self._setup = setup
        self._use_sparse_attn = bool(use_sparse_attn)
        self._sparse_dense_layers = set(sparse_dense_layers or set())
        self._sparse_win_frames = int(sparse_win_frames)
        self._sparse_halo_frames = int(sparse_halo_frames)
        self._sparse_anchor_frames = int(sparse_anchor_frames)
        self._sparse_sink_video_stride = int(sparse_sink_video_stride)
        self._use_cuda_graphs = bool(use_cuda_graphs)
        self.attn_op: Any = None
        self.nvfp4_lp: Any = None

    def _build(self, *args: Any) -> None:
        from kernels.nvfp4_linear.tp4_nvfp4_pipeline import NVFP4LinearPipeline

        super()._build(*args)
        n_ranks = len(self.block.ranks)
        if n_ranks == 4:
            # 4-GPU TP4xCP1: zero cross-CP ring communication!
            self.attn_op = CP1DeCoAttention(
                self.block, self._setup.meta["token_tags"], use_cuda_graphs=self._use_cuda_graphs
            )
        else:
            from kernels.cp2_deco_fp8.ring_hook import CP2RingDeCoAttention

            if self._use_sparse_attn:
                from kernels.cp2_deco_fp8.ring_hook_sparse import CP2RingDeCoSparseAttention

                # Exact target-video start offset from packed layout (100% invariant to interleaved video audio / ref order!)
                vstart = int(self._setup.meta["video_indices"][self._setup.ncv].item())
                self.attn_op = CP2RingDeCoSparseAttention(
                    self.block,
                    self._setup.meta["token_tags"],
                    video_start=vstart,
                    rpf=self._setup.rpf,
                    T_frames=self._setup.T,
                    dense_layers=self._sparse_dense_layers,
                    win_frames=self._sparse_win_frames,
                    halo_frames=self._sparse_halo_frames,
                    anchor_frames=self._sparse_anchor_frames,
                    sink_video_stride=self._sparse_sink_video_stride,
                    use_cuda_graphs=self._use_cuda_graphs,
                )
            else:
                self.attn_op = CP2RingDeCoAttention(
                    self.block, self._setup.meta["token_tags"], use_cuda_graphs=self._use_cuda_graphs
                )

        self.block.int8_attention = self.attn_op
        self.nvfp4_lp = NVFP4LinearPipeline(self.block, self._wstore)

    def end_request(self) -> None:
        if self.nvfp4_lp is not None:
            self.nvfp4_lp.close()
            self.nvfp4_lp = None
        if self.attn_op is not None:
            self.attn_op.close()
            self.attn_op = None
        super().end_request()
        gc.collect()
