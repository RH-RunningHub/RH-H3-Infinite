"""RH-H3 Infinite Engine Adapter (`rh_infinite/serve/adapters/h3_adapter.py`).

Supports ALL 3 hardware residency tiers over the identical `/v1/*` + `/dev/shm` protocol:
  - 8-GPU (`TP4xCP2`): Full 768p real-time (`RTF < 1.0`), 50L QwenTP8, Official 8-GPU FP8 VAE
  - 4-GPU (`TP4xCP1`): Single PCIe Switch GPUs 0-3, 50L Qwen FP8 PP4, Official 4-GPU FP8 VAE
  - 1-GPU (`1gpu_hybrid`): Curve-AdaLN + NVFP4-RHT16 + Gen5 swap + 1-GPU FP8 VAE (`SingleGPUHybridExp4c`)
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException

from ..dynamic_canvas import DynamicCanvasManager
from ..handle_store import HandleStore
from ..lease import LeaseManager
from ..omni_ref_prefix import OmniRefPrefixEngine
from ..omni_ref_setup import (
    HIST_STAB_RAMP,
    KNOTS_8STEP,
    SEAM_GRAD_BASE,
    SEAM_H2_ACTUAL,
    SEAM_H2_DECLARED,
    h3_window_spec,
    sample_omni_window,
)
from ..protocol import (
    PrefixEncodeRequest,
    PrefixEncodeResponse,
    WindowGenerateRequest,
    WindowGenerateResponse,
    validate_9plus3_refs,
)
from .base import AbortCheckFn, EngineAdapter, ShmWriter

# Sanitized adapter slot tag matching `rh_infinite.h3_infinite.core.dit.live_engine_helpers.build_minimal_dit_recipe`
RELEASE_ADAPTER_TAG = "ref2va"


class H3EngineAdapter(EngineAdapter):
    """Resident RH-H3 Infinite backend supporting 8-GPU (`TP4xCP2`), 4-GPU (`TP4xCP1`), and 1-GPU hybrid."""

    engine_name: str = "h3"

    def __init__(
        self,
        cfg: Any,
        *,
        n_gpus: int = 8,
        qwen_max_len: int = 6144,
        init_width: int = 768,
        init_height: int = 1344,
        max_cached_stacks: int = 2,
    ) -> None:
        if int(n_gpus) not in (1, 4, 8):
            raise ValueError(f"H3EngineAdapter supports n_gpus in (1, 4, 8); got {n_gpus}")
        super().__init__(n_gpus=int(n_gpus), qwen_max_len=int(qwen_max_len))
        self.cfg = cfg
        self.init_width = int(init_width)
        self.init_height = int(init_height)
        self.max_cached_stacks = max(1, int(max_cached_stacks))

        # 8-GPU / 4-GPU resident state
        self.dit: Any = None
        self.adapter: Any = None
        self.wstore: Any = None
        self.qwen_enc: Any = None
        self.vae_dec: Any = None
        self.prefix_engine: OmniRefPrefixEngine | None = None
        self.canvas_mgr: DynamicCanvasManager | None = None
        self._active_qwen_prefix_id: str | None = None

        # 1-GPU hybrid resident state
        self._single_engine: Any = None
        self._single_prefixes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._weight_format: str = "unloaded"
        # Optional in-process live SR upscalers (`span_2x` 8-GPU parallel / `nvvfx_vsr`)
        self._sr_upscalers: dict[str, Any] = {}
        # Tracks which handle last advanced `self.vae_dec._deflicker` so Best-of-2 / reroll never cross-contaminate!
        self._last_deflicker_handle_id: str | None = None

    @property
    def topology(self) -> str:
        if self.n_gpus == 8:
            return "8gpu_tp4_cp2"
        if self.n_gpus == 4:
            return "4gpu_tp4_cp1"
        return "1gpu_hybrid"

    def capabilities(self) -> dict[str, Any]:
        return {
            "engine": self.engine_name,
            "n_gpus": self.n_gpus,
            "topology": self.topology,
            "weight_format": self._weight_format,
            "supports_9plus3": True,
            "supports_live_streaming": True,
            "live_mode": "realtime" if self.n_gpus == 8 else ("tp4_live" if self.n_gpus == 4 else "buffered_streaming"),
            "supports_two_pass": self.n_gpus == 1,
            "modes": ["ref2va"],
        }

    def active_canvases(self) -> list[str]:
        if self.canvas_mgr is not None:
            return self.canvas_mgr.active_keys()
        if self._single_engine is not None:
            return ["1gpu_hybrid_nvfp4"]
        return []

    def cached_prefixes(self) -> int:
        if self.prefix_engine is not None:
            return self.prefix_engine.cached_count()
        return len(self._single_prefixes)

    def load_models(self) -> None:
        import torch
        from rh_infinite.common.kernel_loader import configure_persistent_jit_cache, ensure_runtime_paths

        configure_persistent_jit_cache()
        ensure_runtime_paths()

        t0 = time.perf_counter()
        if self.n_gpus == 1:
            self._load_single_gpu()
        else:
            self._load_multi_gpu()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.ready = True
        vram = (
            [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in range(min(self.n_gpus, torch.cuda.device_count()))]
            if torch.cuda.is_available()
            else []
        )
        print(
            f"[RH-Serve:h3] READY ({self.topology}) in {self.load_seconds:.1f}s | VRAM={vram} GiB",
            flush=True,
        )

    def _resolve_h3_fp4_file(self) -> Path | None:
        from rh_infinite.common.kernel_loader import resolve_h3_nvfp4_path
        from rh_infinite.h3_infinite.core.fp4_checkpoint import is_h3_single_fp4

        cand = (
            self.cfg.paths.h3_nvfp4_file()
            if (self.cfg is not None and hasattr(self.cfg, "paths") and hasattr(self.cfg.paths, "h3_nvfp4_file"))
            else resolve_h3_nvfp4_path()
        )
        if cand is not None and cand.is_file() and is_h3_single_fp4(cand):
            return cand
        return None

    def _load_single_gpu(self) -> None:
        from rh_infinite.h3_infinite.single_gpu.hybrid_engine import SingleGPUHybridExp4c

        h3_root = self.cfg.paths.model_root_path()
        fp4_file = self._resolve_h3_fp4_file()
        self._weight_format = "single_nvfp4" if fp4_file is not None else "legacy_int8c_lora"
        print(
            f"[RH-Serve:h3] Booting 1-GPU Hybrid resident engine "
            f"(root={h3_root}, weights={fp4_file or 'legacy INT8c+LoRA'})...",
            flush=True,
        )
        init_params = inspect.signature(SingleGPUHybridExp4c.__init__).parameters
        kwargs: dict[str, Any] = {}
        if fp4_file is not None and "fp4_path" in init_params:
            kwargs["fp4_path"] = fp4_file
        if "model_root" in init_params:
            kwargs["model_root"] = h3_root
        elif "h3_root" in init_params:
            kwargs["h3_root"] = h3_root
        self._single_engine = SingleGPUHybridExp4c(**kwargs)

    def _load_multi_gpu(self) -> None:
        import torch
        from rh_infinite.h3_infinite.core.dit.live_engine_helpers import (
            AUDIO_SIGMAS,
            VIDEO_SIGMAS,
            f32,
            standard_h3_extra_sigmas,
        )
        from rh_infinite.h3_infinite.core.qwen_live_encoder import LiveQwenTPEncoder
        from rh_infinite.h3_infinite.core.vae_fp8_official import OfficialFP8LivestreamDecoder

        h3_root = self.cfg.paths.model_root_path()
        fp4_file = self._resolve_h3_fp4_file()

        extra = standard_h3_extra_sigmas()

        # 1. Load 50L DiT — fast-path directly from universal single-file NVFP4-RHT16 when present
        # (ZERO INT8c, ZERO LoRA, ZERO online quantization!).
        if fp4_file is not None:
            from rh_infinite.h3_infinite.core.fp4_checkpoint import load_h3_single_fp4_multi_gpu

            self._weight_format = "single_nvfp4"
            print(
                f"[RH-Serve:h3] Booting {self.n_gpus}-GPU ({self.topology}) single-file NVFP4 weights "
                f"(fp4={fp4_file.name}, root={h3_root}, qwen_max_len={self.qwen_max_len})...",
                flush=True,
            )
            self.dit, self.adapter, self.wstore = load_h3_single_fp4_multi_gpu(
                fp4_file,
                n_gpus=self.n_gpus,
                extra_sigmas=extra,
                name="h3-model-server",
            )
        else:
            from kernels.nvfp4_linear.tp4_nvfp4_pipeline import NVFP4WeightStore
            from rh_infinite.h3_infinite.core.dit.h3_chain_runtime import ChainAdapter, ChainResident
            from rh_infinite.h3_infinite.core.dit.h3_workflow_hot import bind_bounded_frontend
            from rh_infinite.h3_infinite.core.dit.h3_workflow_lora import WorkflowFactors
            from rh_infinite.h3_infinite.core.dit.live_engine_helpers import (
                build_minimal_dit_recipe,
                load_release_adapter,
                model_time_f32,
            )

            self._weight_format = "legacy_int8c_lora"
            adapter_dir = self.cfg.paths.adapter_path()
            dit_base_path = self.cfg.paths.dit_base_file()
            print(
                f"[RH-Serve:h3] Booting {self.n_gpus}-GPU ({self.topology}) legacy INT8c+LoRA weights "
                f"(root={h3_root}, qwen_max_len={self.qwen_max_len})...",
                flush=True,
            )

            recipe = build_minimal_dit_recipe(extra)
            rel_pairs, rel_manifest = load_release_adapter(adapter_dir)
            factors = WorkflowFactors(())
            _dummy_curves = {
                f"blocks.{i}.adaln_proj.linear": (
                    torch.full((16, 8), 1e-4),
                    torch.full((96768, 16), 1e-4),
                    torch.zeros(96768),
                )
                for i in range(50)
            }
            _dummy_curves["final_layer.adaln_proj.linear"] = (
                torch.full((16, 8), 1e-4),
                torch.full((10752, 16), 1e-4),
                torch.zeros(10752),
            )
            for _t in ("dasiwa", "eros"):
                factors.models[_t] = dict(ordinary={}, curves=_dummy_curves)
                factors.records[_t] = dict(sha256="zero-strength-unused", metadata={}, path="unused")
            factors.models[RELEASE_ADAPTER_TAG] = dict(ordinary=rel_pairs, curves={})
            factors.records[RELEASE_ADAPTER_TAG] = dict(
                sha256=rel_manifest["sha256"],
                metadata=rel_manifest,
                path=str(adapter_dir / "adapter.safetensors"),
            )

            cr_params = inspect.signature(ChainResident.__init__).parameters
            cr_kwargs: dict[str, Any] = {"n_gpus": self.n_gpus} if "n_gpus" in cr_params else {}
            self.dit = ChainResident("h3-model-server", h3_root, **cr_kwargs).load_workflow(
                recipe, factors, dit_base_path=dit_base_path
            )
            self.dit.prepare_banks()
            self.dit.optimized = True
            bind_bounded_frontend(self.dit.model)
            self.adapter = ChainAdapter(factors, {RELEASE_ADAPTER_TAG: 1.0}, "coarse", shared_a={})
            self.adapter.mount_native(self.dit)
            needed = sorted(
                {model_time_f32(x) for x in (VIDEO_SIGMAS[:-1] + AUDIO_SIGMAS[:-1] + extra)}
                | {f32(0.999), f32(1.0)}
            )
            self.dit.match_rows(self.dit.model.time_embedder(torch.tensor(needed, dtype=torch.float32, device=0)).detach())

            ws_params = inspect.signature(NVFP4WeightStore.__init__).parameters
            ws_kwargs: dict[str, Any] = {"do_rht": True}
            if "n_gpus" in ws_params:
                ws_kwargs["n_gpus"] = self.n_gpus
            self.wstore = NVFP4WeightStore(self.dit, self.adapter, **ws_kwargs)
            for k in list(self.dit.store.keys()):
                if isinstance(k, tuple) and len(k) == 4 and k[0] in ("q", "s"):
                    del self.dit.store[k]
            self.adapter.fused_parts.clear()
            gc.collect()
            for d in range(min(self.n_gpus, torch.cuda.device_count())):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()

        # 2. Load 50L Qwen encoder (8-GPU TP8 or 4-GPU FP8 PP4)
        if self.n_gpus == 4:
            from rh_infinite.h3_infinite.core.qwen_live_encoder import LiveQwen4GPUEncoder

            self.qwen_enc = LiveQwen4GPUEncoder(
                prefix_path=None,
                model_dir=h3_root / "text_encoder",
                max_len=self.qwen_max_len,
            )
        else:
            self.qwen_enc = LiveQwenTPEncoder(
                prefix_path=None,
                model_dir=h3_root / "text_encoder",
                max_len=self.qwen_max_len,
            )

        # 3. Load Official Rowwise-FP8 VAE (8-GPU or 4-GPU)
        init_spec = h3_window_spec(37)
        vae_params = inspect.signature(OfficialFP8LivestreamDecoder.__init__).parameters
        vae_kwargs: dict[str, Any] = {
            "height": self.init_height,
            "width": self.init_width,
            "latent_frames": 37,
            "audio_frames": init_spec["audio_frames"],
        }
        if "n_gpus" in vae_params:
            vae_kwargs["n_gpus"] = self.n_gpus
        self.vae_dec = OfficialFP8LivestreamDecoder(h3_root, **vae_kwargs)

        # 4. Initialize OmniRef 9+3 Prefix Engine + Dynamic Canvas Manager
        self.prefix_engine = OmniRefPrefixEngine(
            h3_model_root=h3_root,
            cache_dir=self.cfg.paths.cache_path(),
        )
        self.canvas_mgr = DynamicCanvasManager(
            dit=self.dit,
            wstore=self.wstore,
            n_gpus=self.n_gpus,
            max_cached_stacks=self.max_cached_stacks,
            sparse_dense_layers=set(self.cfg.sparse_attn.dense_layers),
            sparse_win_frames=self.cfg.sparse_attn.win_frames,
            sparse_halo_frames=self.cfg.sparse_attn.halo_frames,
            sparse_anchor_frames=self.cfg.sparse_attn.anchor_frames,
            sparse_sink_video_stride=self.cfg.sparse_attn.sink_video_stride,
        )

    def prepare_prefix_cpu(self, req: PrefixEncodeRequest) -> dict[str, Any] | None:
        """Run CPU/Disk prefix resolution & media prep OFF the GPU worker thread so live windows never stall."""
        if not self.ready or self.n_gpus == 1:
            return None
        if self.prefix_engine is None or self.qwen_enc is None:
            return None
        try:
            qwen_max_len = int(getattr(getattr(self.qwen_enc, "engine", self.qwen_enc), "max_len", 6144))
            return self.prefix_engine.prepare_cpu(
                references=req.references,
                width=req.width,
                height=req.height,
                qwen_fill_ids=self.qwen_enc._fill_ids,
                qwen_max_len=qwen_max_len,
                target_t=req.target_t,
                base_prompt=req.base_prompt,
                cache_namespace=req.cache_namespace,
                explicit_prefix_pt=req.explicit_prefix_pt,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def prepare_prefix_media_off_lock(self, req: PrefixEncodeRequest, prepared: dict[str, Any]) -> dict[str, Any]:
        """Run VisionTower + video/audio VAE encoders OFF `_gpu_lock` on the freest aux GPU (`cuda:1..n-2`)."""
        if not self.ready or self.n_gpus == 1 or self.prefix_engine is None or self.vae_dec is None:
            return prepared
        if os.environ.get("H3_PREFIX_ASYNC_MEDIA", "0").strip().lower() not in ("1", "true", "yes"):
            return prepared
        try:
            return self.prefix_engine.prepare_media_gpu(
                prepared,
                video_vae=self.vae_dec._vae,
                audio_vae=self.vae_dec._audio_vae,
                use_private_stream=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            print(f"[RH-Serve:h3] Off-lock media pre-encode failed, falling back to GPU lock: {exc}", flush=True)
            return prepared

    def _build_prefix_response(
        self,
        req: PrefixEncodeRequest,
        prefix_id: str,
        pre: dict[str, Any],
        cache_hit: bool,
        dt: float,
    ) -> PrefixEncodeResponse:
        ncv = sum(
            int(t.shape[2]) * (int(t.shape[3]) // 2) * (int(t.shape[4]) // 2)
            for t in pre.get("condition_latents", [])
        )
        nca = sum(int(t.shape[0]) for t in pre.get("audio_condition_latents", []))
        return PrefixEncodeResponse(
            ok=True,
            prefix_id=prefix_id,
            cache_hit=cache_hit,
            counts=pre.get("counts", {}),
            offset=int(pre.get("offset", 0)),
            target_t=int(pre.get("target_t", req.target_t)),
            ncv=ncv,
            nca=nca,
            ref_resolutions=pre.get("ref_resolutions", []),
            seconds=dt,
        )

    def encode_prefix(
        self,
        req: PrefixEncodeRequest,
        *,
        prepared: dict[str, Any] | None = None,
    ) -> PrefixEncodeResponse:
        if not self.ready:
            raise HTTPException(status_code=503, detail="H3 Model Server still loading weights")

        if self.n_gpus == 1:
            return self._encode_prefix_1gpu(req)

        if self.prefix_engine is None or self.qwen_enc is None or self.vae_dec is None:
            raise HTTPException(status_code=503, detail="H3 multi-GPU subsystems not initialized")

        try:
            if prepared is not None:
                prefix_id, pre, cache_hit, dt = self.prefix_engine.finish_gpu_encode(
                    prepared,
                    qwen_enc=self.qwen_enc,
                    video_vae=self.vae_dec._vae,
                    audio_vae=self.vae_dec._audio_vae,
                )
            else:
                prefix_id, pre, cache_hit, dt = self.prefix_engine.encode_or_get(
                    references=req.references,
                    width=req.width,
                    height=req.height,
                    qwen_enc=self.qwen_enc,
                    video_vae=self.vae_dec._vae,
                    audio_vae=self.vae_dec._audio_vae,
                    target_t=req.target_t,
                    base_prompt=req.base_prompt,
                    cache_namespace=req.cache_namespace,
                    explicit_prefix_pt=req.explicit_prefix_pt,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        # Only activate immediately if no live prefix is already active (avoid clobbering active live stream!)
        if self._active_qwen_prefix_id is None:
            self.qwen_enc.apply_prefix(pre, prefix_id=prefix_id)
            self._active_qwen_prefix_id = prefix_id

        return self._build_prefix_response(req, prefix_id, pre, cache_hit, dt)

    def _encode_prefix_1gpu(self, req: PrefixEncodeRequest) -> PrefixEncodeResponse:
        t0 = time.perf_counter()
        try:
            counts = validate_9plus3_refs(req.references)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        for r in req.references:
            if not Path(r.path).is_file():
                raise HTTPException(status_code=404, detail=f"Reference {r.kind} file not found: {r.path}")

        key_blob = json.dumps(
            {
                "w": req.width,
                "h": req.height,
                "ns": req.cache_namespace,
                "refs": [r.model_dump() for r in req.references],
            },
            sort_keys=True,
        )
        prefix_id = f"pfx1g_{hashlib.sha256(key_blob.encode()).hexdigest()[:18]}"
        hit = prefix_id in self._single_prefixes
        if not hit:
            self._single_prefixes[prefix_id] = {
                "references": [r.model_dump() for r in req.references],
                "width": req.width,
                "height": req.height,
                "counts": counts,
            }
            while len(self._single_prefixes) > 32:
                self._single_prefixes.popitem(last=False)
        else:
            self._single_prefixes.move_to_end(prefix_id)

        return PrefixEncodeResponse(
            ok=True,
            prefix_id=prefix_id,
            cache_hit=hit,
            counts=counts,
            offset=0,
            target_t=req.target_t,
            ncv=0,
            nca=0,
            ref_resolutions=[[req.width, req.height]] * counts.get("images", 0),
            seconds=round(time.perf_counter() - t0, 4),
        )

    def generate_window(
        self,
        req: WindowGenerateRequest,
        *,
        handles: HandleStore,
        lease: LeaseManager,
        write_rgb_shm: ShmWriter,
        write_wav_shm: ShmWriter,
        abort_check: AbortCheckFn | None = None,
    ) -> WindowGenerateResponse:
        if not self.ready:
            raise HTTPException(status_code=503, detail="H3 Model Server still loading weights")

        if self.n_gpus == 1:
            return self._generate_window_1gpu(
                req,
                handles=handles,
                lease=lease,
                write_rgb_shm=write_rgb_shm,
                write_wav_shm=write_wav_shm,
            )

        return self._generate_window_multi_gpu(
            req,
            handles=handles,
            lease=lease,
            write_rgb_shm=write_rgb_shm,
            write_wav_shm=write_wav_shm,
            abort_check=abort_check,
        )

    def _generate_window_1gpu(
        self,
        req: WindowGenerateRequest,
        *,
        handles: HandleStore,
        lease: LeaseManager,
        write_rgb_shm: ShmWriter,
        write_wav_shm: ShmWriter,
    ) -> WindowGenerateResponse:
        import torch

        pfx = self._single_prefixes.get(req.prefix_id)
        if pfx is None:
            raise HTTPException(status_code=404, detail=f"Unknown prefix_id={req.prefix_id!r}; call /v1/prefix/encode first")
        if self._single_engine is None:
            raise HTTPException(status_code=503, detail="1-GPU Hybrid engine not initialized")

        parent_handle = handles.get(req.parent_handle_id) if (req.transition == "CONTINUE" and req.parent_handle_id) else None
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        tier = str((req.engine_kwargs or {}).get("tier") or ("4+4" if req.steps >= 8 else ("3+3" if req.steps >= 6 else "2+2")))
        refs = pfx["references"]
        ref_images = [r["path"] for r in refs if r["kind"] == "image"]
        ref_videos = [
            (r["path"], bool(r.get("include_video_audio", False) and req.uses_audio_ref))
            for r in refs
            if r["kind"] == "video"
        ]
        ref_audios = [r["path"] for r in refs if r["kind"] == "audio"] if req.uses_audio_ref else []

        # Delegate to SingleGPUHybridExp4c.generate_window / render_window if exposed
        gen_fn = getattr(self._single_engine, "generate_window", None) or getattr(self._single_engine, "render_window", None)
        if gen_fn is None:
            raise HTTPException(status_code=501, detail="1-GPU Hybrid engine does not expose generate_window/render_window")

        gen_kw: dict[str, Any] = {
            "prompt": req.prompt,
            "width": req.width,
            "height": req.height,
            "latent_frames": req.latent_frames,
            "seed": req.seed,
            "ref_images": ref_images,
            "ref_audios": ref_audios,
            "tier": tier,
            "with_hist": (req.transition == "CONTINUE" and parent_handle is not None),
            "history_video": parent_handle.history_video_pub if parent_handle is not None else None,
            "history_audio": parent_handle.history_audio_raw if parent_handle is not None else None,
        }
        sig_p = inspect.signature(gen_fn).parameters
        if "ref_videos" in sig_p:
            gen_kw["ref_videos"] = ref_videos
        if "prev_tail_rgb" in sig_p:
            gen_kw["prev_tail_rgb"] = parent_handle.vae_tail_rgb if parent_handle is not None else None
        if "is_last" in sig_p:
            gen_kw["is_last"] = bool(req.is_last)
        if "uses_audio_ref" in sig_p:
            gen_kw["uses_audio_ref"] = bool(req.uses_audio_ref)
        out = gen_fn(**gen_kw)
        rgb_np = np.asarray(out["rgb"], dtype=np.uint8)
        wav_np = np.asarray(out["wav"], dtype=np.float32)
        if wav_np.ndim == 3 and wav_np.shape[0] == 1:
            wav_np = wav_np[0]
        rgb_shm = write_rgb_shm(rgb_np)
        wav_shm = write_wav_shm(wav_np)
        emit_f = int(rgb_np.shape[0])
        vram_max = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2) if torch.cuda.is_available() else 0.0

        handle = handles.put(
            owner=req.owner,
            parent_handle_id=req.parent_handle_id,
            width=req.width,
            height=req.height,
            latent_frames=req.latent_frames,
            history_video_dit=out.get("history_video_dit"),
            history_video_pub=out.get("history_video_pub"),
            history_audio_raw=out.get("history_audio_raw"),
            vae_tail_rgb=out.get("vae_tail_rgb"),
            was_speech=bool(req.uses_audio_ref),
        )
        total_s = time.perf_counter() - t0
        preempted = lease.touch(req.owner)
        return WindowGenerateResponse(
            ok=True,
            aborted=False,
            handle_id=handle.handle_id,
            parent_handle_id=req.parent_handle_id,
            width=req.width,
            height=req.height,
            latent_frames=req.latent_frames,
            emit_frames=emit_f,
            window_s=round(emit_f / 24.0, 4),
            rgb_shm=rgb_shm,
            wav_shm=wav_shm,
            sample_rate=int(out.get("sample_rate", 32000)),
            timing={"total_s": round(total_s, 4), **dict(out.get("timing") or {})},
            spectral={},
            vram_max_gb=vram_max,
            lease_preempted=preempted,
            engine=self.engine_name,
        )

    def _generate_window_multi_gpu(
        self,
        req: WindowGenerateRequest,
        *,
        handles: HandleStore,
        lease: LeaseManager,
        write_rgb_shm: ShmWriter,
        write_wav_shm: ShmWriter,
        abort_check: AbortCheckFn | None = None,
    ) -> WindowGenerateResponse:
        import torch
        from rh_infinite.common.physics import (
            apply_spectral_cov_stabilizer,
            compute_audio_idle_ref,
            compute_ref_stats,
            compute_spectral_health,
            stabilize_idle_audio_latent,
            stabilizer_kwargs_for_profile,
        )
        from rh_infinite.h3_infinite.core.dit.live_engine_helpers import (
            HISTORY_AUDIO,
            HISTORY_VIDEO,
            SAMPLE_RATE,
            peak_vram_per_gpu,
        )

        if self.prefix_engine is None or self.qwen_enc is None or self.vae_dec is None or self.canvas_mgr is None:
            raise HTTPException(status_code=503, detail="H3 multi-GPU subsystems still loading")

        pre = self.prefix_engine.get_cached(req.prefix_id)
        if pre is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown prefix_id={req.prefix_id!r}; call /v1/prefix/encode first"
            )

        parent_handle = None
        with_hist = req.transition == "CONTINUE"
        if with_hist:
            if not req.parent_handle_id:
                raise HTTPException(status_code=400, detail="transition='CONTINUE' requires parent_handle_id")
            parent_handle = handles.get(req.parent_handle_id)
            if parent_handle is None:
                raise HTTPException(status_code=404, detail=f"Unknown parent_handle_id={req.parent_handle_id!r}")
            if (parent_handle.width, parent_handle.height) != (req.width, req.height):
                raise HTTPException(
                    status_code=400,
                    detail=f"CONTINUE resolution mismatch: parent={parent_handle.width}x{parent_handle.height} vs req={req.width}x{req.height}",
                )

        t_total0 = time.perf_counter()
        with torch.inference_mode():
            for d in range(min(self.n_gpus, torch.cuda.device_count())):
                torch.cuda.reset_peak_memory_stats(d)

            # 1. Hot-swap Qwen prefix + encode dynamic prompt
            t_q0 = time.perf_counter()
            if self._active_qwen_prefix_id != req.prefix_id:
                self.qwen_enc.apply_prefix(pre, prefix_id=req.prefix_id)
                self._active_qwen_prefix_id = req.prefix_id
            fx, q_stat = self.qwen_enc.encode(req.prompt, uses_audio_ref=req.uses_audio_ref)
            qwen_s = time.perf_counter() - t_q0

            # 2. Acquire zero-recompile NVFP4CanvasStack
            # Disable per-shape CP2 attention CUDA Graph churn by default so arbitrary Live host switches
            # (varying S) + Live<->Cinema canvas evictions NEVER trigger SM120 Xid 31 FAULT_PDE!
            # Opt-in via H3_ATTENTION_CUDA_GRAPHS=1 only for fixed single-host benchmarks.
            t_c0 = time.perf_counter()
            is_live_owner = str(req.owner).startswith("live")
            enable_attn_cg = (
                is_live_owner
                and os.environ.get("H3_ATTENTION_CUDA_GRAPHS", "0").strip().lower() in ("1", "true", "yes")
            )
            setup, stack, canvas_hit = self.canvas_mgr.acquire(
                text_token_tags=fx["text_token_tags"],
                prompt_embeds=fx["prompt_embeds"],
                references=pre.get("references_meta", []),
                condition_latents=fx["condition_latents"],
                audio_condition_latents=fx["audio_condition_latents"],
                width=req.width,
                height=req.height,
                latent_frames=req.latent_frames,
                uses_audio_ref=req.uses_audio_ref,
                sparse_mode=req.sparse_mode,
                max_resident=(
                    (3 if os.environ.get("H3_FAST_ONSET_T22", "0").strip().lower() in ("1", "true", "yes") else 4)
                    if is_live_owner
                    else 1
                ),
                use_cuda_graphs=enable_attn_cg,
            )
            canvas_s = time.perf_counter() - t_c0

            # 3. Prepare history latents (Stunt-aware spectral + idle-audio stabilization)
            stab_cfg = req.stabilize
            req_profile = str(getattr(stab_cfg, "profile", "baseline") or "baseline").strip().lower()
            parent_was_stunt = bool(getattr(parent_handle, "was_stunt", False)) if parent_handle is not None else False
            if req_profile == "ref2_steady":
                hist_profile = "ref2_steady"
                out_profile = "ref2_steady"
            else:
                hist_profile = "stunt" if (parent_was_stunt or req_profile in ("stunt", "stunt_exit")) else "baseline"
                out_profile = "stunt_exit" if (req_profile == "baseline" and parent_was_stunt) else req_profile
            ref_stats = parent_handle.ref_stats if parent_handle is not None else None
            audio_idle_ref = parent_handle.audio_idle_ref if parent_handle is not None else None

            h_v_pub = None
            h_v_dit = None
            h_a = None
            if with_hist and parent_handle is not None:
                h_v_pub = parent_handle.history_video_pub.to(device=0, dtype=torch.float32)
                h_v_dit = h_v_pub.clone()
                if stab_cfg.enable_spectral_cov and ref_stats is not None:
                    hist_kw = stabilizer_kwargs_for_profile(hist_profile, for_history=True)
                    h_v_full = apply_spectral_cov_stabilizer(h_v_pub, ref_stats, **hist_kw)
                    for _fi, _alpha in enumerate(HIST_STAB_RAMP):
                        if _alpha >= 0.999:
                            h_v_dit[:, :, _fi] = h_v_full[:, :, _fi]
                        elif _alpha > 0.0:
                            h_v_dit[:, :, _fi] = (1.0 - _alpha) * h_v_pub[:, :, _fi] + _alpha * h_v_full[:, :, _fi]
                h_a = parent_handle.history_audio_raw.to(device=0, dtype=torch.float32)
                if stab_cfg.enable_spectral_cov:
                    if parent_handle.was_speech and (stab_cfg.is_idle or not req.uses_audio_ref):
                        # Suppress speech-latent energy cleanly toward quiet floor on BOTH silent idle
                        # AND non-speech physical stunts (`STUNT_PERFORM` without BGM/ASMR) so DiT never
                        # rings a 400Hz tone or hallucinates gibberish speech mid-stunt!
                        if audio_idle_ref is None:
                            audio_idle_ref = compute_audio_idle_ref(h_a)
                        idle_m = audio_idle_ref["a_mean"].to(h_a.device) if audio_idle_ref is not None else 0.0
                        h_a = idle_m + (h_a - idle_m) * 0.03
                    elif stab_cfg.is_idle:
                        if audio_idle_ref is None:
                            audio_idle_ref = compute_audio_idle_ref(h_a)
                        h_a = stabilize_idle_audio_latent(h_a, audio_idle_ref, hist_a=0, strength=0.80)

            # 4. Denoise via SM120 NVFP4-RHT16 + DeCo-FP8
            try:
                state, dit_s = sample_omni_window(
                    self.dit,
                    self.adapter,
                    setup,
                    stack,
                    seed=req.seed,
                    steps=req.steps,
                    with_hist=with_hist,
                    history_video_dit=h_v_dit,
                    history_video_pub=h_v_pub,
                    history_audio_raw=h_a,
                    abort_check_fn=abort_check,
                    return_on_gpu=True,
                )
            except Exception:
                if not canvas_hit:
                    self.canvas_mgr.evict_stack(stack)
                raise

            if state is None:
                preempted = lease.touch(req.owner)
                return WindowGenerateResponse(
                    ok=True,
                    aborted=True,
                    parent_handle_id=req.parent_handle_id,
                    width=req.width,
                    height=req.height,
                    latent_frames=req.latent_frames,
                    timing={"qwen_s": round(qwen_s, 4), "canvas_s": round(canvas_s, 4), "dit_s": round(dit_s, 4)},
                    lease_preempted=preempted,
                    engine=self.engine_name,
                )

            v_pub = state["video"].to(device=0, dtype=torch.float32).clone()
            a_pub = state["audio"].to(device=0, dtype=torch.float32).clone()

            # 5. Post-DiT spectral covariance + idle-audio stabilization (on GPU:0 -> <1ms vs ~40ms CPU!)
            spectral_info: dict[str, Any] = {}
            if not with_hist:
                ref_stats = compute_ref_stats(v_pub[:, :, :HISTORY_VIDEO])
                if not req.uses_audio_ref:
                    audio_idle_ref = compute_audio_idle_ref(a_pub)
            elif stab_cfg.enable_spectral_cov and ref_stats is not None and h_v_pub is not None:
                out_kw = stabilizer_kwargs_for_profile(
                    out_profile,
                    for_history=False,
                    spectral_blend=float(stab_cfg.spectral_blend) if stab_cfg.spectral_blend > 0.0 else 0.60,
                )
                v_pub[:, :, HISTORY_VIDEO:] = apply_spectral_cov_stabilizer(
                    v_pub[:, :, HISTORY_VIDEO:], ref_stats, **out_kw
                )
                v_pub[:, :, :HISTORY_VIDEO] = h_v_pub
                if stab_cfg.is_idle:
                    if audio_idle_ref is None:
                        audio_idle_ref = compute_audio_idle_ref(a_pub[:, :, HISTORY_AUDIO:])
                    a_pub = stabilize_idle_audio_latent(a_pub, audio_idle_ref, hist_a=HISTORY_AUDIO, strength=0.72)

            if stab_cfg.enable_spectral_cov and ref_stats is not None:
                pc_tot, pc_max_s, hi_max_s, sp_max_s = compute_spectral_health(v_pub[:, :, HISTORY_VIDEO:], ref_stats)
                spectral_info = {
                    "pc_tot": round(float(pc_tot), 4),
                    "pc_max_s": round(float(pc_max_s), 4),
                    "hi_max_s": round(float(hi_max_s), 4),
                    "sp_max_s": round(float(sp_max_s), 4),
                    "stab_profile": out_profile,
                }

            v_pub_cpu = v_pub.detach().cpu().contiguous()
            a_pub_cpu = a_pub.detach().cpu().contiguous()
            del v_pub, a_pub

            # 6. Decode via Official Rowwise-FP8 VAE
            t_v0 = time.perf_counter()
            if (self.vae_dec.width, self.vae_dec.height) != (req.width, req.height):
                spec = h3_window_spec(req.latent_frames)
                self.vae_dec.reconfigure_geometry(
                    height=req.height,
                    width=req.width,
                    latent_frames=req.latent_frames,
                    audio_frames=spec["audio_frames"],
                )

            # Prevent cross-branch `_deflicker` IIR contamination during Best-of-2 / reroll!
            df_reset = (
                (not with_hist)
                or stab_cfg.deflicker_reset
                or (req.parent_handle_id != self._last_deflicker_handle_id)
            )
            rgb_t, wav_t, vae_rec = self.vae_dec.decode_window(
                v_pub_cpu,
                a_pub_cpu,
                is_w0=(not with_hist),
                is_last=req.is_last,
                apply_deflicker=stab_cfg.apply_deflicker,
                prev_tail_override=parent_handle.vae_tail_rgb if parent_handle else None,
                use_explicit_tail=True,
                deflicker_reset=df_reset,
                copy_output=False,
            )
            vae_s = time.perf_counter() - t_v0
            vram_max = max(peak_vram_per_gpu() or [0.0])

            # Zero-copy write into pre-faulted `/dev/shm`
            rgb_np = rgb_t.numpy() if isinstance(rgb_t, torch.Tensor) else np.asarray(rgb_t, dtype=np.uint8)
            wav_np = wav_t.numpy() if isinstance(wav_t, torch.Tensor) else np.asarray(wav_t, dtype=np.float32)
            if wav_np.ndim == 3 and wav_np.shape[0] == 1:
                wav_np = wav_np[0]

            # 7. Optional in-process multi-GPU live super-resolution (`span_2x` / `nvvfx_vsr`)
            t_sr0 = time.perf_counter()
            rgb_np, out_w, out_h = self._apply_live_sr(rgb_np, req)
            sr_s = time.perf_counter() - t_sr0

            t_ipc0 = time.perf_counter()
            rgb_shm = write_rgb_shm(rgb_np)
            wav_shm = write_wav_shm(wav_np)
            ipc_s = time.perf_counter() - t_ipc0
            emit_f = int(rgb_np.shape[0])

        handle = handles.put(
            owner=req.owner,
            parent_handle_id=req.parent_handle_id,
            width=req.width,
            height=req.height,
            latent_frames=req.latent_frames,
            history_video_dit=v_pub_cpu[:, :, -HISTORY_VIDEO:].clone(),
            history_video_pub=v_pub_cpu[:, :, -HISTORY_VIDEO:].clone(),
            history_audio_raw=a_pub_cpu.clone(),
            vae_tail_rgb=vae_rec.get("next_tail"),
            ref_stats=ref_stats,
            audio_idle_ref=audio_idle_ref,
            was_speech=bool(req.uses_audio_ref),
            was_stunt=(req_profile == "stunt"),
        )
        if stab_cfg.apply_deflicker:
            self._last_deflicker_handle_id = handle.handle_id
        total_s = time.perf_counter() - t_total0
        preempted = lease.touch(req.owner)

        return WindowGenerateResponse(
            ok=True,
            aborted=False,
            handle_id=handle.handle_id,
            parent_handle_id=req.parent_handle_id,
            width=out_w,
            height=out_h,
            latent_frames=req.latent_frames,
            emit_frames=emit_f,
            window_s=round(emit_f / 24.0, 4),
            rgb_shm=rgb_shm,
            wav_shm=wav_shm,
            sample_rate=SAMPLE_RATE,
            timing={
                "qwen_s": round(qwen_s, 4),
                "qwen_cache_hit": 1.0 if q_stat.get("cache_hit") else 0.0,
                "canvas_s": round(canvas_s, 4),
                "canvas_hit": 1.0 if canvas_hit else 0.0,
                "dit_s": round(dit_s, 4),
                "vae_s": round(vae_s, 4),
                "sr_s": round(sr_s, 4),
                "ipc_s": round(ipc_s, 4),
                "total_s": round(total_s, 4),
            },
            spectral=spectral_info,
            vram_max_gb=round(vram_max, 2),
            lease_preempted=preempted,
            engine=self.engine_name,
        )

    def _apply_live_sr(self, rgb_np: np.ndarray, req: WindowGenerateRequest) -> tuple[np.ndarray, int, int]:
        kw = req.engine_kwargs or {}
        sr_model = str(kw.get("sr_model") or "").strip().lower()
        out_w = int(kw.get("output_width") or 0) or int(req.width)
        out_h = int(kw.get("output_height") or 0) or int(req.height)
        if not sr_model or (out_w == int(req.width) and out_h == int(req.height)):
            return rgb_np, int(req.width), int(req.height)

        from rh_infinite.common.upscale_span import (
            MultiGPUSpanUpscaler,
            NvVFXSuperResUpscaler,
            resolve_span_weights_path,
        )

        if sr_model in ("span_2x", "span"):
            wpath = str(resolve_span_weights_path(kw.get("sr_weights") or None))
            cache_key = f"span:{wpath}:{self.n_gpus}"
            up = self._sr_upscalers.get(cache_key)
            if up is None:
                up = MultiGPUSpanUpscaler(wpath, gpu_ids=list(range(self.n_gpus)), batch_size=1)
                self._sr_upscalers[cache_key] = up
            return up.upscale_chunk(rgb_np, out_width=out_w, out_height=out_h), out_w, out_h

        if sr_model in ("nvvfx_vsr", "nvvfx"):
            quality = str(kw.get("sr_quality") or "HIGHBITRATE_ULTRA").upper()
            cache_key = f"nvvfx:{quality}:{out_w}x{out_h}"
            up = self._sr_upscalers.get(cache_key)
            if up is None:
                up = NvVFXSuperResUpscaler(gpu_index=0, quality=quality)
                self._sr_upscalers[cache_key] = up
            return up.upscale_chunk(rgb_np, out_width=out_w, out_height=out_h), out_w, out_h

        return rgb_np, int(req.width), int(req.height)

    def shutdown(self) -> None:
        for up in self._sr_upscalers.values():
            try:
                up.close()
            except Exception:
                pass
        self._sr_upscalers.clear()
        if self.canvas_mgr is not None:
            try:
                self.canvas_mgr.clear_all()
            except Exception:
                pass
        for attr in ("vae_dec", "qwen_enc", "_single_engine"):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
            if obj is not None:
                setattr(self, attr, None)
        super().shutdown()
