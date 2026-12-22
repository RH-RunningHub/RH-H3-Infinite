"""Hardware Topology Resolver & In-Process Direct Live Engine (`topologies.py`).

Unifies all 3 RH-H3 Infinite hardware residency tiers:
  - `8` GPUs -> `tp4xcp2` (`TP=4, CP=2`, `realtime_capable=True`, 768p real-time `< 1.0 RTF`)
  - `4` GPUs -> `tp4xcp1` (`TP=4, CP=1`, single PCIe Switch GPUs 0–3, zero CP2 ring comm,
                `LiveQwen4GPUEncoder` + `OfficialFP8LivestreamDecoder(n_gpus=4)`)
  - `1` GPU  -> `buffered_streaming` (`TP=1, CP=1`, `realtime_capable=False`, Curve-AdaLN + NVFP4-RHT16
                + 1-GPU FP8 VAE via `H3TwoPassEngine`)
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import torch

from rh_infinite.common.config import StudioConfig
from rh_infinite.common.kernel_loader import configure_persistent_jit_cache, ensure_runtime_paths

from ..core.omni_ref import (
    HIST_STAB_RAMP,
    OmniRefSlotSetup,
    h3_window_spec,
    sample_omni_window,
)

TopologyMode = Literal["tp4xcp2", "tp4xcp1", "buffered_streaming"]
RELEASE_ADAPTER_TAG = "ref2va"


@dataclass(frozen=True)
class HardwareTopology:
    gpus: int
    mode: TopologyMode
    tp_size: int
    cp_size: int
    realtime_capable: bool
    streaming_class: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_topology(n_gpus: int) -> HardwareTopology:
    """Map requested GPU count (`8 | 4 | 1`) to its exact execution topology and capability metadata."""
    g = int(n_gpus)
    if g == 8:
        return HardwareTopology(
            gpus=8,
            mode="tp4xcp2",
            tp_size=4,
            cp_size=2,
            realtime_capable=True,
            streaming_class="realtime_8gpu_tp4xcp2",
            description="8-GPU TP4xCP2 production 768p real-time live streaming (RTF < 1.0)",
        )
    if g == 4:
        return HardwareTopology(
            gpus=4,
            mode="tp4xcp1",
            tp_size=4,
            cp_size=1,
            realtime_capable=False,
            streaming_class="tp4_cp1_single_switch",
            description="4-GPU TP4xCP1 single PCIe Switch live engine (GPUs 0-3, zero CP2 ring comm)",
        )
    if g == 1:
        return HardwareTopology(
            gpus=1,
            mode="buffered_streaming",
            tp_size=1,
            cp_size=1,
            realtime_capable=False,
            streaming_class="buffered_streaming",
            description="1-GPU buffered streaming (Curve-AdaLN + NVFP4-RHT16 + Gen5 swap; NOT <1.0x real-time)",
        )
    raise ValueError(f"Unsupported H3 Live GPU count={g}; expected 8, 4, or 1.")


class H3DirectLiveEngine:
    """In-process direct RH-H3 Infinite Live backend for 8-GPU, 4-GPU (`TP4xCP1`), and 1-GPU (`buffered_streaming`)."""

    def __init__(
        self,
        cfg: StudioConfig,
        *,
        gpus: int = 4,
        init_width: int = 768,
        init_height: int = 1344,
        qwen_max_len: int = 4096,
    ) -> None:
        self.cfg = cfg
        self.topology = resolve_topology(gpus)
        self.n_gpus = self.topology.gpus
        self.width = int(init_width)
        self.height = int(init_height)
        self.qwen_max_len = int(qwen_max_len)

        # Multi-GPU state (4 or 8 GPUs)
        self.dit: Any = None
        self.adapter: Any = None
        self.wstore: Any = None
        self.qwen_enc: Any = None
        self.vae_dec: Any = None
        self.prefix_engine: Any = None
        self._stacks: dict[tuple[Any, ...], tuple[OmniRefSlotSetup, Any]] = {}
        self._active_pre: dict[str, Any] | None = None

        # 1-GPU buffered streaming state
        self._single_engine: Any = None
        self._single_ref_images: list[str] = []
        self._single_ref_audios: list[str] = []

        # Streaming continuity state
        self._hist_v_pub: torch.Tensor | None = None
        self._hist_a_raw: torch.Tensor | None = None
        self._ref_stats: Any = None
        self._audio_idle_ref: Any = None
        self._prev_was_speech: bool = False
        self._prev_was_stunt: bool = False
        self._prev_vae_tail: Any = None

    def load(self) -> None:
        configure_persistent_jit_cache()
        ensure_runtime_paths()
        t0 = time.perf_counter()
        from ..core.fp4_checkpoint import is_h3_single_fp4, load_h3_single_fp4_multi_gpu, resolve_h3_single_fp4_file

        cfg_fp4_cand = self.cfg.paths.h3_nvfp4_file() if hasattr(self.cfg.paths, "h3_nvfp4_file") else None
        fp4_file = cfg_fp4_cand if is_h3_single_fp4(cfg_fp4_cand) else resolve_h3_single_fp4_file(None)

        if self.n_gpus == 1:
            from ..single_gpu.two_pass import H3TwoPassEngine

            self._single_engine = H3TwoPassEngine(
                model_root=self.cfg.paths.model_root_path(),
                fp4_path=fp4_file,
                device=0,
            )
            print(
                f"[H3DirectLiveEngine] Initialized 1-GPU buffered_streaming engine "
                f"(realtime_capable=False, single_fp4={fp4_file is not None}) in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
            return

        import torch

        from ..core.dit.live_engine_helpers import (
            peak_vram_per_gpu,
            standard_h3_extra_sigmas,
        )
        from ..core.prefix_engine import OnlinePrefixEngine
        from ..core.qwen_live_encoder import LiveQwen4GPUEncoder, LiveQwenTPEncoder
        from ..core.vae_fp8_official import OfficialFP8LivestreamDecoder

        h3_root = self.cfg.paths.model_root_path()

        avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if avail < self.n_gpus:
            raise RuntimeError(
                f"H3DirectLiveEngine(gpus={self.n_gpus}, mode={self.topology.mode}) requires {self.n_gpus} CUDA GPUs, found {avail}."
            )

        extra = standard_h3_extra_sigmas()

        if fp4_file is not None:
            print(
                f"[H3DirectLiveEngine] Booting {self.n_gpus}-GPU ({self.topology.mode}) direct live engine "
                f"from single-file NVFP4 ({fp4_file.name})...",
                flush=True,
            )
            self.dit, self.adapter, self.wstore = load_h3_single_fp4_multi_gpu(
                fp4_file,
                n_gpus=self.n_gpus,
                extra_sigmas=extra,
                name=f"h3-live-{self.topology.mode}",
            )
        else:
            from kernels.nvfp4_linear.tp4_nvfp4_pipeline import NVFP4WeightStore

            from ..core.dit.h3_chain_runtime import ChainAdapter, ChainResident
            from ..core.dit.h3_workflow_hot import bind_bounded_frontend
            from ..core.dit.h3_workflow_lora import WorkflowFactors
            from ..core.dit.live_engine_helpers import (
                AUDIO_SIGMAS,
                VIDEO_SIGMAS,
                build_minimal_dit_recipe,
                f32,
                load_release_adapter,
                model_time_f32,
            )

            adapter_dir = self.cfg.paths.adapter_path()
            dit_base_path = self.cfg.paths.dit_base_file()
            print(
                f"[H3DirectLiveEngine] Booting {self.n_gpus}-GPU ({self.topology.mode}) direct live engine "
                f"(legacy INT8c+LoRA fallback)...",
                flush=True,
            )
            recipe = build_minimal_dit_recipe(extra)
            rel_pairs, rel_manifest = load_release_adapter(adapter_dir)
            factors = WorkflowFactors(())
            dummy_curves = {
                f"blocks.{i}.adaln_proj.linear": (
                    torch.full((16, 8), 1e-4),
                    torch.full((96768, 16), 1e-4),
                    torch.zeros(96768),
                )
                for i in range(50)
            }
            dummy_curves["final_layer.adaln_proj.linear"] = (
                torch.full((16, 8), 1e-4),
                torch.full((10752, 16), 1e-4),
                torch.zeros(10752),
            )
            for tag in ("dasiwa", "eros"):
                factors.models[tag] = dict(ordinary={}, curves=dummy_curves)
                factors.records[tag] = dict(sha256="zero-strength-unused", metadata={}, path="unused")
            factors.models[RELEASE_ADAPTER_TAG] = dict(ordinary=rel_pairs, curves={})
            factors.records[RELEASE_ADAPTER_TAG] = dict(
                sha256=rel_manifest["sha256"],
                metadata=rel_manifest,
                path=str(adapter_dir / "adapter.safetensors"),
            )

            self.dit = ChainResident(f"h3-live-{self.topology.mode}", h3_root, n_gpus=self.n_gpus).load_workflow(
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

            self.wstore = NVFP4WeightStore(self.dit, self.adapter, do_rht=True, n_gpus=self.n_gpus)
            for k in list(self.dit.store.keys()):
                if isinstance(k, tuple) and len(k) == 4 and k[0] in ("q", "s"):
                    del self.dit.store[k]
            self.adapter.fused_parts.clear()
            gc.collect()
            for d in range(self.n_gpus):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()

        if self.n_gpus == 4:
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

        init_spec = h3_window_spec(self.cfg.engine.latent_frames)
        self.vae_dec = OfficialFP8LivestreamDecoder(
            h3_root,
            height=self.height,
            width=self.width,
            latent_frames=init_spec["latent_frames"],
            audio_frames=init_spec["audio_frames"],
            n_gpus=self.n_gpus,
        )
        self.prefix_engine = OnlinePrefixEngine(
            h3_model_root=h3_root,
            cache_dir=self.cfg.paths.cache_path(),
        )
        print(
            f"[H3DirectLiveEngine] READY ({self.topology.mode}, {self.n_gpus} GPUs) in {time.perf_counter() - t0:.1f}s | "
            f"VRAM={peak_vram_per_gpu(self.n_gpus)} GiB",
            flush=True,
        )

    def reset_continuity(self) -> None:
        self._hist_v_pub = None
        self._hist_a_raw = None
        self._ref_stats = None
        self._audio_idle_ref = None
        self._prev_was_speech = False
        self._prev_was_stunt = False
        self._prev_vae_tail = None

    def set_host_refs(
        self,
        *,
        host_pkg: Any = None,
        ref_image: Path | None = None,
        ref_audio: Path | None = None,
        ref_image_override: Path | None = None,
        ref_audio_override: Path | None = None,
        width: int,
        height: int,
        base_prompt: str = "",
        explicit_prefix_pt: str | Path | None = None,
    ) -> dict[str, Any]:
        del base_prompt
        self.width = int(width)
        self.height = int(height)
        self.reset_continuity()

        eff_img = ref_image_override or ref_image
        eff_aud = ref_audio_override or ref_audio

        if self.n_gpus == 1:
            self._single_ref_images = [str(eff_img)] if (eff_img and Path(eff_img).is_file()) else []
            self._single_ref_audios = [str(eff_aud)] if (eff_aud and Path(eff_aud).is_file()) else []
            stem = Path(eff_img).stem if eff_img else (getattr(host_pkg, "host_id", "host") or "host")
            return {"prefix_id": f"1gpu_{stem}", "cache_hit": False, "seconds": 0.0}

        if host_pkg is None:
            from rh_infinite.agent.grounding import load_host_package

            host_pkg = load_host_package(self.cfg.engine.host)

        t0 = time.perf_counter()
        pre, cache_path, hit = self.prefix_engine.resolve_or_build(
            host_pkg=host_pkg,
            qwen_enc=self.qwen_enc,
            width=self.width,
            height=self.height,
            target_t=int(self.cfg.engine.target_text_tokens),
            ref_image_override=ref_image_override,
            ref_audio_override=ref_audio_override,
            explicit_prefix_pt=Path(explicit_prefix_pt) if explicit_prefix_pt else None,
            video_vae=self.vae_dec._vae,
            audio_vae=self.vae_dec._audio_vae,
            apply_immediately=True,
        )
        self._active_pre = pre
        self._clear_stacks()
        return {
            "prefix_id": f"direct_{cache_path.stem}",
            "cache_hit": bool(hit),
            "seconds": round(time.perf_counter() - t0, 3),
        }

    def _clear_stacks(self) -> None:
        import torch

        if torch.cuda.is_available():
            for d in range(min(self.n_gpus, torch.cuda.device_count())):
                torch.cuda.synchronize(d)
        for _, st in self._stacks.values():
            st.end_request()
        self._stacks.clear()
        gc.collect()
        # Intentionally avoid `torch.cuda.empty_cache()` while QwenTP / DecodeGraph CUDAGraphs stay live.

    def _acquire_stack(
        self,
        *,
        fx: dict[str, Any],
        latent_frames: int,
        uses_audio_ref: bool,
    ) -> tuple[OmniRefSlotSetup, Any]:
        import torch

        from ..core.dit.live_engine_helpers import NVFP4CanvasStack

        wspec = h3_window_spec(latent_frames)
        at = int(wspec["audio_frames"])
        want_sparse = (self.n_gpus == 8) and self.cfg.sparse_attn.should_enable(self.width, self.height)
        key = (self.width, self.height, latent_frames, bool(uses_audio_ref), bool(want_sparse))
        if key in self._stacks:
            setup, stack = self._stacks[key]
            setup.meta["prompt_embeds"] = fx["prompt_embeds"].to(device=0, dtype=torch.bfloat16)
            return setup, stack

        if len(self._stacks) >= 3:
            if torch.cuda.is_available():
                for d in range(min(self.n_gpus, torch.cuda.device_count())):
                    torch.cuda.synchronize(d)
            old_k = next(iter(self._stacks))
            _, old_st = self._stacks.pop(old_k)
            old_st.end_request()

        refs_meta = [SimpleNamespace(kind="image", has_audio=False) for _ in fx["condition_latents"]]
        if uses_audio_ref and fx["audio_condition_latents"]:
            refs_meta.extend(SimpleNamespace(kind="audio", has_audio=True) for _ in fx["audio_condition_latents"])

        setup = OmniRefSlotSetup(
            text_token_tags=fx["text_token_tags"],
            prompt_embeds=fx["prompt_embeds"],
            references=refs_meta,
            condition_latents=fx["condition_latents"],
            audio_condition_latents=fx["audio_condition_latents"] if uses_audio_ref else [],
            width=self.width,
            height=self.height,
            latent_frames=latent_frames,
            audio_frames=at,
            uses_audio_ref=uses_audio_ref,
            device=0,
        )
        enable_attn_cg = os.environ.get("H3_ATTENTION_CUDA_GRAPHS", "0").strip().lower() in ("1", "true", "yes")
        stack = NVFP4CanvasStack(
            self.dit,
            self.wstore,
            setup,
            use_sparse_attn=want_sparse,
            sparse_dense_layers=set(self.cfg.sparse_attn.dense_layers),
            sparse_win_frames=self.cfg.sparse_attn.win_frames,
            sparse_halo_frames=self.cfg.sparse_attn.halo_frames,
            sparse_anchor_frames=self.cfg.sparse_attn.anchor_frames,
            sparse_sink_video_stride=self.cfg.sparse_attn.sink_video_stride,
            use_cuda_graphs=enable_attn_cg,
        )
        self._stacks[key] = (setup, stack)
        return setup, stack

    def generate_window(
        self,
        *,
        prompt: str,
        latent_frames: int,
        seed: int,
        is_seg_w0: bool,
        is_last: bool,
        uses_audio_ref: bool,
        stabilize_profile: str = "baseline",
    ) -> dict[str, Any]:
        """Generate one live window across 8-GPU (`TP4xCP2`), 4-GPU (`TP4xCP1`), or 1-GPU (`buffered_streaming`)."""
        import torch

        from ..core.dit.live_engine_helpers import HISTORY_AUDIO, HISTORY_VIDEO, SAMPLE_RATE, peak_vram_per_gpu

        with torch.inference_mode():
            return self._generate_window_impl(
                prompt=prompt,
                latent_frames=latent_frames,
                seed=seed,
                is_seg_w0=is_seg_w0,
                is_last=is_last,
                uses_audio_ref=uses_audio_ref,
                stabilize_profile=stabilize_profile,
                torch=torch,
                HISTORY_AUDIO=HISTORY_AUDIO,
                HISTORY_VIDEO=HISTORY_VIDEO,
                SAMPLE_RATE=SAMPLE_RATE,
                peak_vram_per_gpu=peak_vram_per_gpu,
            )

    def _generate_window_impl(
        self,
        *,
        prompt: str,
        latent_frames: int,
        seed: int,
        is_seg_w0: bool,
        is_last: bool,
        uses_audio_ref: bool,
        stabilize_profile: str,
        torch: Any,
        HISTORY_AUDIO: int,
        HISTORY_VIDEO: int,
        SAMPLE_RATE: int,
        peak_vram_per_gpu: Any,
    ) -> dict[str, Any]:
        if self.n_gpus == 1:
            assert self._single_engine is not None
            res = self._single_engine.render_window(
                prompt=prompt,
                width=self.width,
                height=self.height,
                latent_frames=latent_frames,
                seed=seed,
                ref_images=self._single_ref_images,
                ref_audios=self._single_ref_audios if uses_audio_ref else [],
                tier="2+2",
                two_pass=True,
                with_hist=(not is_seg_w0 and self._hist_v_pub is not None),
                history_video=self._hist_v_pub,
                history_audio=self._hist_a_raw,
                decode_pixels=True,
                is_last=is_last,
                next_is_continue=(not is_last),
                uses_audio_ref=uses_audio_ref,
            )
            self._hist_v_pub = res["history_video_pub"]
            self._hist_a_raw = res["history_audio_raw"]
            return {
                "rgb": res["rgb"],
                "wav": res["wav"],
                "sample_rate": res["sample_rate"],
                "timing": res["timing"],
                "spectral": {},
                "vram_max_gb": float(res["peak_vram_gib"]),
            }

        from rh_infinite.common.physics import (
            apply_spectral_cov_stabilizer,
            compute_audio_idle_ref,
            compute_ref_stats,
            compute_spectral_health,
            stabilize_idle_audio_latent,
            stabilizer_kwargs_for_profile,
        )

        t_tot = time.perf_counter()
        for d in range(self.n_gpus):
            torch.cuda.reset_peak_memory_stats(d)

        t_q0 = time.perf_counter()
        fx, _ = self.qwen_enc.encode(prompt, uses_audio_ref=uses_audio_ref)
        qwen_s = time.perf_counter() - t_q0

        setup, stack = self._acquire_stack(fx=fx, latent_frames=latent_frames, uses_audio_ref=uses_audio_ref)
        with_hist = (not is_seg_w0) and (self._hist_v_pub is not None) and (self._hist_a_raw is not None)
        req_profile = str(stabilize_profile or "baseline").strip().lower()
        parent_was_stunt = bool(self._prev_was_stunt) if with_hist else False
        hist_profile = "stunt" if (parent_was_stunt or req_profile in ("stunt", "stunt_exit")) else "baseline"
        out_profile = "stunt_exit" if (req_profile == "baseline" and parent_was_stunt) else req_profile

        h_v_pub = h_v_dit = h_a = None
        if with_hist and self._hist_v_pub is not None and self._hist_a_raw is not None:
            h_v_pub = self._hist_v_pub.float().clone()
            h_v_dit = h_v_pub.clone()
            if self._ref_stats is not None:
                hist_kw = stabilizer_kwargs_for_profile(hist_profile, for_history=True)
                h_v_full = apply_spectral_cov_stabilizer(h_v_pub, self._ref_stats, **hist_kw)
                for fi, alpha in enumerate(HIST_STAB_RAMP):
                    if alpha >= 0.999:
                        h_v_dit[:, :, fi] = h_v_full[:, :, fi]
                    elif alpha > 0.0:
                        h_v_dit[:, :, fi] = (1.0 - alpha) * h_v_pub[:, :, fi] + alpha * h_v_full[:, :, fi]
            h_a = self._hist_a_raw.float().clone()
            if not uses_audio_ref:
                if self._audio_idle_ref is None:
                    self._audio_idle_ref = compute_audio_idle_ref(h_a)
                if self._prev_was_speech:
                    h_a[:, :, -32:] = h_a[:, :, -32:] * 0.06
                else:
                    h_a = stabilize_idle_audio_latent(h_a, self._audio_idle_ref, hist_a=0, strength=0.80)

        state, dit_s = sample_omni_window(
            self.dit,
            self.adapter,
            setup,
            stack,
            seed=seed,
            steps=4,
            with_hist=with_hist,
            history_video_dit=h_v_dit,
            history_video_pub=h_v_pub,
            history_audio_raw=h_a,
        )
        assert state is not None
        v_pub = state["video"].float().clone()
        a_pub = state["audio"].float().clone()

        spectral_info: dict[str, Any] = {}
        if not with_hist:
            self._ref_stats = compute_ref_stats(v_pub[:, :, :HISTORY_VIDEO])
            if not uses_audio_ref:
                self._audio_idle_ref = compute_audio_idle_ref(a_pub)
        elif self._ref_stats is not None and h_v_pub is not None:
            out_kw = stabilizer_kwargs_for_profile(out_profile, for_history=False, spectral_blend=0.60)
            v_pub[:, :, HISTORY_VIDEO:] = apply_spectral_cov_stabilizer(
                v_pub[:, :, HISTORY_VIDEO:], self._ref_stats, **out_kw
            )
            v_pub[:, :, :HISTORY_VIDEO] = h_v_pub
            if not uses_audio_ref:
                if self._audio_idle_ref is None:
                    self._audio_idle_ref = compute_audio_idle_ref(a_pub)
                elif self._prev_was_speech:
                    self._audio_idle_ref = compute_audio_idle_ref(a_pub[:, :, HISTORY_AUDIO:])
                a_pub = stabilize_idle_audio_latent(a_pub, self._audio_idle_ref, hist_a=HISTORY_AUDIO, strength=0.65)

        if self._ref_stats is not None:
            pc_tot, pc_max_s, hi_max_s, sp_max_s = compute_spectral_health(v_pub[:, :, HISTORY_VIDEO:], self._ref_stats)
            spectral_info = {
                "pc_tot": round(float(pc_tot), 4),
                "pc_max_s": round(float(pc_max_s), 4),
                "hi_max_s": round(float(hi_max_s), 4),
                "sp_max_s": round(float(sp_max_s), 4),
                "stab_profile": out_profile,
            }

        t_v0 = time.perf_counter()
        wspec = h3_window_spec(latent_frames)
        if (self.vae_dec.width, self.vae_dec.height) != (self.width, self.height):
            self.vae_dec.reconfigure_geometry(
                height=self.height,
                width=self.width,
                latent_frames=latent_frames,
                audio_frames=wspec["audio_frames"],
            )
        rgb_t, wav_t, vae_rec = self.vae_dec.decode_window(
            v_pub,
            a_pub,
            is_w0=(not with_hist),
            is_last=is_last,
            apply_deflicker=False,
            prev_tail_override=self._prev_vae_tail,
            use_explicit_tail=True,
            deflicker_reset=(not with_hist),
            copy_output=False,
        )
        vae_s = time.perf_counter() - t_v0
        self._prev_vae_tail = vae_rec.get("next_tail")
        self._hist_v_pub = v_pub[:, :, -HISTORY_VIDEO:].clone()
        self._hist_a_raw = a_pub.clone()
        self._prev_was_speech = bool(uses_audio_ref)
        self._prev_was_stunt = (req_profile == "stunt")

        rgb_np = rgb_t.numpy() if isinstance(rgb_t, torch.Tensor) else np.asarray(rgb_t, dtype=np.uint8)
        wav_np = wav_t.numpy() if isinstance(wav_t, torch.Tensor) else np.asarray(wav_t, dtype=np.float32)
        if wav_np.ndim == 3 and wav_np.shape[0] == 1:
            wav_np = wav_np[0]
        vram_max = max(peak_vram_per_gpu(self.n_gpus) or [0.0])
        total_s = time.perf_counter() - t_tot
        return {
            "rgb": rgb_np,
            "wav": wav_np,
            "sample_rate": SAMPLE_RATE,
            "timing": {
                "qwen_s": round(qwen_s, 4),
                "dit_s": round(dit_s, 4),
                "vae_s": round(vae_s, 4),
                "ipc_s": 0.0,
                "total_s": round(total_s, 4),
            },
            "spectral": spectral_info,
            "vram_max_gb": round(vram_max, 2),
        }

    def close(self) -> None:
        if self._single_engine is not None:
            self._single_engine.close()
            self._single_engine = None
        self._clear_stacks()
        if self.qwen_enc is not None and hasattr(self.qwen_enc, "close"):
            self.qwen_enc.close()
        if self.vae_dec is not None and hasattr(self.vae_dec, "close"):
            self.vae_dec.close()
        if self.wstore is not None and hasattr(self.wstore, "close"):
            self.wstore.close()
            self.wstore = None
        if self.dit is not None and hasattr(self.dit, "close"):
            self.dit.close()
            self.dit = None


__all__ = [
    "H3DirectLiveEngine",
    "HardwareTopology",
    "TopologyMode",
    "resolve_topology",
]
