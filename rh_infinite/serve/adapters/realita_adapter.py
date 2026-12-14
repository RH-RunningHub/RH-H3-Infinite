"""SenseNova-Realita SM120 Engine Adapter (`rh_infinite/serve/adapters/realita_adapter.py`).

Exposes SenseNova-Realita SM120 (`8-GPU TP4xCP2`, `4-GPU TP4xCP1`, and `1-GPU TP1xCP1`)
over the EXACT same `/v1/*` HTTP + `/dev/shm` zero-copy IPC + `HandleStore` + `CooperativeLease`
protocol used by RH-H3 Infinite.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException
from PIL import Image

from ..handle_store import HandleStore
from ..lease import LeaseManager
from ..protocol import (
    PrefixEncodeRequest,
    PrefixEncodeResponse,
    WindowGenerateRequest,
    WindowGenerateResponse,
    validate_9plus3_refs,
)
from .base import AbortCheckFn, EngineAdapter, ShmWriter


class RealitaEngineAdapter(EngineAdapter):
    """Resident SenseNova-Realita SM120 adapter supporting 8-GPU, 4-GPU, and 1-GPU topologies."""

    engine_name: str = "realita"

    def __init__(
        self,
        cfg: Any | None = None,
        *,
        n_gpus: int = 4,
        qwen_max_len: int = 4096,
        init_width: int = 768,
        init_height: int = 1344,
        vae_precision: str = "nvfp4",
        step_mode: str = "b4_4fwd",
        attn_backend: str = "deco_compact",
    ) -> None:
        if int(n_gpus) not in (1, 4, 8):
            raise ValueError(f"RealitaEngineAdapter supports n_gpus in (1, 4, 8); got {n_gpus}")
        super().__init__(n_gpus=int(n_gpus), qwen_max_len=int(qwen_max_len))
        self.cfg = cfg
        self.init_width = int(init_width)
        self.init_height = int(init_height)
        self.vae_precision = str(vae_precision)
        self.step_mode = str(step_mode)
        self.attn_backend = str(attn_backend)

        self.devs: tuple[int, ...] = tuple(range(self.n_gpus))
        self.tp_size: int = 4 if self.n_gpus >= 4 else 1
        self.cp_size: int = 2 if self.n_gpus == 8 else 1

        self.engine: Any = None
        self.vae: Any = None
        self.qwen_enc: Any = None
        self._weight_format: str = "unloaded"
        self._transformer_source: Path | None = None
        self._prefixes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    @property
    def topology(self) -> str:
        if self.n_gpus == 8:
            return "8gpu_tp4_cp2"
        if self.n_gpus == 4:
            return "4gpu_tp4_cp1"
        return "1gpu_tp1_cp1"

    def capabilities(self) -> dict[str, Any]:
        return {
            "engine": self.engine_name,
            "n_gpus": self.n_gpus,
            "topology": self.topology,
            "weight_format": self._weight_format,
            "supports_9plus3": True,
            "supports_live_streaming": self.n_gpus >= 4,
            "live_mode": "realtime_33fps" if self.n_gpus == 8 else ("realtime_25fps" if self.n_gpus == 4 else "single_gpu_1pass"),
            "supports_two_pass": False,
            "modes": ["ref2va", "refa2v", "refa2va"],
        }

    def active_canvases(self) -> list[str]:
        return [f"{k}" for k in self._sessions.keys()]

    def cached_prefixes(self) -> int:
        return len(self._prefixes)

    def _resolve_transformer_source(self) -> Path:
        from rh_infinite.common.kernel_loader import (
            resolve_realita_model_dir,
            resolve_realita_nvfp4_dir,
            resolve_realita_nvfp4_path,
        )
        from rh_infinite.realita.core.quantize import is_realita_single_fp4

        fp4_cand = (
            self.cfg.paths.realita_nvfp4_file()
            if (self.cfg is not None and hasattr(self.cfg, "paths") and hasattr(self.cfg.paths, "realita_nvfp4_file"))
            else resolve_realita_nvfp4_path()
        )
        if fp4_cand is not None and fp4_cand.is_file() and is_realita_single_fp4(fp4_cand):
            self._weight_format = "single_nvfp4"
            return fp4_cand

        legacy_nvfp4_dir = resolve_realita_nvfp4_dir()
        if legacy_nvfp4_dir.is_dir():
            self._weight_format = "legacy_nvfp4_dir"
            return legacy_nvfp4_dir

        self._weight_format = "legacy_bf16"
        base = resolve_realita_model_dir()
        sub = base / "transformer_realita"
        return sub if sub.is_dir() else base

    def load_models(self) -> None:
        import torch
        from rh_infinite.common.kernel_loader import (
            configure_persistent_jit_cache,
            ensure_runtime_paths,
            resolve_model_root,
            resolve_realita_qwen_nvfp4_dir,
        )
        from rh_infinite.realita.core.qwen_encoder import create_realita_qwen_encoder
        from rh_infinite.realita.core.unified_engine import UnifiedRealitaSM120Engine
        from rh_infinite.realita.core.vae_parallel import RealitaParallelVAE

        configure_persistent_jit_cache()
        ensure_runtime_paths()

        t0 = time.perf_counter()
        transformer_source = self._resolve_transformer_source()
        self._transformer_source = transformer_source
        h3_root = (
            self.cfg.paths.model_root_path()
            if (self.cfg is not None and hasattr(self.cfg, "paths"))
            else resolve_model_root()
        )
        qwen_nvfp4_dir = (
            self.cfg.paths.realita_qwen_nvfp4_path()
            if (self.cfg is not None and hasattr(self.cfg, "paths") and hasattr(self.cfg.paths, "realita_qwen_nvfp4_path"))
            else resolve_realita_qwen_nvfp4_dir()
        )

        print(
            f"[RH-Serve:realita] Booting {self.n_gpus}-GPU ({self.topology}, TP{self.tp_size}xCP{self.cp_size}) "
            f"resident engine (weights={transformer_source}, fmt={self._weight_format})...",
            flush=True,
        )

        self.engine = UnifiedRealitaSM120Engine(
            transformer_dir=transformer_source,
            devs=self.devs,
            tp_size=self.tp_size,
            cp_size=self.cp_size,
            do_rht=True,
            step_mode=self.step_mode,
        )
        self.vae = RealitaParallelVAE(
            h3_root=h3_root,
            devs=self.devs,
            precision=self.vae_precision,
            init_resolution=(self.init_width, self.init_height),
        )
        self.qwen_enc = create_realita_qwen_encoder(
            devs=self.devs[:4] if self.n_gpus >= 4 else (self.devs[0],),
            h3_root=h3_root,
            quant_root=qwen_nvfp4_dir,
        )

        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.ready = True
        vram = (
            [round(torch.cuda.memory_allocated(d) / (1024**3), 2) for d in self.devs if d < torch.cuda.device_count()]
            if torch.cuda.is_available()
            else []
        )
        print(
            f"[RH-Serve:realita] READY ({self.topology}) in {self.load_seconds:.1f}s | VRAM={vram} GiB",
            flush=True,
        )

    def encode_prefix(self, req: PrefixEncodeRequest) -> PrefixEncodeResponse:
        if not self.ready or self.vae is None:
            raise HTTPException(status_code=503, detail="Realita Model Server still loading weights")

        t0 = time.perf_counter()
        try:
            counts = validate_9plus3_refs(req.references)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        h = hashlib.sha256()
        ref_meta = []
        for r in req.references:
            p = Path(r.path)
            if not p.is_file():
                raise HTTPException(status_code=404, detail=f"Reference {r.kind} file not found: {p}")
            st = p.stat()
            ref_meta.append({"kind": r.kind, "path": str(p.resolve()), "size": st.st_size, "mtime": st.st_mtime_ns})
        h.update(
            json.dumps(
                {"w": req.width, "h": req.height, "base": req.base_prompt.strip(), "refs": ref_meta},
                sort_keys=True,
            ).encode("utf-8")
        )
        prefix_id = f"rpfx_{h.hexdigest()[:18]}"

        if prefix_id in self._prefixes:
            self._prefixes.move_to_end(prefix_id)
            rec = self._prefixes[prefix_id]
            return PrefixEncodeResponse(
                ok=True,
                prefix_id=prefix_id,
                cache_hit=True,
                counts=rec["counts"],
                offset=0,
                target_t=req.target_t,
                ncv=rec["ncv"],
                nca=rec["nca"],
                ref_resolutions=rec["ref_resolutions"],
                seconds=round(time.perf_counter() - t0, 4),
            )

        from rh_infinite.h3_infinite.core.encoder import decode_audio_wav_32k_stereo

        ref_img_latents = []
        ref_aud_latents = []
        ref_resolutions: list[list[int]] = []
        ref_image_paths: list[str] = []
        ref_audio_paths: list[str] = []

        for r in req.references:
            p = Path(r.path)
            if r.kind == "image":
                img = Image.open(p).convert("RGB").resize((req.width, req.height), Image.LANCZOS)
                ref_img_latents.append(self.vae.encode_reference_image(img))
                ref_resolutions.append([req.width, req.height])
                ref_image_paths.append(str(p.resolve()))
            elif r.kind == "audio":
                wav = decode_audio_wav_32k_stereo(p, max_sec=r.max_audio_sec)
                ref_aud_latents.append(self.vae.encode_reference_audio(wav))
                ref_resolutions.append([int(wav.shape[-1])])
                ref_audio_paths.append(str(p.resolve()))

        ncv = sum(int(t.numel()) // max(1, int(t.shape[-1])) for t in ref_img_latents if hasattr(t, "numel"))
        nca = sum(int(t.shape[0]) for t in ref_aud_latents if hasattr(t, "shape"))
        rec = {
            "prefix_id": prefix_id,
            "width": req.width,
            "height": req.height,
            "base_prompt": req.base_prompt,
            "ref_img_latents": ref_img_latents,
            "ref_aud_latents": ref_aud_latents,
            "ref_image_paths": ref_image_paths,
            "ref_audio_paths": ref_audio_paths,
            "ref_resolutions": ref_resolutions,
            "counts": counts,
            "ncv": ncv,
            "nca": nca,
        }
        self._prefixes[prefix_id] = rec
        while len(self._prefixes) > 32:
            self._prefixes.popitem(last=False)

        return PrefixEncodeResponse(
            ok=True,
            prefix_id=prefix_id,
            cache_hit=False,
            counts=counts,
            offset=0,
            target_t=req.target_t,
            ncv=ncv,
            nca=nca,
            ref_resolutions=ref_resolutions,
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
        import torch
        from rh_infinite.realita.single_gpu.runner import RealitaSingleGPUConfig, RealitaSingleGPURunner

        if not self.ready or self.engine is None or self.vae is None:
            raise HTTPException(status_code=503, detail="Realita Model Server still loading weights")

        pfx = self._prefixes.get(req.prefix_id)
        if pfx is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown prefix_id={req.prefix_id!r}; call /v1/prefix/encode first"
            )

        t0 = time.perf_counter()
        n_chunks = int(req.n_chunks) if req.n_chunks is not None else max(1, (req.latent_frames - 2) // 5)
        duration_s = round(n_chunks * (17.0 / 24.0), 3)

        # If the resident engine exposes a direct `generate_chunks` method, use resident hot KV cache;
        # otherwise fall back cleanly to chunked execution sharing the resident engine/VAE weights.
        gen_chunks = getattr(self.engine, "generate_chunks", None)
        if callable(gen_chunks):
            out = gen_chunks(
                prefix=pfx,
                prompt=req.motion_text or req.prompt,
                global_prompt=pfx.get("base_prompt") or req.prompt,
                width=req.width,
                height=req.height,
                n_chunks=n_chunks,
                mode=req.mode,
                seed=req.seed,
                vae=self.vae,
                qwen_enc=self.qwen_enc,
                reset_kv=(req.transition == "CUT"),
                abort_check=abort_check,
            )
            rgb_np = np.asarray(out["rgb"], dtype=np.uint8)
            wav_np = np.asarray(out["wav"], dtype=np.float32)
            timing = dict(out.get("timing") or {})
            sample_rate = int(out.get("sample_rate", 32000))
        else:
            # Clean fallback via RealitaSingleGPURunner in-memory output when using TP1xCP1
            import tempfile
            import soundfile as sf

            with tempfile.TemporaryDirectory(prefix="rh_realita_srv_") as tmpd:
                out_mp4 = Path(tmpd) / "win.mp4"
                rcfg_kwargs: dict[str, Any] = {
                    "duration_s": duration_s,
                    "width": req.width,
                    "height": req.height,
                    "task_mode": req.mode.upper().replace("REF", "Ref"),
                    "prompt": req.motion_text or req.prompt,
                    "global_prompt": pfx.get("base_prompt") or req.prompt,
                    "ref_images": [Path(p) for p in pfx.get("ref_image_paths", [])],
                    "ref_audio": Path(pfx["ref_audio_paths"][0]) if pfx.get("ref_audio_paths") else None,
                    "out_path": out_mp4,
                    "step_mode": self.step_mode,
                    "attn_backend": self.attn_backend,
                    "vae_precision": self.vae_precision,
                    "seed": req.seed,
                }
                if (
                    self._transformer_source is not None
                    and "transformer_dir" in getattr(RealitaSingleGPUConfig, "__dataclass_fields__", {})
                ):
                    rcfg_kwargs["transformer_dir"] = self._transformer_source
                rcfg = RealitaSingleGPUConfig(**rcfg_kwargs)
                runner = RealitaSingleGPURunner(rcfg)
                stats = runner.run()
                timing = {
                    "dit_s": round(float(stats.get("dit_s", 0.0)), 4),
                    "vae_s": round(float(stats.get("vae_s", 0.0)), 4),
                }
                # Read rendered video frames & audio into numpy for /dev/shm
                import av

                frames_list = []
                with av.open(str(stats["mp4_path"])) as container:
                    for frm in container.decode(video=0):
                        frames_list.append(frm.to_ndarray(format="rgb24"))
                rgb_np = np.stack(frames_list, axis=0) if frames_list else np.zeros((17, req.height, req.width, 3), dtype=np.uint8)
                wav_path = stats.get("wav_path")
                if wav_path and Path(wav_path).is_file():
                    wav_raw, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
                    wav_np = wav_raw.T.copy()
                else:
                    sample_rate = 32000
                    wav_np = np.zeros((2, int(rgb_np.shape[0] / 24.0 * sample_rate)), dtype=np.float32)

        rgb_shm = write_rgb_shm(rgb_np)
        wav_shm = write_wav_shm(wav_np)
        emit_f = int(rgb_np.shape[0])
        vram_max = (
            max(
                round(torch.cuda.max_memory_allocated(d) / (1024**3), 2)
                for d in self.devs
                if d < torch.cuda.device_count()
            )
            if torch.cuda.is_available()
            else 0.0
        )

        handle = handles.put(
            owner=req.owner,
            parent_handle_id=req.parent_handle_id,
            width=req.width,
            height=req.height,
            latent_frames=req.latent_frames,
            was_speech=bool(req.uses_audio_ref),
            extra_state={"engine": "realita", "n_chunks": n_chunks, "mode": req.mode},
        )
        total_s = time.perf_counter() - t0
        timing["total_s"] = round(total_s, 4)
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
            sample_rate=sample_rate,
            timing=timing,
            spectral={},
            vram_max_gb=vram_max,
            lease_preempted=preempted,
            engine=self.engine_name,
        )

    def shutdown(self) -> None:
        for obj in (self.engine, self.vae, self.qwen_enc):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        super().shutdown()
