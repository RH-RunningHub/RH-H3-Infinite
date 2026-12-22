"""Zero-Recompile Online Reference Prefix Engine (`prefix_engine.py`).

Works identically with both 8-GPU `LiveQwenTPEncoder` and 4-GPU `LiveQwen4GPUEncoder`:
  1. Content-addressed cache key: `sha256(ref_image, ref_audio, subject_prefix, W, H, target_t)`.
  2. Cache hit loads in `<150 ms`.
  3. Cache miss encodes image/audio VAE refs + lightweight 1-shard Qwen3-VL VisionTower + 50-layer
     3D M-RoPE + DeepStack prefill on the resident Qwen encoder in `~1.5s`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from rh_infinite.common.kernel_loader import ensure_runtime_paths, resolve_cache_dir, resolve_model_root

from .dit.tensor_utils import subset
from .encoder import ENCODE_SEED, H3ConditionEncoder, PIXEL_MEAN, PIXEL_STD, decode_audio_wav_32k_stereo
from .qwen_live_encoder import FILL


def compute_prefix_cache_key(
    *,
    ref_image_path: Path,
    ref_audio_path: Path | None,
    subject_prefix: str,
    width: int,
    height: int,
    target_t: int,
) -> str:
    h = hashlib.sha256()
    h.update(ref_image_path.read_bytes())
    if ref_audio_path is not None and ref_audio_path.is_file():
        h.update(ref_audio_path.read_bytes())
    h.update(
        json.dumps(
            {
                "subject_prefix": subject_prefix,
                "width": int(width),
                "height": int(height),
                "target_t": int(target_t),
                "schema": "prefix_v2_mm50",
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    )
    return h.hexdigest()[:20]


def _fit_prompt_string(tok, prompt: str, want_text_tokens: int) -> str:
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) > want_text_tokens:
        ids = ids[:want_text_tokens]
    elif len(ids) < want_text_tokens:
        fids = [tok.encode(" " + w, add_special_tokens=False)[-1] for w in FILL]
        need = want_text_tokens - len(ids)
        ids = ids + [fids[i % len(fids)] for i in range(need)]
    return tok.decode(ids, skip_special_tokens=False)


def _pick_freest_cuda_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    if n <= 1:
        return "cuda:0"
    candidates = list(range(1, n - 1)) if n >= 4 else list(range(n))
    best_d = candidates[0]
    best_free = -1
    for d in candidates:
        try:
            free_b, _ = torch.cuda.mem_get_info(d)
        except Exception:
            free_b = 0
        if free_b > best_free:
            best_free = free_b
            best_d = d
    return f"cuda:{best_d}"


class OnlinePrefixEngine:
    """Content-addressed online prefix cache & VisionTower + Resident-Qwen builder."""

    def __init__(
        self,
        *,
        h3_model_root: Path | str | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        ensure_runtime_paths()
        self.h3_model_root = Path(h3_model_root) if h3_model_root is not None else resolve_model_root()
        self.te_dir = self.h3_model_root / "text_encoder"
        self.cache_root = (Path(cache_dir) if cache_dir is not None else resolve_cache_dir()) / "prefixes"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._prefix_pipe: Any = None
        self._processor: Any = None
        self._vision_model: Any = None
        self._vision_merge_size: int = 2

    def _ensure_presentation_pipe(self) -> tuple[Any, Any]:
        if self._prefix_pipe is not None and self._processor is not None:
            return self._prefix_pipe, self._processor

        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.te_dir, local_files_only=True)
        pipe = subset(
            "ref2va",
            lambda name: not name.startswith(("denoise.", "decode.", "vae_encoder")),
            model_dir=self.h3_model_root,
        )
        rf_names = {comp.name for comp in pipe.blocks.expected_components}
        pipe.load_components(
            names=[n for n in ("tokenizer", "processor", "image_processor", "video_processor") if n in rf_names],
            local_files_only=True,
        )
        self._prefix_pipe = pipe
        return self._prefix_pipe, self._processor

    @torch.inference_mode()
    def _extract_presentation(
        self,
        *,
        img: Image.Image,
        base_prompt: str,
        width: int,
        height: int,
        target_t: int,
    ) -> dict[str, Any]:
        import diffusers.modular_pipelines.minimax_h3.encoders as enc_mod
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

        pipe, processor = self._ensure_presentation_pipe()
        tok = processor.tokenizer
        short_edge = min(int(width), int(height))
        pipe.register_to_config(
            canvas_short_edge=short_edge,
            canvas_max_pixels=max(1032192, int(width) * int(height)),
            reference_image_short_edge=short_edge,
        )

        class _StubTE:
            device = torch.device("cpu")
            dtype = torch.bfloat16

        if "text_encoder" in {c.name for c in pipe.blocks.expected_components}:
            pipe.update_components(text_encoder=_StubTE())

        cap: dict[str, Any] = {}
        orig = enc_mod.get_qwen3vl_prompt_embeds

        def _spy_stub(text_encoder, proc, token_ids, vision_inputs, **kw):
            cap["ids"] = list(token_ids)
            cap["vision"] = vision_inputs
            return torch.zeros((1, len(token_ids), 5120), dtype=torch.bfloat16)

        enc_mod.get_qwen3vl_prompt_embeds = _spy_stub
        try:
            raw_ntok = len(tok(base_prompt, add_special_tokens=False)["input_ids"])
            pipe(
                prompt=base_prompt,
                height=int(height),
                width=int(width),
                num_frames=124,
                references=[MiniMaxH3ImageReference(image=img)],
            )
            offset = len(cap["ids"]) - raw_ntok
            want_text = int(target_t) - offset
            if want_text < 64:
                target_t = ((offset + raw_ntok + 256 + 31) // 32) * 32
                want_text = target_t - offset
            padded_prompt = _fit_prompt_string(tok, base_prompt, want_text)
            st = pipe(
                prompt=padded_prompt,
                height=int(height),
                width=int(width),
                num_frames=124,
                references=[MiniMaxH3ImageReference(image=img)],
            )
        finally:
            enc_mod.get_qwen3vl_prompt_embeds = orig

        ids = list(cap["ids"])
        if len(ids) > target_t:
            ids = ids[:target_t]
        elif len(ids) < target_t:
            pad_id = tok.encode(" natural", add_special_tokens=False)[-1]
            ids = ids + [pad_id] * (target_t - len(ids))

        ref_tags = st.get("text_token_tags").detach().cpu()
        if ref_tags.shape[0] != len(ids):
            ref_tags = torch.cat([ref_tags[:offset], torch.ones(len(ids) - offset, dtype=ref_tags.dtype)])

        return {
            "ids": ids,
            "vision": cap["vision"],
            "ref_tags": ref_tags,
            "offset": offset,
            "target_t": len(ids),
            "padded_prompt": padded_prompt,
            "image_token_id": int(getattr(processor, "image_token_id", tok.convert_tokens_to_ids("<|image_pad|>"))),
        }

    @torch.inference_mode()
    def _run_lightweight_vision_tower(
        self,
        vision_inputs: dict[str, Any],
        *,
        device: str = "cuda:0",
    ) -> tuple[torch.Tensor, list[torch.Tensor], int, int]:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        if self._vision_model is None:
            cfg = Qwen3VLConfig.from_pretrained(self.te_dir, local_files_only=True)
            vis_cfg = cfg.vision_config
            vis_cfg._attn_implementation = "sdpa"
            self._vision_merge_size = int(getattr(vis_cfg, "spatial_merge_size", 2))

            idx_path = self.te_dir / "model.safetensors.index.json"
            if idx_path.is_file():
                wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
                vis_keys = [k for k in wmap if k.startswith("model.visual.")]
                shards = sorted({wmap[k] for k in vis_keys})
            else:
                shards = ["model.safetensors"]

            state: dict[str, torch.Tensor] = {}
            for sh in shards:
                with safe_open(str(self.te_dir / sh), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.startswith("model.visual."):
                            state[k[len("model.visual.") :]] = f.get_tensor(k)

            vis_model = Qwen3VLVisionModel._from_config(vis_cfg)
            missing, _ = vis_model.load_state_dict(state, strict=False, assign=True)
            if missing:
                raise RuntimeError(f"VisionTower missing keys: {missing[:5]}")
            del state
            self._vision_model = vis_model.eval()

        merge_size = self._vision_merge_size
        vis_model = self._vision_model.to(device)
        try:
            pixel_values = vision_inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
            grid_thw = vision_inputs["image_grid_thw"].to(device=device)
            out = vis_model(pixel_values, grid_thw=grid_thw)
            emb = out.pooler_output.detach().cpu().contiguous()
            ds = [t.detach().cpu().contiguous() for t in (out.deepstack_features or [])]
            thw0 = grid_thw[0].tolist()
            gh = int(thw0[1]) // merge_size
            gw = int(thw0[2]) // merge_size
        finally:
            self._vision_model.to("cpu")
            gc.collect()
            if torch.cuda.is_available() and device.startswith("cuda"):
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
        return emb, ds, gh, gw

    @torch.inference_mode()
    def _encode_vae_refs(
        self,
        *,
        img: Image.Image,
        ref_audio_path: Path | None,
        video_vae: Any | None = None,
        audio_vae: Any | None = None,
        device: str = "cuda:0",
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

        enc = H3ConditionEncoder(self.h3_model_root)
        owned_vaes = (video_vae is None) or (ref_audio_path is not None and audio_vae is None)
        if owned_vaes:
            enc._load_vaes("cpu")
            v_vae = video_vae if video_vae is not None else enc._vae
            a_vae = audio_vae if audio_vae is not None else enc._audio_vae
        else:
            v_vae = video_vae
            a_vae = audio_vae

        def _move_submodules(mod: Any, names: tuple[str, ...], target: str) -> None:
            for nm in names:
                sub = getattr(mod, nm, None)
                if sub is not None:
                    sub.to(target)

        v_enc_parts = ("encoder", "quant_conv")
        a_enc_parts = ("encoder", "pre_block", "mean_proj", "logs_proj")

        try:
            _move_submodules(v_vae, v_enc_parts, device)
            try:
                arr = np.array(img, dtype=np.uint8, copy=True)
                pix = torch.from_numpy(arr).to(device).permute(2, 0, 1)[None, :, None]
                img_lat = (
                    encode_vae_condition(v_vae, pix, PIXEL_MEAN, PIXEL_STD, encode_seed=ENCODE_SEED)
                    .to(torch.bfloat16)
                    .cpu()
                    .contiguous()
                )
                cond_latents = [img_lat]
            finally:
                _move_submodules(v_vae, v_enc_parts, "cpu")
                if torch.cuda.is_available() and device.startswith("cuda"):
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()

            aud_latents: list[torch.Tensor] = []
            if ref_audio_path is not None and ref_audio_path.is_file() and a_vae is not None:
                _move_submodules(a_vae, a_enc_parts, device)
                try:
                    wav_np = decode_audio_wav_32k_stereo(ref_audio_path, max_sec=4.0)
                    wav_t = torch.from_numpy(np.ascontiguousarray(wav_np)).to(device=device, dtype=torch.float32)
                    posterior = a_vae.encode(wav_t[:, None], return_dict=False)[0]
                    latents = posterior.mode().float().cpu().transpose(1, 2)
                    a_mean = torch.tensor(a_vae.config.latents_mean, dtype=torch.float32).view(1, 1, -1)
                    a_std = torch.tensor(a_vae.config.latents_std, dtype=torch.float32).view(1, 1, -1)
                    normalized = (latents - a_mean) / a_std
                    aud_latents = [normalized.reshape(-1, latents.shape[-1]).to(torch.bfloat16).contiguous()]
                finally:
                    _move_submodules(a_vae, a_enc_parts, "cpu")
                    if torch.cuda.is_available() and device.startswith("cuda"):
                        with torch.cuda.device(device):
                            torch.cuda.empty_cache()
        finally:
            if owned_vaes:
                enc.unload_vaes()
            gc.collect()
            if torch.cuda.is_available() and device.startswith("cuda"):
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()

        return cond_latents, aud_latents

    @torch.inference_mode()
    def resolve_or_build(
        self,
        *,
        host_pkg: Any,
        qwen_enc: Any,
        width: int,
        height: int,
        target_t: int = 1536,
        ref_image_override: Path | None = None,
        ref_audio_override: Path | None = None,
        explicit_prefix_pt: Path | None = None,
        video_vae: Any | None = None,
        audio_vae: Any | None = None,
        apply_immediately: bool = True,
    ) -> tuple[dict[str, Any], Path, bool]:
        from rh_infinite.agent.compilers import compile_warmup_h3_prompt
        from rh_infinite.agent.grounding import resolve_host_asset, verify_prefix_parity

        ref_img = (
            Path(ref_image_override)
            if ref_image_override is not None
            else resolve_host_asset(host_pkg.visual.ref_image_path)
        )
        ref_aud = (
            Path(ref_audio_override)
            if ref_audio_override is not None
            else resolve_host_asset(host_pkg.vocal.ref_audio_path)
        )
        if not ref_img.is_file():
            raise FileNotFoundError(f"Reference image not found: {ref_img}")

        if explicit_prefix_pt is not None and explicit_prefix_pt.is_file():
            pre = torch.load(explicit_prefix_pt, map_location="cpu", weights_only=False)
            ok, msg = verify_prefix_parity(
                host_pkg,
                {
                    "width": int(pre.get("width", width)),
                    "height": int(pre.get("height", height)),
                    "visual_hash": str(pre.get("visual_hash", "")),
                    "base_prompt": str(pre.get("base_prompt", "")),
                },
                expected_geometry=(int(width), int(height)),
            )
            if ok and ref_image_override is None and ref_audio_override is None:
                if apply_immediately:
                    qwen_enc.apply_prefix(pre)
                return pre, explicit_prefix_pt, True

        cache_key = compute_prefix_cache_key(
            ref_image_path=ref_img,
            ref_audio_path=ref_aud if ref_aud.is_file() else None,
            subject_prefix=host_pkg.shared_prefix_speech(),
            width=int(width),
            height=int(height),
            target_t=int(target_t),
        )
        cache_path = self.cache_root / f"{host_pkg.host_id}_{int(width)}x{int(height)}_{cache_key}.pt"
        if cache_path.is_file():
            pre = torch.load(cache_path, map_location="cpu", weights_only=False)
            if apply_immediately:
                qwen_enc.apply_prefix(pre)
            return pre, cache_path, True

        t0 = time.perf_counter()
        img = Image.open(ref_img).convert("RGB")
        if img.size != (int(width), int(height)):
            img = img.resize((int(width), int(height)), Image.Resampling.LANCZOS)

        init_say = (
            "Hey everyone, welcome in!"
            if host_pkg.persona.language == "en"
            else "哈喽大家好呀，欢迎来到直播间！"
        )
        base_prompt = compile_warmup_h3_prompt(
            host_pkg,
            spoken_line=init_say,
            visual_cue="smiles warmly while looking forward with bright eyes",
        )

        pres = self._extract_presentation(
            img=img,
            base_prompt=base_prompt,
            width=int(width),
            height=int(height),
            target_t=int(target_t),
        )
        work_dev = _pick_freest_cuda_device()
        cond_latents, aud_latents = self._encode_vae_refs(
            img=img,
            ref_audio_path=ref_aud if ref_aud.is_file() else None,
            video_vae=video_vae,
            audio_vae=audio_vae,
            device=work_dev,
        )
        emb, ds, gh, gw = self._run_lightweight_vision_tower(pres["vision"], device=work_dev)
        ids = pres["ids"]
        img_tok_id = pres["image_token_id"]
        row_start = ids.index(img_tok_id)
        mm = {"row": row_start, "emb": emb, "ds": ds, "gh": gh, "gw": gw}

        ref_h50, ref_kv, rope_delta = qwen_enc.build_prefix_mm(ids, mm)
        pre: dict[str, Any] = {
            "ref_ids": ids,
            "ref_h50": ref_h50,
            "ref_kv": ref_kv,
            "rope_deltas": torch.tensor([[rope_delta]], dtype=torch.long),
            "ref_tags": pres["ref_tags"],
            "target_t": pres["target_t"],
            "offset": pres["offset"],
            "width": int(width),
            "height": int(height),
            "scene": host_pkg.host_id,
            "host_id": host_pkg.host_id,
            "visual_hash": host_pkg.visual_hash(),
            "base_prompt": pres["padded_prompt"],
            "condition_latents": cond_latents,
            "audio_condition_latents": aud_latents,
        }
        tmp_path = cache_path.with_suffix(".pt.tmp")
        torch.save(pre, tmp_path)
        tmp_path.replace(cache_path)

        if apply_immediately:
            qwen_enc.apply_prefix(pre)

        print(
            f"[PrefixEngine] Built prefix in {time.perf_counter() - t0:.2f}s "
            f"(host={host_pkg.host_id}, {width}x{height}, target_t={pres['target_t']}, offset={pres['offset']})",
            flush=True,
        )
        return pre, cache_path, False


__all__ = ["OnlinePrefixEngine", "compute_prefix_cache_key"]
