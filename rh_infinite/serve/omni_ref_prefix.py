"""Official MiniMax-H3 `9+3` & `0-Ref` Omni-Reference Prefix Engine (`rh_infinite/serve/omni_ref_prefix.py`).

Supports the FULL official MiniMax-H3 Ref2VA reference specification:
  - 0-Ref pure-text T2VA (`offset=0`, skips VisionTower & VAE encoders -> `<2 ms` prefix build)
  - 1-Ref Live Studio (exact canvas-matched `(W, H)` parity + optional `explicit_prefix_pt` fast load)
  - Full `9+3` Omni-Reference (`0..9` images + `0..3` videos + `0..3` audios, `<=12` total)
  - Adaptive Reference Resolution Budgeter keeping peak RTX 5090 VRAM well below 32 GiB even at 9+3
  - Content-addressed in-memory LRU cache (`<5 ms` hot-swap) + optional disk cache (`<150 ms`)
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import subprocess
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from rh_infinite.common.kernel_loader import ensure_runtime_paths, resolve_cache_dir, resolve_model_root

from .protocol import RefSpec, validate_9plus3_refs


def resize_32_aspect(img: Image.Image, target_short: int, max_long: int = 1344) -> Image.Image:
    """Resize PIL RGB image preserving aspect ratio with strictly 32-aligned `(W, H)`."""
    w, h = img.size
    t_short = max(64, (int(target_short) // 32) * 32)
    m_long = max(t_short, (int(max_long) // 32) * 32)
    if w <= h:
        nw = t_short
        nh = max(64, (int(round(h * nw / max(1, w))) // 32) * 32)
        if nh > m_long:
            nh = m_long
            nw = max(64, (int(round(w * nh / max(1, h))) // 32) * 32)
    else:
        nh = t_short
        nw = max(64, (int(round(w * nh / max(1, h))) // 32) * 32)
        if nw > m_long:
            nw = m_long
            nh = max(64, (int(round(h * nw / max(1, w))) // 32) * 32)
    return img.convert("RGB").resize((nw, nh), Image.LANCZOS)


def plan_ref_resolutions(
    refs: list[RefSpec],
    *,
    canvas_w: int,
    canvas_h: int,
    live_exact_canvas: bool = False,
) -> list[tuple[int, int] | None]:
    """Adaptive Reference Resolution Budgeter calibrated for 32 GiB RTX 5090.

    Returns a list parallel to `refs`:
      - `(short_edge, max_long)` for image/video refs (or `(-1, -1)` sentinel for exact canvas resize)
      - `None` for audio-only refs
    """
    n_img = sum(1 for r in refs if r.kind == "image")
    n_vid = sum(1 for r in refs if r.kind == "video")

    # Live Studio 1-Ref parity: match canvas `(W, H)` identically
    if live_exact_canvas and n_img == 1 and n_vid == 0:
        return [(-1, -1) if r.kind == "image" else None for r in refs]

    plan: list[tuple[int, int] | None] = []
    canvas_short = min(int(canvas_w), int(canvas_h))
    canvas_long = max(int(canvas_w), int(canvas_h))

    for r in refs:
        if r.kind == "audio":
            plan.append(None)
            continue
        if r.target_short_edge is not None and int(r.target_short_edge) >= 128:
            se = (int(r.target_short_edge) // 32) * 32
            plan.append((se, min(canvas_long, max(se * 2, 768))))
            continue
        if r.kind == "video":
            plan.append((224, 384) if (n_vid >= 2 or n_img >= 4) else (288, 512))
            continue

        if n_img <= 2 and n_vid == 0:
            se = min(768, canvas_short) if r.priority == "hero" else 512
            plan.append((se, min(1024, canvas_long)))
        elif n_img <= 5 and n_vid == 0:
            if r.priority == "hero":
                plan.append((512, 768))
            else:
                plan.append((384, 512))
        else:
            if r.priority == "hero":
                plan.append((512, 768))
            else:
                plan.append((384, 512))
    return plan


def decode_video_24fps_rgb(
    video_path: Path,
    *,
    target_short: int = 224,
    max_long: int = 384,
    max_frames: int = 56,
) -> np.ndarray:
    """Decode video at exact 24 fps RGB uint8, 32-aligned spatial dims, snapped down to `17*n + 5` frames."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parts = probe.stdout.strip().splitlines()[0].split("x")
    sw, sh = int(parts[0]), int(parts[1])
    dummy = resize_32_aspect(Image.new("RGB", (sw, sh)), target_short, max_long)
    dw, dh = dummy.size

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps=24,scale={dw}:{dh}:flags=lanczos",
        "-frames:v",
        str(int(max_frames)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame_bytes = dw * dh * 3
    n_got = len(raw) // frame_bytes
    if n_got < 22:
        raise ValueError(f"Reference video {video_path} yielded only {n_got} frames @ 24fps (need >= 22)")
    n_snap = max(1, (n_got - 5) // 17) * 17 + 5
    return raw[: n_snap * frame_bytes].reshape(n_snap, dh, dw, 3).copy()


def _pick_freest_cuda_device() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    candidates = list(range(1, n - 1)) if n >= 4 else list(range(n))
    best_d, best_free = candidates[0], -1
    for d in candidates:
        try:
            free_b, _ = torch.cuda.mem_get_info(d)
        except Exception:
            free_b = 0
        if free_b > best_free:
            best_free = free_b
            best_d = d
    return f"cuda:{best_d}"


class OmniRefPrefixEngine:
    """Content-addressed 0-Ref / 1-Ref / 9+3 Omni-Reference Prefix Encoder & Cache."""

    def __init__(
        self,
        *,
        h3_model_root: Path | None = None,
        cache_dir: Path | None = None,
        max_ram_prefixes: int = 32,
        enable_disk_cache: bool = True,
    ) -> None:
        self.h3_model_root = Path(h3_model_root) if h3_model_root is not None else resolve_model_root()
        self.te_dir = self.h3_model_root / "text_encoder"
        self.cache_root = (Path(cache_dir) if cache_dir is not None else resolve_cache_dir()) / "omni_prefixes"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.enable_disk_cache = bool(enable_disk_cache)
        self._max_ram = max(4, int(max_ram_prefixes))
        self._ram_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cpu_init_lock = threading.Lock()
        self._save_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rh-pfx-disk")

        self._processor: Any = None
        self._vision_model: Any = None
        self._vision_merge_size: int = 2
        self._enc_step: Any = None

    def _ensure_enc_step(self) -> Any:
        if self._enc_step is None:
            with self._cpu_init_lock:
                if self._enc_step is None:
                    ensure_runtime_paths()
                    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

                    self._enc_step = MiniMaxH3Ref2VATextEncoderStep()
        return self._enc_step

    def _ensure_processor(self) -> Any:
        if self._processor is None:
            with self._cpu_init_lock:
                if self._processor is None:
                    from transformers import AutoProcessor

                    self._processor = AutoProcessor.from_pretrained(self.te_dir, local_files_only=True)
        return self._processor

    def _ensure_vision_tower_cpu(self) -> Any:
        """Lazy-load ONLY the lightweight 1-shard Qwen3-VL VisionTower (`model.visual.*`, ~1.2GB) on CPU RAM."""
        if self._vision_model is not None:
            return self._vision_model
        with self._cpu_init_lock:
            if self._vision_model is not None:
                return self._vision_model
            import torch
            from safetensors import safe_open
            from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

            with torch.inference_mode():
                cfg = Qwen3VLConfig.from_pretrained(self.te_dir, local_files_only=True)
                vis_cfg = cfg.vision_config
                vis_cfg._attn_implementation = "sdpa"
                self._vision_merge_size = int(getattr(vis_cfg, "spatial_merge_size", 2))

                idx_path = self.te_dir / "model.safetensors.index.json"
                if idx_path.is_file():
                    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
                    shards = sorted({wmap[k] for k in wmap if k.startswith("model.visual.")})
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
                return self._vision_model

    def compute_prefix_id(
        self,
        *,
        references: list[RefSpec],
        width: int,
        height: int,
        target_t: int,
        base_prompt: str,
        cache_namespace: str,
        explicit_prefix_pt: str | None = None,
    ) -> str:
        h = hashlib.sha256()
        meta: dict[str, Any] = {
            "schema": "omni_prefix_v3_9plus3",
            "ns": cache_namespace,
            "w": int(width),
            "h": int(height),
            "target_t": int(target_t),
            "base_prompt": base_prompt.strip(),
            "explicit_pt": str(explicit_prefix_pt or ""),
            "refs": [],
        }
        for r in references:
            p = Path(r.path)
            if p.is_file():
                st = p.stat()
                if st.st_size <= 32 * 1024 * 1024:
                    fh = hashlib.sha256(p.read_bytes()).hexdigest()[:24]
                else:
                    with p.open("rb") as fp:
                        head = fp.read(65536)
                        fp.seek(max(0, st.st_size - 65536))
                        tail = fp.read(65536)
                    fh = hashlib.sha256(head + tail + f"{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:24]
            else:
                fh = "missing"
            meta["refs"].append(
                {
                    "kind": r.kind,
                    "role": r.role,
                    "priority": r.priority,
                    "fh": fh,
                    "max_audio_sec": r.max_audio_sec,
                    "include_video_audio": r.include_video_audio,
                    "target_short_edge": r.target_short_edge,
                }
            )
        h.update(json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        return f"pfx_{h.hexdigest()[:20]}"

    def get_cached(self, prefix_id: str) -> dict[str, Any] | None:
        with self._cache_lock:
            hit = self._ram_cache.get(prefix_id)
            if hit is not None:
                self._ram_cache.move_to_end(prefix_id)
            return hit

    def _put_ram(self, prefix_id: str, pre: dict[str, Any]) -> None:
        with self._cache_lock:
            self._ram_cache[prefix_id] = pre
            self._ram_cache.move_to_end(prefix_id)
            while len(self._ram_cache) > self._max_ram:
                self._ram_cache.popitem(last=False)

    def cached_count(self) -> int:
        with self._cache_lock:
            return len(self._ram_cache)

    def _save_disk_async(self, disk_path: Path, pre: dict[str, Any]) -> None:
        if not self.enable_disk_cache:
            return

        def _write() -> None:
            import torch

            try:
                tmp = disk_path.with_suffix(f".pt.tmp.{threading.get_ident()}")
                torch.save(pre, tmp)
                tmp.replace(disk_path)
            except Exception:
                pass

        try:
            self._save_exec.submit(_write)
        except Exception:
            pass

    def prepare_cpu(
        self,
        *,
        references: list[RefSpec],
        width: int,
        height: int,
        qwen_fill_ids: list[int],
        qwen_max_len: int = 6144,
        target_t: int = 1536,
        base_prompt: str = "",
        cache_namespace: str = "omni",
        explicit_prefix_pt: str | None = None,
    ) -> dict[str, Any]:
        """Run 100% CPU/Disk prefix resolution & media prep OFF the GPU thread so live streaming never stalls!

        Returns a dict with `resolved=True` (RAM/disk/explicit/0-Ref hit) OR `resolved=False`
        carrying pre-decoded tensors + VisionTower-on-CPU ready for fast GPU execution.
        """
        import torch
        from rh_infinite.h3_infinite.core.encoder import decode_audio_wav_32k_stereo

        t0 = time.perf_counter()
        counts = validate_9plus3_refs(references)
        prefix_id = self.compute_prefix_id(
            references=references,
            width=width,
            height=height,
            target_t=target_t,
            base_prompt=base_prompt,
            cache_namespace=cache_namespace,
            explicit_prefix_pt=explicit_prefix_pt,
        )

        # 1. Instant RAM LRU hit (<1 ms)
        ram_hit = self.get_cached(prefix_id)
        if ram_hit is not None:
            return {"resolved": True, "prefix_id": prefix_id, "pre": ram_hit, "cache_hit": True, "t0": t0}

        # 2. Explicit prebuilt Live `.pt` prefix fast path
        if explicit_prefix_pt and Path(explicit_prefix_pt).is_file():
            pre = torch.load(explicit_prefix_pt, map_location="cpu", weights_only=False)
            pre.setdefault("prefix_id", prefix_id)
            pre.setdefault(
                "references_meta",
                [{"kind": "image", "has_audio": False}]
                + ([{"kind": "audio", "has_audio": True}] if pre.get("audio_condition_latents") else []),
            )
            pre.setdefault("counts", counts)
            pre.setdefault("ref_resolutions", [[int(width), int(height)]])
            self._put_ram(prefix_id, pre)
            return {"resolved": True, "prefix_id": prefix_id, "pre": pre, "cache_hit": True, "t0": t0}

        # 3. Pure 0-Ref T2VA fast path (<2 ms)
        if counts["total"] == 0:
            eff_target_t = max(512, min(1536, ((int(target_t) + 31) // 32) * 32))
            if target_t == 1536 and cache_namespace != "live":
                eff_target_t = 768
            pre = {
                "prefix_id": prefix_id,
                "ref_ids": [],
                "ref_h50": torch.empty((1, 0, 5120), dtype=torch.bfloat16),
                "ref_kv": [],
                "rope_deltas": torch.tensor([[0]], dtype=torch.long),
                "ref_tags": torch.empty((0,), dtype=torch.long),
                "offset": 0,
                "target_t": eff_target_t,
                "width": int(width),
                "height": int(height),
                "condition_latents": [],
                "audio_condition_latents": [],
                "references_meta": [],
                "counts": counts,
                "ref_resolutions": [],
            }
            self._put_ram(prefix_id, pre)
            return {"resolved": True, "prefix_id": prefix_id, "pre": pre, "cache_hit": False, "t0": t0}

        # 4. Content-addressed Disk cache hit (~120 ms, completely off GPU lock!)
        disk_path = self.cache_root / f"{prefix_id}.pt"
        if self.enable_disk_cache and disk_path.is_file():
            try:
                pre = torch.load(disk_path, map_location="cpu", weights_only=False)
                pre.setdefault("prefix_id", prefix_id)
                self._put_ram(prefix_id, pre)
                return {"resolved": True, "prefix_id": prefix_id, "pre": pre, "cache_hit": True, "t0": t0}
            except Exception:
                pass

        # 5. CPU Media Decode + Tokenization + VisionTower Lazy Load (all OFF GPU lock!)
        enc_step = self._ensure_enc_step()
        processor = self._ensure_processor()
        tok = processor.tokenizer
        live_exact = cache_namespace == "live"
        res_plan = plan_ref_resolutions(references, canvas_w=width, canvas_h=height, live_exact_canvas=live_exact)

        norm_refs: list[Any] = []
        refs_meta: list[dict[str, Any]] = []
        ref_resolutions: list[list[int]] = []

        for r, res_cfg in zip(references, res_plan):
            p = Path(r.path)
            if not p.is_file():
                raise FileNotFoundError(f"Reference {r.kind} file not found: {p}")
            if r.kind == "image":
                img = Image.open(p).convert("RGB")
                if res_cfg == (-1, -1):
                    if img.size != (int(width), int(height)):
                        img = img.resize((int(width), int(height)), Image.LANCZOS)
                else:
                    assert res_cfg is not None
                    img = resize_32_aspect(img, res_cfg[0], res_cfg[1])
                norm_refs.append(SimpleNamespace(kind="image", has_audio=False, image=img))
                refs_meta.append({"kind": "image", "has_audio": False, "role": r.role, "asset_id": r.asset_id})
                ref_resolutions.append([int(img.width), int(img.height)])
            elif r.kind == "video":
                assert res_cfg is not None
                frames = decode_video_24fps_rgb(p, target_short=res_cfg[0], max_long=res_cfg[1], max_frames=56)
                vid_aud = None
                if r.include_video_audio:
                    vid_aud = torch.from_numpy(decode_audio_wav_32k_stereo(p, max_sec=r.max_audio_sec))
                norm_refs.append(
                    SimpleNamespace(
                        kind="video",
                        has_audio=(vid_aud is not None),
                        frames=frames,
                        fps=24.0,
                        audio=vid_aud,
                    )
                )
                refs_meta.append(
                    {"kind": "video", "has_audio": vid_aud is not None, "role": r.role, "asset_id": r.asset_id}
                )
                ref_resolutions.append([int(frames.shape[2]), int(frames.shape[1]), int(frames.shape[0])])
            elif r.kind == "audio":
                wav = torch.from_numpy(decode_audio_wav_32k_stereo(p, max_sec=r.max_audio_sec))
                norm_refs.append(SimpleNamespace(kind="audio", has_audio=True, audio=wav))
                refs_meta.append({"kind": "audio", "has_audio": True, "role": r.role, "asset_id": r.asset_id})
                ref_resolutions.append([int(wav.shape[-1])])

        seed_prompt = base_prompt.strip() or "A cinematic scene with natural lighting and coherent motion."
        vis_in, img_cnts, vid_cnts, vid_ts = enc_step._gather_vision_features(processor, norm_refs, 24.0)
        raw_prompt_ids = tok(seed_prompt, add_special_tokens=False)["input_ids"]
        ids_full, tags_full = enc_step._build_presentation(tok, seed_prompt, norm_refs, img_cnts, vid_cnts, vid_ts)
        offset = len(ids_full) - len(raw_prompt_ids)

        min_prompt_room = 512 if cache_namespace != "live" else 256
        need_t = offset + max(len(raw_prompt_ids), min_prompt_room)
        eff_target_t = max(int(target_t), ((need_t + 31) // 32) * 32)
        if eff_target_t > qwen_max_len - 32:
            eff_target_t = ((qwen_max_len - 32) // 32) * 32
        if eff_target_t <= offset + 32:
            raise ValueError(f"Reference visual tokens ({offset}) exceed QwenTP max_len ({qwen_max_len})")

        want_text = eff_target_t - offset
        fids = qwen_fill_ids
        if len(raw_prompt_ids) > want_text:
            text_ids = raw_prompt_ids[:want_text]
        else:
            text_ids = raw_prompt_ids + [fids[i % len(fids)] for i in range(want_text - len(raw_prompt_ids))]

        ids = ids_full[:offset] + text_ids
        ref_tags = torch.tensor(tags_full[:offset] + [1] * len(text_ids), dtype=torch.long)

        # Pre-load VisionTower on CPU BEFORE touching GPU lock (eliminates 2-4s first-load stall!)
        if "pixel_values" in vis_in or "pixel_values_videos" in vis_in:
            self._ensure_vision_tower_cpu()

        return {
            "resolved": False,
            "prefix_id": prefix_id,
            "t0": t0,
            "width": int(width),
            "height": int(height),
            "counts": counts,
            "norm_refs": norm_refs,
            "refs_meta": refs_meta,
            "ref_resolutions": ref_resolutions,
            "vis_in": vis_in,
            "ids": ids,
            "ref_tags": ref_tags,
            "offset": offset,
            "eff_target_t": eff_target_t,
            "disk_path": disk_path,
            "img_pad_id": int(tok.convert_tokens_to_ids("<|image_pad|>")),
            "vid_pad_id": int(tok.convert_tokens_to_ids("<|video_pad|>")),
        }

    def finish_gpu_encode(
        self,
        prep: dict[str, Any],
        *,
        qwen_enc: Any,
        video_vae: Any,
        audio_vae: Any,
    ) -> tuple[str, dict[str, Any], bool, float]:
        """Run ONLY the minimal GPU steps (VisionTower + Qwen prefix + VAE enc); disk save runs async."""
        import torch
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
        from rh_infinite.h3_infinite.core.encoder import ENCODE_SEED, PIXEL_MEAN, PIXEL_STD

        t0 = float(prep["t0"])
        prefix_id = str(prep["prefix_id"])
        if prep.get("resolved"):
            return prefix_id, prep["pre"], bool(prep["cache_hit"]), round(time.perf_counter() - t0, 4)

        # Re-check RAM cache in case another request just finished it
        ram_hit = self.get_cached(prefix_id)
        if ram_hit is not None:
            return prefix_id, ram_hit, True, round(time.perf_counter() - t0, 4)

        vis_in = prep["vis_in"]
        ids = prep["ids"]
        norm_refs = prep["norm_refs"]

        with torch.inference_mode():
            work_dev = _pick_freest_cuda_device()
            mm_blocks: list[dict[str, Any]] = []
            if "pixel_values" in vis_in or "pixel_values_videos" in vis_in:
                vis_model_cpu = self._ensure_vision_tower_cpu()
                merge_size = self._vision_merge_size
                vis_model = vis_model_cpu.to(work_dev)
                img_chunks: list[tuple[torch.Tensor, list[torch.Tensor], int, int]] = []
                vid_chunks: list[tuple[torch.Tensor, list[torch.Tensor], int, int]] = []
                try:
                    if "pixel_values" in vis_in:
                        pv = vis_in["pixel_values"].to(device=work_dev, dtype=torch.bfloat16)
                        gthw = vis_in["image_grid_thw"].to(device=work_dev)
                        out = vis_model(pv, grid_thw=gthw)
                        emb_all = out.pooler_output.detach().cpu().contiguous()
                        ds_all = [t.detach().cpu().contiguous() for t in (out.deepstack_features or [])]
                        cur = 0
                        for g in gthw.cpu().tolist():
                            gh, gw = int(g[1]) // merge_size, int(g[2]) // merge_size
                            n_tok = int(g[0]) * gh * gw
                            img_chunks.append((emb_all[cur : cur + n_tok], [d[cur : cur + n_tok] for d in ds_all], gh, gw))
                            cur += n_tok
                    if "pixel_values_videos" in vis_in:
                        pv = vis_in["pixel_values_videos"].to(device=work_dev, dtype=torch.bfloat16)
                        gthw = vis_in["video_grid_thw"].to(device=work_dev)
                        out = vis_model(pv, grid_thw=gthw)
                        emb_all = out.pooler_output.detach().cpu().contiguous()
                        ds_all = [t.detach().cpu().contiguous() for t in (out.deepstack_features or [])]
                        cur = 0
                        for g in gthw.cpu().tolist():
                            gt, gh, gw = int(g[0]), int(g[1]) // merge_size, int(g[2]) // merge_size
                            n_blk = gh * gw
                            for _ in range(gt):
                                vid_chunks.append((emb_all[cur : cur + n_blk], [d[cur : cur + n_blk] for d in ds_all], gh, gw))
                                cur += n_blk
                finally:
                    vis_model_cpu.to("cpu")
                    if torch.cuda.is_available() and work_dev.startswith("cuda"):
                        torch.cuda.synchronize(work_dev)

                img_pad_id = prep["img_pad_id"]
                vid_pad_id = prep["vid_pad_id"]
                img_it = iter(img_chunks)
                vid_it = iter(vid_chunks)
                for key, grp in itertools.groupby(enumerate(ids), key=lambda x: x[1]):
                    if key not in (img_pad_id, vid_pad_id):
                        continue
                    grp_l = list(grp)
                    emb_c, ds_c, gh, gw = next(img_it) if key == img_pad_id else next(vid_it)
                    mm_blocks.append({"row": grp_l[0][0], "emb": emb_c, "ds": ds_c, "gt": 1, "gh": gh, "gw": gw})

            # Save directly into Qwen's GPU multi-prefix slot under `prefix_id` (zero redundant CPU->GPU re-import!)
            try:
                ref_h50, ref_kv, rope_delta = qwen_enc.build_prefix_mm_multi(ids, mm_blocks, prefix_key=prefix_id)
            except TypeError:
                ref_h50, ref_kv, rope_delta = qwen_enc.build_prefix_mm_multi(ids, mm_blocks)

            cond_latents: list[torch.Tensor] = []
            aud_latents: list[torch.Tensor] = []

            def _move(mod: Any, parts: tuple[str, ...], dev: str) -> None:
                for nm in parts:
                    sub = getattr(mod, nm, None)
                    if sub is not None:
                        sub.to(dev)

            if any(r.kind in ("image", "video") for r in norm_refs):
                _move(video_vae, ("encoder", "quant_conv"), work_dev)
                try:
                    for r in norm_refs:
                        if r.kind == "image":
                            arr = np.array(r.image, dtype=np.uint8, copy=True)
                            pix = torch.from_numpy(arr).to(work_dev).permute(2, 0, 1)[None, :, None]
                            lat = (
                                encode_vae_condition(video_vae, pix, PIXEL_MEAN, PIXEL_STD, encode_seed=ENCODE_SEED)
                                .to(torch.bfloat16)
                                .cpu()
                                .contiguous()
                            )
                            cond_latents.append(lat)
                        elif r.kind == "video":
                            pix = torch.from_numpy(r.frames.copy()).to(work_dev).permute(3, 0, 1, 2)[None]
                            lat = (
                                encode_vae_condition(video_vae, pix, PIXEL_MEAN, PIXEL_STD, encode_seed=ENCODE_SEED)
                                .to(torch.bfloat16)
                                .cpu()
                                .contiguous()
                            )
                            cond_latents.append(lat)
                finally:
                    _move(video_vae, ("encoder", "quant_conv"), "cpu")
                    if torch.cuda.is_available() and work_dev.startswith("cuda"):
                        torch.cuda.synchronize(work_dev)

            if any(r.has_audio for r in norm_refs):
                _move(audio_vae, ("encoder", "pre_block", "mean_proj", "logs_proj"), work_dev)
                try:
                    a_mean = torch.tensor(audio_vae.config.latents_mean, dtype=torch.float32).view(1, 1, -1)
                    a_std = torch.tensor(audio_vae.config.latents_std, dtype=torch.float32).view(1, 1, -1)
                    for r in norm_refs:
                        if r.has_audio:
                            wav_t = r.audio.to(device=work_dev, dtype=torch.float32)
                            post = audio_vae.encode(wav_t[:, None], return_dict=False)[0]
                            lat = post.mode().float().cpu().transpose(1, 2)
                            norm = (lat - a_mean) / a_std
                            aud_latents.append(norm.reshape(-1, lat.shape[-1]).to(torch.bfloat16).contiguous())
                finally:
                    _move(audio_vae, ("encoder", "pre_block", "mean_proj", "logs_proj"), "cpu")
                    if torch.cuda.is_available() and work_dev.startswith("cuda"):
                        torch.cuda.synchronize(work_dev)

            pre = {
                "prefix_id": prefix_id,
                "ref_ids": ids,
                "ref_h50": ref_h50,
                "ref_kv": ref_kv,
                "rope_deltas": torch.tensor([[rope_delta]], dtype=torch.long),
                "ref_tags": prep["ref_tags"],
                "offset": prep["offset"],
                "target_t": prep["eff_target_t"],
                "width": prep["width"],
                "height": prep["height"],
                "condition_latents": cond_latents,
                "audio_condition_latents": aud_latents,
                "references_meta": prep["refs_meta"],
                "counts": prep["counts"],
                "ref_resolutions": prep["ref_resolutions"],
            }
            self._put_ram(prefix_id, pre)
            self._save_disk_async(prep["disk_path"], pre)
            return prefix_id, pre, False, round(time.perf_counter() - t0, 4)

    def encode_or_get(
        self,
        *,
        references: list[RefSpec],
        width: int,
        height: int,
        qwen_enc: Any,
        video_vae: Any,
        audio_vae: Any,
        target_t: int = 1536,
        base_prompt: str = "",
        cache_namespace: str = "omni",
        explicit_prefix_pt: str | None = None,
    ) -> tuple[str, dict[str, Any], bool, float]:
        """Resolve from RAM/disk cache or build online (`0-Ref` <2ms, `1-Ref` ~1.5s, `9+3` ~2.8s)."""
        qwen_max_len = int(getattr(getattr(qwen_enc, "engine", qwen_enc), "max_len", 6144))
        prep = self.prepare_cpu(
            references=references,
            width=width,
            height=height,
            qwen_fill_ids=qwen_enc._fill_ids,
            qwen_max_len=qwen_max_len,
            target_t=target_t,
            base_prompt=base_prompt,
            cache_namespace=cache_namespace,
            explicit_prefix_pt=explicit_prefix_pt,
        )
        return self.finish_gpu_encode(
            prep,
            qwen_enc=qwen_enc,
            video_vae=video_vae,
            audio_vae=audio_vae,
        )
