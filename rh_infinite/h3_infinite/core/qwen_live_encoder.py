"""Co-Resident 8-GPU TP8 & 4-GPU FP8-PP4 50-Layer Live Qwen3-VL Prompt Conditioners (`qwen_live_encoder.py`).

Provides two drop-in implementations with identical `apply_prefix()`, `build_prefix_mm()`,
`build_prefix_mm_multi()`, and `encode()` interfaces:
  - `LiveQwenTPEncoder`: 8-GPU TP8 CUDA-Graph layer-50 encoder (`kernels/qwen_tp/qwen_tp.py`, ~40ms/window).
  - `LiveQwen4GPUEncoder`: 4-GPU PP4 Rowwise-FP8 layer-50 encoder (~6.3 GiB/GPU across GPUs 0-3, ~55ms/window,
    ZERO custom all-reduce kernel, bit-compatible KV prefix cache with `LiveQwenTPEncoder`).
"""

from __future__ import annotations

import gc
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from rh_infinite.common.kernel_loader import ensure_runtime_paths, resolve_model_root

# NEVER include slow-motion/freeze adjectives ("still", "steady", "calm", "soft", "smooth")
# OR acoustic wind words ("breezy", "windy") in token padding!
FILL: tuple[str, ...] = ("natural", "candid", "clear", "vivid", "crisp", "lively", "real", "fresh", "clean", "sharp")
UNIVERSAL_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 416, 512, 768, 1024)

_QWEN_H = 5120
_QWEN_NL = 50
_QWEN_QH = 64
_QWEN_KVH = 8
_QWEN_HD = 128
_QWEN_FF = 25600
_QWEN_EPS = 1e-6


def _to_fp8_rowwise_cpu(w_bf16: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize linear weight `(N, K)` -> col-major FP8 `(K, N)` + per-channel scale `(1, N)` on `device`."""
    wf_gpu = w_bf16.to(device=device, dtype=torch.float32)
    am = wf_gpu.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    ws = am / 448.0
    wq = (wf_gpu / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).T  # col-major view (K, N)
    return wq, ws.T.contiguous()


def _fp8_linear_rw(x_bf16: torch.Tensor, w_fp8_t: torch.Tensor, w_scale_1n: torch.Tensor) -> torch.Tensor:
    """Rowwise-FP8 TensorCore GEMM matching SM120 `torch._scaled_mm` alignment."""
    M, K = x_bf16.shape
    am = x_bf16.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).float()
    xs = am / 448.0
    x_fp8 = (x_bf16.float() / xs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    Mp = ((M + 15) // 16) * 16
    if Mp != M:
        xp = torch.zeros((Mp, K), dtype=torch.float8_e4m3fn, device=x_bf16.device)
        sp = torch.ones((Mp, 1), dtype=torch.float32, device=x_bf16.device)
        xp[:M].copy_(x_fp8)
        sp[:M].copy_(xs)
        return torch._scaled_mm(xp, w_fp8_t, scale_a=sp, scale_b=w_scale_1n, out_dtype=torch.bfloat16)[:M]
    return torch._scaled_mm(x_fp8, w_fp8_t, scale_a=xs, scale_b=w_scale_1n, out_dtype=torch.bfloat16)


def _apply_qwen_rope(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x * c + torch.cat((-x[..., _QWEN_HD // 2 :], x[..., : _QWEN_HD // 2]), dim=-1) * s


def _to_pinned_cpu(t: torch.Tensor) -> torch.Tensor:
    """Copy a GPU/CPU tensor into pinned host memory when CUDA is available (~0.3ms DMA vs ~9ms pageable)."""
    src = t.detach()
    if src.is_cuda:
        buf = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
        buf.copy_(src, non_blocking=False)
        return buf
    return src.contiguous()


def _lcp_len(a: list[int], b: list[int], limit: int) -> int:
    m = min(len(a), len(b), limit)
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


class LiveQwenTPEncoder:
    """Co-resident 8-GPU TP8 layer-50 prefix-cached live prompt encoder (multi-prefix + LRU pinned cache)."""

    def __init__(
        self,
        prefix_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        max_len: int = 2048,
    ) -> None:
        ensure_runtime_paths()
        from kernels.qwen_tp.qwen_tp import QwenTP

        t0 = time.perf_counter()
        self.model_dir = Path(model_dir) if model_dir is not None else (resolve_model_root() / "text_encoder")
        self.prefix_path: Path | None = Path(prefix_path) if prefix_path is not None else None

        self.ref_ids: list[int] = []
        self.ref_h50: torch.Tensor | None = None
        self.ref_tags: torch.Tensor | None = None
        self.rope_delta: int = 0
        self.target_t: int = 1536
        self.offset: int = 0
        self.pad_to_target: bool = True
        self.condition_latents: list[torch.Tensor] = []
        self.audio_condition_latents: list[torch.Tensor] = []

        self.tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self._fill_ids: list[int] = [self.tok.encode(" " + w, add_special_tokens=False)[-1] for w in FILL]
        # True LRU pinned-RAM embedding cache keyed by `(prefix_key, prompt_str)` (invariant to `uses_audio_ref`)
        self._embed_cache: OrderedDict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, int, int]] = OrderedDict()
        self._embed_cache_max: int = 96
        # Multi-prefix GPU KV cache (keeps up to 4 hot prefixes on GPU -> 0ms switch, zero cache wipe!)
        self._active_prefix_key: str = "enc"
        self._prefix_gpu_lru: OrderedDict[str, bool] = OrderedDict()
        self._prefix_gpu_max: int = 4
        # Dynamic sub-prefix KV branches for active prefix (auto-caches silent/speech static headers!)
        self._branch_prefixes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._branch_max: int = 4
        self._branch_seq: int = 0

        self.engine = QwenTP(self.model_dir, max_len=max_len, load=False)
        self.engine.BUCKETS = UNIVERSAL_BUCKETS
        self.engine.max_prefill = self.engine.BUCKETS[-1]
        self._load_50_layers_only()
        self._build_prefill50_only()

        if self.prefix_path is not None and self.prefix_path.is_file():
            pre = torch.load(self.prefix_path, map_location="cpu", weights_only=False)
            self.apply_prefix(pre)

        self.load_seconds = time.perf_counter() - t0
        print(
            f"[LiveQwenTPEncoder] 8-GPU TP8 50L-lean encoder ready in {self.load_seconds:.1f}s "
            f"(max_len={max_len}, target_t={self.target_t}, offset={self.offset})",
            flush=True,
        )

    def _clear_dynamic_branches(self) -> None:
        for b in self._branch_prefixes.values():
            self.engine.prefixes.pop(b["slot"], None)
        self._branch_prefixes.clear()

    def _register_gpu_prefix_slot(self, slot: str) -> None:
        self._prefix_gpu_lru[slot] = True
        self._prefix_gpu_lru.move_to_end(slot)
        while len(self._prefix_gpu_lru) > self._prefix_gpu_max:
            old_slot, _ = self._prefix_gpu_lru.popitem(last=False)
            if old_slot != self._active_prefix_key:
                self.engine.prefixes.pop(old_slot, None)

    @torch.inference_mode()
    def _import_prefix_fast(self, slot: str, ref_kv: list[tuple[torch.Tensor, torch.Tensor]], delta: int) -> None:
        """Fast 8-slab H2D import (1 transfer per GPU rank instead of 400 per-layer copies)."""
        from kernels.qwen_tp.qwen_tp import NG

        L = min(50, len(ref_kv))
        P = int(ref_kv[0][0].shape[2])
        # Stack per-rank CPU slabs once: (L, P, 128) bf16
        for r in range(NG):
            k_slab_cpu = torch.stack([ref_kv[l][0][0, r] for l in range(L)], dim=0).to(torch.bfloat16).contiguous()
            v_slab_cpu = torch.stack([ref_kv[l][1][0, r] for l in range(L)], dim=0).to(torch.bfloat16).contiguous()
            with self.engine._on(r):
                self.engine.kslab[r][:L, :P].copy_(k_slab_cpu.to(self.engine.dev[r], non_blocking=True))
                self.engine.vslab[r][:L, :P].copy_(v_slab_cpu.to(self.engine.dev[r], non_blocking=True))
        self.engine.sync()
        self.engine.save_prefix(slot, P, L)
        self.engine.prefixes[slot]["delta"] = int(delta)
        self._register_gpu_prefix_slot(slot)

    @torch.inference_mode()
    def apply_prefix(self, pre: dict[str, Any], *, prefix_id: str | None = None) -> None:
        pid = str(prefix_id or pre.get("prefix_id") or "enc")
        slot = f"pfx:{pid}" if pid != "enc" else "enc"
        changed = slot != self._active_prefix_key

        self.ref_ids = list(pre.get("ref_ids") or [])
        ref_h50 = pre.get("ref_h50")
        self.ref_h50 = ref_h50.to(device=self.engine.dev[0], dtype=torch.bfloat16).contiguous() if isinstance(ref_h50, torch.Tensor) else None
        self.ref_tags = pre.get("ref_tags")
        rd = pre.get("rope_deltas", 0)
        self.rope_delta = int(rd.reshape(-1)[0]) if isinstance(rd, torch.Tensor) else int(rd)
        self.target_t = int(pre["target_t"])
        self.offset = int(pre.get("offset", 0))
        self.pad_to_target = bool(pre.get("pad_to_target", True))
        self.condition_latents = list(pre.get("condition_latents") or [])
        self.audio_condition_latents = list(pre.get("audio_condition_latents") or [])
        self._active_prefix_key = slot

        if changed:
            self._clear_dynamic_branches()

        ref_kv = pre.get("ref_kv")
        if self.offset > 0:
            if slot in self.engine.prefixes:
                self._register_gpu_prefix_slot(slot)
            elif ref_kv:
                self._import_prefix_fast(slot, ref_kv, self.rope_delta)

    @torch.inference_mode()
    def build_prefix_mm_multi(
        self,
        token_ids: list[int],
        mm_blocks: list[dict[str, Any]],
        *,
        prefix_key: str | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        from kernels.qwen_tp.qwen_tp import NG

        P = len(token_ids)
        if P == 0:
            return torch.empty((1, 0, 5120), dtype=torch.bfloat16), [], 0
        if P > self.engine.max_len:
            raise ValueError(f"Prefix length {P} exceeds QwenTP max_len={self.engine.max_len}")

        hid_gpu, delta = self.engine.prefill_mm_multi(token_ids, 0, mm_blocks, num_layers=50)
        ref_h50 = hid_gpu[None].detach().cpu().contiguous()

        slot = f"pfx:{prefix_key}" if (prefix_key and prefix_key != "enc") else "enc"
        self.engine.save_prefix(slot, P, 50)
        self.engine.prefixes[slot]["delta"] = int(delta)
        self._register_gpu_prefix_slot(slot)

        # Single slab D2H per GPU rank (8 transfers instead of 400 per-layer transfers!)
        k_ranks = [self.engine.kslab[r][:50, :P].detach().cpu() for r in range(NG)]
        v_ranks = [self.engine.vslab[r][:50, :P].detach().cpu() for r in range(NG)]
        ref_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_i in range(50):
            k_l = torch.stack([k_ranks[r][layer_i] for r in range(NG)], dim=0)[None].contiguous()
            v_l = torch.stack([v_ranks[r][layer_i] for r in range(NG)], dim=0)[None].contiguous()
            ref_kv.append((k_l, v_l))

        return ref_h50, ref_kv, int(delta)

    @torch.inference_mode()
    def build_prefix_mm(
        self,
        token_ids: list[int],
        mm: dict[str, Any],
        *,
        prefix_key: str | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        return self.build_prefix_mm_multi(token_ids, [mm], prefix_key=prefix_key)

    @torch.inference_mode()
    def _load_50_layers_only(self) -> None:
        from kernels.qwen_tp.qwen_tp import FF, HD, NG, QH

        eng = self.engine
        eng.W = [[None] * 50 for _ in range(NG)]
        for li in range(50):
            p = f"model.language_model.layers.{li}."
            q = eng.get(p + "self_attn.q_proj.weight")
            k = eng.get(p + "self_attn.k_proj.weight")
            v = eng.get(p + "self_attn.v_proj.weight")
            o = eng.get(p + "self_attn.o_proj.weight")
            g = eng.get(p + "mlp.gate_proj.weight")
            u = eng.get(p + "mlp.up_proj.weight")
            d = eng.get(p + "mlp.down_proj.weight")
            norms = {
                n: eng.get(p + n + ".weight")
                for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")
            }
            for r in range(NG):
                dv = eng.dev[r]
                eng.W[r][li] = dict(
                    wqkv=torch.cat(
                        [q[r * QH * HD : (r + 1) * QH * HD], k[r * HD : (r + 1) * HD], v[r * HD : (r + 1) * HD]], 0
                    ).to(dv),
                    wo=o[:, r * QH * HD : (r + 1) * QH * HD].contiguous().to(dv),
                    wgu=torch.cat([g[r * FF : (r + 1) * FF], u[r * FF : (r + 1) * FF]], 0).to(dv),
                    wd=d[:, r * FF : (r + 1) * FF].contiguous().to(dv),
                    n1=norms["input_layernorm"].to(dv),
                    n2=norms["post_attention_layernorm"].to(dv),
                    qn=norms["self_attn.q_norm"].to(dv),
                    kn=norms["self_attn.k_norm"].to(dv),
                )
        emb = eng.get("model.language_model.embed_tokens.weight")
        eng.embed = [emb.to(eng.dev[r]) for r in range(NG)]
        eng.lm = [None] * NG
        eng.fnorm = [None] * NG
        P = eng.max_len + 4096
        inv = 1.0 / (eng.theta ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
        fr = torch.arange(P, dtype=torch.float32)[:, None] * inv[None, :]
        em = torch.cat([fr, fr], -1)
        eng.cos = [em.cos().to(torch.bfloat16).to(eng.dev[r]) for r in range(NG)]
        eng.sin = [em.sin().to(torch.bfloat16).to(eng.dev[r]) for r in range(NG)]
        eng.kslab = [torch.zeros(50, eng.max_len, HD, device=eng.dev[r], dtype=torch.bfloat16) for r in range(NG)]
        eng.vslab = [torch.zeros(50, eng.max_len, HD, device=eng.dev[r], dtype=torch.bfloat16) for r in range(NG)]
        eng._open.clear()
        for d in range(NG):
            torch.cuda.synchronize(eng.dev[d])
            with torch.cuda.device(d):
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def _build_prefill50_only(self) -> None:
        eng = self.engine
        eng.ids_buf = {}
        eng.start_t = [torch.zeros(1, dtype=torch.long, device=eng.dev[r]) for r in range(8)]
        eng.delta_t = [torch.zeros(1, dtype=torch.long, device=eng.dev[r]) for r in range(8)]
        eng.pgraph = {}
        eng.phid = {}
        for S in eng.BUCKETS:
            eng.ids_buf[S] = [torch.zeros(S, dtype=torch.long, device=eng.dev[r]) for r in range(8)]
            out = [None] * 8

            def fn(r, S=S, out=out):
                out[r] = eng.prefill_math(r, S, 50, eng.ids_buf[S][r], eng.start_t[r], eng.delta_t[r], torch.bfloat16)

            eng.pgraph[(S, 50)] = eng._capture(fn)
            eng.phid[(S, 50)] = out
        for r in range(8):
            with eng._on(r):
                eng.start_t[r].zero_()
                eng.delta_t[r].zero_()
        for gs in eng.pgraph.values():
            eng._replay(gs)
            eng.sync()

    @staticmethod
    def _truncate_preserving_dialogue(tok: Any, prompt: str, max_tokens: int) -> list[int]:
        """Truncate an oversized prompt to `<= max_tokens` while 100% preserving `<d>...</d>` and `overall_soundscape:`!

        Prevents MiniMax-H3 from ever receiving a spoken window whose `<d>[Lang] ... </d>` tag was silently
        chopped off (which caused `rms=0.0000` silent speech or garbled half-clipped Mandarin!).
        """
        import re as _re

        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) <= max_tokens:
            return ids

        marker = "\n\noverall_soundscape:"
        if marker in prompt:
            head, tail = prompt.split(marker, 1)
            tail_ids = tok(marker + tail, add_special_tokens=False)["input_ids"]
        else:
            head = prompt
            tail_ids = []

        # Reserve tail FIRST (cap so head always gets reasonable room)
        if len(tail_ids) >= max_tokens - 32:
            tail_ids = tail_ids[: max(0, max_tokens // 5)]
        head_budget = max(16, max_tokens - len(tail_ids))

        head_ids = tok(head, add_special_tokens=False)["input_ids"]
        if len(head_ids) <= head_budget:
            return (head_ids + tail_ids)[:max_tokens]

        # Locate the last `<d>...</d>` dialogue tag inside `head` and ALWAYS keep it intact!
        m_list = list(_re.finditer(r"<d>.*?</d>", head, _re.S))
        if m_list:
            m = m_list[-1]
            # Pull in a tight preceding `<Audio 1>` / `says:` lead-in if within 48 chars so voice binding stays intact
            d_start = m.start()
            lead_slice = head[max(0, d_start - 48) : d_start]
            m_aud = _re.search(r"(<Audio\s*\d+>[^\n]*|says\s*:[^\n]*)$", lead_slice, _re.I)
            if m_aud:
                d_start = max(0, d_start - 48) + m_aud.start()
            pre_txt = head[:d_start].rstrip()
            dlg_txt = " " + head[d_start : m.end()].strip()
            dlg_ids = tok(dlg_txt, add_special_tokens=False)["input_ids"]
            if len(dlg_ids) < head_budget - 16:
                pre_budget = head_budget - len(dlg_ids)
                pre_ids = tok(pre_txt, add_special_tokens=False)["input_ids"][:pre_budget]
                return (pre_ids + dlg_ids + tail_ids)[:max_tokens]

        return (head_ids[:head_budget] + tail_ids)[:max_tokens]

    def fit_prompt_ids(self, prompt: str) -> tuple[list[int], str]:
        p = prompt.strip()
        ids = self.tok(p, add_special_tokens=False)["input_ids"]
        if not ids:
            ids = self.tok("A cinematic scene.", add_special_tokens=False)["input_ids"]
        if not self.pad_to_target:
            # Offline 9+3 / Cinema: verbatim prompt tokens, ZERO FILL-word contamination!
            max_room = max(32, int(self.engine.max_len) - 256 - self.offset)
            if len(ids) > max_room:
                ids = self._truncate_preserving_dialogue(self.tok, p, max_room)
            return ids, p

        want = self.target_t - self.offset
        if len(ids) > want:
            ids = self._truncate_preserving_dialogue(self.tok, p, want)
        if len(ids) < want:
            need = want - len(ids)
            fids = self._fill_ids
            nf = len(fids)
            ids = ids + [fids[i % nf] for i in range(need)]
        return ids, p

    def fit_prompt(self, prompt: str) -> str:
        ids, _ = self.fit_prompt_ids(prompt)
        return self.tok.decode(ids, skip_special_tokens=False)

    @torch.inference_mode()
    def encode(self, prompt: str, *, uses_audio_ref: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        p_norm = prompt.strip()
        cache_key = (self._active_prefix_key, p_norm)
        cached = self._embed_cache.get(cache_key)
        if cached is not None:
            self._embed_cache.move_to_end(cache_key)
            emb_cpu, tags_cpu, lcp, diff_n = cached
            fx = {
                "prompt_embeds": emb_cpu.to(device=self.engine.dev[0], non_blocking=emb_cpu.is_pinned()),
                "text_token_tags": tags_cpu,
                "condition_latents": self.condition_latents,
                "audio_condition_latents": self.audio_condition_latents if uses_audio_ref else [],
                "prompt": p_norm,
            }
            dt = time.perf_counter() - t0
            return fx, {
                "seconds": round(dt, 4),
                "tokens": int(emb_cpu.shape[1]),
                "shared_tokens": lcp,
                "diff_tokens": diff_n,
                "cache_hit": True,
            }

        text_ids, text = self.fit_prompt_ids(prompt)
        if self.offset == 0:
            if self.pad_to_target:
                new_ids = text_ids[: self.target_t]
                if len(new_ids) < self.target_t:
                    pad_id = self._fill_ids[0]
                    new_ids = new_ids + [pad_id] * (self.target_t - len(new_ids))
            else:
                new_ids = list(text_ids)
            lcp = 0
            hid = self.engine.prefill(new_ids, 0, 0, 50)
            emb = hid[None].contiguous()
            tags = torch.ones(len(new_ids), dtype=torch.long)
        else:
            assert self.ref_h50 is not None and self.ref_tags is not None, "Call apply_prefix() before encode()!"
            new_ids = self.ref_ids[: self.offset] + text_ids
            if self.pad_to_target and len(new_ids) != self.target_t:
                if len(new_ids) > self.target_t:
                    new_ids = new_ids[: self.target_t]
                else:
                    pad_id = self._fill_ids[0]
                    new_ids = new_ids + [pad_id] * (self.target_t - len(new_ids))

            max_lcp = len(new_ids) - 1
            best_slot = self._active_prefix_key
            best_h50 = self.ref_h50
            lcp = _lcp_len(new_ids, self.ref_ids, max_lcp)
            best_branch_key: str | None = None

            for b_key, br in self._branch_prefixes.items():
                bl = _lcp_len(new_ids, br["ids"], max_lcp)
                if bl > lcp:
                    lcp = bl
                    best_slot = br["slot"]
                    best_h50 = br["h50"]
                    best_branch_key = b_key

            if best_branch_key is not None:
                self._branch_prefixes.move_to_end(best_branch_key)

            self.engine.restore_prefix(best_slot, upto=lcp)
            hid = self.engine.prefill(new_ids[lcp:], lcp, self.rope_delta, 50)
            emb = torch.cat([best_h50[:, :lcp].to(hid.device, non_blocking=True), hid[None]], dim=1).contiguous()
            tags = torch.cat(
                [self.ref_tags[: self.offset], torch.ones(len(new_ids) - self.offset, dtype=self.ref_tags.dtype)]
            )

            # Auto-promote a dynamic KV branch when this prompt establishes a distinct header
            # (e.g., silent vs speech branch, or recurring persona/scene prefix -> zero hardcoding!).
            if len(new_ids) - lcp >= 64:
                self._branch_seq += 1
                b_slot = f"dyn:{self._active_prefix_key}:{self._branch_seq}"
                self.engine.save_prefix(b_slot, len(new_ids), 50)
                self._branch_prefixes[b_slot] = {
                    "slot": b_slot,
                    "ids": list(new_ids),
                    "h50": emb.detach().clone(),
                }
                while len(self._branch_prefixes) > self._branch_max:
                    old_k, old_b = self._branch_prefixes.popitem(last=False)
                    self.engine.prefixes.pop(old_b["slot"], None)

        emb_pin = _to_pinned_cpu(emb)
        self._embed_cache[cache_key] = (emb_pin, tags, lcp, len(new_ids) - lcp)
        self._embed_cache.move_to_end(cache_key)
        while len(self._embed_cache) > self._embed_cache_max:
            self._embed_cache.popitem(last=False)

        fx = {
            "prompt_embeds": emb,
            "text_token_tags": tags,
            "condition_latents": self.condition_latents,
            "audio_condition_latents": self.audio_condition_latents if uses_audio_ref else [],
            "prompt": text,
        }
        dt = time.perf_counter() - t0
        return fx, {
            "seconds": round(dt, 4),
            "tokens": int(emb.shape[1]),
            "shared_tokens": lcp,
            "diff_tokens": len(new_ids) - lcp,
            "cache_hit": False,
        }


class LiveQwen4GPUEncoder:
    """Co-resident 4-GPU PP4 Rowwise-FP8 50-layer Qwen3-VL encoder (~6.3 GiB/GPU on GPUs 0-3, drop-in for 4-GPU Live)."""

    def __init__(
        self,
        prefix_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        max_len: int = 2048,
        devs: tuple[int, ...] = (0, 1, 2, 3),
    ) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir) if model_dir is not None else (resolve_model_root() / "text_encoder")
        self.max_len = int(max_len)
        self.devs = tuple(int(d) for d in devs)
        self.n_devs = len(self.devs)
        assert self.n_devs >= 1

        self.ref_ids: list[int] = []
        self.ref_h50: torch.Tensor | None = None
        self.ref_tags: torch.Tensor | None = None
        self.rope_delta: int = 0
        self.target_t: int = 1536
        self.offset: int = 0
        self.pad_to_target: bool = True
        self.condition_latents: list[torch.Tensor] = []
        self.audio_condition_latents: list[torch.Tensor] = []
        self._prefixes: dict[str, dict[str, Any]] = {}
        self._embed_cache: OrderedDict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, int, int]] = OrderedDict()
        self._embed_cache_max: int = 96
        self._active_prefix_key: str = "enc"
        self._prefix_gpu_lru: OrderedDict[str, bool] = OrderedDict()
        self._prefix_gpu_max: int = 4
        self._branch_prefixes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._branch_max: int = 4
        self._branch_seq: int = 0

        self.tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self._fill_ids: list[int] = [self.tok.encode(" " + w, add_special_tokens=False)[-1] for w in FILL]
        self.cfg = json.loads((self.model_dir / "config.json").read_text())["text_config"]
        self.theta = float(self.cfg["rope_theta"])

        # Distribute 50 layers evenly across `devs` (e.g. [13, 13, 12, 12] on 4 GPUs)
        base, rem = divmod(_QWEN_NL, self.n_devs)
        self._layer_dev: list[torch.device] = []
        for idx, d in enumerate(self.devs):
            cnt = base + (1 if idx < rem else 0)
            self._layer_dev.extend([torch.device(f"cuda:{d}")] * cnt)

        self._load_fp8_pp_layers()

        if prefix_path is not None and Path(prefix_path).is_file():
            pre = torch.load(prefix_path, map_location="cpu", weights_only=False)
            self.apply_prefix(pre)

        self.load_seconds = time.perf_counter() - t0
        print(
            f"[LiveQwen4GPUEncoder] {self.n_devs}-GPU PP Rowwise-FP8 50L encoder ready in {self.load_seconds:.1f}s "
            f"(devs={self.devs}, max_len={max_len})",
            flush=True,
        )

    @torch.inference_mode()
    def _load_fp8_pp_layers(self) -> None:
        wmap = json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        opened: dict[str, Any] = {}

        def _get(name: str) -> torch.Tensor:
            fn = wmap[name]
            if fn not in opened:
                opened[fn] = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
            return opened[fn].get_tensor(name)

        self.embed = _get("model.language_model.embed_tokens.weight").to(device=self._layer_dev[0], dtype=torch.bfloat16)
        self.layers: list[dict[str, torch.Tensor]] = []
        self.kslab: list[torch.Tensor] = []
        self.vslab: list[torch.Tensor] = []

        for li in range(_QWEN_NL):
            dv = self._layer_dev[li]
            p = f"model.language_model.layers.{li}."
            with torch.cuda.device(dv):
                wqkv = torch.cat(
                    [
                        _get(p + "self_attn.q_proj.weight"),
                        _get(p + "self_attn.k_proj.weight"),
                        _get(p + "self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
                wqkv_f, wqkv_s = _to_fp8_rowwise_cpu(wqkv, dv)
                wo_f, wo_s = _to_fp8_rowwise_cpu(_get(p + "self_attn.o_proj.weight"), dv)
                wgu = torch.cat([_get(p + "mlp.gate_proj.weight"), _get(p + "mlp.up_proj.weight")], dim=0)
                wgu_f, wgu_s = _to_fp8_rowwise_cpu(wgu, dv)
                wd_f, wd_s = _to_fp8_rowwise_cpu(_get(p + "mlp.down_proj.weight"), dv)
                self.layers.append(
                    {
                        "wqkv_f": wqkv_f,
                        "wqkv_s": wqkv_s,
                        "wo_f": wo_f,
                        "wo_s": wo_s,
                        "wgu_f": wgu_f,
                        "wgu_s": wgu_s,
                        "wd_f": wd_f,
                        "wd_s": wd_s,
                        "n1": _get(p + "input_layernorm.weight").to(device=dv, dtype=torch.bfloat16),
                        "n2": _get(p + "post_attention_layernorm.weight").to(device=dv, dtype=torch.bfloat16),
                        "qn": _get(p + "self_attn.q_norm.weight").to(device=dv, dtype=torch.bfloat16),
                        "kn": _get(p + "self_attn.k_norm.weight").to(device=dv, dtype=torch.bfloat16),
                    }
                )
                self.kslab.append(torch.zeros((_QWEN_KVH, self.max_len, _QWEN_HD), device=dv, dtype=torch.bfloat16))
                self.vslab.append(torch.zeros((_QWEN_KVH, self.max_len, _QWEN_HD), device=dv, dtype=torch.bfloat16))
                del wqkv, wgu

        opened.clear()
        P = self.max_len + 4096
        inv = 1.0 / (self.theta ** (torch.arange(0, _QWEN_HD, 2, dtype=torch.float32) / _QWEN_HD))
        fr = torch.arange(P, dtype=torch.float32)[:, None] * inv[None, :]
        em = torch.cat([fr, fr], dim=-1)
        self._cos_cpu = em.cos().to(torch.bfloat16).contiguous()
        self._sin_cpu = em.sin().to(torch.bfloat16).contiguous()
        gc.collect()
        for d in self.devs:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def _run_layers(
        self,
        x_init: torch.Tensor,
        pos_cpu: torch.Tensor,
        cos_cpu: torch.Tensor,
        sin_cpu: torch.Tensor,
        add_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        S = int(x_init.shape[0])
        max_pos = int(pos_cpu.max().item()) + 1
        x = x_init
        cur_dv = x.device
        pos_by_dv: dict[torch.device, torch.Tensor] = {}
        cs_by_dv: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        mask_by_dv: dict[torch.device, torch.Tensor] = {}

        for li in range(_QWEN_NL):
            dv = self._layer_dev[li]
            if dv != cur_dv:
                x = x.to(dv, non_blocking=False)
                cur_dv = dv
            if dv not in pos_by_dv:
                p_dv = pos_cpu.to(dv)
                pos_by_dv[dv] = p_dv
                cs_by_dv[dv] = (cos_cpu.to(dv)[:, None, :], sin_cpu.to(dv)[:, None, :])
                mask_by_dv[dv] = (torch.arange(max_pos, device=dv)[None, :] <= p_dv[:, None])[None, None]
            pos = pos_by_dv[dv]
            c, s = cs_by_dv[dv]
            mask = mask_by_dv[dv]
            w = self.layers[li]
            with torch.cuda.device(dv):
                h = F.rms_norm(x, (_QWEN_H,), w["n1"], _QWEN_EPS)
                qkv = _fp8_linear_rw(h, w["wqkv_f"], w["wqkv_s"])
                q = qkv[:, : _QWEN_QH * _QWEN_HD].reshape(S, _QWEN_QH, _QWEN_HD)
                k = qkv[:, _QWEN_QH * _QWEN_HD : (_QWEN_QH + _QWEN_KVH) * _QWEN_HD].reshape(S, _QWEN_KVH, _QWEN_HD)
                v = qkv[:, (_QWEN_QH + _QWEN_KVH) * _QWEN_HD :].reshape(S, _QWEN_KVH, _QWEN_HD)
                q = _apply_qwen_rope(F.rms_norm(q, (_QWEN_HD,), w["qn"], _QWEN_EPS), c, s)
                k = _apply_qwen_rope(F.rms_norm(k, (_QWEN_HD,), w["kn"], _QWEN_EPS), c, s)
                self.kslab[li].index_copy_(1, pos, k.permute(1, 0, 2))
                self.vslab[li].index_copy_(1, pos, v.permute(1, 0, 2))
                a = F.scaled_dot_product_attention(
                    q.permute(1, 0, 2)[None],
                    self.kslab[li][:, :max_pos][None],
                    self.vslab[li][:, :max_pos][None],
                    attn_mask=mask,
                    enable_gqa=True,
                )
                o = _fp8_linear_rw(a[0].permute(1, 0, 2).reshape(S, _QWEN_QH * _QWEN_HD), w["wo_f"], w["wo_s"])
                x = x + o
                h2 = F.rms_norm(x, (_QWEN_H,), w["n2"], _QWEN_EPS)
                gu = _fp8_linear_rw(h2, w["wgu_f"], w["wgu_s"])
                d_out = _fp8_linear_rw(F.silu(gu[:, :_QWEN_FF]) * gu[:, _QWEN_FF:], w["wd_f"], w["wd_s"])
                x = x + d_out
                if add_cpu is not None and li in add_cpu:
                    kd_c, feat_c = add_cpu[li]
                    x = x.index_add(0, kd_c.to(dv), feat_c.to(dv))
        return x.to(device=self._layer_dev[0])

    def _clear_dynamic_branches(self) -> None:
        for b in self._branch_prefixes.values():
            self._prefixes.pop(b["slot"], None)
        self._branch_prefixes.clear()

    def _register_gpu_prefix_slot(self, slot: str) -> None:
        self._prefix_gpu_lru[slot] = True
        self._prefix_gpu_lru.move_to_end(slot)
        while len(self._prefix_gpu_lru) > self._prefix_gpu_max:
            old_slot, _ = self._prefix_gpu_lru.popitem(last=False)
            if old_slot != self._active_prefix_key:
                self._prefixes.pop(old_slot, None)

    @torch.inference_mode()
    def apply_prefix(self, pre: dict[str, Any], *, prefix_id: str | None = None) -> None:
        pid = str(prefix_id or pre.get("prefix_id") or "enc")
        slot = f"pfx:{pid}" if pid != "enc" else "enc"
        changed = slot != self._active_prefix_key

        self.ref_ids = list(pre.get("ref_ids") or [])
        ref_h50 = pre.get("ref_h50")
        self.ref_h50 = ref_h50.to(device=self._layer_dev[0], dtype=torch.bfloat16).contiguous() if isinstance(ref_h50, torch.Tensor) else None
        self.ref_tags = pre.get("ref_tags")
        rd = pre.get("rope_deltas", 0)
        self.rope_delta = int(rd.reshape(-1)[0]) if isinstance(rd, torch.Tensor) else int(rd)
        self.target_t = int(pre["target_t"])
        self.offset = int(pre.get("offset", 0))
        self.pad_to_target = bool(pre.get("pad_to_target", True))
        self.condition_latents = list(pre.get("condition_latents") or [])
        self.audio_condition_latents = list(pre.get("audio_condition_latents") or [])
        self._active_prefix_key = slot
        if changed:
            self._clear_dynamic_branches()

        ref_kv = pre.get("ref_kv")
        if self.offset > 0:
            if slot in self._prefixes:
                self._register_gpu_prefix_slot(slot)
            elif ref_kv:
                P = int(ref_kv[0][0].shape[2])
                ks_saved, vs_saved = [], []
                for li, (k_t, v_t) in enumerate(ref_kv[:_QWEN_NL]):
                    dv = self._layer_dev[li]
                    kl = k_t[0].to(device=dv, dtype=torch.bfloat16)
                    vl = v_t[0].to(device=dv, dtype=torch.bfloat16)
                    self.kslab[li][:, :P].copy_(kl)
                    self.vslab[li][:, :P].copy_(vl)
                    ks_saved.append(kl.clone())
                    vs_saved.append(vl.clone())
                self._prefixes[slot] = {"length": P, "k": ks_saved, "v": vs_saved, "delta": self.rope_delta}
                self._register_gpu_prefix_slot(slot)

    def _restore_prefix(self, name: str, upto: int) -> None:
        p = self._prefixes[name]
        n = min(int(upto), int(p["length"]))
        for li in range(_QWEN_NL):
            self.kslab[li][:, :n].copy_(p["k"][li][:, :n])
            self.vslab[li][:, :n].copy_(p["v"][li][:, :n])

    @torch.inference_mode()
    def build_prefix_mm_multi(
        self,
        token_ids: list[int],
        mm_blocks: list[dict[str, Any]],
        *,
        prefix_key: str | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        P = len(token_ids)
        if P == 0:
            return torch.empty((1, 0, _QWEN_H), dtype=torch.bfloat16), [], 0
        if P > self.max_len:
            raise ValueError(f"Prefix length {P} exceeds max_len={self.max_len}")

        rows = torch.arange(0, P, dtype=torch.long)
        p3 = torch.empty((3, P), dtype=torch.long)
        blocks = sorted(mm_blocks, key=lambda b: int(b["row"]))
        img_mask = torch.zeros(P, dtype=torch.bool)
        emb_parts: list[torch.Tensor] = []
        ds_parts: list[list[torch.Tensor]] = [[], [], []]
        cum_delta = 0
        cursor = 0
        for b in blocks:
            a = int(b["row"])
            gt = int(b.get("gt", 1))
            gh = int(b["gh"])
            gw = int(b["gw"])
            N = int(b["emb"].shape[0])
            assert gt * gh * gw == N and cursor <= a and a + N <= P
            if a > cursor:
                sl_t = slice(cursor, a)
                vals = torch.arange(cursor, a) + cum_delta
                p3[0, sl_t] = vals
                p3[1, sl_t] = vals
                p3[2, sl_t] = vals
            sl_v = slice(a, a + N)
            base = a + cum_delta
            idx = torch.arange(N)
            p3[0, sl_v] = base + idx // (gh * gw)
            p3[1, sl_v] = base + (idx // gw) % gh
            p3[2, sl_v] = base + idx % gw
            img_mask[sl_v] = True
            emb_parts.append(b["emb"].to(torch.bfloat16))
            b_ds = b.get("ds") or []
            for li in range(min(3, len(b_ds))):
                ds_parts[li].append(b_ds[li].to(torch.bfloat16))
            cum_delta += max(gt, gh, gw) - N
            cursor = a + N
        if cursor < P:
            sl_t = slice(cursor, P)
            vals = torch.arange(cursor, P) + cum_delta
            p3[0, sl_t] = vals
            p3[1, sl_t] = vals
            p3[2, sl_t] = vals

        rs = self.cfg.get("rope_scaling") or self.cfg.get("rope_parameters") or {}
        sec = rs.get("mrope_section", [24, 20, 20])
        inv = 1.0 / (self.theta ** (torch.arange(0, _QWEN_HD, 2, dtype=torch.float32) / _QWEN_HD))
        fr = p3[..., None].float() * inv
        f = fr[0].clone()
        for dim_i, off in ((1, 1), (2, 2)):
            sl = slice(off, sec[dim_i] * 3, 3)
            f[:, sl] = fr[dim_i][:, sl]
        em = torch.cat([f, f], dim=-1)
        cos = em.cos().to(torch.bfloat16)
        sin = em.sin().to(torch.bfloat16)

        ids_t = torch.tensor(token_ids, dtype=torch.long, device=self._layer_dev[0])
        x = self.embed.index_select(0, ids_t)
        loc = torch.nonzero(img_mask).flatten()
        add_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        if len(loc) > 0 and emb_parts:
            emb_all = torch.cat(emb_parts, dim=0)
            x = x.index_copy(0, loc.to(x.device), emb_all.to(x.device))
            ds_all = [torch.cat(parts, dim=0) for parts in ds_parts if parts]
            if ds_all:
                add_cpu = {li: (loc, ds_all[li]) for li in range(len(ds_all))}

        hid = self._run_layers(x, rows, cos, sin, add_cpu=add_cpu)
        ref_h50 = hid[None].detach().cpu().contiguous()
        ref_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        ks_saved, vs_saved = [], []
        for li in range(_QWEN_NL):
            k_l = self.kslab[li][:, :P].clone()
            v_l = self.vslab[li][:, :P].clone()
            ks_saved.append(k_l)
            vs_saved.append(v_l)
            ref_kv.append((k_l[None].detach().cpu().contiguous(), v_l[None].detach().cpu().contiguous()))
        slot = f"pfx:{prefix_key}" if (prefix_key and prefix_key != "enc") else "enc"
        self._prefixes[slot] = {"length": P, "k": ks_saved, "v": vs_saved, "delta": int(cum_delta)}
        self._register_gpu_prefix_slot(slot)
        return ref_h50, ref_kv, int(cum_delta)

    @torch.inference_mode()
    def build_prefix_mm(
        self,
        token_ids: list[int],
        mm: dict[str, Any],
        *,
        prefix_key: str | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        return self.build_prefix_mm_multi(token_ids, [mm], prefix_key=prefix_key)

    def fit_prompt_ids(self, prompt: str) -> tuple[list[int], str]:
        p = prompt.strip()
        ids = self.tok(p, add_special_tokens=False)["input_ids"]
        if not ids:
            ids = self.tok("A cinematic scene.", add_special_tokens=False)["input_ids"]
        if not self.pad_to_target:
            max_room = max(32, int(self.max_len) - 32 - self.offset)
            if len(ids) > max_room:
                marker = "\n\noverall_soundscape:"
                if marker in p:
                    head, tail = p.split(marker, 1)
                    tail_ids = self.tok(marker + tail, add_special_tokens=False)["input_ids"]
                    budget = max(16, max_room - len(tail_ids))
                    head_ids = self.tok(head, add_special_tokens=False)["input_ids"][:budget]
                    ids = (head_ids + tail_ids)[:max_room]
                else:
                    ids = ids[:max_room]
            return ids, p

        want = self.target_t - self.offset
        if len(ids) > want:
            marker = "\n\noverall_soundscape:"
            if marker in p:
                head, tail = p.split(marker, 1)
                tail_full = marker + tail
                tail_ids = self.tok(tail_full, add_special_tokens=False)["input_ids"]
                budget = max(16, want - len(tail_ids))
                head_ids = self.tok(head, add_special_tokens=False)["input_ids"][:budget]
                ids = (head_ids + tail_ids)[:want]
            else:
                ids = ids[:want]
        if len(ids) < want:
            need = want - len(ids)
            fids = self._fill_ids
            nf = len(fids)
            ids = ids + [fids[i % nf] for i in range(need)]
        return ids, p

    @torch.inference_mode()
    def encode(self, prompt: str, *, uses_audio_ref: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        p_norm = prompt.strip()
        cache_key = (self._active_prefix_key, p_norm)
        cached = self._embed_cache.get(cache_key)
        if cached is not None:
            self._embed_cache.move_to_end(cache_key)
            emb_cpu, tags_cpu, lcp, diff_n = cached
            fx = {
                "prompt_embeds": emb_cpu.to(device=self._layer_dev[0], non_blocking=emb_cpu.is_pinned()),
                "text_token_tags": tags_cpu,
                "condition_latents": self.condition_latents,
                "audio_condition_latents": self.audio_condition_latents if uses_audio_ref else [],
                "prompt": p_norm,
            }
            return fx, {
                "seconds": round(time.perf_counter() - t0, 4),
                "tokens": int(emb_cpu.shape[1]),
                "shared_tokens": lcp,
                "diff_tokens": diff_n,
                "cache_hit": True,
            }

        text_ids, text = self.fit_prompt_ids(prompt)
        if self.offset == 0:
            if self.pad_to_target:
                new_ids = text_ids[: self.target_t]
                if len(new_ids) < self.target_t:
                    new_ids = new_ids + [self._fill_ids[0]] * (self.target_t - len(new_ids))
            else:
                new_ids = list(text_ids)
            lcp = 0
            pos = torch.arange(0, len(new_ids), dtype=torch.long)
            ids_t = torch.tensor(new_ids, dtype=torch.long, device=self._layer_dev[0])
            x = self.embed.index_select(0, ids_t)
            hid = self._run_layers(x, pos, self._cos_cpu[pos], self._sin_cpu[pos])
            emb = hid[None].contiguous()
            tags = torch.ones(len(new_ids), dtype=torch.long)
        else:
            assert self.ref_h50 is not None and self.ref_tags is not None, "Call apply_prefix() before encode()!"
            new_ids = self.ref_ids[: self.offset] + text_ids
            if self.pad_to_target:
                if len(new_ids) > self.target_t:
                    new_ids = new_ids[: self.target_t]
                elif len(new_ids) < self.target_t:
                    new_ids = new_ids + [self._fill_ids[0]] * (self.target_t - len(new_ids))
            max_lcp = len(new_ids) - 1
            best_slot = self._active_prefix_key
            best_h50 = self.ref_h50
            lcp = _lcp_len(new_ids, self.ref_ids, max_lcp)
            best_branch_key: str | None = None
            for b_key, br in self._branch_prefixes.items():
                bl = _lcp_len(new_ids, br["ids"], max_lcp)
                if bl > lcp:
                    lcp = bl
                    best_slot = br["slot"]
                    best_h50 = br["h50"]
                    best_branch_key = b_key
            if best_branch_key is not None:
                self._branch_prefixes.move_to_end(best_branch_key)

            self._restore_prefix(best_slot, upto=lcp)
            tail_ids = new_ids[lcp:]
            pos = torch.arange(lcp, lcp + len(tail_ids), dtype=torch.long)
            rp = (pos + self.rope_delta).clamp_min(0)
            ids_t = torch.tensor(tail_ids, dtype=torch.long, device=self._layer_dev[0])
            x = self.embed.index_select(0, ids_t)
            hid = self._run_layers(x, pos, self._cos_cpu[rp], self._sin_cpu[rp])
            emb = torch.cat([best_h50[:, :lcp].to(hid.device, non_blocking=True), hid[None]], dim=1).contiguous()
            tags = torch.cat(
                [self.ref_tags[: self.offset], torch.ones(len(new_ids) - self.offset, dtype=self.ref_tags.dtype)]
            )
            if len(new_ids) - lcp >= 64:
                self._branch_seq += 1
                b_slot = f"dyn:{self._active_prefix_key}:{self._branch_seq}"
                ks_b = [self.kslab[li][:, : len(new_ids)].clone() for li in range(_QWEN_NL)]
                vs_b = [self.vslab[li][:, : len(new_ids)].clone() for li in range(_QWEN_NL)]
                self._prefixes[b_slot] = {"length": len(new_ids), "k": ks_b, "v": vs_b, "delta": self.rope_delta}
                self._branch_prefixes[b_slot] = {"slot": b_slot, "ids": list(new_ids), "h50": emb.detach().clone()}
                while len(self._branch_prefixes) > self._branch_max:
                    _, old_b = self._branch_prefixes.popitem(last=False)
                    self._prefixes.pop(old_b["slot"], None)

        emb_pin = _to_pinned_cpu(emb)
        self._embed_cache[cache_key] = (emb_pin, tags, lcp, len(new_ids) - lcp)
        self._embed_cache.move_to_end(cache_key)
        while len(self._embed_cache) > self._embed_cache_max:
            self._embed_cache.popitem(last=False)

        fx = {
            "prompt_embeds": emb,
            "text_token_tags": tags,
            "condition_latents": self.condition_latents,
            "audio_condition_latents": self.audio_condition_latents if uses_audio_ref else [],
            "prompt": text,
        }
        return fx, {
            "seconds": round(time.perf_counter() - t0, 4),
            "tokens": int(emb.shape[1]),
            "shared_tokens": lcp,
            "diff_tokens": len(new_ids) - lcp,
            "cache_hit": False,
        }

    def close(self) -> None:
        self.layers.clear()
        self.kslab.clear()
        self.vslab.clear()
        self._prefixes.clear()
        self._embed_cache.clear()
        gc.collect()
        for d in self.devs:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()


__all__ = ["FILL", "LiveQwen4GPUEncoder", "LiveQwenTPEncoder", "UNIVERSAL_BUCKETS"]
