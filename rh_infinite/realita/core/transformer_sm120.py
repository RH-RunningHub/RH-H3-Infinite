"""Drop-in SM120 NVFP4-RHT16 + Fused Block Ops + Split-KV CausalTransformer for SenseNova-Realita.

Supports:
  - `devs=(0, 1, 2, 3)` (4x RTX 5090 single-switch TP4)
  - `devs=(0,)` (single RTX 5090 TP1)
  - Pluggable attention backend: `sdpa` (SM120 CuDNN/Flash BF16) or `deco_fp8` (SM120 CuTe-DSL Split-KV).
  - Optional `keep_bf16_layers` (e.g. `{0, 49}`) for mixed-precision evaluation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fused_ops
from .adaln_cache import RealitaAdaLNCache
from .compat import resolve_realita_transformer_dir
from .kv_cache_sm120 import ShardedRealitaKVCache
from .nvfp4_ops import RealitaNVFP4WeightStore, RealitaTPPipeline


def _import_minimax_h3_blocks():
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MiniMaxH3RotaryPosEmbed,
        MiniMaxH3TokenRefiner,
        MiniMaxH3TransformerOutput,
    )

    return MiniMaxH3RotaryPosEmbed, MiniMaxH3TokenRefiner, MiniMaxH3TransformerOutput


class RealitaSM120Transformer(nn.Module):
    """Multi-GPU TP4 / Single-GPU TP1 SM120 NVFP4 Causal Transformer compatible with SenseNovaRealitaPipeline."""

    def __init__(
        self,
        transformer_dir: str | Path | None = None,
        devs: tuple[int, ...] = (0, 1, 2, 3),
        *,
        do_rht: bool = True,
        keep_bf16_layers: set[int] | None = None,
        max_m: int = 8192,
        adaln_timesteps: list[float] | None = None,
        step_mode: str = "all",
    ):
        super().__init__()
        MiniMaxH3RotaryPosEmbed, MiniMaxH3TokenRefiner, MiniMaxH3TransformerOutput = _import_minimax_h3_blocks()
        self._output_cls = MiniMaxH3TransformerOutput

        self.tr_dir = Path(transformer_dir) if transformer_dir is not None else resolve_realita_transformer_dir()
        self.devs = tuple(int(d) for d in devs)
        self.tp_size = len(self.devs)
        self.lead_dev = self.devs[0]

        cfg = json.loads((self.tr_dir / "config.json").read_text())
        self.cfg = cfg
        self.num_layers = int(cfg["num_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.head_dim = int(cfg["attention_head_dim"])
        self.heads_local = self.num_heads // self.tp_size
        self.inner_local = self.heads_local * self.head_dim
        self.ffn_local = int(cfg["ffn_dim"]) // self.tp_size
        self.norm_eps = float(cfg["norm_eps"])
        self.qk_norm_eps = float(cfg["qk_norm_eps"])
        self.final_norm_eps = float(cfg["final_norm_eps"])
        self.max_m = int(max_m)

        self.adaln_cache = RealitaAdaLNCache.build_or_load(
            self.tr_dir, timesteps=adaln_timesteps, step_mode=step_mode
        )
        self.adaln_by_rank = [self.adaln_cache.to_device(d) for d in self.devs]

        self.store = RealitaNVFP4WeightStore(
            self.tr_dir, devs=self.devs, do_rht=do_rht, keep_bf16_layers=keep_bf16_layers
        )
        self.pipe = RealitaTPPipeline(self.store, max_m=max_m)

        patch_t, patch_h, patch_w = cfg["patch_size"]
        video_patch_dim = int(cfg["in_channels"]) * patch_t * patch_h * patch_w
        audio_dim = int(cfg["audio_in_channels"])
        text_dim = int(cfg["text_dim"])

        with torch.cuda.device(self.lead_dev):
            self.proj_in = nn.Linear(video_patch_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.audio_proj_in = nn.Linear(audio_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.context_embedder = nn.Linear(text_dim, self.hidden_size, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.token_refiner = MiniMaxH3TokenRefiner(
                hidden_size=self.hidden_size,
                num_attention_heads=self.num_heads,
                attention_head_dim=self.head_dim,
                ffn_dim=int(cfg["ffn_dim"]),
                num_layers=int(cfg["num_refiner_layers"]),
                norm_eps=self.norm_eps,
                qk_norm_eps=self.qk_norm_eps,
                final_norm_eps=self.final_norm_eps,
            ).to(device=self.lead_dev, dtype=torch.bfloat16)
            self.rope = MiniMaxH3RotaryPosEmbed(
                rope_freq_dim=int(cfg["rope_freq_dim"]),
                rope_theta=float(cfg["rope_theta"]),
            ).to(device=self.lead_dev)
            self.norm_out_weight = nn.Parameter(
                torch.empty(self.hidden_size, device=self.lead_dev, dtype=torch.bfloat16), requires_grad=False
            )
            self.proj_out = nn.Linear(self.hidden_size, video_patch_dim, bias=True, device=self.lead_dev, dtype=torch.bfloat16)
            self.audio_proj_out = nn.Linear(self.hidden_size, audio_dim, bias=True, device=self.lead_dev, dtype=torch.bfloat16)

            sd = self.store.non_block_sd
            self.proj_in.weight.data.copy_(sd["proj_in.weight"])
            self.proj_in.bias.data.copy_(sd["proj_in.bias"])
            self.audio_proj_in.weight.data.copy_(sd["audio_proj_in.weight"])
            self.audio_proj_in.bias.data.copy_(sd["audio_proj_in.bias"])
            self.context_embedder.weight.data.copy_(sd["context_embedder.weight"])
            self.context_embedder.bias.data.copy_(sd["context_embedder.bias"])
            self.norm_out_weight.data.copy_(sd["norm_out.norm.weight"])
            self.proj_out.weight.data.copy_(sd["proj_out.weight"])
            self.proj_out.bias.data.copy_(sd["proj_out.bias"])
            self.audio_proj_out.weight.data.copy_(sd["audio_proj_out.weight"])
            self.audio_proj_out.bias.data.copy_(sd["audio_proj_out.bias"])
            ref_sd = {k[len("token_refiner."):]: v for k, v in sd.items() if k.startswith("token_refiner.")}
            self.token_refiner.load_state_dict(ref_sd, strict=True)
            self.store.non_block_sd.clear()

        self.attn_scratch: list[dict[str, torch.Tensor]] = []
        for _, dev in enumerate(self.devs):
            with torch.cuda.device(dev):
                self.attn_scratch.append({
                    "q_rot": torch.empty((1, max_m, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    "k_rot": torch.empty((1, max_m, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    "k_pre": torch.empty((1, max_m, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                    "v": torch.empty((1, max_m, self.heads_local, 128), dtype=torch.bfloat16, device=dev),
                })

        self.transformer_blocks = [None] * self.num_layers
        self.stage_timings_ms: dict[str, float] = {}

    def create_kv_cache(self, plan, *, attn_backend: str = "sdpa", max_kv: int = 24576) -> ShardedRealitaKVCache:
        return ShardedRealitaKVCache(
            num_blocks=self.num_layers,
            plan=plan,
            devs=self.devs,
            heads_local=self.heads_local,
            attn_backend=attn_backend,
            max_kv=max_kv,
            max_sq=self.max_m,
        )

    def _run_bf16_gather(self, layer: int, stage: int, rows: list[int], offs: list[int], M: int) -> None:
        kind = "wqkv" if stage == 0 else "wup"
        full_x_0 = torch.cat(
            [self.pipe.bufs[t]["local_norm"][: rows[t]].to(self.lead_dev) for t in range(self.tp_size)], dim=0
        )
        for t, dev in enumerate(self.devs):
            st = self.pipe.compute_streams[t]
            with torch.cuda.device(dev), torch.cuda.stream(st):
                x_d = full_x_0.to(dev)
                w = self.store.w_bf16[layer, t, kind]
                out = F.linear(x_d, w)
                dst = self.pipe.bufs[t]["qkv"] if stage == 0 else self.pipe.bufs[t]["up"]
                dst[:M].copy_(out)

    def _run_bf16_row_project(self, layer: int, key: int, rows: list[int], offs: list[int], M: int) -> None:
        kind = "wo" if key == 0 else "wdown"
        src_name = "packed_attention" if key == 0 else "act"
        for t, dev in enumerate(self.devs):
            st = self.pipe.compute_streams[t]
            with torch.cuda.device(dev), torch.cuda.stream(st):
                r0, r1 = offs[t], offs[t] + rows[t]
                slices = [self.pipe.bufs[peer][src_name][r0:r1].to(dev) for peer in range(self.tp_size)]
                cat_in = torch.cat(slices, dim=-1)
                w = self.store.w_bf16[layer, t, kind]
                out_f32 = F.linear(cat_in, w).float()
                self.pipe.bufs[t]["local_projection"][: rows[t]].copy_(out_f32)

    @torch.inference_mode()
    def forward(
        self,
        hidden_states: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        audio_hidden_states: torch.Tensor | None = None,
        *,
        kv_cache: ShardedRealitaKVCache,
        streaming_mode: Literal["condition", "chunk"],
        chunk_index: int | None = None,
        condition_video_states: torch.Tensor | None = None,
        condition_audio_states: torch.Tensor | None = None,
        return_dict: bool = True,
        profile: bool = False,
        **kwargs,
    ) -> Any:
        t_all0 = time.perf_counter() if profile else 0.0
        M = int(position_ids.shape[0])
        assert M <= self.max_m, f"Sequence length M={M} exceeds max_m={self.max_m}"

        with torch.cuda.device(self.lead_dev):
            position_ids = position_ids.to(self.lead_dev)
            token_tags = token_tags.to(self.lead_dev)
            timestep_indices = timestep_indices.to(self.lead_dev)
            video_indices = video_indices.to(self.lead_dev)
            audio_indices = audio_indices.to(self.lead_dev)
            text_indices = text_indices.to(self.lead_dev)

            if streaming_mode == "condition":
                text_embeds = video_embeds = audio_embeds = None
                if text_indices.numel():
                    text_embeds = self.context_embedder(encoder_hidden_states.to(self.lead_dev, dtype=torch.bfloat16))
                    text_embeds = self.token_refiner(text_embeds)
                if video_indices.numel():
                    assert condition_video_states is not None
                    video_embeds = self.proj_in(condition_video_states.to(self.lead_dev, dtype=torch.bfloat16))
                if audio_indices.numel():
                    assert condition_audio_states is not None
                    audio_embeds = self.audio_proj_in(condition_audio_states.to(self.lead_dev, dtype=torch.bfloat16))
                packed = torch.zeros((1, M, self.hidden_size), dtype=torch.bfloat16, device=self.lead_dev)
                if text_embeds is not None:
                    packed.index_copy_(1, text_indices, text_embeds)
                if video_embeds is not None:
                    packed.index_copy_(1, video_indices, video_embeds)
                if audio_embeds is not None:
                    packed.index_copy_(1, audio_indices, audio_embeds)
                prefix_pos = kv_cache.condition_prefix_position_ids().to(self.lead_dev)
                kv_cache.begin_condition()
            else:
                assert hidden_states is not None and audio_hidden_states is not None and chunk_index is not None
                video_embeds = self.proj_in(hidden_states.to(self.lead_dev, dtype=torch.bfloat16))
                audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.lead_dev, dtype=torch.bfloat16))
                packed = torch.zeros((1, M, self.hidden_size), dtype=torch.bfloat16, device=self.lead_dev)
                packed.index_copy_(1, video_indices, video_embeds)
                packed.index_copy_(1, audio_indices, audio_embeds)
                prefix_pos = kv_cache.prefix_position_ids(chunk_index).to(self.lead_dev)
                kv_cache.begin_chunk(chunk_index)

            cos_q_0, sin_q_0 = self.rope(position_ids)
            cos_q_0 = cos_q_0.float().contiguous()
            sin_q_0 = sin_q_0.float().contiguous()
            if prefix_pos.numel() > 0 and not kv_cache.prefix_cache_is_valid():
                cos_p_0, sin_p_0 = self.rope(prefix_pos)
                cos_p_0 = cos_p_0.float().contiguous()
                sin_p_0 = sin_p_0.float().contiguous()
            else:
                cos_p_0 = sin_p_0 = None

            adaln_idx_0, t_idx_0 = self.adaln_cache.map_timesteps(timestep, timestep_indices, token_tags)

        torch.cuda.current_stream(self.lead_dev).synchronize()

        rows, offs = self.pipe.split_rows(M)
        packed_2d = packed[0]
        adaln_idx_by_rank: list[torch.Tensor] = []
        cos_q_by_rank: list[torch.Tensor] = []
        sin_q_by_rank: list[torch.Tensor] = []
        cos_p_by_rank: list[torch.Tensor] = []
        sin_p_by_rank: list[torch.Tensor] = []

        for t, dev in enumerate(self.devs):
            st = self.pipe.compute_streams[t]
            r0, r1 = offs[t], offs[t] + rows[t]
            with torch.cuda.device(dev), torch.cuda.stream(st):
                self.pipe.bufs[t]["x"][: rows[t]].copy_(packed_2d[r0:r1], non_blocking=True)
                adaln_idx_by_rank.append(adaln_idx_0[r0:r1].to(dev, non_blocking=True).contiguous())
                cos_q_by_rank.append(cos_q_0.to(dev, non_blocking=True).contiguous())
                sin_q_by_rank.append(sin_q_0.to(dev, non_blocking=True).contiguous())
                if cos_p_0 is not None:
                    cos_p_by_rank.append(cos_p_0.to(dev, non_blocking=True).contiguous())
                    sin_p_by_rank.append(sin_p_0.to(dev, non_blocking=True).contiguous())

        t_pref0 = time.perf_counter() if profile else 0.0
        kv_cache.prepare_prefix_cache_if_needed(cos_p_by_rank, sin_p_by_rank, self.pipe.compute_streams, M)
        kv_cache.ensure_persist_buffers(M)
        if profile:
            self.pipe.synchronize()
            t_pref_ms = (time.perf_counter() - t_pref0) * 1000.0
        else:
            t_pref_ms = 0.0

        for t, dev in enumerate(self.devs):
            st = self.pipe.compute_streams[t]
            sh_msa, sc_msa = self.adaln_by_rank[t]["layers"][0][0], self.adaln_by_rank[t]["layers"][0][1]
            fused_ops.rmsnorm_adaln(
                dev, self.pipe.bufs[t]["x"], self.store.norms[0, t]["norm1"],
                sh_msa, sc_msa, adaln_idx_by_rank[t],
                self.pipe.bufs[t]["local_norm"], rows[t], self.hidden_size, self.norm_eps, st.cuda_stream,
            )

        prof = {"gather": 0.0, "qkv_rope": 0.0, "attn": 0.0, "row_proj": 0.0, "elem": 0.0}
        need_k_pre = kv_cache._persist

        for layer in range(self.num_layers):
            is_bf16 = layer in self.store.keep_bf16_layers

            if profile:
                self.pipe.synchronize()
                _t = time.perf_counter()
            if is_bf16:
                self._run_bf16_gather(layer, 0, rows, offs, M)
            else:
                self.pipe.gather(layer, 0, rows, offs)
            if profile:
                self.pipe.synchronize()
                prof["gather"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            for t, dev in enumerate(self.devs):
                st = self.pipe.compute_streams[t]
                asc = self.attn_scratch[t]
                nrm = self.store.norms[layer, t]
                fused_ops.qkv_qknorm_rope_nhd(
                    dev, self.pipe.bufs[t]["qkv"], nrm["norm_q"], nrm["norm_k"],
                    cos_q_by_rank[t], sin_q_by_rank[t],
                    asc["q_rot"], asc["k_rot"], asc["k_pre"] if need_k_pre else None, asc["v"],
                    M, self.heads_local, self.qk_norm_eps, st.cuda_stream,
                )
            if profile:
                self.pipe.synchronize()
                prof["qkv_rope"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            for t in range(self.tp_size):
                asc = self.attn_scratch[t]
                kv_cache.attend_layer(
                    t, layer,
                    asc["q_rot"][:, :M], asc["k_rot"][:, :M],
                    asc["k_pre"][:, :M] if need_k_pre else None,
                    asc["v"][:, :M],
                    self.pipe.bufs[t]["packed_attention"][:M],
                    self.pipe.compute_streams[t],
                )
            if profile:
                self.pipe.synchronize()
                prof["attn"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if is_bf16:
                self._run_bf16_row_project(layer, 0, rows, offs, M)
            else:
                self.pipe.row_project(layer, 0, rows, offs)
            if profile:
                self.pipe.synchronize()
                prof["row_proj"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            for t, dev in enumerate(self.devs):
                st = self.pipe.compute_streams[t]
                _, _, g_msa, sh_mlp, sc_mlp, _ = self.adaln_by_rank[t]["layers"][layer]
                fused_ops.residual_rmsnorm_adaln(
                    dev, self.pipe.bufs[t]["x"], self.pipe.bufs[t]["local_projection"], g_msa,
                    self.store.norms[layer, t]["norm2"], sh_mlp, sc_mlp, adaln_idx_by_rank[t],
                    self.pipe.bufs[t]["local_norm"], rows[t], self.hidden_size, self.norm_eps, st.cuda_stream,
                )
            if profile:
                self.pipe.synchronize()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if is_bf16:
                self._run_bf16_gather(layer, 1, rows, offs, M)
            else:
                self.pipe.gather(layer, 1, rows, offs)
            if profile:
                self.pipe.synchronize()
                prof["gather"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            for t, dev in enumerate(self.devs):
                st = self.pipe.compute_streams[t]
                fused_ops.swiglu(dev, self.pipe.bufs[t]["up"], self.pipe.bufs[t]["act"], M, self.ffn_local, st.cuda_stream)
            if profile:
                self.pipe.synchronize()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            if is_bf16:
                self._run_bf16_row_project(layer, 1, rows, offs, M)
            else:
                self.pipe.row_project(layer, 1, rows, offs)
            if profile:
                self.pipe.synchronize()
                prof["row_proj"] += (time.perf_counter() - _t) * 1000.0

            if profile:
                _t = time.perf_counter()
            for t, dev in enumerate(self.devs):
                st = self.pipe.compute_streams[t]
                g_mlp = self.adaln_by_rank[t]["layers"][layer][5]
                if layer + 1 < self.num_layers:
                    sh_next, sc_next = self.adaln_by_rank[t]["layers"][layer + 1][0], self.adaln_by_rank[t]["layers"][layer + 1][1]
                    fused_ops.residual_rmsnorm_adaln(
                        dev, self.pipe.bufs[t]["x"], self.pipe.bufs[t]["local_projection"], g_mlp,
                        self.store.norms[layer + 1, t]["norm1"], sh_next, sc_next, adaln_idx_by_rank[t],
                        self.pipe.bufs[t]["local_norm"], rows[t], self.hidden_size, self.norm_eps, st.cuda_stream,
                    )
                else:
                    fused_ops.residual_only(
                        dev, self.pipe.bufs[t]["x"], self.pipe.bufs[t]["local_projection"], g_mlp,
                        adaln_idx_by_rank[t], rows[t], self.hidden_size, st.cuda_stream,
                    )
            if profile:
                self.pipe.synchronize()
                prof["elem"] += (time.perf_counter() - _t) * 1000.0

        self.pipe.synchronize()
        if profile:
            prof["prefix_prep"] = t_pref_ms
            prof["total"] = (time.perf_counter() - t_all0) * 1000.0
            self.stage_timings_ms = prof

        if streaming_mode == "condition":
            return None

        with torch.cuda.device(self.lead_dev):
            out_x = torch.cat(
                [self.pipe.bufs[t]["x"][: rows[t]].to(self.lead_dev) for t in range(self.tp_size)], dim=0
            ).unsqueeze(0)
            out_shift = self.adaln_by_rank[0]["out_shift"].index_select(0, t_idx_0.long())
            out_scale = self.adaln_by_rank[0]["out_scale"].index_select(0, t_idx_0.long())
            normed = F.rms_norm(out_x, (self.hidden_size,), self.norm_out_weight, self.final_norm_eps)
            normed = (normed * (1.0 + out_scale.unsqueeze(0)) + out_shift.unsqueeze(0)).to(torch.bfloat16)

            v_in = normed.index_select(1, video_indices)
            a_in = normed.index_select(1, audio_indices)
            video_output = self.proj_out(v_in)
            audio_output = self.audio_proj_out(a_in)

        if not return_dict:
            return video_output, audio_output
        return self._output_cls(sample=video_output, audio_sample=audio_output)

    def close(self) -> None:
        self.pipe.close()
        self.store.close()
