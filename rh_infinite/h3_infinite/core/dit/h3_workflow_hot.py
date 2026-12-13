"""Retained-workspace `HotStack`, `HotWorkflowResident`, and `bind_bounded_frontend` (`h3_workflow_hot.py`)."""

from __future__ import annotations

import time
import types

import torch
import torch.nn.functional as F

from .h3_workflow_resident import WorkflowResident
from .resident_dit import LAYERS, SMALL, ResidentStack


class HotStack(ResidentStack):
    def reset_request(self) -> None:
        self.calls = 0
        self.stack_times = []

    @torch.inference_mode()
    def forward(self, hidden_states, temb, adaln_indices, rotary_emb):
        dit = self.dit
        if self.calls == 0:
            self.t_first = time.perf_counter()
        if self.block is not None:
            assert hidden_states.shape[1] == self.block.tokens, "Hot workspace geometry changed"
        if self.block is None:
            self._build(hidden_states, temb, adaln_indices, rotary_emb)
        block = self.block
        n_gpus = dit.n_gpus
        block.synchronize()
        rows = dit.match_rows(temb)
        idx_cpu = adaln_indices.detach().cpu()
        selected = []
        for d in range(n_gpus):
            with torch.cuda.device(d):
                selected.append(dit.store["T", d].index_select(1, rows.to(d)))
        for d, r in enumerate(block.ranks):
            lo, hi = block.slices[d]
            with torch.cuda.device(d):
                r["indices"] = idx_cpu[lo:hi].contiguous().to(d)
                block.native.copy(self.activations[d][0], hidden_states[0, lo:hi], r["copy"])
        block.synchronize()
        begin = time.perf_counter()
        for layer in range(LAYERS):
            block.current_layer = layer
            for d, r in enumerate(block.ranks):
                for key in SMALL:
                    r[key] = dit.store[key, layer, d]
                r["x"] = self.activations[d][layer % 2]
                r["out"] = self.activations[d][1 - layer % 2]
            block.precomputed_modulation = [selected[d][layer] for d in range(n_gpus)]
            block.run()
        block.synchronize()
        self.stack_times.append(time.perf_counter() - begin)
        with torch.cuda.device(0):
            for r, (lo, hi) in zip(block.ranks, block.slices):
                block.native.copy(self.gathered[0, lo:hi], r["out"], self.gather_stream)
            self.gather_stream.synchronize()
        self.calls += 1
        return self.gathered


class HotWorkflowResident(WorkflowResident):
    def prepare_banks(self) -> None:
        self.table_banks = {name: [table.to(d) for d in range(self.n_gpus)] for name, table in self.tables.items()}
        self.set_stage("coarse")

    def set_stage(self, name: str) -> None:
        if not hasattr(self, "table_banks"):
            return super().set_stage(name)
        for d in range(self.n_gpus):
            self.store["T", d] = self.table_banks[name][d]
        self.head_table = self.heads[name]
        self.stage = name


def bind_bounded_frontend(model, chunk_rows: int = 8192) -> None:
    """Bounded-memory row-chunked frontend & output heads for MiniMax-H3."""
    from diffusers.models.modeling_utils import get_parameter_dtype

    model.bounded_frontend_checks = {}

    @torch.inference_mode()
    def forward(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
        attention_kwargs=None,
        return_dict=False,
    ):
        assert return_dict is False, "Bounded frontend exposes tuple output only"
        rotary = self.rope(position_ids)
        te = self.token_refiner(self.context_embedder(encoder_hidden_states.to(get_parameter_dtype(self.context_embedder))))
        h = te.new_zeros((te.shape[0], position_ids.shape[0], te.shape[-1]))
        h.index_copy_(1, text_indices, te)
        owner = self.norm_out.owner
        for name, source, indices, projection in [
            ("video_patch", hidden_states, video_indices, self.proj_in),
            ("audio_patch", audio_hidden_states, audio_indices, self.audio_proj_in),
        ]:
            for start in range(0, indices.numel(), chunk_rows):
                ids = indices[start : start + chunk_rows]
                inputs = source[:, start : start + ids.numel()].to(get_parameter_dtype(projection))
                projected = projection(inputs)
                h.index_copy_(1, ids, projected.to(te.dtype))
                key = (owner.stage, name)
                if key not in self.bounded_frontend_checks:
                    reference = projection(inputs[:, : min(64, ids.numel())])
                    actual = projected[:, : reference.shape[1]]
                    rel = float((actual - reference).norm() / reference.norm().clamp_min(1e-30))
                    assert rel <= 1e-5, (key, rel)
                    self.bounded_frontend_checks[key] = dict(
                        relative_l2=rel,
                        max_abs=float((actual - reference).abs().max()),
                        rows=reference.shape[1],
                    )
                del inputs, projected
        torch.cuda.current_stream(h.device).synchronize()
        del te
        temb = self.time_embedder(self.time_proj(timestep).to(get_parameter_dtype(self.time_embedder)))
        adaln = timestep_indices * 3 + token_tags
        for block in self.transformer_blocks:
            h = block(h, temb, adaln, rotary)
        owner = self.norm_out.owner
        rows = owner.match_rows(temb).to(h.device)
        mod = owner.head_table.index_select(0, rows)
        shift, scale = mod.chunk(2, -1)
        outputs = []
        for name, indices, head in [("video", video_indices, self.proj_out), ("audio", audio_indices, self.audio_proj_out)]:
            output = torch.empty((h.shape[0], indices.numel(), head.out_features), dtype=head.weight.dtype, device=h.device)
            for start in range(0, indices.numel(), chunk_rows):
                ids = indices[start : start + chunk_rows]
                ts = timestep_indices.index_select(0, ids)
                selected = h.index_select(1, ids)
                normalized = self.norm_out.norm(selected)
                value = normalized * (1.0 + scale.index_select(0, ts)) + shift.index_select(0, ts)
                output[:, start : start + ids.numel()] = F.linear(value.float(), head.weight, head.bias)
            key = (owner.stage, name)
            if key not in self.bounded_frontend_checks:
                picks = torch.linspace(0, indices.numel() - 1, min(64, indices.numel()), device=h.device).long().unique()
                ids = indices[picks]
                original = self.norm_out(h.index_select(1, ids), temb, timestep_indices[ids]).float()
                reference = head(original)
                actual = output.index_select(1, picks)
                rel = float((actual - reference).norm() / reference.norm().clamp_min(1e-30))
                assert rel <= 1e-5, (key, rel)
                self.bounded_frontend_checks[key] = dict(
                    relative_l2=rel,
                    max_abs=float((actual - reference).abs().max()),
                    rows=picks.numel(),
                )
            outputs.append(output)
        return tuple(outputs)

    model.forward = types.MethodType(forward, model)
