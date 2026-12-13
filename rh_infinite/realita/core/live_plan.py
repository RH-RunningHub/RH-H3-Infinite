"""Infinite Dynamic LiveStreamingPlan for 24/7 SenseNova-Realita Causal Streaming.

Matches `sensenova_realita.streaming.StreamingPlan` bit-for-bit on RoPE position_ids,
rolling chunk offset capping (`media_rope_max_chunk_offset=7`), attention sink, asymmetric
audio/video history eviction, and 0.71s-chunk motion prompt switching (`motion_prompt_origin=20480`),
while growing dynamically without upper frame bound and O(1) memory.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .compat import require_sensenova_realita

REF_VIDEO_KEY = ("ref_video", -1)


def _ceil_boundary(value: float) -> int:
    nearest = round(value)
    return nearest if math.isclose(value, nearest, rel_tol=0.0, abs_tol=1e-9) else math.ceil(value)


def _realita_modules() -> tuple[Any, Any, Any]:
    cfg_mod = require_sensenova_realita("config")
    pack_mod = require_sensenova_realita("packing")
    stream_mod = require_sensenova_realita("streaming")
    return cfg_mod, pack_mod, stream_mod


class LiveStreamingPlan:
    """Dynamic unbounded streaming plan drop-in compatible with `UnifiedSM120KVCache`."""

    def __init__(
        self,
        *,
        global_token_tags: torch.Tensor,
        references: list[Any],
        num_reference_audio_latents: int,
        latent_height: int,
        latent_width: int,
        policy: Any | None = None,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ) -> None:
        cfg_mod, pack_mod, stream_mod = _realita_modules()
        self._pack = pack_mod
        self._stream = stream_mod

        self.policy = policy or cfg_mod.AttentionConfig()
        self.patch_size = patch_size
        _, patch_h, patch_w = patch_size
        self.latent_height = int(latent_height)
        self.latent_width = int(latent_width)
        self.rows_per_frame = (self.latent_height // patch_h) * (self.latent_width // patch_w)

        self.frame_grid, self.width_grid = pack_mod.frame_position_grid(
            self.latent_height, self.latent_width, patch_h, patch_w
        )

        # Global text+vision condition positions [0 .. global_count)
        g_tags = global_token_tags.long().cpu()
        g_cnt = int(g_tags.numel())
        self.global_position_ids = torch.stack(
            (
                torch.arange(g_cnt, dtype=torch.float64),
                torch.zeros(g_cnt, dtype=torch.float64),
                torch.zeros(g_cnt, dtype=torch.float64),
            ),
            dim=1,
        )
        self.global_token_tags = g_tags

        # Reference video + audio condition positions
        ref_pos = []
        ref_tags = []
        v_rows = 0
        for idx, ref in enumerate(references):
            rows = ref.num_video_rows(patch_size)
            spatial, _ = pack_mod.frame_position_grid(ref.latent_height, ref.latent_width, patch_h, patch_w)
            pos = torch.zeros((rows, 3), dtype=torch.float64)
            pos[:, 0] = g_cnt + idx
            pos[:, 1:] = spatial
            ref_pos.append(pos)
            ref_tags.append(torch.full((rows,), pack_mod.VIDEO_TAG, dtype=torch.long))
            v_rows += rows

        a_rows = int(num_reference_audio_latents) * pack_mod.AUDIO_CHANNELS
        if a_rows > 0:
            pos = torch.zeros((a_rows, 3), dtype=torch.float64)
            times = g_cnt + len(references) + torch.arange(num_reference_audio_latents, dtype=torch.float64)
            pos[:, 0] = times.repeat(pack_mod.AUDIO_CHANNELS)
            pos[:, 2] = self.width_grid[[0, -1]].repeat_interleave(num_reference_audio_latents)
            ref_pos.append(pos)
            ref_tags.append(torch.full((a_rows,), pack_mod.AUDIO_TAG, dtype=torch.long))

        if ref_pos:
            self.reference_position_ids = torch.cat(ref_pos, dim=0)
            self.reference_token_tags = torch.cat(ref_tags, dim=0)
        else:
            self.reference_position_ids = torch.empty((0, 3), dtype=torch.float64)
            self.reference_token_tags = torch.empty((0,), dtype=torch.long)
        self.num_reference_video_rows = v_rows
        self.num_reference_audio_rows = a_rows

        # Dynamic prompt segments (added on the fly at chunk boundaries)
        self.segment_starts: list[int] = []
        self.segment_use_ref_audio: dict[int, bool] = {}
        self.prompt_position_ids: dict[int, torch.Tensor] = {}
        self.prompt_kv_position_ids: dict[int, torch.Tensor] = {}
        self.prompt_token_tags: dict[int, torch.Tensor] = {}

        # Dynamic chunk metadata (pruned beyond rolling window, retaining chunk 0 & active sinks)
        self._chunk_specs: dict[int, tuple[int, int, int, int]] = {}
        self._chunk_pos: dict[int, torch.Tensor] = {}
        self._chunk_tags: dict[int, torch.Tensor] = {}
        self._next_chunk_to_build: int = 0
        self._audio_cursor: int = 0
        self._chunk0_time: float = float(self.policy.media_origin)

        self.ensure_chunk(0)

    def update_global_prompt(self, global_token_tags: torch.Tensor) -> None:
        """Hot-update GLOBAL_KEY token tags & shift REFERENCE_KEY time origin."""
        old_g_cnt = int(self.global_token_tags.numel())
        g_tags = global_token_tags.long().cpu()
        new_g_cnt = int(g_tags.numel())
        self.global_position_ids = torch.stack(
            (
                torch.arange(new_g_cnt, dtype=torch.float64),
                torch.zeros(new_g_cnt, dtype=torch.float64),
                torch.zeros(new_g_cnt, dtype=torch.float64),
            ),
            dim=1,
        )
        self.global_token_tags = g_tags
        delta = float(new_g_cnt - old_g_cnt)
        if delta != 0.0:
            self.reference_position_ids = self.reference_position_ids.clone()
            self.reference_position_ids[:, 0] += delta

    def add_motion_segment(
        self,
        start_chunk: int,
        motion_token_tags: torch.Tensor,
        *,
        use_ref_audio: bool = True,
        kv_bucket_len: int = 0,
    ) -> int:
        """Register a new dynamic motion prompt starting at `start_chunk` -> returns `segment_id`."""
        seg_id = len(self.segment_starts)
        if self.segment_starts and start_chunk <= self.segment_starts[-1]:
            raise ValueError(f"start_chunk={start_chunk} must be > last start {self.segment_starts[-1]}")
        tags = motion_token_tags.long().cpu()
        n = int(tags.numel())
        po = float(self.policy.motion_prompt_origin)
        pos = torch.stack(
            (
                po + torch.arange(n, dtype=torch.float64),
                torch.zeros(n, dtype=torch.float64),
                torch.zeros(n, dtype=torch.float64),
            ),
            dim=1,
        )
        kv_n = max(n, int(kv_bucket_len)) if kv_bucket_len > 0 else n
        kv_pos = (
            pos
            if kv_n == n
            else torch.stack(
                (
                    po + torch.arange(kv_n, dtype=torch.float64),
                    torch.zeros(kv_n, dtype=torch.float64),
                    torch.zeros(kv_n, dtype=torch.float64),
                ),
                dim=1,
            )
        )
        self.segment_starts.append(int(start_chunk))
        self.segment_use_ref_audio[seg_id] = bool(use_ref_audio)
        self.prompt_position_ids[seg_id] = pos
        self.prompt_kv_position_ids[seg_id] = kv_pos
        self.prompt_token_tags[seg_id] = tags
        for old_seg in list(self.prompt_position_ids.keys()):
            if old_seg < seg_id - 3:
                self.prompt_position_ids.pop(old_seg, None)
                self.prompt_kv_position_ids.pop(old_seg, None)
                self.prompt_token_tags.pop(old_seg, None)
                self.segment_use_ref_audio.pop(old_seg, None)
        return seg_id

    def ensure_chunk(self, target_chunk: int) -> None:
        """Materialize chunk specs & RoPE positions up through `target_chunk + max_offset`."""
        need_until = int(target_chunk) + self.policy.media_rope_max_chunk_offset + 2
        if self._next_chunk_to_build > need_until:
            return
        cs = self.policy.chunk_size
        total_f = (need_until + 1) * cs + 1
        rel_times = self._pack.temporal_position_grid(total_f, 0.0)
        abs_times = self._pack.temporal_position_grid(total_f, float(self.policy.media_origin))
        media_origin = float(self.policy.media_origin)

        while self._next_chunk_to_build <= need_until:
            c = self._next_chunk_to_build
            f0 = c * cs
            f1 = f0 + cs
            a0 = self._audio_cursor
            a1 = _ceil_boundary(float(rel_times[f1]))
            self._audio_cursor = a1
            self._chunk_specs[c] = (f0, f1, a0, a1)

            n_vf = f1 - f0
            n_vr = n_vf * self.rows_per_frame
            v_pos = torch.zeros((n_vr, 3), dtype=torch.float64)
            v_pos[:, 0] = abs_times[f0:f1].repeat_interleave(self.rows_per_frame)
            v_pos[:, 1:] = self.frame_grid.repeat(n_vf, 1)

            n_a = a1 - a0
            a_pos = torch.zeros((self._pack.AUDIO_CHANNELS * n_a, 3), dtype=torch.float64)
            a_pos[:, 0] = (media_origin + torch.arange(a0, a1, dtype=torch.float64)).repeat(self._pack.AUDIO_CHANNELS)
            a_pos[:, 2] = self.width_grid[[0, -1]].repeat_interleave(n_a)

            self._chunk_pos[c] = torch.cat((v_pos, a_pos), dim=0)
            self._chunk_tags[c] = torch.cat(
                (
                    torch.full((n_vr,), self._pack.VIDEO_TAG, dtype=torch.long),
                    torch.full((self._pack.AUDIO_CHANNELS * n_a,), self._pack.AUDIO_TAG, dtype=torch.long),
                ),
                dim=0,
            )
            if c == 0:
                self._chunk0_time = float(v_pos[0, 0].item())
            self._next_chunk_to_build += 1

    def prune_old_chunks(self, current_chunk: int) -> None:
        """Keep O(1) memory across unbounded hours of live streaming."""
        keep = {0}
        sinks, origin, _ = self._rope_window(current_chunk)
        keep.update(sinks)
        keep.add(origin)
        keep.add(origin + self.policy.media_rope_max_chunk_offset)
        min_keep = max(0, current_chunk - self.policy.audio_latest_chunk_num - 4)
        for c in list(self._chunk_pos.keys()):
            if c < min_keep and c not in keep:
                self._chunk_pos.pop(c, None)
                self._chunk_tags.pop(c, None)
                self._chunk_specs.pop(c, None)

    @property
    def num_chunks(self) -> int:
        return self._next_chunk_to_build

    def segment_index(self, chunk_index: int) -> int:
        for seg in range(len(self.segment_starts) - 1, -1, -1):
            if chunk_index >= self.segment_starts[seg]:
                return seg
        return 0

    def chunk_slices(self, chunk_index: int) -> tuple[slice, slice]:
        self.ensure_chunk(chunk_index)
        f0, f1, a0, a1 = self._chunk_specs[chunk_index]
        return slice(f0 * self.rows_per_frame, f1 * self.rows_per_frame), slice(a0, a1)

    def chunk_audio_row_slice(self, chunk_index: int) -> slice:
        self.ensure_chunk(chunk_index)
        f0, f1, a0, a1 = self._chunk_specs[chunk_index]
        v_rows = (f1 - f0) * self.rows_per_frame
        a_rows = self._pack.AUDIO_CHANNELS * (a1 - a0)
        return slice(v_rows, v_rows + a_rows)

    def chunk_num_audio_latents(self, chunk_index: int) -> int:
        self.ensure_chunk(chunk_index)
        _, _, a0, a1 = self._chunk_specs[chunk_index]
        return a1 - a0

    def entry_position_ids(self, key: tuple[str, int]) -> torch.Tensor:
        kind, idx = key
        if key == self._stream.GLOBAL_KEY:
            return self.global_position_ids
        if key == self._stream.REFERENCE_KEY:
            return self.reference_position_ids
        if key == REF_VIDEO_KEY:
            return self.reference_position_ids[: self.num_reference_video_rows]
        if kind == "prompt":
            return self.prompt_kv_position_ids.get(idx, self.prompt_position_ids[idx])
        if kind in ("chunk", "audio_chunk"):
            self.ensure_chunk(idx)
            pos = self._chunk_pos[idx]
            if kind == "audio_chunk":
                return pos[self.chunk_audio_row_slice(idx)]
            return pos
        raise KeyError(f"unknown cache entry {key}")

    def _layout(
        self,
        positions: torch.Tensor,
        tags: torch.Tensor,
        video_rows: int,
        audio_rows: int,
        *,
        condition_video_rows: int = 0,
        condition_audio_rows: int = 0,
    ) -> Any:
        count = int(positions.shape[0])
        return self._pack.PackedSequence(
            sequence_length=count,
            position_ids=positions,
            token_tags=tags,
            video_indices=torch.arange(video_rows),
            audio_indices=torch.arange(video_rows, video_rows + audio_rows),
            text_indices=torch.arange(video_rows + audio_rows, count),
            num_condition_video_rows=condition_video_rows,
            num_condition_audio_rows=condition_audio_rows,
        )

    def global_layout(self) -> Any:
        return self._layout(self.global_position_ids, self.global_token_tags, 0, 0)

    def reference_layout(self) -> Any:
        return self._layout(
            self.reference_position_ids,
            self.reference_token_tags,
            self.num_reference_video_rows,
            self.num_reference_audio_rows,
            condition_video_rows=self.num_reference_video_rows,
            condition_audio_rows=self.num_reference_audio_rows,
        )

    def prompt_layout(self, prompt_index: int) -> Any:
        return self._layout(
            self.prompt_position_ids[prompt_index],
            self.prompt_token_tags[prompt_index],
            0,
            0,
        )

    def chunk_layout(self, chunk_index: int) -> Any:
        self.ensure_chunk(chunk_index)
        positions = self.chunk_position_ids(chunk_index, chunk_index)
        f0, f1, a0, a1 = self._chunk_specs[chunk_index]
        v_rows = (f1 - f0) * self.rows_per_frame
        a_rows = self._pack.AUDIO_CHANNELS * (a1 - a0)
        return self._layout(positions, self._chunk_tags[chunk_index], v_rows, a_rows)

    def fixed_keys(self, *, use_ref_audio: bool = True) -> tuple[tuple[str, int], ...]:
        keys = []
        if self.policy.sink_text_condition:
            keys.append(self._stream.GLOBAL_KEY)
        if self.policy.sink_ref_condition:
            if use_ref_audio or self.num_reference_audio_rows == 0:
                keys.append(self._stream.REFERENCE_KEY)
            else:
                keys.append(REF_VIDEO_KEY)
        return tuple(keys)

    def segment_sink_indices(self, segment: int) -> tuple[int, ...]:
        count = self.policy.sink_chunk_num
        start = int(self.segment_starts[segment])
        if segment == 0:
            end = int(self.segment_starts[1]) if len(self.segment_starts) > 1 else max(count, 1)
            return tuple(range(min(count, end)))
        return tuple(range(max(0, start - count), start))

    def _rope_window(self, current: int) -> tuple[tuple[int, ...], int, int]:
        seg = self.segment_index(current)
        sinks = self.segment_sink_indices(seg)
        seg_start = int(self.segment_starts[seg])
        origin = sinks[0] if sinks else seg_start
        return sinks, origin, current - origin

    def chunk_position_ids(self, chunk: int, current: int, *, audio_only: bool = False) -> torch.Tensor:
        self.ensure_chunk(current)
        key = self._stream.audio_chunk_key(chunk) if audio_only else self._stream.chunk_key(chunk)
        positions = self.entry_position_ids(key)
        sinks, origin, current_local = self._rope_window(current)
        source_origin = float(self.entry_position_ids(self._stream.chunk_key(origin))[0, 0].item())
        target_origin = self._chunk0_time
        segment_shift = target_origin - source_origin
        if chunk in sinks or current_local <= self.policy.media_rope_max_chunk_offset:
            shift = segment_shift
        else:
            max_slot_chunk = origin + self.policy.media_rope_max_chunk_offset
            self.ensure_chunk(max_slot_chunk)
            max_time = float(self.entry_position_ids(self._stream.chunk_key(max_slot_chunk))[0, 0].item()) + segment_shift
            current_time = float(self.entry_position_ids(self._stream.chunk_key(current))[0, 0].item())
            shift = max_time - current_time
        if not bool(shift):
            return positions
        shifted = positions.clone()
        shifted[:, 0] += shift
        return shifted

    def prefix_position_ids(self, keys: tuple[tuple[str, int], ...], current: int) -> torch.Tensor:
        positions = [
            self.chunk_position_ids(idx, current, audio_only=(kind == "audio_chunk"))
            if kind in ("chunk", "audio_chunk")
            else self.entry_position_ids((kind, idx))
            for kind, idx in keys
        ]
        return torch.cat(positions) if positions else self.global_position_ids.new_empty((0, 3))

    def clean_history_indices(self, chunk: int) -> tuple[int, ...]:
        seg = self.segment_index(chunk)
        history = {idx for idx in self.segment_sink_indices(seg) if idx < chunk}
        history.update(range(max(0, chunk - self.policy.latest_chunk_num + 1), chunk))
        return tuple(sorted(history))

    def recent_audio_indices(self, chunk: int) -> range:
        return range(max(0, chunk - self.policy.audio_latest_chunk_num + 1), chunk)

    def _history_keys(self, chunk: int, segment: int) -> tuple[tuple[str, int], ...]:
        if chunk == int(self.segment_starts[segment]):
            return tuple(self._stream.chunk_key(idx) for idx in self.segment_sink_indices(segment) if idx < chunk)
        full = set(self.clean_history_indices(chunk))
        return tuple(
            self._stream.chunk_key(idx) if idx in full else self._stream.audio_chunk_key(idx)
            for idx in sorted(full.union(self.recent_audio_indices(chunk)))
        )

    def cached_history_indices(self, next_chunk: int) -> tuple[int, ...]:
        history = set(self.clean_history_indices(next_chunk))
        if next_chunk > 0:
            history.add(next_chunk - 1)
        return tuple(sorted(history))

    def clean_prefix_keys(self, chunk: int) -> tuple[tuple[str, int], ...]:
        seg = self.segment_index(chunk)
        use_ra = self.segment_use_ref_audio.get(seg, True)
        return self.fixed_keys(use_ref_audio=use_ra) + self._history_keys(chunk, seg)

    def noisy_prefix_keys(self, chunk: int) -> tuple[tuple[str, int], ...]:
        seg = self.segment_index(chunk)
        use_ra = self.segment_use_ref_audio.get(seg, True)
        return self.fixed_keys(use_ref_audio=use_ra) + (self._stream.prompt_key(seg),) + self._history_keys(chunk, seg)
