"""Multi-GPU peer enablement & reference CUDA attention adapter (`h3_cuda_attention_adapter.py`)."""

from __future__ import annotations

import torch

from .cuda_binding import Attention

_peers_enabled_count = 0


def enable_all_peers(operator: Attention, n_gpus: int | None = None) -> None:
    """Enable CUDA P2P across `range(n_gpus)` once per process."""
    global _peers_enabled_count
    if n_gpus is None:
        cnt = torch.cuda.device_count() if torch.cuda.is_available() else 8
        n_gpus = 4 if cnt == 4 else min(8, max(1, cnt))
    n_gpus = int(n_gpus)
    if _peers_enabled_count >= n_gpus or n_gpus <= 1:
        return
    for d in range(n_gpus):
        with torch.cuda.device(d):
            for peer in range(n_gpus):
                if peer != d:
                    operator.check(operator.lib.h3_enable_peer(peer))
    _peers_enabled_count = max(_peers_enabled_count, n_gpus)


class EightGPUAttention:
    def __init__(self) -> None:
        self.operator = Attention()
        self.streams = []
        self.buffers = []
        self.previous_done = None
        self.pending = []
        self.calls = 0
        self.remote_bytes = 0
        self.shape = None
        enable_all_peers(self.operator, n_gpus=8)
        for d in range(8):
            with torch.cuda.device(d):
                self.streams.append(torch.cuda.Stream())

    def allocate(self, tokens: int) -> None:
        assert self.shape in (None, tokens), "One fixed packed length per adapter instance"
        if self.shape is not None:
            return
        self.shape = tokens
        for d in range(8):
            with torch.cuda.device(d):
                buffer = torch.empty((3, 7, tokens, 128), dtype=torch.bfloat16, device=f"cuda:{d}")
                output = torch.empty_like(buffer[0])
                state = self.operator.state(buffer[0])
                self.streams[d].wait_stream(torch.cuda.current_stream())
                self.buffers.append((buffer, output, state))

    def __call__(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        assert attn_mask is None and dropout_p == 0 and not is_causal
        assert query.shape == key.shape == value.shape
        assert query.shape[0] == 1 and tuple(query.shape[2:]) == (56, 128)
        assert all(x.dtype == torch.bfloat16 and x.device == query.device for x in (query, key, value))
        tokens = query.shape[1]
        owner = query.device.index
        self.allocate(tokens)
        with torch.cuda.device(owner):
            packed = torch.stack(
                [x[0].unflatten(1, (8, 7)).permute(1, 2, 0, 3) for x in (query, key, value)], dim=1
            )
            assert packed.is_contiguous()
            ready = torch.cuda.Event()
            ready.record()
            gathered = torch.empty((8, 7, tokens, 128), device=query.device, dtype=query.dtype)
        events = []
        for d in range(8):
            with torch.cuda.device(d):
                stream = self.streams[d]
                stream.wait_event(ready)
                if self.previous_done is not None:
                    stream.wait_event(self.previous_done)
                buffer, output, state = self.buffers[d]
                self.operator.copy_peer(buffer, packed[d], stream)
                self.operator.check(
                    self.operator.lib.h3_attention_init(
                        *(x.data_ptr() for x in state), 7, tokens, self.operator.stream(stream)
                    )
                )
                self.operator.update(buffer[0], buffer[1], buffer[2], state, stream=stream)
                self.operator.check(
                    self.operator.lib.h3_attention_finalize(
                        state[1].data_ptr(), state[2].data_ptr(), output.data_ptr(), 7, tokens, self.operator.stream(stream)
                    )
                )
                done = torch.cuda.Event()
                done.record(stream)
                events.append(done)
        with torch.cuda.device(owner):
            gather_stream = torch.cuda.current_stream()
            for d, done in enumerate(events):
                gather_stream.wait_event(done)
                self.operator.copy_peer(gathered[d], self.buffers[d][1], gather_stream)
            self.previous_done = torch.cuda.Event()
            self.previous_done.record(gather_stream)
        packed.record_stream(gather_stream)
        self.pending = [(event, refs) for event, refs in self.pending if not event.query()]
        self.pending.append((self.previous_done, (ready, events)))
        self.calls += 1
        self.remote_bytes += 4 * 7 / 8 * query.numel() * query.element_size()
        return gathered.view(56, tokens, 128).permute(1, 0, 2)[None]
