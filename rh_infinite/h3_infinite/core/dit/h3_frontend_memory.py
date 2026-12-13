"""Bounded temporaries for H3 Qwen3-VL layer-50 feature extraction and chunked ops (`h3_frontend_memory.py`)."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import torch


class _FeatureReady(Exception):
    def __init__(self, value) -> None:
        self.value = value


def feature50_only(model) -> None:
    if getattr(model, "_h3_feature50", False):
        return
    original = model.model.forward
    target = model.model.language_model.layers[49]

    def forward(self, *args, **kwargs):
        if not kwargs.get("output_hidden_states", False):
            return original(*args, **kwargs)
        kwargs["output_hidden_states"] = False

        def ready(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError("Qwen layer output contract changed")
            raise _FeatureReady(output)

        hook = target.register_forward_hook(ready)
        try:
            original(*args, **kwargs)
        except _FeatureReady as feature:
            return SimpleNamespace(hidden_states={50: feature.value})
        finally:
            hook.remove()
        raise RuntimeError("Qwen layer50 boundary was not reached")

    model.model.forward = MethodType(forward, model.model)
    model._h3_feature50 = True


def chunk_norm_out(module, rows: int = 512) -> None:
    if getattr(module, "_h3_chunked", False):
        return
    original = module.forward

    def forward(self, hidden, temb, indices):
        if hidden.ndim != 3 or hidden.shape[0] != 1 or indices.ndim != 1:
            raise ValueError("Expected packed batch1 output norm and 1D timestep indices")
        if hidden.shape[1] <= rows:
            return original(hidden, temb, indices).float()
        result = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
        for lo in range(0, hidden.shape[1], rows):
            hi = min(hidden.shape[1], lo + rows)
            result[:, lo:hi].copy_(original(hidden[:, lo:hi], temb, indices[lo:hi]))
        return result

    module.forward = MethodType(forward, module)
    module._h3_chunked = True


def chunk_convrot(operator, rows: int = 2048, threshold: int = 2048) -> None:
    if getattr(operator, "_h3_chunked", False):
        return
    original = operator.gemm_w8a8

    def gemm(self, x, wq, scales, out=None):
        if x.shape[0] <= threshold:
            return original(x, wq, scales, out=out)
        if out is None:
            out = torch.empty((x.shape[0], wq.shape[0]), device=x.device, dtype=x.dtype)
        for lo in range(0, x.shape[0], rows):
            chunk = x[lo : lo + rows]
            if chunk.shape[0] < 32:
                padded = torch.zeros((32, x.shape[1]), device=x.device, dtype=x.dtype)
                padded[: chunk.shape[0]] = chunk
                padded_out = torch.empty((32, wq.shape[0]), device=out.device, dtype=out.dtype)
                original(padded, wq, scales, out=padded_out)
                out[lo : lo + chunk.shape[0]].copy_(padded_out[: chunk.shape[0]])
            else:
                original(chunk, wq, scales, out=out[lo : lo + chunk.shape[0]])
        return out

    operator.gemm_w8a8 = MethodType(gemm, operator)
    operator._h3_chunked = True


def balance_qwen_embedding(model, device: int = 2) -> None:
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module

    embedding = model.model.language_model.embed_tokens
    old_embedding_device = str(embedding.weight.device)
    remove_hook_from_module(embedding)
    embedding.to(torch.device("cuda", device))
    add_hook_to_module(embedding, AlignDevicesHook(execution_device=torch.device("cuda", device), io_same_device=True))

    moves = []
    destinations = (1, 3, 4, 5)
    for index, layer in enumerate(model.model.language_model.layers):
        devices = {p.device for p in layer.parameters()}
        if devices == {torch.device("cuda", 0)}:
            target = destinations[len(moves) % len(destinations)]
            remove_hook_from_module(layer)
            layer.to(torch.device("cuda", target))
            add_hook_to_module(layer, AlignDevicesHook(execution_device=torch.device("cuda", target), io_same_device=True))
            moves.append(dict(layer=index, device=target))
    model._h3_qwen_placement = dict(embedding_from=old_embedding_device, embedding_to=device, layers_from_gpu0=moves)
