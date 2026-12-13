"""INT8 ConvRot (regular Hadamard group=256 rotation + per-row INT8 quantization) (`h3_int8_convrot.py`)."""

from __future__ import annotations

import torch

H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]


def regular_hadamard_cpu(n: int) -> torch.Tensor:
    h = torch.tensor(H4, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.kron(h, torch.tensor(H4, dtype=torch.float32))
    assert h.shape[0] == n
    return h / n**0.5


class ConvRot:
    def __init__(self, group: int = 256) -> None:
        self.group = group
        self._H: dict = {}

    def H(self, device):
        if device not in self._H:
            self._H[device] = regular_hadamard_cpu(self.group).to(device=device)
        return self._H[device]

    def _blocks(self, t: torch.Tensor, dim_size: int) -> torch.Tensor:
        return t.reshape(*t.shape[:-1], dim_size // self.group, self.group)

    def fold_quant_w8(self, w: torch.Tensor, chunk: int = 4096):
        out_f, in_f = w.shape
        q = torch.empty(out_f, in_f, device=w.device, dtype=torch.int8)
        scale = torch.empty(out_f, 1, device=w.device, dtype=torch.float32)
        sq = torch.zeros((), device=w.device, dtype=torch.float64)
        sr = torch.zeros((), device=w.device, dtype=torch.float64)
        for begin in range(0, out_f, chunk):
            end = min(out_f, begin + chunk)
            wf = (self._blocks(w[begin:end].float(), in_f) @ self.H(w.device).t()).reshape(end - begin, in_f)
            s = wf.abs().amax(dim=1, keepdim=True) / 127.0
            qb = torch.clamp(torch.round(wf / s.clamp_min(1e-12)), -127, 127)
            sq += ((qb - wf) ** 2).double().sum()
            sr += wf.double().pow(2).sum()
            q[begin:end] = qb.to(torch.int8)
            scale[begin:end] = s
            del wf, qb
        return q, scale, (sq / sr.clamp_min(1e-30)).sqrt().item()

    def dequant_w16(self, q: torch.Tensor, scale: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        out = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
        for begin in range(0, q.shape[0], chunk):
            end = min(q.shape[0], begin + chunk)
            out[begin:end] = (q[begin:end].float() * scale[begin:end]).to(torch.bfloat16)
        return out.contiguous()

    def rotate_act(self, x: torch.Tensor) -> torch.Tensor:
        m, k = x.shape
        xr = self._blocks(x.float(), k) @ self.H(x.device).t()
        return xr.reshape(m, k)

    def quant_act_w8(self, xr: torch.Tensor):
        scale = xr.abs().amax(dim=1, keepdim=True) / 127.0
        q = torch.clamp(torch.round(xr / scale.clamp_min(1e-12)), -127, 127).to(torch.int8)
        return q, scale

    def gemm_w8a8(self, x: torch.Tensor, wq: torch.Tensor, w_scale: torch.Tensor, out=None):
        xr = self.rotate_act(x)
        xq, x_scale = self.quant_act_w8(xr)
        acc = torch._int_mm(xq, wq.t())
        result = (acc.float() * (x_scale * w_scale.t())).to(torch.bfloat16)
        if out is not None:
            out.copy_(result if out.dtype == result.dtype else result.to(out.dtype))
            return out
        return result


def int8_invariance_check(m: int = 512, k: int = 5376, n: int = 1024, group: int = 256, seed: int = 0) -> dict:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w = torch.randn(n, k, device="cuda", generator=g).mul_(0.05).to(torch.bfloat16)
    cr = ConvRot(group)
    ref = x @ w.t()
    h = cr.H(w.device)
    xr = cr._blocks(x.float(), k) @ h.t()
    wf = cr._blocks(w.float(), k) @ h.t()
    got = (xr.reshape(m, k) @ wf.reshape(n, k).t()).to(torch.bfloat16)
    rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    eye = torch.eye(group, device="cuda")
    hmat = cr.H(torch.device("cuda"))
    orth = (hmat @ hmat.t() - eye).abs().max().item()
    return dict(
        invariance_relative_l2=round(rel, 5),
        regular_hadamard_orthogonality_max_err=round(orth, 6),
        ok=bool(rel < 0.02 and orth < 1e-4),
    )
