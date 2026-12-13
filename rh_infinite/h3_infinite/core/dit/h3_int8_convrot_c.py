"""CUDA-fused ConvRot W8A8 GEMM (`h3_int8_convrot_c.py`)."""

from __future__ import annotations

import json
import os

import torch

from rh_infinite.common.kernel_loader import resolve_cache_dir

from .h3_int8_convrot import ConvRot

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

#define GROUP 256

__device__ __forceinline__ void h4(float& x0, float& x1, float& x2, float& x3) {
    float a = x0 + x1, b = x0 - x1, c = x2 + x3, d = x2 - x3;
    x0 = a + d; x1 = a - d; x2 = b + c; x3 = c - b;
}

__device__ __forceinline__ void rot_group(float* s, int t) {
    if (t < 64) { float x0 = s[t*4], x1 = s[t*4+1], x2 = s[t*4+2], x3 = s[t*4+3]; h4(x0,x1,x2,x3);
                  s[t*4]=x0; s[t*4+1]=x1; s[t*4+2]=x2; s[t*4+3]=x3; }
    __syncthreads();
    if (t < 64) { int q = (t >> 4) << 6, r = ((t >> 2) & 3) << 4, d = t & 3; int b0 = q | r | d;
                  float x0 = s[b0], x1 = s[b0+4], x2 = s[b0+8], x3 = s[b0+12]; h4(x0,x1,x2,x3);
                  s[b0]=x0; s[b0+4]=x1; s[b0+8]=x2; s[b0+12]=x3; }
    __syncthreads();
    if (t < 64) { int q = (t >> 4) << 6, r = ((t >> 2) & 3) << 2, d = t & 3; int b0 = q | r | d;
                  float x0 = s[b0], x1 = s[b0+16], x2 = s[b0+32], x3 = s[b0+48]; h4(x0,x1,x2,x3);
                  s[b0]=x0; s[b0+16]=x1; s[b0+32]=x2; s[b0+48]=x3; }
    __syncthreads();
    if (t < 64) { int b0 = ((t >> 4) << 4) | ((t >> 2) & 3) << 2 | (t & 3);
                  float x0 = s[b0], x1 = s[b0+64], x2 = s[b0+128], x3 = s[b0+192]; h4(x0,x1,x2,x3);
                  s[b0]=x0; s[b0+64]=x1; s[b0+128]=x2; s[b0+192]=x3; }
    __syncthreads();
}

__device__ __forceinline__ void rot8(float* v, unsigned) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float* x = v + h * 4;
        float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        float s = (x0 + x1) + (x2 + x3);
        x[0] = s - 2.f * x3; x[1] = s - 2.f * x2;
        x[2] = s - 2.f * x1; x[3] = s - 2.f * x0;
    }
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        float x0 = v[d], x1 = v[d + 4];
        float x2 = __shfl_xor_sync(0xffffffffu, x0, 1);
        float x3 = __shfl_xor_sync(0xffffffffu, x1, 1);
        float s = (x0 + x1) + (x2 + x3);
        v[d] = s - 2.f * x3; v[d + 4] = s - 2.f * x2;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x0 = v[r];
        float x1 = __shfl_xor_sync(0xffffffffu, x0, 2);
        float x2 = __shfl_xor_sync(0xffffffffu, x0, 4);
        float x3 = __shfl_xor_sync(0xffffffffu, x0, 6);
        float s = (x0 + x1) + (x2 + x3);
        v[r] = s - 2.f * x3;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float x0 = v[r];
        float x1 = __shfl_xor_sync(0xffffffffu, x0, 8);
        float x2 = __shfl_xor_sync(0xffffffffu, x0, 16);
        float x3 = __shfl_xor_sync(0xffffffffu, x0, 24);
        float s = (x0 + x1) + (x2 + x3);
        v[r] = s - 2.f * x3;
    }
}

__global__ void rot_quant_warp_kernel(const __nv_bfloat16* __restrict__ x,
                                      int8_t* __restrict__ xq,
                                      float* __restrict__ xs,
                                      int rows, int kgroups) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int row = blockIdx.x * 8 + wid; row < rows; row += gridDim.x * 8) {
        const __nv_bfloat16* xr = x + (long)row * kgroups * GROUP;
        float rowmax = 0.f;
        for (int g = 0; g < kgroups; ++g) {
            uint4 u = *reinterpret_cast<const uint4*>(xr + (long)g * GROUP + lane * 8);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            float v[8];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float2 f = __bfloat1622float2(p[h]);
                v[h * 2] = f.x; v[h * 2 + 1] = f.y;
            }
            rot8(v, lane);
            float m = 0.f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) m = fmaxf(m, fabsf(v[r]));
            #pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            rowmax = fmaxf(rowmax, m);
        }
        float scale = (rowmax * 0.0625f) / 127.0f;
        if (lane == 0) xs[row] = scale;
        float denom = fmaxf(scale, 1e-12f);
        int8_t* qr = xq + (long)row * kgroups * GROUP;
        for (int g = 0; g < kgroups; ++g) {
            uint4 u = *reinterpret_cast<const uint4*>(xr + (long)g * GROUP + lane * 8);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            float v[8];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float2 f = __bfloat1622float2(p[h]);
                v[h * 2] = f.x; v[h * 2 + 1] = f.y;
            }
            rot8(v, lane);
            union { int2 i2; unsigned char b[8]; } o;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float q = rintf((v[r] * 0.0625f) / denom);
                o.b[r] = (unsigned char)(int)lrintf(fminf(fmaxf(q, -127.f), 127.f));
            }
            *reinterpret_cast<int2*>(qr + (long)g * GROUP + lane * 8) = o.i2;
        }
    }
}

__global__ void dequant_kernel(const int32_t* __restrict__ acc,
                               const float* __restrict__ xs,
                               const float* __restrict__ ws,
                               __nv_bfloat16* __restrict__ out,
                               long total, int n) {
    long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= total) return;
    int col = (int)(i % n);
    float sx = xs[i / n];
    int4 v0 = *reinterpret_cast<const int4*>(acc + i);
    int4 v1 = *reinterpret_cast<const int4*>(acc + i + 4);
    float4 w0 = *reinterpret_cast<const float4*>(ws + col);
    float4 w1 = *reinterpret_cast<const float4*>(ws + col + 4);
    int iv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __nv_bfloat16 o[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        o[c] = __float2bfloat16_rn(__int2float_rn(iv[c]) * (sx * wv[c]));
    *reinterpret_cast<int4*>(out + i) = *reinterpret_cast<int4*>(o);
}

void rot_quant(torch::Tensor x, torch::Tensor xq, torch::Tensor xs) {
    int rows = (int)x.size(0), k = (int)x.size(1);
    TORCH_CHECK(k % GROUP == 0 && rows > 0);
    int kgroups = k / GROUP;
    int grid = (rows + 7) / 8 < 65535 ? (rows + 7) / 8 : 65535;
    rot_quant_warp_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), rows, kgroups);
}

__global__ void dequant_f32_kernel(const int32_t* __restrict__ acc,
                                   const float* __restrict__ xs,
                                   const float* __restrict__ ws,
                                   float* __restrict__ out,
                                   long total, int n) {
    long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= total) return;
    int col = (int)(i % n);
    float sx = xs[i / n];
    int4 v0 = *reinterpret_cast<const int4*>(acc + i);
    int4 v1 = *reinterpret_cast<const int4*>(acc + i + 4);
    float4 w0 = *reinterpret_cast<const float4*>(ws + col);
    float4 w1 = *reinterpret_cast<const float4*>(ws + col + 4);
    int iv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float o[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        o[c] = __bfloat162float(__float2bfloat16_rn(__int2float_rn(iv[c]) * (sx * wv[c])));
    float4* op = reinterpret_cast<float4*>(out + i);
    op[0] = make_float4(o[0], o[1], o[2], o[3]);
    op[1] = make_float4(o[4], o[5], o[6], o[7]);
}

void dequant(torch::Tensor acc, torch::Tensor xs, torch::Tensor ws, torch::Tensor out) {
    int n = (int)out.size(1);
    long total = out.numel();
    TORCH_CHECK(n % 8 == 0);
    long blocks = (total / 8 + 255) / 256;
    if (out.dtype() == torch::kFloat32) {
        dequant_f32_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            acc.data_ptr<int32_t>(), xs.data_ptr<float>(), ws.data_ptr<float>(),
            out.data_ptr<float>(), total, n);
        return;
    }
    dequant_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        acc.data_ptr<int32_t>(), xs.data_ptr<float>(), ws.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total, n);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rot_quant", &rot_quant);
    m.def("dequant", &dequant);
}
"""

_ext = None
GROUP = 256
_stats = {"fast": 0, "fallback_w": 0, "fallback_shape": 0, "fallback_dtypes": {}}


def _dump_stats() -> None:
    import atexit

    atexit.register(lambda: print("INT8C_STATS", json.dumps(_stats), flush=True))


def get_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline

        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        bd = resolve_cache_dir() / "torchext_int8c"
        bd.mkdir(parents=True, exist_ok=True)
        _ext = load_inline(
            name="h3_int8c_ext4",
            cpp_sources="// auto-generated",
            cuda_sources=_CUDA_SRC,
            verbose=False,
            build_directory=str(bd),
        )
    return _ext


class ConvRotC(ConvRot):
    """Fused CUDA ConvRot W8A8 GEMM drop-in for `ConvRot`."""

    _nshapes = 0

    def supported(self, x: torch.Tensor) -> bool:
        return (
            x.dim() == 2
            and x.size(0) > 0
            and x.is_contiguous()
            and x.size(1) % self.group == 0
            and x.size(1) % GROUP == 0
            and x.dtype == torch.bfloat16
            and x.is_cuda
        )

    def gemm_w8a8(self, x, wq, w_scale, out=None):
        if not self.supported(x):
            _stats["fallback_shape"] += 1
            if self._nshapes < 8:
                self._nshapes += 1
                print(
                    "INT8C_FALLBACK",
                    tuple(x.shape),
                    x.dtype,
                    x.is_contiguous(),
                    None if out is None else out.dtype,
                    flush=True,
                )
            return super().gemm_w8a8(x, wq, w_scale, out=out)
        if out is not None and out.dtype not in (torch.bfloat16, torch.float32):
            _stats["fallback_dtypes"][str(out.dtype)] = _stats["fallback_dtypes"].get(str(out.dtype), 0) + 1
            return super().gemm_w8a8(x, wq, w_scale, out=out)
        _stats["fast"] += 1
        ext = get_ext()
        m, k = x.shape
        n = wq.shape[0]
        if not wq.is_contiguous() or n % 8 != 0:
            _stats["fallback_w"] += 1
            return super().gemm_w8a8(x, wq, w_scale, out=out)
        xq = torch.empty(m, k, device=x.device, dtype=torch.int8)
        xs = torch.empty(m, 1, device=x.device, dtype=torch.float32)
        ext.rot_quant(x, xq, xs)
        acc = torch._int_mm(xq, wq.t())
        if out is None:
            out = torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        ext.dequant(acc, xs, w_scale, out)
        return out

    def fast(self, x, wq, w_scale, out):
        ext = get_ext()
        m, k = x.shape
        xq = torch.empty(m, k, device=x.device, dtype=torch.int8)
        xs = torch.empty(m, 1, device=x.device, dtype=torch.float32)
        ext.rot_quant(x, xq, xs)
        acc = torch._int_mm(xq, wq.t())
        ext.dequant(acc, xs, w_scale, out)
        return out
