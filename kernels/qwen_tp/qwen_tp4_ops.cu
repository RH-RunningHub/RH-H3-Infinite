#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

extern "C" {
int realita_quantize_rht16(
    int dev, const void* x_bf16, void* q_u8, void* sf_u8, void* amax_f32, void* s_glob_f32,
    int M, int K, int Mp, int do_rht, void* stream_ptr);
int realita_gemm(
    void* handle, int dev,
    const void* x_q, const void* x_sf, const void* x_glob,
    const void* w_q, const void* w_sf, const void* w_glob,
    void* out_ptr, int M, int N, int K,
    int out_fp32, int beta1, int alpha_slot, void* stream_ptr);
}

static __device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_qwen_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* orow = out + (size_t)row * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        orow[i] = __float2bfloat16(v);
    }
}

__global__ void k_qwen_add4_res_rmsnorm(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ p0,
    const __nv_bfloat16* __restrict__ p1,
    const __nv_bfloat16* __restrict__ p2,
    const __nv_bfloat16* __restrict__ p3,
    const __nv_bfloat16* __restrict__ nw,
    __nv_bfloat16* __restrict__ norm_out,
    int D, float eps
) {
    int row = blockIdx.x;
    size_t base = (size_t)row * D;
    __nv_bfloat16* xr = x + base;
    const __nv_bfloat16* r0 = p0 + base;
    const __nv_bfloat16* r1 = p1 + base;
    const __nv_bfloat16* r2 = p2 + base;
    const __nv_bfloat16* r3 = p3 + base;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i])
                + __bfloat162float(r0[i])
                + __bfloat162float(r1[i])
                + __bfloat162float(r2[i])
                + __bfloat162float(r3[i]);
        __nv_bfloat16 vb = __float2bfloat16(v);
        xr[i] = vb;
        float vf = __bfloat162float(vb);
        sum += vf * vf;
    }
    if (!norm_out) return;

    sum = warp_sum(sum);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    __nv_bfloat16* orow = norm_out + base;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(nw[i]);
        orow[i] = __float2bfloat16(v);
    }
}

// Fused QKV split + per-head RMSNorm (Q & K) + half-split M-RoPE -> [H, S, 128] layout!
// Grid: (S, n_q + 2*n_kv), Block: 64 threads (hd=128 -> each thread handles j and j+64)
__global__ void k_qwen_qkv_qknorm_rope(
    const __nv_bfloat16* __restrict__ qkv,  // [S, (n_q + 2*n_kv)*128]
    const __nv_bfloat16* __restrict__ qn,   // [128]
    const __nv_bfloat16* __restrict__ kn,   // [128]
    const float* __restrict__ cos_t,        // [S, 128]
    const float* __restrict__ sin_t,        // [S, 128]
    __nv_bfloat16* __restrict__ q_out,      // [n_q, S, 128]
    __nv_bfloat16* __restrict__ k_out,      // [n_kv, S, 128]
    __nv_bfloat16* __restrict__ v_out,      // [n_kv, S, 128]
    int S, int n_q, int n_kv, float eps
) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x;  // 0..63
    int total_h = n_q + 2 * n_kv;
    const __nv_bfloat16* src = qkv + ((size_t)s * total_h + h) * 128;

    if (h >= n_q + n_kv) {
        // V head: direct copy to [vh, s, 128]
        int vh = h - (n_q + n_kv);
        __nv_bfloat16* dst = v_out + ((size_t)vh * S + s) * 128;
        dst[j] = src[j];
        dst[j + 64] = src[j + 64];
        return;
    }

    bool is_q = (h < n_q);
    const __nv_bfloat16* nw = is_q ? qn : kn;
    float a = __bfloat162float(src[j]);
    float b = __bfloat162float(src[j + 64]);
    float ss = a * a + b * b;
    ss = warp_sum(ss);
    __shared__ float sm[2];
    if ((j & 31) == 0) sm[j >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1]) * (1.0f / 128.0f) + eps);

    // Match exact bf16 rounding after QK-norm before RoPE (matches qwen_fp8_4gpu.py!)
    float an = __bfloat162float(__float2bfloat16(a * inv * __bfloat162float(nw[j])));
    float bn = __bfloat162float(__float2bfloat16(b * inv * __bfloat162float(nw[j + 64])));

    const float* c_row = cos_t + (size_t)s * 128;
    const float* s_row = sin_t + (size_t)s * 128;
    float r0 = an * c_row[j] - bn * s_row[j];
    float r1 = bn * c_row[j + 64] + an * s_row[j + 64];

    __nv_bfloat16* dst = is_q
        ? (q_out + ((size_t)h * S + s) * 128)
        : (k_out + ((size_t)(h - n_q) * S + s) * 128);
    dst[j] = __float2bfloat16(r0);
    dst[j + 64] = __float2bfloat16(r1);
}

__global__ void k_qwen_swiglu(
    const __nv_bfloat16* __restrict__ gu,  // [S, 2*I]
    __nv_bfloat16* __restrict__ out,       // [S, I]
    int I
) {
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= I) return;
    const __nv_bfloat16* r = gu + (size_t)row * (2 * I);
    float g = __bfloat162float(r[col]);
    float u = __bfloat162float(r[col + I]);
    float sg = g / (1.0f + __expf(-g));
    out[(size_t)row * I + col] = __float2bfloat16(sg * u);
}

struct QwenArState {
    int tp;
    int devs[4];
    cudaEvent_t ev_ready[4];
    cudaEvent_t ev_copied[4];
};

extern "C" {

int qwen_ar_create(int tp, const int* devs, void** out_state) {
    if (tp != 4) return -1;
    auto* st = new QwenArState();
    st->tp = tp;
    for (int t = 0; t < tp; ++t) {
        st->devs[t] = devs[t];
        cudaSetDevice(devs[t]);
        cudaEventCreateWithFlags(&st->ev_ready[t], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&st->ev_copied[t], cudaEventDisableTiming);
        for (int p = 0; p < tp; ++p) {
            if (p != t) {
                cudaError_t e = cudaDeviceEnablePeerAccess(devs[p], 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
    }
    *out_state = st;
    return 0;
}

int qwen_ar_destroy(void* state_ptr) {
    auto* st = reinterpret_cast<QwenArState*>(state_ptr);
    if (!st) return 0;
    for (int t = 0; t < st->tp; ++t) {
        cudaSetDevice(st->devs[t]);
        cudaEventDestroy(st->ev_ready[t]);
        cudaEventDestroy(st->ev_copied[t]);
    }
    delete st;
    return 0;
}

int qwen_rmsnorm_batch(
    int n, const int* devs,
    void** x_ptrs, void** w_ptrs, void** out_ptrs,
    int S, int D, float eps, void** streams
) {
    for (int i = 0; i < n; ++i) {
        cudaSetDevice(devs[i]);
        k_qwen_rmsnorm<<<S, 256, 0, (cudaStream_t)streams[i]>>>(
            (const __nv_bfloat16*)x_ptrs[i], (const __nv_bfloat16*)w_ptrs[i],
            (__nv_bfloat16*)out_ptrs[i], D, eps);
    }
    return 0;
}

int qwen_qkv_qknorm_rope_batch(
    int n, const int* devs,
    void** qkv_ptrs, void** qn_ptrs, void** kn_ptrs,
    void** cos_ptrs, void** sin_ptrs,
    void** q_ptrs, void** k_ptrs, void** v_ptrs,
    int S, int n_q, int n_kv, float eps, void** streams
) {
    dim3 grid(S, n_q + 2 * n_kv);
    for (int i = 0; i < n; ++i) {
        cudaSetDevice(devs[i]);
        k_qwen_qkv_qknorm_rope<<<grid, 64, 0, (cudaStream_t)streams[i]>>>(
            (const __nv_bfloat16*)qkv_ptrs[i],
            (const __nv_bfloat16*)qn_ptrs[i], (const __nv_bfloat16*)kn_ptrs[i],
            (const float*)cos_ptrs[i], (const float*)sin_ptrs[i],
            (__nv_bfloat16*)q_ptrs[i], (__nv_bfloat16*)k_ptrs[i], (__nv_bfloat16*)v_ptrs[i],
            S, n_q, n_kv, eps);
    }
    return 0;
}

int qwen_swiglu_batch(
    int n, const int* devs,
    void** gu_ptrs, void** out_ptrs,
    int S, int I, void** streams
) {
    dim3 grid(S, (I + 255) / 256);
    for (int i = 0; i < n; ++i) {
        cudaSetDevice(devs[i]);
        k_qwen_swiglu<<<grid, 256, 0, (cudaStream_t)streams[i]>>>(
            (const __nv_bfloat16*)gu_ptrs[i], (__nv_bfloat16*)out_ptrs[i], I);
    }
    return 0;
}

int qwen_nvfp4_linear_batch(
    void* eng_handle, int n, const int* devs,
    void** x_ptrs, void** xq_ptrs, void** xsf_ptrs, void** amax_ptrs, void** sglob_ptrs,
    void** wq_ptrs, void** wsf_ptrs, void** wglob_ptrs,
    void** out_ptrs, int M, int N, int K, int Mp, int do_rht, void** streams
) {
    for (int i = 0; i < n; ++i) {
        int rc = realita_quantize_rht16(
            devs[i], x_ptrs[i], xq_ptrs[i], xsf_ptrs[i], amax_ptrs[i], sglob_ptrs[i],
            M, K, Mp, do_rht, streams[i]);
        if (rc) return rc;
        rc = realita_gemm(
            eng_handle, devs[i],
            xq_ptrs[i], xsf_ptrs[i], sglob_ptrs[i],
            wq_ptrs[i], wsf_ptrs[i], wglob_ptrs[i],
            out_ptrs[i], Mp, N, K, 0, 0, 0, streams[i]);
        if (rc) return rc;
    }
    return 0;
}

int qwen_p2p_allreduce_res_rmsnorm_batch(
    void* state_ptr,
    void** x_ptrs,
    void** partial_ptrs,
    void** peer0_ptrs, void** peer1_ptrs, void** peer2_ptrs,
    void** nw_ptrs, void** norm_out_ptrs,
    int S, int D, float eps, void** streams
) {
    auto* st = reinterpret_cast<QwenArState*>(state_ptr);
    const size_t nbytes = (size_t)S * (size_t)D * 2ULL;

    // 1. Mark each GPU's partial GEMM output ready
    for (int t = 0; t < 4; ++t) {
        cudaSetDevice(st->devs[t]);
        cudaEventRecord(st->ev_ready[t], (cudaStream_t)streams[t]);
    }
    // 2. Peer-copy all 3 peers' partials into local recv buffers
    for (int t = 0; t < 4; ++t) {
        cudaSetDevice(st->devs[t]);
        cudaStream_t s = (cudaStream_t)streams[t];
        void* pbufs[3] = {peer0_ptrs[t], peer1_ptrs[t], peer2_ptrs[t]};
        for (int pi = 0; pi < 3; ++pi) {
            int p = (t + 1 + pi) & 3;
            cudaStreamWaitEvent(s, st->ev_ready[p], 0);
            cudaError_t e = cudaMemcpyPeerAsync(pbufs[pi], st->devs[t], partial_ptrs[p], st->devs[p], nbytes, s);
            if (e != cudaSuccess) return (int)e;
        }
        cudaEventRecord(st->ev_copied[t], s);
    }
    // 3. Fused local sum + residual + optional next RMSNorm!
    for (int t = 0; t < 4; ++t) {
        cudaSetDevice(st->devs[t]);
        cudaStream_t s = (cudaStream_t)streams[t];
        k_qwen_add4_res_rmsnorm<<<S, 256, 0, s>>>(
            (__nv_bfloat16*)x_ptrs[t],
            (const __nv_bfloat16*)partial_ptrs[t],
            (const __nv_bfloat16*)peer0_ptrs[t],
            (const __nv_bfloat16*)peer1_ptrs[t],
            (const __nv_bfloat16*)peer2_ptrs[t],
            nw_ptrs ? (const __nv_bfloat16*)nw_ptrs[t] : nullptr,
            norm_out_ptrs ? (__nv_bfloat16*)norm_out_ptrs[t] : nullptr,
            D, eps);
    }
    // 4. Ensure all peers finished reading our partial_ptrs[t] before next GEMM overwrites it
    for (int t = 0; t < 4; ++t) {
        cudaSetDevice(st->devs[t]);
        cudaStream_t s = (cudaStream_t)streams[t];
        for (int pi = 0; pi < 3; ++pi) {
            int p = (t + 1 + pi) & 3;
            cudaStreamWaitEvent(s, st->ev_copied[p], 0);
        }
    }
    return 0;
}

}  // extern "C"
