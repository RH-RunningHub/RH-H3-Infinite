// Fused SM120 CUDA Block Operators for SenseNova-Realita Causal Transformer:
//   1) realita_rmsnorm_adaln         : RMSNorm(5376) + AdaLN(scale, shift)
//   2) realita_residual_rmsnorm_adaln: x += gate * proj_f32 -> fused next RMSNorm + AdaLN
//   3) realita_residual_only         : x += gate * proj_f32
//   4) realita_qkv_qknorm_rope_nhd   : Split QKV + QK-RMSNorm(128) + 96-dim RoPE -> NHD [1,M,H,128] (+ optional pre-RoPE K)
//   5) realita_rope_k_nhd            : 96-dim RoPE on cached pre-RoPE K [1,S,H,128] (run once per chunk!)
//   6) realita_swiglu                : val * silu(gate) on [M, 2*D] -> [M, D]

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#define CHECK_CUDA(expr) do { \
    cudaError_t e = (expr); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "[realita_fused] CUDA err %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); \
        return (int)e; \
    } \
} while (0)

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    v = warp_reduce_sum(v);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (lane < 8) ? smem[lane] : 0.0f;
    if (wid == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. Fused RMSNorm + AdaLN Modulation (D must be divisible by 8; 5376 = 672*8)
// ---------------------------------------------------------------------------
__global__ void realita_rmsnorm_adaln_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, D]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    const __nv_bfloat16* __restrict__ shift_tbl,  // [N_tbl, D]
    const __nv_bfloat16* __restrict__ scale_tbl,  // [N_tbl, D]
    const int32_t* __restrict__ adaln_idx,        // [M]
    __nv_bfloat16* __restrict__ out,              // [M, D]
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec = D >> 3;
    const int idx = adaln_idx[row];

    const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    float sum_sq = 0.0f;
    for (int i = tid; i < n_vec; i += 256) {
        uint4 v = x_row[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    float total_sq = block_reduce_sum_256(sum_sq);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);

    const uint4* nw_vec = reinterpret_cast<const uint4*>(norm_w);
    const uint4* sh_vec = reinterpret_cast<const uint4*>(shift_tbl + (size_t)idx * D);
    const uint4* sc_vec = reinterpret_cast<const uint4*>(scale_tbl + (size_t)idx * D);
    uint4* out_row = reinterpret_cast<uint4*>(out + (size_t)row * D);

    for (int i = tid; i < n_vec; i += 256) {
        uint4 xv = x_row[i];
        uint4 wv = nw_vec[i];
        uint4 shv = sh_vec[i];
        uint4 scv = sc_vec[i];
        uint4 ov;
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
        const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            float2 shf = __bfloat1622float2(shp[j]);
            float2 scf = __bfloat1622float2(scp[j]);
            float y0 = (xf.x * inv_rms * wf.x) * (1.0f + scf.x) + shf.x;
            float y1 = (xf.y * inv_rms * wf.y) * (1.0f + scf.y) + shf.y;
            op[j] = __floats2bfloat162_rn(y0, y1);
        }
        out_row[i] = ov;
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Residual Update (from FP32 proj) + Next RMSNorm + Next AdaLN
// ---------------------------------------------------------------------------
__global__ void realita_residual_rmsnorm_adaln_kernel(
    __nv_bfloat16* __restrict__ x,                // [M, D] in-place updated
    const float* __restrict__ proj_f32,           // [M, D] fp32
    const __nv_bfloat16* __restrict__ gate_tbl,   // [N_tbl, D]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    const __nv_bfloat16* __restrict__ shift_tbl,  // [N_tbl, D]
    const __nv_bfloat16* __restrict__ scale_tbl,  // [N_tbl, D]
    const int32_t* __restrict__ adaln_idx,        // [M]
    __nv_bfloat16* __restrict__ norm_out,         // [M, D]
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec = D >> 3;
    const int idx = adaln_idx[row];

    uint4* x_row = reinterpret_cast<uint4*>(x + (size_t)row * D);
    const float4* p_row = reinterpret_cast<const float4*>(proj_f32 + (size_t)row * D);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gate_tbl + (size_t)idx * D);

    float sum_sq = 0.0f;
    for (int i = tid; i < n_vec; i += 256) {
        uint4 xv = x_row[i];
        uint4 gv = g_vec[i];
        float4 pf0 = p_row[i * 2];
        float4 pf1 = p_row[i * 2 + 1];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        uint4 new_xv;
        __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&new_xv);

        float2 xf0 = __bfloat1622float2(xp[0]); float2 gf0 = __bfloat1622float2(gp[0]);
        float2 xf1 = __bfloat1622float2(xp[1]); float2 gf1 = __bfloat1622float2(gp[1]);
        float2 xf2 = __bfloat1622float2(xp[2]); float2 gf2 = __bfloat1622float2(gp[2]);
        float2 xf3 = __bfloat1622float2(xp[3]); float2 gf3 = __bfloat1622float2(gp[3]);

        np[0] = __floats2bfloat162_rn(xf0.x + gf0.x * pf0.x, xf0.y + gf0.y * pf0.y);
        np[1] = __floats2bfloat162_rn(xf1.x + gf1.x * pf0.z, xf1.y + gf1.y * pf0.w);
        np[2] = __floats2bfloat162_rn(xf2.x + gf2.x * pf1.x, xf2.y + gf2.y * pf1.y);
        np[3] = __floats2bfloat162_rn(xf3.x + gf3.x * pf1.z, xf3.y + gf3.y * pf1.w);
        x_row[i] = new_xv;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 nf = __bfloat1622float2(np[j]);
            sum_sq += nf.x * nf.x + nf.y * nf.y;
        }
    }
    float total_sq = block_reduce_sum_256(sum_sq);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);

    const uint4* nw_vec = reinterpret_cast<const uint4*>(norm_w);
    const uint4* sh_vec = reinterpret_cast<const uint4*>(shift_tbl + (size_t)idx * D);
    const uint4* sc_vec = reinterpret_cast<const uint4*>(scale_tbl + (size_t)idx * D);
    uint4* out_row = reinterpret_cast<uint4*>(norm_out + (size_t)row * D);

    for (int i = tid; i < n_vec; i += 256) {
        uint4 xv = x_row[i];
        uint4 wv = nw_vec[i];
        uint4 shv = sh_vec[i];
        uint4 scv = sc_vec[i];
        uint4 ov;
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* shp = reinterpret_cast<const __nv_bfloat162*>(&shv);
        const __nv_bfloat162* scp = reinterpret_cast<const __nv_bfloat162*>(&scv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            float2 shf = __bfloat1622float2(shp[j]);
            float2 scf = __bfloat1622float2(scp[j]);
            float y0 = (xf.x * inv_rms * wf.x) * (1.0f + scf.x) + shf.x;
            float y1 = (xf.y * inv_rms * wf.y) * (1.0f + scf.y) + shf.y;
            op[j] = __floats2bfloat162_rn(y0, y1);
        }
        out_row[i] = ov;
    }
}

// ---------------------------------------------------------------------------
// 3. Residual Update Only (final layer 49)
// ---------------------------------------------------------------------------
__global__ void realita_residual_only_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ proj_f32,
    const __nv_bfloat16* __restrict__ gate_tbl,
    const int32_t* __restrict__ adaln_idx,
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec = D >> 3;
    const int idx = adaln_idx[row];

    uint4* x_row = reinterpret_cast<uint4*>(x + (size_t)row * D);
    const float4* p_row = reinterpret_cast<const float4*>(proj_f32 + (size_t)row * D);
    const uint4* g_vec = reinterpret_cast<const uint4*>(gate_tbl + (size_t)idx * D);

    for (int i = tid; i < n_vec; i += 256) {
        uint4 xv = x_row[i];
        uint4 gv = g_vec[i];
        float4 pf0 = p_row[i * 2];
        float4 pf1 = p_row[i * 2 + 1];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        uint4 new_xv;
        __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&new_xv);
        float2 xf0 = __bfloat1622float2(xp[0]); float2 gf0 = __bfloat1622float2(gp[0]);
        float2 xf1 = __bfloat1622float2(xp[1]); float2 gf1 = __bfloat1622float2(gp[1]);
        float2 xf2 = __bfloat1622float2(xp[2]); float2 gf2 = __bfloat1622float2(gp[2]);
        float2 xf3 = __bfloat1622float2(xp[3]); float2 gf3 = __bfloat1622float2(gp[3]);
        np[0] = __floats2bfloat162_rn(xf0.x + gf0.x * pf0.x, xf0.y + gf0.y * pf0.y);
        np[1] = __floats2bfloat162_rn(xf1.x + gf1.x * pf0.z, xf1.y + gf1.y * pf0.w);
        np[2] = __floats2bfloat162_rn(xf2.x + gf2.x * pf1.x, xf2.y + gf2.y * pf1.y);
        np[3] = __floats2bfloat162_rn(xf3.x + gf3.x * pf1.z, xf3.y + gf3.y * pf1.w);
        x_row[i] = new_xv;
    }
}

// ---------------------------------------------------------------------------
// 4. Fused QKV Split + Per-Head QK-RMSNorm(128) + 96-dim RoPE -> NHD [1,M,H,128]
//    Grid: (M, H), Block: (128). Optionally also writes pre-RoPE K for KVCache!
// ---------------------------------------------------------------------------
__global__ void realita_qkv_qknorm_rope_nhd_kernel(
    const __nv_bfloat16* __restrict__ qkv,         // [M, 3 * H * 128]
    const __nv_bfloat16* __restrict__ nq_w,        // [128]
    const __nv_bfloat16* __restrict__ nk_w,        // [128]
    const float* __restrict__ cos_q,               // [M, 96] fp32
    const float* __restrict__ sin_q,               // [M, 96] fp32
    __nv_bfloat16* __restrict__ q_rot_out,         // [1, M, H, 128]
    __nv_bfloat16* __restrict__ k_rot_out,         // [1, M, H, 128]
    __nv_bfloat16* __restrict__ k_pre_out,         // [1, M, H, 128] or nullptr
    __nv_bfloat16* __restrict__ v_out,             // [1, M, H, 128]
    int H,
    float eps
) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int c = threadIdx.x;  // 0..127
    const int inner = H * 128;
    const size_t row_base = (size_t)tok * (size_t)(3 * inner);
    const size_t h_off = (size_t)h * 128 + c;
    const size_t dst_off = ((size_t)tok * H + h) * 128 + c;

    __shared__ float smem[128];
    __shared__ float wsum[4];

    // Load Q, K, V
    float qv = __bfloat162float(qkv[row_base + h_off]);
    float kv = __bfloat162float(qkv[row_base + inner + h_off]);
    v_out[dst_off] = qkv[row_base + 2 * inner + h_off];

    int wid = c >> 5;
    int lane = c & 31;

    // --- Q RMSNorm(128) ---
    float qsq = warp_reduce_sum(qv * qv);
    if (lane == 0) wsum[wid] = qsq;
    __syncthreads();
    float q_tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    float q_inv = rsqrtf(q_tot * (1.0f / 128.0f) + eps);
    float qn = __bfloat162float(__float2bfloat16_rn(qv * q_inv * __bfloat162float(nq_w[c])));
    smem[c] = qn;
    __syncthreads();

    float q_out_f = qn;
    if (c < 96) {
        float partner = (c < 48) ? -smem[c + 48] : smem[c - 48];
        float cs = cos_q[(size_t)tok * 96 + c];
        float sn = sin_q[(size_t)tok * 96 + c];
        q_out_f = qn * cs + partner * sn;
    }
    q_rot_out[dst_off] = __float2bfloat16_rn(q_out_f);

    // --- K RMSNorm(128) ---
    float ksq = warp_reduce_sum(kv * kv);
    if (lane == 0) wsum[wid] = ksq;
    __syncthreads();
    float k_tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    float k_inv = rsqrtf(k_tot * (1.0f / 128.0f) + eps);
    __nv_bfloat16 kn_bf = __float2bfloat16_rn(kv * k_inv * __bfloat162float(nk_w[c]));
    if (k_pre_out != nullptr) {
        k_pre_out[dst_off] = kn_bf;
    }
    float kn = __bfloat162float(kn_bf);
    smem[c] = kn;
    __syncthreads();

    float k_out_f = kn;
    if (c < 96) {
        float partner = (c < 48) ? -smem[c + 48] : smem[c - 48];
        float cs = cos_q[(size_t)tok * 96 + c];
        float sn = sin_q[(size_t)tok * 96 + c];
        k_out_f = kn * cs + partner * sn;
    }
    k_rot_out[dst_off] = __float2bfloat16_rn(k_out_f);
}

// ---------------------------------------------------------------------------
// 5. Fused K-only 96-dim RoPE on cached pre-RoPE K [1, S, H, 128]
//    Grid: (S, H), Block: (128).
// ---------------------------------------------------------------------------
__global__ void realita_rope_k_nhd_kernel(
    const __nv_bfloat16* __restrict__ k_pre,  // [1, S, H, 128]
    const float* __restrict__ cos_k,          // [S, 96] fp32
    const float* __restrict__ sin_k,          // [S, 96] fp32
    __nv_bfloat16* __restrict__ k_rot_out,    // [1, S, H, 128]
    int H
) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int c = threadIdx.x;
    const size_t off = ((size_t)tok * H + h) * 128 + c;

    __shared__ float smem[128];
    float kv = __bfloat162float(k_pre[off]);
    smem[c] = kv;
    __syncthreads();

    float out_f = kv;
    if (c < 96) {
        float partner = (c < 48) ? -smem[c + 48] : smem[c - 48];
        float cs = cos_k[(size_t)tok * 96 + c];
        float sn = sin_k[(size_t)tok * 96 + c];
        out_f = kv * cs + partner * sn;
    }
    k_rot_out[off] = __float2bfloat16_rn(out_f);
}

// ---------------------------------------------------------------------------
// 6. Fused SwiGLU: up [M, 2*D] -> act [M, D] = val * silu(gate)
//    D divisible by 8 (3584 for TP4, 14336 for TP1)
// ---------------------------------------------------------------------------
__global__ void realita_swiglu_kernel(
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ act,
    int M,
    int D
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec = D >> 3;
    const uint4* val_row = reinterpret_cast<const uint4*>(up + (size_t)row * (size_t)(2 * D));
    const uint4* gate_row = reinterpret_cast<const uint4*>(up + (size_t)row * (size_t)(2 * D) + D);
    uint4* out_row = reinterpret_cast<uint4*>(act + (size_t)row * D);

    for (int i = tid; i < n_vec; i += 256) {
        uint4 vv = val_row[i];
        uint4 gv = gate_row[i];
        uint4 ov;
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vf = __bfloat1622float2(vp[j]);
            float2 gf = __bfloat1622float2(gp[j]);
            float s0 = gf.x / (1.0f + expf(-gf.x));
            float s1 = gf.y / (1.0f + expf(-gf.y));
            op[j] = __floats2bfloat162_rn(vf.x * s0, vf.y * s1);
        }
        out_row[i] = ov;
    }
}


__global__ void realita_rope_k_layers_nhd_kernel(
    const __nv_bfloat16* __restrict__ k_pre,  // [num_layers, max_kv, H, 128]
    const float* __restrict__ cos_k,          // [S, 96] fp32
    const float* __restrict__ sin_k,          // [S, 96] fp32
    __nv_bfloat16* __restrict__ k_rot_out,    // [num_layers, max_kv, H, 128]
    int max_kv,
    int H
) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int layer = blockIdx.z;
    const int c = threadIdx.x;
    const size_t off = ((((size_t)layer * max_kv + tok) * H + h) * 128) + c;

    __shared__ float smem[128];
    float kv = __bfloat162float(k_pre[off]);
    smem[c] = kv;
    __syncthreads();

    float out_f = kv;
    if (c < 96) {
        float partner = (c < 48) ? -smem[c + 48] : smem[c - 48];
        float cs = cos_k[(size_t)tok * 96 + c];
        float sn = sin_k[(size_t)tok * 96 + c];
        out_f = kv * cs + partner * sn;
    }
    k_rot_out[off] = __float2bfloat16_rn(out_f);
}

extern "C" {

int realita_rmsnorm_adaln(
    int dev, const void* x, const void* norm_w,
    const void* shift_tbl, const void* scale_tbl, const void* adaln_idx,
    void* out, int M, int D, float eps, void* stream_ptr
) {
    if (M <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    realita_rmsnorm_adaln_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<const __nv_bfloat16*>(shift_tbl),
        reinterpret_cast<const __nv_bfloat16*>(scale_tbl),
        reinterpret_cast<const int32_t*>(adaln_idx),
        reinterpret_cast<__nv_bfloat16*>(out),
        D, eps
    );
    return 0;
}

int realita_residual_rmsnorm_adaln(
    int dev, void* x, const void* proj_f32, const void* gate_tbl,
    const void* norm_w, const void* shift_tbl, const void* scale_tbl, const void* adaln_idx,
    void* norm_out, int M, int D, float eps, void* stream_ptr
) {
    if (M <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    realita_residual_rmsnorm_adaln_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<__nv_bfloat16*>(x),
        reinterpret_cast<const float*>(proj_f32),
        reinterpret_cast<const __nv_bfloat16*>(gate_tbl),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<const __nv_bfloat16*>(shift_tbl),
        reinterpret_cast<const __nv_bfloat16*>(scale_tbl),
        reinterpret_cast<const int32_t*>(adaln_idx),
        reinterpret_cast<__nv_bfloat16*>(norm_out),
        D, eps
    );
    return 0;
}

int realita_residual_only(
    int dev, void* x, const void* proj_f32, const void* gate_tbl,
    const void* adaln_idx, int M, int D, void* stream_ptr
) {
    if (M <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    realita_residual_only_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<__nv_bfloat16*>(x),
        reinterpret_cast<const float*>(proj_f32),
        reinterpret_cast<const __nv_bfloat16*>(gate_tbl),
        reinterpret_cast<const int32_t*>(adaln_idx),
        D
    );
    return 0;
}

int realita_qkv_qknorm_rope_nhd(
    int dev, const void* qkv, const void* nq_w, const void* nk_w,
    const void* cos_q, const void* sin_q,
    void* q_rot_out, void* k_rot_out, void* k_pre_out, void* v_out,
    int M, int H, float eps, void* stream_ptr
) {
    if (M <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    dim3 grid(M, H);
    realita_qkv_qknorm_rope_nhd_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<const __nv_bfloat16*>(nq_w),
        reinterpret_cast<const __nv_bfloat16*>(nk_w),
        reinterpret_cast<const float*>(cos_q),
        reinterpret_cast<const float*>(sin_q),
        reinterpret_cast<__nv_bfloat16*>(q_rot_out),
        reinterpret_cast<__nv_bfloat16*>(k_rot_out),
        reinterpret_cast<__nv_bfloat16*>(k_pre_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        H, eps
    );
    return 0;
}

int realita_rope_k_nhd(
    int dev, const void* k_pre, const void* cos_k, const void* sin_k,
    void* k_rot_out, int S, int H, void* stream_ptr
) {
    if (S <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    dim3 grid(S, H);
    realita_rope_k_nhd_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_pre),
        reinterpret_cast<const float*>(cos_k),
        reinterpret_cast<const float*>(sin_k),
        reinterpret_cast<__nv_bfloat16*>(k_rot_out),
        H
    );
    return 0;
}

int realita_swiglu(
    int dev, const void* up, void* act, int M, int D, void* stream_ptr
) {
    if (M <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    realita_swiglu_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(act),
        M, D
    );
    return 0;
}


int realita_rope_k_layers_nhd(
    int dev, const void* k_pre, const void* cos_k, const void* sin_k,
    void* k_rot_out, int num_layers, int max_kv, int S, int H, void* stream_ptr
) {
    if (S <= 0 || num_layers <= 0) return 0;
    CHECK_CUDA(cudaSetDevice(dev));
    dim3 grid(S, H, num_layers);
    realita_rope_k_layers_nhd_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_pre),
        reinterpret_cast<const float*>(cos_k),
        reinterpret_cast<const float*>(sin_k),
        reinterpret_cast<__nv_bfloat16*>(k_rot_out),
        max_kv, H
    );
    return 0;
}


int realita_stage_d2d_3(
    int dev,
    void* dst0, const void* src0, size_t n0,
    void* dst1, const void* src1, size_t n1,
    void* dst2, const void* src2, size_t n2,
    void* stream_ptr
) {
    CHECK_CUDA(cudaSetDevice(dev));
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n0 > 0) CHECK_CUDA(cudaMemcpyAsync(dst0, src0, n0, cudaMemcpyDeviceToDevice, st));
    if (n1 > 0) CHECK_CUDA(cudaMemcpyAsync(dst1, src1, n1, cudaMemcpyDeviceToDevice, st));
    if (n2 > 0) CHECK_CUDA(cudaMemcpyAsync(dst2, src2, n2, cudaMemcpyDeviceToDevice, st));
    return 0;
}

int realita_qkv_qknorm_rope_batch(
    int n_devs, const int* devs,
    void* const* qkv_in, void* const* norm_q, void* const* norm_k,
    void* const* cos_q, void* const* sin_q,
    void* const* q_out, void* const* k_rot_out, void* const* k_pre_out, void* const* v_out,
    const int* M_arr, int H, float eps, void* const* streams
) {
    for (int i = 0; i < n_devs; ++i) {
        int M = M_arr[i];
        if (M <= 0) continue;
        CHECK_CUDA(cudaSetDevice(devs[i]));
        dim3 grid(M, H);
        realita_qkv_qknorm_rope_nhd_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(streams[i])>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv_in[i]),
            reinterpret_cast<const __nv_bfloat16*>(norm_q[i]),
            reinterpret_cast<const __nv_bfloat16*>(norm_k[i]),
            reinterpret_cast<const float*>(cos_q[i]),
            reinterpret_cast<const float*>(sin_q[i]),
            reinterpret_cast<__nv_bfloat16*>(q_out[i]),
            reinterpret_cast<__nv_bfloat16*>(k_rot_out[i]),
            reinterpret_cast<__nv_bfloat16*>(k_pre_out[i]),
            reinterpret_cast<__nv_bfloat16*>(v_out[i]),
            H, eps
        );
    }
    return 0;
}

int realita_residual_rmsnorm_adaln_batch(
    int n_devs, const int* devs,
    void* const* x_inout, void* const* proj_f32, void* const* gate_table,
    void* const* norm_w, void* const* shift_table, void* const* scale_table,
    void* const* idx_table, void* const* out_norm,
    const int* M_arr, int D, float eps, void* const* streams
) {
    for (int i = 0; i < n_devs; ++i) {
        int M = M_arr[i];
        if (M <= 0) continue;
        CHECK_CUDA(cudaSetDevice(devs[i]));
        realita_residual_rmsnorm_adaln_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(streams[i])>>>(
            reinterpret_cast<__nv_bfloat16*>(x_inout[i]),
            reinterpret_cast<const float*>(proj_f32[i]),
            reinterpret_cast<const __nv_bfloat16*>(gate_table[i]),
            reinterpret_cast<const __nv_bfloat16*>(norm_w[i]),
            reinterpret_cast<const __nv_bfloat16*>(shift_table[i]),
            reinterpret_cast<const __nv_bfloat16*>(scale_table[i]),
            reinterpret_cast<const int32_t*>(idx_table[i]),
            reinterpret_cast<__nv_bfloat16*>(out_norm[i]),
            D, eps
        );
    }
    return 0;
}

int realita_swiglu_batch(
    int n_devs, const int* devs,
    void* const* up_arr, void* const* act_arr,
    const int* M_arr, int D, void* const* streams
) {
    for (int i = 0; i < n_devs; ++i) {
        int M = M_arr[i];
        if (M <= 0) continue;
        CHECK_CUDA(cudaSetDevice(devs[i]));
        realita_swiglu_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(streams[i])>>>(
            reinterpret_cast<const __nv_bfloat16*>(up_arr[i]),
            reinterpret_cast<__nv_bfloat16*>(act_arr[i]),
            M, D
        );
    }
    return 0;
}


int realita_rmsnorm_adaln_batch(
    int n_devs, const int* devs,
    void* const* x_arr, void* const* norm_w, void* const* sh_tbl, void* const* sc_tbl,
    void* const* idx_arr, void* const* out_arr,
    const int* M_arr, int D, float eps, void* const* streams
) {
    for (int i = 0; i < n_devs; ++i) {
        int M = M_arr[i];
        if (M <= 0) continue;
        CHECK_CUDA(cudaSetDevice(devs[i]));
        realita_rmsnorm_adaln_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(streams[i])>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_arr[i]),
            reinterpret_cast<const __nv_bfloat16*>(norm_w[i]),
            reinterpret_cast<const __nv_bfloat16*>(sh_tbl[i]),
            reinterpret_cast<const __nv_bfloat16*>(sc_tbl[i]),
            reinterpret_cast<const int32_t*>(idx_arr[i]),
            reinterpret_cast<__nv_bfloat16*>(out_arr[i]),
            D, eps
        );
    }
    return 0;
}

int realita_residual_only_batch(
    int n_devs, const int* devs,
    void* const* x_arr, void* const* proj_arr, void* const* gate_arr,
    void* const* idx_arr, const int* M_arr, int D, void* const* streams
) {
    for (int i = 0; i < n_devs; ++i) {
        int M = M_arr[i];
        if (M <= 0) continue;
        CHECK_CUDA(cudaSetDevice(devs[i]));
        realita_residual_only_kernel<<<M, 256, 0, reinterpret_cast<cudaStream_t>(streams[i])>>>(
            reinterpret_cast<__nv_bfloat16*>(x_arr[i]),
            reinterpret_cast<const float*>(proj_arr[i]),
            reinterpret_cast<const __nv_bfloat16*>(gate_arr[i]),
            reinterpret_cast<const int32_t*>(idx_arr[i]),
            D
        );
    }
    return 0;
}

}  // extern "C"
