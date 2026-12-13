#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unordered_map>

#define CHECK_CUDA(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); return (int)e; } } while (0)
#define CHECK_LT(expr) do { cublasStatus_t s = (expr); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLASLt err %d at %s:%d\n", (int)s, __FILE__, __LINE__); return 1000 + (int)s; } } while (0)

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }
static inline int pad128(int m) { return ((m + 127) / 128) * 128; }

// 1. High-bandwidth uint4 grid-stride BF16 abs-max kernel (256 blocks -> 256 atomics total)
__global__ void nvfp4_amax_bf16_kernel(const __nv_bfloat16* __restrict__ x, float* __restrict__ out_amax, size_t n_elems) {
    size_t n_vec = n_elems >> 3;
    const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x);
    float local_max = 0.0f;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_vec; i += stride) {
        uint4 v = xv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    if (tid == 0) {
        for (size_t i = n_vec << 3; i < n_elems; ++i) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
        }
        if (lane == 0) {
            atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(m));
        }
    }
}

// 2. Coalesced 128B-per-warp register-fused H_16 RHT + native sm_120 FP4 E2M1x2 + SWIZZLE_32_4_4 store
template <bool DO_RHT>
__global__ void nvfp4_quantize_rht16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ amax_ptr,
    float* __restrict__ s_glob_out,
    uint8_t* __restrict__ q_u8,
    uint8_t* __restrict__ sf_u8,
    int M, int K, int Mp, int Kp
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + warp_id;
    int k_tile = (int)blockIdx.y;

    float raw_amax = fmaxf(*amax_ptr, 1e-12f);
    float mult = DO_RHT ? 3.0f : 1.0f;
    float s_glob = raw_amax * (mult / (6.0f * 448.0f));
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *s_glob_out = s_glob;
    }
    if (row >= Mp) return;

    float v0 = 0.0f, v1 = 0.0f;
    if (row < M) {
        const __nv_bfloat162* row_p = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)row * K);
        __nv_bfloat162 v2 = row_p[(size_t)k_tile * 32 + lane];
        float2 f = __bfloat1622float2(v2);
        v0 = f.x;
        v1 = f.y;
    }

    int sub_lane = lane & 7;
    if constexpr (DO_RHT) {
        float s0 = ((0x93 >> sub_lane) & 1) ? 1.0f : -1.0f;
        float s1 = ((0x66 >> sub_lane) & 1) ? 1.0f : -1.0f;
        v0 *= s0;
        v1 *= s1;
        float a0 = v0 + v1;
        float a1 = v0 - v1;
        v0 = a0;
        v1 = a1;
        float p0 = __shfl_xor_sync(0xffffffff, v0, 1);
        float p1 = __shfl_xor_sync(0xffffffff, v1, 1);
        if (sub_lane & 1) { v0 = p0 - v0; v1 = p1 - v1; } else { v0 += p0; v1 += p1; }
        p0 = __shfl_xor_sync(0xffffffff, v0, 2);
        p1 = __shfl_xor_sync(0xffffffff, v1, 2);
        if (sub_lane & 2) { v0 = p0 - v0; v1 = p1 - v1; } else { v0 += p0; v1 += p1; }
        p0 = __shfl_xor_sync(0xffffffff, v0, 4);
        p1 = __shfl_xor_sync(0xffffffff, v1, 4);
        if (sub_lane & 4) { v0 = p0 - v0; v1 = p1 - v1; } else { v0 += p0; v1 += p1; }
        v0 *= 0.25f;
        v1 *= 0.25f;
    }

    float bm = fmaxf(fabsf(v0), fabsf(v1));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));

    float inv_glob_6 = 1.0f / (6.0f * s_glob + 1e-30f);
    float sb_f = fminf(bm * inv_glob_6, 448.0f);
    __nv_fp8_e4m3 sb_fp8(sb_f);
    float sb_deq = static_cast<float>(sb_fp8);
    float inv_eff = 1.0f / fmaxf(sb_deq * s_glob, 1e-30f);

    __nv_fp4x2_storage_t qbyte = __nv_cvt_float2_to_fp4x2(make_float2(v0 * inv_eff, v1 * inv_eff), __NV_E2M1, cudaRoundNearest);
    q_u8[(size_t)row * (K >> 1) + (size_t)k_tile * 32 + lane] = static_cast<uint8_t>(qbyte);

    uint32_t b0 = static_cast<uint32_t>(sb_fp8.__x);
    uint32_t b1 = __shfl_sync(0xffffffff, b0, 8);
    uint32_t b2 = __shfl_sync(0xffffffff, b0, 16);
    uint32_t b3 = __shfl_sync(0xffffffff, b0, 24);
    if (lane == 0) {
        uint32_t packed_sf = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        size_t m_tile = (size_t)row >> 7;
        size_t m_in = (size_t)row & 127;
        size_t sub = m_in >> 5;
        size_t row32 = m_in & 31;
        size_t sf_off = (((m_tile * (size_t)(Kp >> 2) + (size_t)k_tile) * 32 + row32) * 4 + sub) * 4;
        *reinterpret_cast<uint32_t*>(sf_u8 + sf_off) = packed_sf;
    }
}

__global__ void mul_scalars_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out) {
    out[0] = a[0] * b[0];
}

// Per-GPU cuBLASLt context + cached algo per (M, N, K, out_fp32)
struct AlgoKey {
    int M, N, K, out_fp32;
    bool operator==(const AlgoKey& o) const {
        return M == o.M && N == o.N && K == o.K && out_fp32 == o.out_fp32;
    }
};
struct AlgoHash {
    size_t operator()(const AlgoKey& k) const {
        return ((size_t)k.M * 73856093u) ^ ((size_t)k.N * 19349663u) ^ ((size_t)k.K * 83492791u) ^ (size_t)k.out_fp32;
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t layoutA, layoutB, layoutC, layoutD;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

struct GpuCtx {
    int dev;
    cublasLtHandle_t lt;
    void* workspace;
    size_t ws_bytes;
    float* d_zero;
    float* d_one;
    float* d_alpha_scratch;  // 16 slots
    std::unordered_map<AlgoKey, CachedPlan, AlgoHash> plans;
};

struct EngineHandle {
    GpuCtx gpus[8];
    int n_gpus;
};

static int init_plan(GpuCtx& g, const AlgoKey& key, CachedPlan& p) {
    CHECK_LT(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
    int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    const void* dummy_sf = g.workspace;
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf)));

    cudaDataType_t out_dt = key.out_fp32 ? CUDA_R_32F : CUDA_R_16BF;
    CHECK_LT(cublasLtMatrixLayoutCreate(&p.layoutA, CUDA_R_4F_E2M1, key.K, key.N, key.K));
    CHECK_LT(cublasLtMatrixLayoutCreate(&p.layoutB, CUDA_R_4F_E2M1, key.K, key.M, key.K));
    CHECK_LT(cublasLtMatrixLayoutCreate(&p.layoutC, out_dt, key.N, key.M, key.N));
    CHECK_LT(cublasLtMatrixLayoutCreate(&p.layoutD, out_dt, key.N, key.M, key.N));

    cublasLtMatmulPreference_t pref;
    CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g.ws_bytes, sizeof(g.ws_bytes)));

    cublasLtMatmulHeuristicResult_t res[1];
    int n_res = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        g.lt, p.desc, p.layoutA, p.layoutB, p.layoutC, p.layoutD, pref, 1, res, &n_res
    );
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || n_res == 0) {
        fprintf(stderr, "No cuBLASLt NVFP4 heuristic for M=%d N=%d K=%d fp32=%d (status=%d n=%d)\n",
                key.M, key.N, key.K, key.out_fp32, (int)hs, n_res);
        p.valid = false;
        return 2000 + (int)hs;
    }
    p.algo = res[0].algo;
    p.valid = true;
    return 0;
}

static inline int run_quant_internal(
    const void* x_bf16, void* q_u8, void* sf_u8, void* amax_f32, void* s_glob_f32,
    int M, int K, int Mp, int do_rht, cudaStream_t stream
) {
    CHECK_CUDA(cudaMemsetAsync(amax_f32, 0, sizeof(float), stream));
    nvfp4_amax_bf16_kernel<<<256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<float*>(amax_f32),
        (size_t)M * (size_t)K
    );
    int Kp = K >> 4;
    dim3 grid(Mp >> 2, Kp >> 2);
    if (do_rht) {
        nvfp4_quantize_rht16_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const float*>(amax_f32),
            reinterpret_cast<float*>(s_glob_f32),
            reinterpret_cast<uint8_t*>(q_u8),
            reinterpret_cast<uint8_t*>(sf_u8),
            M, K, Mp, Kp
        );
    } else {
        nvfp4_quantize_rht16_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const float*>(amax_f32),
            reinterpret_cast<float*>(s_glob_f32),
            reinterpret_cast<uint8_t*>(q_u8),
            reinterpret_cast<uint8_t*>(sf_u8),
            M, K, Mp, Kp
        );
    }
    return 0;
}

static inline int run_gemm_internal(
    GpuCtx& g,
    const void* x_q, const void* x_sf, const void* x_glob,
    const void* w_q, const void* w_sf, const void* w_glob,
    void* out_ptr,
    int M, int N, int K,
    int out_fp32, int beta1, int alpha_slot,
    cudaStream_t stream
) {
    AlgoKey key{M, N, K, out_fp32};
    auto it = g.plans.find(key);
    if (it == g.plans.end()) {
        CachedPlan p{};
        int rc = init_plan(g, key, p);
        if (rc != 0) return rc;
        it = g.plans.emplace(key, p).first;
    }
    CachedPlan& p = it->second;

    float* alpha_dev = g.d_alpha_scratch + (alpha_slot & 15);
    mul_scalars_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const float*>(x_glob),
        reinterpret_cast<const float*>(w_glob),
        alpha_dev
    );
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf)));

    const float* beta_dev = beta1 ? g.d_one : g.d_zero;
    CHECK_LT(cublasLtMatmul(
        g.lt, p.desc,
        alpha_dev,
        w_q, p.layoutA,
        x_q, p.layoutB,
        beta_dev,
        out_ptr, p.layoutC,
        out_ptr, p.layoutD,
        &p.algo,
        g.workspace, g.ws_bytes,
        stream
    ));
    return 0;
}

// =========================================================================
// Full C++ 8-GPU TP4 NVFP4 Pipeline State (ZERO Python per-layer overhead!)
// =========================================================================
struct PacketBuf {
    uint8_t* base;
    uint8_t* q;
    uint8_t* sf;
    float* s_glob;
    size_t total_bytes;
    int Mp;
    int K;
};

static cudaError_t alloc_packet(PacketBuf& pb, int Mp, int K) {
    pb.Mp = Mp;
    pb.K = K;
    size_t q_bytes = (size_t)Mp * (size_t)(K >> 1);
    size_t sf_bytes = (size_t)Mp * (size_t)(K >> 4);
    size_t off_sf = align256(q_bytes);
    size_t off_sg = align256(off_sf + sf_bytes);
    pb.total_bytes = align256(off_sg + sizeof(float));
    cudaError_t e = cudaMalloc(&pb.base, pb.total_bytes);
    if (e != cudaSuccess) return e;
    pb.q = pb.base;
    pb.sf = pb.base + off_sf;
    pb.s_glob = reinterpret_cast<float*>(pb.base + off_sg);
    return cudaSuccess;
}

static void free_packet(PacketBuf& pb) {
    if (pb.base) cudaFree(pb.base);
    memset(&pb, 0, sizeof(pb));
}

struct WeightPtrs {
    const void* q;
    const void* sf;
    const void* s_glob;
};

struct RankBind {
    int dev;
    int rows;
    int offset;
    int m;
    int grp;
    int t_self;
    int peers[3];
    void* local_norm;       // [rows, 5376] bf16
    void* qkv;              // [m, 5376] bf16
    void* up;               // [m, 7168] bf16
    void* packed_attention; // [m, 1792] bf16
    void* act;              // [m, 3584] bf16
    void* local_projection; // [rows, 5376] fp32
    cudaStream_t compute;
    cudaStream_t copy;

    float* amax_buf;
    PacketBuf g_send;
    PacketBuf g_recv[3];
    // key=0: packed_attention (K=1792), key=1: act (K=3584)
    PacketBuf rp_send[2][4];
    PacketBuf rp_recv[2][3];

    // ALL events below are created on device `dev` and ONLY recorded on streams of `dev`!
    cudaEvent_t ev_g_q_ready;
    cudaEvent_t ev_g_recv_done[3];      // recorded on copy[dev] after peer->dev copy
    cudaEvent_t ev_g_recv_consumed[3];  // recorded on compute[dev] after GEMM reads g_recv[pi]

    cudaEvent_t ev_rp_send_ready[2][4];    // recorded on compute[dev] after quant of slice t_dst
    cudaEvent_t ev_rp_recv_done[2][3];     // recorded on copy[dev] after peer->dev copy
    cudaEvent_t ev_rp_recv_consumed[2][3]; // recorded on compute[dev] after GEMM reads rp_recv[key][pi]
};

struct Tp4Pipeline {
    EngineHandle* eng;
    int n_gpus;
    int do_rht;
    int n_layers;
    bool first_g;
    bool first_rp[2];
    RankBind ranks[8];
    // Weights indexed by [layer][dev]
    // kind 0=wqkv, 1=wup; row_kind 0=wo[4], 1=wdown[4]
    WeightPtrs w_gather[64][8][2];
    WeightPtrs w_row[64][8][2][4];
};

extern "C" {

int nvfp4_engine_create(int n_gpus, void** out_handle) {
    if (n_gpus <= 0 || n_gpus > 8) {
        fprintf(stderr, "nvfp4_engine_create: invalid n_gpus=%d (expected 1..8)\n", n_gpus);
        return -1;
    }
    auto* h = new EngineHandle();
    h->n_gpus = n_gpus;
    size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;
    for (int d = 0; d < n_gpus; ++d) {
        CHECK_CUDA(cudaSetDevice(d));
        GpuCtx& g = h->gpus[d];
        g.dev = d;
        g.ws_bytes = ws_bytes;
        CHECK_LT(cublasLtCreate(&g.lt));
        CHECK_CUDA(cudaMalloc(&g.workspace, ws_bytes));
        CHECK_CUDA(cudaMalloc(&g.d_zero, sizeof(float)));
        CHECK_CUDA(cudaMalloc(&g.d_one, sizeof(float)));
        CHECK_CUDA(cudaMalloc(&g.d_alpha_scratch, 16 * sizeof(float)));
        float z = 0.0f, o = 1.0f;
        CHECK_CUDA(cudaMemcpy(g.d_zero, &z, sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(g.d_one, &o, sizeof(float), cudaMemcpyHostToDevice));
    }
    *out_handle = h;
    return 0;
}

int nvfp4_engine_destroy(void* handle) {
    if (!handle) return 0;
    auto* h = reinterpret_cast<EngineHandle*>(handle);
    for (int d = 0; d < h->n_gpus; ++d) {
        cudaSetDevice(d);
        GpuCtx& g = h->gpus[d];
        for (auto& kv : g.plans) {
            if (kv.second.valid) {
                cublasLtMatmulDescDestroy(kv.second.desc);
                cublasLtMatrixLayoutDestroy(kv.second.layoutA);
                cublasLtMatrixLayoutDestroy(kv.second.layoutB);
                cublasLtMatrixLayoutDestroy(kv.second.layoutC);
                cublasLtMatrixLayoutDestroy(kv.second.layoutD);
            }
        }
        cudaFree(g.workspace);
        cudaFree(g.d_zero);
        cudaFree(g.d_one);
        cudaFree(g.d_alpha_scratch);
        cublasLtDestroy(g.lt);
    }
    delete h;
    return 0;
}

int nvfp4_quantize_rht16(
    int dev,
    const void* x_bf16, void* q_u8, void* sf_u8, void* amax_f32, void* s_glob_f32,
    int M, int K, int Mp, int do_rht, void* stream_ptr
) {
    CHECK_CUDA(cudaSetDevice(dev));
    return run_quant_internal(x_bf16, q_u8, sf_u8, amax_f32, s_glob_f32, M, K, Mp, do_rht, reinterpret_cast<cudaStream_t>(stream_ptr));
}

int nvfp4_gemm(
    void* handle, int dev,
    const void* x_q, const void* x_sf, const void* x_glob,
    const void* w_q, const void* w_sf, const void* w_glob,
    void* out_ptr, int M, int N, int K,
    int out_fp32, int beta1, int alpha_slot, void* stream_ptr
) {
    auto* h = reinterpret_cast<EngineHandle*>(handle);
    CHECK_CUDA(cudaSetDevice(dev));
    return run_gemm_internal(h->gpus[dev], x_q, x_sf, x_glob, w_q, w_sf, w_glob, out_ptr, M, N, K, out_fp32, beta1, alpha_slot, reinterpret_cast<cudaStream_t>(stream_ptr));
}

// Create a TP4 pipeline bound to one DistributedBlock
struct RankInitDesc {
    int dev, rows, offset, m;
    void* local_norm;
    void* qkv;
    void* up;
    void* packed_attention;
    void* act;
    void* local_projection;
    void* compute_stream;
    void* copy_stream;
};

int nvfp4_tp4_create(void* eng_handle, const RankInitDesc* descs, int n_layers, int do_rht, void** out_pipe) {
    auto* eng = reinterpret_cast<EngineHandle*>(eng_handle);
    if (!eng || (eng->n_gpus != 4 && eng->n_gpus != 8)) {
        fprintf(stderr, "nvfp4_tp4_create: invalid n_gpus=%d (expected 4 or 8)\n", eng ? eng->n_gpus : -1);
        return -1;
    }
    auto* p = new Tp4Pipeline();
    memset(p, 0, sizeof(Tp4Pipeline));
    p->eng = eng;
    p->n_gpus = eng->n_gpus;
    p->do_rht = do_rht;
    p->n_layers = n_layers;
    p->first_g = true;
    p->first_rp[0] = true;
    p->first_rp[1] = true;

    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        r.dev = descs[d].dev;
        r.rows = descs[d].rows;
        r.offset = descs[d].offset;
        r.m = descs[d].m;
        r.grp = (d / 4) * 4;
        r.t_self = d % 4;
        for (int pi = 0; pi < 3; ++pi) r.peers[pi] = r.grp + ((r.t_self + 1 + pi) % 4);
        r.local_norm = descs[d].local_norm;
        r.qkv = descs[d].qkv;
        r.up = descs[d].up;
        r.packed_attention = descs[d].packed_attention;
        r.act = descs[d].act;
        r.local_projection = descs[d].local_projection;
        r.compute = reinterpret_cast<cudaStream_t>(descs[d].compute_stream);
        r.copy = reinterpret_cast<cudaStream_t>(descs[d].copy_stream);
    }

    const int k_rp[2] = {1792, 3584};
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        CHECK_CUDA(cudaSetDevice(d));
        CHECK_CUDA(cudaMalloc(&r.amax_buf, sizeof(float)));
        CHECK_CUDA(alloc_packet(r.g_send, pad128(r.rows), 5376));
        for (int pi = 0; pi < 3; ++pi) {
            int peer = r.peers[pi];
            CHECK_CUDA(alloc_packet(r.g_recv[pi], pad128(p->ranks[peer].rows), 5376));
        }
        for (int key = 0; key < 2; ++key) {
            for (int t = 0; t < 4; ++t) {
                int dst_rows = p->ranks[r.grp + t].rows;
                CHECK_CUDA(alloc_packet(r.rp_send[key][t], pad128(dst_rows), k_rp[key]));
            }
            for (int pi = 0; pi < 3; ++pi) {
                CHECK_CUDA(alloc_packet(r.rp_recv[key][pi], pad128(r.rows), k_rp[key]));
            }
        }
        CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_g_q_ready, cudaEventDisableTiming));
        for (int pi = 0; pi < 3; ++pi) {
            CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_g_recv_done[pi], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_g_recv_consumed[pi], cudaEventDisableTiming));
        }
        for (int key = 0; key < 2; ++key) {
            for (int t = 0; t < 4; ++t) {
                CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_rp_send_ready[key][t], cudaEventDisableTiming));
            }
            for (int pi = 0; pi < 3; ++pi) {
                CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_rp_recv_done[key][pi], cudaEventDisableTiming));
                CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_rp_recv_consumed[key][pi], cudaEventDisableTiming));
            }
        }
    }
    *out_pipe = p;
    return 0;
}

int nvfp4_tp4_set_weight_gather(void* pipe, int layer, int dev, int stage, const void* q, const void* sf, const void* s_glob) {
    auto* p = reinterpret_cast<Tp4Pipeline*>(pipe);
    p->w_gather[layer][dev][stage] = WeightPtrs{q, sf, s_glob};
    return 0;
}

int nvfp4_tp4_set_weight_row(void* pipe, int layer, int dev, int key, int t_shard, const void* q, const void* sf, const void* s_glob) {
    auto* p = reinterpret_cast<Tp4Pipeline*>(pipe);
    p->w_row[layer][dev][key][t_shard] = WeightPtrs{q, sf, s_glob};
    return 0;
}

int nvfp4_tp4_destroy(void* pipe) {
    if (!pipe) return 0;
    auto* p = reinterpret_cast<Tp4Pipeline*>(pipe);
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        cudaSetDevice(d);
        cudaFree(r.amax_buf);
        free_packet(r.g_send);
        for (int pi = 0; pi < 3; ++pi) free_packet(r.g_recv[pi]);
        for (int key = 0; key < 2; ++key) {
            for (int t = 0; t < 4; ++t) free_packet(r.rp_send[key][t]);
            for (int pi = 0; pi < 3; ++pi) free_packet(r.rp_recv[key][pi]);
        }
        cudaEventDestroy(r.ev_g_q_ready);
        for (int pi = 0; pi < 3; ++pi) {
            cudaEventDestroy(r.ev_g_recv_done[pi]);
            cudaEventDestroy(r.ev_g_recv_consumed[pi]);
        }
        for (int key = 0; key < 2; ++key) {
            for (int t = 0; t < 4; ++t) cudaEventDestroy(r.ev_rp_send_ready[key][t]);
            for (int pi = 0; pi < 3; ++pi) {
                cudaEventDestroy(r.ev_rp_recv_done[key][pi]);
                cudaEventDestroy(r.ev_rp_recv_consumed[key][pi]);
            }
        }
    }
    delete p;
    return 0;
}

// stage=0: wqkv (N=5376, out=r.qkv), stage=1: wup (N=7168, out=r.up)
int nvfp4_tp4_gather(void* pipe, int layer, int stage) {
    auto* p = reinterpret_cast<Tp4Pipeline*>(pipe);
    const int N = (stage == 0) ? 5376 : 7168;
    const bool first = p->first_g;
    p->first_g = false;

    // 1. Quantize local_norm -> g_send on every GPU
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        CHECK_CUDA(cudaSetDevice(d));
        if (!first) {
            // Wait until all 3 peer copy streams finished reading our g_send from previous gather!
            for (int pi = 0; pi < 3; ++pi) {
                int dst = r.peers[pi];
                int rev_pi = 2 - pi;
                CHECK_CUDA(cudaStreamWaitEvent(r.compute, p->ranks[dst].ev_g_recv_done[rev_pi], 0));
            }
        }
        int rc = run_quant_internal(
            r.local_norm, r.g_send.q, r.g_send.sf, r.amax_buf, r.g_send.s_glob,
            r.rows, 5376, r.g_send.Mp, p->do_rht, r.compute
        );
        if (rc) return rc;
        CHECK_CUDA(cudaEventRecord(r.ev_g_q_ready, r.compute));
    }

    // 2. Async 4-bit PIX P2P gather across TP4 group
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        CHECK_CUDA(cudaSetDevice(d));
        for (int pi = 0; pi < 3; ++pi) {
            int peer = r.peers[pi];
            RankBind& pr = p->ranks[peer];
            if (!first) {
                CHECK_CUDA(cudaStreamWaitEvent(r.copy, r.ev_g_recv_consumed[pi], 0));
            }
            CHECK_CUDA(cudaStreamWaitEvent(r.copy, pr.ev_g_q_ready, 0));
            CHECK_CUDA(cudaMemcpyPeerAsync(r.g_recv[pi].base, d, pr.g_send.base, peer, r.g_recv[pi].total_bytes, r.copy));
            CHECK_CUDA(cudaEventRecord(r.ev_g_recv_done[pi], r.copy));
        }
    }

    // 3. Direct NVFP4 cuBLASLt GEMM into r.qkv / r.up (ZERO copy!)
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        GpuCtx& g = p->eng->gpus[d];
        WeightPtrs w = p->w_gather[layer][d][stage];
        uint8_t* out_base = reinterpret_cast<uint8_t*>((stage == 0) ? r.qkv : r.up);
        CHECK_CUDA(cudaSetDevice(d));

        // Local tile first (overlaps with PIX P2P!)
        void* out_loc = out_base + (size_t)r.offset * (size_t)N * 2ULL;
        int rc = run_gemm_internal(
            g, r.g_send.q, r.g_send.sf, r.g_send.s_glob,
            w.q, w.sf, w.s_glob,
            out_loc, r.rows, N, 5376, 0, 0, 0, r.compute
        );
        if (rc) return rc;

        for (int pi = 0; pi < 3; ++pi) {
            int peer = r.peers[pi];
            RankBind& pr = p->ranks[peer];
            CHECK_CUDA(cudaStreamWaitEvent(r.compute, r.ev_g_recv_done[pi], 0));
            void* out_peer = out_base + (size_t)pr.offset * (size_t)N * 2ULL;
            rc = run_gemm_internal(
                g, r.g_recv[pi].q, r.g_recv[pi].sf, r.g_recv[pi].s_glob,
                w.q, w.sf, w.s_glob,
                out_peer, pr.rows, N, 5376, 0, 0, pi + 1, r.compute
            );
            if (rc) return rc;
            CHECK_CUDA(cudaEventRecord(r.ev_g_recv_consumed[pi], r.compute));
        }
    }
    return 0;
}

// key=0: packed_attention/wo (K_sh=1792), key=1: act/wdown (K_sh=3584)
int nvfp4_tp4_row_project(void* pipe, int layer, int key) {
    auto* p = reinterpret_cast<Tp4Pipeline*>(pipe);
    const int K_sh = (key == 0) ? 1792 : 3584;
    const bool first = p->first_rp[key];
    p->first_rp[key] = false;

    // 1. Quantize peer slices first (eager P2P start!), then local slice
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>((key == 0) ? r.packed_attention : r.act);
        CHECK_CUDA(cudaSetDevice(d));
        if (!first) {
            for (int pi = 0; pi < 3; ++pi) {
                int dst = r.peers[pi];
                int rev_pi = 2 - pi;
                CHECK_CUDA(cudaStreamWaitEvent(r.compute, p->ranks[dst].ev_rp_recv_done[key][rev_pi], 0));
            }
        }
        for (int pi = 0; pi < 3; ++pi) {
            int dst = r.peers[pi];
            RankBind& dr = p->ranks[dst];
            int t_dst = dr.t_self;
            PacketBuf& sb = r.rp_send[key][t_dst];
            const void* src_slice = src_base + (size_t)dr.offset * (size_t)K_sh * 2ULL;
            int rc = run_quant_internal(
                src_slice, sb.q, sb.sf, r.amax_buf, sb.s_glob,
                dr.rows, K_sh, sb.Mp, p->do_rht, r.compute
            );
            if (rc) return rc;
            CHECK_CUDA(cudaEventRecord(r.ev_rp_send_ready[key][t_dst], r.compute));
        }
        // Local slice
        PacketBuf& sb_loc = r.rp_send[key][r.t_self];
        const void* src_loc = src_base + (size_t)r.offset * (size_t)K_sh * 2ULL;
        int rc = run_quant_internal(
            src_loc, sb_loc.q, sb_loc.sf, r.amax_buf, sb_loc.s_glob,
            r.rows, K_sh, sb_loc.Mp, p->do_rht, r.compute
        );
        if (rc) return rc;
    }

    // 2. Async 4-bit PIX P2P all-to-all
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        CHECK_CUDA(cudaSetDevice(d));
        for (int pi = 0; pi < 3; ++pi) {
            int peer = r.peers[pi];
            RankBind& pr = p->ranks[peer];
            if (!first) {
                CHECK_CUDA(cudaStreamWaitEvent(r.copy, r.ev_rp_recv_consumed[key][pi], 0));
            }
            CHECK_CUDA(cudaStreamWaitEvent(r.copy, pr.ev_rp_send_ready[key][r.t_self], 0));
            CHECK_CUDA(cudaMemcpyPeerAsync(
                r.rp_recv[key][pi].base, d,
                pr.rp_send[key][r.t_self].base, peer,
                r.rp_recv[key][pi].total_bytes, r.copy
            ));
            CHECK_CUDA(cudaEventRecord(r.ev_rp_recv_done[key][pi], r.copy));
        }
    }

    // 3. Direct split-K FP32 accumulation (beta=0 then beta=1,1,1) straight into r.local_projection!
    for (int d = 0; d < p->n_gpus; ++d) {
        RankBind& r = p->ranks[d];
        GpuCtx& g = p->eng->gpus[d];
        CHECK_CUDA(cudaSetDevice(d));

        PacketBuf& sb_loc = r.rp_send[key][r.t_self];
        WeightPtrs w_loc = p->w_row[layer][d][key][r.t_self];
        int rc = run_gemm_internal(
            g, sb_loc.q, sb_loc.sf, sb_loc.s_glob,
            w_loc.q, w_loc.sf, w_loc.s_glob,
            r.local_projection, r.rows, 5376, K_sh,
            1, 0, 0, r.compute
        );
        if (rc) return rc;

        for (int pi = 0; pi < 3; ++pi) {
            int peer = r.peers[pi];
            int t_p = p->ranks[peer].t_self;
            WeightPtrs w_p = p->w_row[layer][d][key][t_p];
            CHECK_CUDA(cudaStreamWaitEvent(r.compute, r.ev_rp_recv_done[key][pi], 0));
            rc = run_gemm_internal(
                g, r.rp_recv[key][pi].q, r.rp_recv[key][pi].sf, r.rp_recv[key][pi].s_glob,
                w_p.q, w_p.sf, w_p.s_glob,
                r.local_projection, r.rows, 5376, K_sh,
                1, 1, pi + 1, r.compute
            );
            if (rc) return rc;
            CHECK_CUDA(cudaEventRecord(r.ev_rp_recv_consumed[key][pi], r.compute));
        }
    }
    return 0;
}

}  // extern "C"
