// Isolated Blackwell SM120 NVFP4-RHT16 Engine for SenseNova-Realita Causal Streaming
// Supports dynamic sequence length M per call, configurable tp_size in {1, 4} (or arbitrary device list),
// direct BF16->NVFP4-RHT16 weight quantization, and dynamic-M contiguous 4-bit PIX P2P packets.
// Kept strictly outside release/ until benchmarked and fidelity-verified.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unordered_map>
#include <atomic>
#include <thread>
#include <unistd.h>

#define CHECK_CUDA(expr) do { \
    cudaError_t e = (expr); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "[realita_nvfp4] CUDA err %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); \
        return (int)e; \
    } \
} while (0)

#define CHECK_LT(expr) do { \
    cublasStatus_t s = (expr); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[realita_nvfp4] cuBLASLt err %d at %s:%d\n", (int)s, __FILE__, __LINE__); \
        return 1000 + (int)s; \
    } \
} while (0)

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }
static inline int pad128(int m) { return ((m + 127) / 128) * 128; }

// 1. High-bandwidth uint4 grid-stride BF16 abs-max kernel (256 blocks -> 256 atomics)
__global__ void nvfp4_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_amax,
    size_t n_elems
) {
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

    __nv_fp4x2_storage_t qbyte = __nv_cvt_float2_to_fp4x2(
        make_float2(v0 * inv_eff, v1 * inv_eff), __NV_E2M1, cudaRoundNearest
    );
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
    bool initialized;
    cublasLtHandle_t lt;
    void* workspace;
    size_t ws_bytes;
    float* d_zero;
    float* d_one;
    float* d_alpha_scratch;
    std::unordered_map<AlgoKey, CachedPlan, AlgoHash> plans;
};

struct EngineHandle {
    GpuCtx gpus[8];
    int devs[8];
    int n_gpus;
};

static GpuCtx* find_gpu(EngineHandle* h, int dev) {
    if (!h || dev < 0 || dev >= 8 || !h->gpus[dev].initialized) return nullptr;
    return &h->gpus[dev];
}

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
        fprintf(stderr, "[realita_nvfp4] No cuBLASLt NVFP4 heuristic for M=%d N=%d K=%d fp32=%d (status=%d n=%d)\n",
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
// Dynamic-M Contiguous Packet Buffer (single PeerMemcpy of ONLY active Mp!)
// =========================================================================
struct DynPacket {
    uint8_t* base;
    size_t cap_bytes;
    int max_mp;
    int K;
};

struct DynPacketView {
    uint8_t* q;
    uint8_t* sf;
    float* s_glob;
    size_t active_bytes;
    int Mp;
};

static inline size_t packet_bytes_for(int Mp, int K) {
    size_t off_sf = align256((size_t)Mp * (size_t)(K >> 1));
    size_t off_sg = align256(off_sf + (size_t)Mp * (size_t)(K >> 4));
    return align256(off_sg + sizeof(float));
}

static inline DynPacketView packet_view(const DynPacket& pb, int rows) {
    int Mp = pad128(rows);
    size_t off_sf = align256((size_t)Mp * (size_t)(pb.K >> 1));
    size_t off_sg = align256(off_sf + (size_t)Mp * (size_t)(pb.K >> 4));
    DynPacketView v;
    v.q = pb.base;
    v.sf = pb.base + off_sf;
    v.s_glob = reinterpret_cast<float*>(pb.base + off_sg);
    v.active_bytes = align256(off_sg + sizeof(float));
    v.Mp = Mp;
    return v;
}

static cudaError_t alloc_dyn_packet(DynPacket& pb, int max_rows, int K) {
    pb.max_mp = pad128(max_rows);
    pb.K = K;
    pb.cap_bytes = packet_bytes_for(pb.max_mp, K);
    return cudaMalloc(&pb.base, pb.cap_bytes);
}

static void free_dyn_packet(DynPacket& pb) {
    if (pb.base) cudaFree(pb.base);
    memset(&pb, 0, sizeof(pb));
}

struct WeightPtrs {
    const void* q;
    const void* sf;
    const void* s_glob;
};

struct RealitaRank {
    int dev;
    int tp_idx;
    int peers[7];   // indices into RealitaTpPipe::ranks[0..tp_size-1]
    int rev_pi[7];  // index in ranks[peers[pi]].peers where value == tp_idx

    void* local_norm;       // [max_rows, 5376] bf16
    void* qkv;              // [max_m, N_qkv] bf16
    void* up;               // [max_m, N_up] bf16
    void* packed_attention; // [max_m, K_o] bf16
    void* act;              // [max_m, K_d] bf16
    void* local_projection; // [max_rows, 5376] fp32
    cudaStream_t compute;
    cudaStream_t copy;

    float* amax_buf;
    DynPacket g_send;
    DynPacket g_recv[7];
    DynPacket rp_send[2][8];
    DynPacket rp_recv[2][7];

    cudaEvent_t ev_g_q_ready;
    cudaEvent_t ev_g_recv_done[7];
    cudaEvent_t ev_g_recv_consumed[7];

    cudaEvent_t ev_rp_send_ready[2][8];
    cudaEvent_t ev_rp_recv_done[2][7];
    cudaEvent_t ev_rp_recv_consumed[2][7];
};

struct RealitaTpPipe {
    EngineHandle* eng = nullptr;
    int tp_size = 1;  // 1, 2, 4, or 8
    int max_rows = 0;
    int do_rht = 1;
    int n_layers = 0;
    int N_gather[2] = {0, 0};  // {21504 / tp, 28672 / tp}
    int K_row[2] = {0, 0};     // {7168 / tp, 14336 / tp}
    bool first_g = true;
    bool first_rp[2] = {true, true};
    RealitaRank ranks[8];
    WeightPtrs w_gather[64][8][2];
    WeightPtrs w_row[64][8][2][8];

    // Persistent per-GPU C++ worker threads (eliminates 4x/8x single-thread CUDA submission serialization!)
    std::thread workers[8];
    bool workers_started = false;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> phase_done[3];
    std::atomic<int> job_rc{0};
    int job_kind = 0;   // 1=gather, 2=row_project, 3=stop
    int job_layer = 0;
    int job_stage = 0;
    bool job_first = true;
    int job_rows[8] = {0};
    int job_offs[8] = {0};

    RealitaTpPipe() {
        memset(ranks, 0, sizeof(ranks));
        memset(w_gather, 0, sizeof(w_gather));
        memset(w_row, 0, sizeof(w_row));
        for (int i = 0; i < 3; ++i) phase_done[i].store(0, std::memory_order_relaxed);
    }
};

static inline void spin_wait_eq(std::atomic<int>& counter, int target) {
    int spins = 0;
    while (counter.load(std::memory_order_acquire) < target) {
        if (++spins > 200000) {
            std::this_thread::yield();
        }
    }
}

static void worker_run_gather_p1(RealitaTpPipe* p, int t) {
    RealitaRank& r = p->ranks[t];
    const int n_peers = p->tp_size - 1;
    if (!p->job_first && n_peers > 0) {
        for (int pi = 0; pi < n_peers; ++pi) {
            int dst_t = r.peers[pi];
            int rev_pi = r.rev_pi[pi];
            cudaError_t e = cudaStreamWaitEvent(r.compute, p->ranks[dst_t].ev_g_recv_done[rev_pi], 0);
            if (e != cudaSuccess) { p->job_rc.store((int)e, std::memory_order_relaxed); return; }
        }
    }
    DynPacketView sv = packet_view(r.g_send, p->job_rows[t]);
    int rc = run_quant_internal(
        r.local_norm, sv.q, sv.sf, r.amax_buf, sv.s_glob,
        p->job_rows[t], 5376, sv.Mp, p->do_rht, r.compute
    );
    if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }
    if (n_peers > 0) {
        cudaError_t e = cudaEventRecord(r.ev_g_q_ready, r.compute);
        if (e != cudaSuccess) { p->job_rc.store((int)e, std::memory_order_relaxed); return; }
    }
}

static void worker_run_gather_p2(RealitaTpPipe* p, int t) {
    RealitaRank& r = p->ranks[t];
    const int n_peers = p->tp_size - 1;
    if (n_peers <= 0) return;
    for (int pi = 0; pi < n_peers; ++pi) {
        int peer_t = r.peers[pi];
        RealitaRank& pr = p->ranks[peer_t];
        DynPacketView pv = packet_view(pr.g_send, p->job_rows[peer_t]);
        if (!p->job_first) {
            cudaError_t e = cudaStreamWaitEvent(r.copy, r.ev_g_recv_consumed[pi], 0);
            if (e != cudaSuccess) { p->job_rc.store((int)e, std::memory_order_relaxed); return; }
        }
        cudaError_t e1 = cudaStreamWaitEvent(r.copy, pr.ev_g_q_ready, 0);
        if (e1 != cudaSuccess) { p->job_rc.store((int)e1, std::memory_order_relaxed); return; }
        cudaError_t e2 = cudaMemcpyPeerAsync(r.g_recv[pi].base, r.dev, pr.g_send.base, pr.dev, pv.active_bytes, r.copy);
        if (e2 != cudaSuccess) { p->job_rc.store((int)e2, std::memory_order_relaxed); return; }
        cudaError_t e3 = cudaEventRecord(r.ev_g_recv_done[pi], r.copy);
        if (e3 != cudaSuccess) { p->job_rc.store((int)e3, std::memory_order_relaxed); return; }
    }
}

static void worker_run_gather_p3(RealitaTpPipe* p, int t) {
    RealitaRank& r = p->ranks[t];
    GpuCtx* g = find_gpu(p->eng, r.dev);
    const int n_peers = p->tp_size - 1;
    const int N = p->N_gather[p->job_stage];
    WeightPtrs w = p->w_gather[p->job_layer][t][p->job_stage];
    uint8_t* out_base = reinterpret_cast<uint8_t*>((p->job_stage == 0) ? r.qkv : r.up);

    DynPacketView sv = packet_view(r.g_send, p->job_rows[t]);
    void* out_loc = out_base + (size_t)p->job_offs[t] * (size_t)N * 2ULL;
    int rc = run_gemm_internal(
        *g, sv.q, sv.sf, sv.s_glob,
        w.q, w.sf, w.s_glob,
        out_loc, p->job_rows[t], N, 5376, 0, 0, 0, r.compute
    );
    if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }

    for (int pi = 0; pi < n_peers; ++pi) {
        int peer_t = r.peers[pi];
        DynPacketView rv = packet_view(r.g_recv[pi], p->job_rows[peer_t]);
        cudaError_t e1 = cudaStreamWaitEvent(r.compute, r.ev_g_recv_done[pi], 0);
        if (e1 != cudaSuccess) { p->job_rc.store((int)e1, std::memory_order_relaxed); return; }
        void* out_peer = out_base + (size_t)p->job_offs[peer_t] * (size_t)N * 2ULL;
        rc = run_gemm_internal(
            *g, rv.q, rv.sf, rv.s_glob,
            w.q, w.sf, w.s_glob,
            out_peer, p->job_rows[peer_t], N, 5376, 0, 0, pi + 1, r.compute
        );
        if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }
        cudaError_t e2 = cudaEventRecord(r.ev_g_recv_consumed[pi], r.compute);
        if (e2 != cudaSuccess) { p->job_rc.store((int)e2, std::memory_order_relaxed); return; }
    }
}

static void worker_run_rp_p1(RealitaTpPipe* p, int t) {
    RealitaRank& r = p->ranks[t];
    const int key = p->job_stage;
    const int n_peers = p->tp_size - 1;
    const int K_sh = p->K_row[key];
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>((key == 0) ? r.packed_attention : r.act);

    if (!p->job_first && n_peers > 0) {
        for (int pi = 0; pi < n_peers; ++pi) {
            int dst_t = r.peers[pi];
            int rev_pi = r.rev_pi[pi];
            cudaError_t e = cudaStreamWaitEvent(r.compute, p->ranks[dst_t].ev_rp_recv_done[key][rev_pi], 0);
            if (e != cudaSuccess) { p->job_rc.store((int)e, std::memory_order_relaxed); return; }
        }
    }
    for (int pi = 0; pi < n_peers; ++pi) {
        int dst_t = r.peers[pi];
        DynPacketView sv = packet_view(r.rp_send[key][dst_t], p->job_rows[dst_t]);
        const void* src_slice = src_base + (size_t)p->job_offs[dst_t] * (size_t)K_sh * 2ULL;
        int rc = run_quant_internal(
            src_slice, sv.q, sv.sf, r.amax_buf, sv.s_glob,
            p->job_rows[dst_t], K_sh, sv.Mp, p->do_rht, r.compute
        );
        if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }
        cudaError_t e = cudaEventRecord(r.ev_rp_send_ready[key][dst_t], r.compute);
        if (e != cudaSuccess) { p->job_rc.store((int)e, std::memory_order_relaxed); return; }
    }
    DynPacketView sv_loc = packet_view(r.rp_send[key][t], p->job_rows[t]);
    const void* src_loc = src_base + (size_t)p->job_offs[t] * (size_t)K_sh * 2ULL;
    int rc = run_quant_internal(
        src_loc, sv_loc.q, sv_loc.sf, r.amax_buf, sv_loc.s_glob,
        p->job_rows[t], K_sh, sv_loc.Mp, p->do_rht, r.compute
    );
    if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }
}

static void worker_run_rp_p2(RealitaTpPipe* p, int t) {
    RealitaRank& r = p->ranks[t];
    const int key = p->job_stage;
    const int n_peers = p->tp_size - 1;
    if (n_peers <= 0) return;
    for (int pi = 0; pi < n_peers; ++pi) {
        int peer_t = r.peers[pi];
        RealitaRank& pr = p->ranks[peer_t];
        DynPacketView pv = packet_view(pr.rp_send[key][t], p->job_rows[t]);
        if (!p->job_first) {
            cudaError_t e = cudaStreamWaitEvent(r.copy, r.ev_rp_recv_consumed[key][pi], 0);
            if (e != cudaSuccess) { p->job_rc.store((int)e, std::memory_order_relaxed); return; }
        }
        cudaError_t e1 = cudaStreamWaitEvent(r.copy, pr.ev_rp_send_ready[key][t], 0);
        if (e1 != cudaSuccess) { p->job_rc.store((int)e1, std::memory_order_relaxed); return; }
        cudaError_t e2 = cudaMemcpyPeerAsync(
            r.rp_recv[key][pi].base, r.dev,
            pr.rp_send[key][t].base, pr.dev,
            pv.active_bytes, r.copy
        );
        if (e2 != cudaSuccess) { p->job_rc.store((int)e2, std::memory_order_relaxed); return; }
        cudaError_t e3 = cudaEventRecord(r.ev_rp_recv_done[key][pi], r.copy);
        if (e3 != cudaSuccess) { p->job_rc.store((int)e3, std::memory_order_relaxed); return; }
    }
}

static void worker_run_rp_p3(RealitaTpPipe* p, int t) {
    RealitaRank& r = p->ranks[t];
    GpuCtx* g = find_gpu(p->eng, r.dev);
    const int key = p->job_stage;
    const int n_peers = p->tp_size - 1;
    const int K_sh = p->K_row[key];

    DynPacketView sv_loc = packet_view(r.rp_send[key][t], p->job_rows[t]);
    WeightPtrs w_loc = p->w_row[p->job_layer][t][key][t];
    int rc = run_gemm_internal(
        *g, sv_loc.q, sv_loc.sf, sv_loc.s_glob,
        w_loc.q, w_loc.sf, w_loc.s_glob,
        r.local_projection, p->job_rows[t], 5376, K_sh,
        1, 0, 0, r.compute
    );
    if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }

    for (int pi = 0; pi < n_peers; ++pi) {
        int peer_t = r.peers[pi];
        WeightPtrs w_p = p->w_row[p->job_layer][t][key][peer_t];
        DynPacketView rv = packet_view(r.rp_recv[key][pi], p->job_rows[t]);
        cudaError_t e1 = cudaStreamWaitEvent(r.compute, r.ev_rp_recv_done[key][pi], 0);
        if (e1 != cudaSuccess) { p->job_rc.store((int)e1, std::memory_order_relaxed); return; }
        rc = run_gemm_internal(
            *g, rv.q, rv.sf, rv.s_glob,
            w_p.q, w_p.sf, w_p.s_glob,
            r.local_projection, p->job_rows[t], 5376, K_sh,
            1, 1, pi + 1, r.compute
        );
        if (rc) { p->job_rc.store(rc, std::memory_order_relaxed); return; }
        cudaError_t e2 = cudaEventRecord(r.ev_rp_recv_consumed[key][pi], r.compute);
        if (e2 != cudaSuccess) { p->job_rc.store((int)e2, std::memory_order_relaxed); return; }
    }
}

static void worker_loop(RealitaTpPipe* p, int t) {
    cudaSetDevice(p->ranks[t].dev);
    const int tp = p->tp_size;
    uint64_t seen = 0;
    for (;;) {
        int spins = 0;
        uint64_t cur;
        while ((cur = p->epoch.load(std::memory_order_acquire)) == seen) {
            ++spins;
            if (spins > 2000000) {
                usleep(50);
            } else if (spins > 200000) {
                std::this_thread::yield();
            }
        }
        seen = cur;
        int kind = p->job_kind;
        if (kind == 3) break;
        if (kind == 1) {
            worker_run_gather_p1(p, t);
            p->phase_done[0].fetch_add(1, std::memory_order_acq_rel);
            spin_wait_eq(p->phase_done[0], tp);
            if (p->job_rc.load(std::memory_order_relaxed) == 0) worker_run_gather_p2(p, t);
            p->phase_done[1].fetch_add(1, std::memory_order_acq_rel);
            spin_wait_eq(p->phase_done[1], tp);
            if (p->job_rc.load(std::memory_order_relaxed) == 0) worker_run_gather_p3(p, t);
            p->phase_done[2].fetch_add(1, std::memory_order_acq_rel);
        } else if (kind == 2) {
            worker_run_rp_p1(p, t);
            p->phase_done[0].fetch_add(1, std::memory_order_acq_rel);
            spin_wait_eq(p->phase_done[0], tp);
            if (p->job_rc.load(std::memory_order_relaxed) == 0) worker_run_rp_p2(p, t);
            p->phase_done[1].fetch_add(1, std::memory_order_acq_rel);
            spin_wait_eq(p->phase_done[1], tp);
            if (p->job_rc.load(std::memory_order_relaxed) == 0) worker_run_rp_p3(p, t);
            p->phase_done[2].fetch_add(1, std::memory_order_acq_rel);
        }
    }
}

extern "C" {

int realita_enable_p2p(int n_gpus, const int* devs) {
    for (int i = 0; i < n_gpus; ++i) {
        CHECK_CUDA(cudaSetDevice(devs[i]));
        for (int j = 0; j < n_gpus; ++j) {
            if (i == j) continue;
            int can = 0;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&can, devs[i], devs[j]));
            if (can) {
                cudaError_t e = cudaDeviceEnablePeerAccess(devs[j], 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    fprintf(stderr, "[realita_nvfp4] P2P enable %d->%d failed: %s\n", devs[i], devs[j], cudaGetErrorString(e));
                    return (int)e;
                }
                cudaGetLastError();
            }
        }
    }
    return 0;
}

int realita_engine_create(int n_gpus, const int* devs, void** out_handle) {
    auto* h = new EngineHandle();
    for (int d = 0; d < 8; ++d) { h->gpus[d].initialized = false; h->gpus[d].dev = -1; }
    h->n_gpus = n_gpus;
    size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;
    for (int i = 0; i < n_gpus; ++i) {
        int d = devs[i];
        if (d < 0 || d >= 8) return -1;
        h->devs[i] = d;
        CHECK_CUDA(cudaSetDevice(d));
        GpuCtx& g = h->gpus[d];
        g.dev = d;
        g.initialized = true;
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

int realita_engine_destroy(void* handle) {
    if (!handle) return 0;
    auto* h = reinterpret_cast<EngineHandle*>(handle);
    for (int i = 0; i < h->n_gpus; ++i) {
        int d = h->devs[i];
        GpuCtx& g = h->gpus[d];
        if (!g.initialized) continue;
        cudaSetDevice(d);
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
        g.initialized = false;
    }
    delete h;
    return 0;
}

int realita_quantize_rht16(
    int dev,
    const void* x_bf16, void* q_u8, void* sf_u8, void* amax_f32, void* s_glob_f32,
    int M, int K, int Mp, int do_rht, void* stream_ptr
) {
    CHECK_CUDA(cudaSetDevice(dev));
    return run_quant_internal(x_bf16, q_u8, sf_u8, amax_f32, s_glob_f32, M, K, Mp, do_rht, reinterpret_cast<cudaStream_t>(stream_ptr));
}

int realita_gemm(
    void* handle, int dev,
    const void* x_q, const void* x_sf, const void* x_glob,
    const void* w_q, const void* w_sf, const void* w_glob,
    void* out_ptr, int M, int N, int K,
    int out_fp32, int beta1, int alpha_slot, void* stream_ptr
) {
    auto* h = reinterpret_cast<EngineHandle*>(handle);
    GpuCtx* g = find_gpu(h, dev);
    if (!g) return -2;
    CHECK_CUDA(cudaSetDevice(dev));
    return run_gemm_internal(*g, x_q, x_sf, x_glob, w_q, w_sf, w_glob, out_ptr, M, N, K, out_fp32, beta1, alpha_slot, reinterpret_cast<cudaStream_t>(stream_ptr));
}

int realita_tp_create(
    void* eng_handle, int tp_size, const int* devs,
    int max_rows_per_rank, int n_layers, int do_rht,
    void** out_pipe
) {
    if (tp_size != 1 && tp_size != 2 && tp_size != 4 && tp_size != 8) return -3;
    auto* p = new RealitaTpPipe();
    p->eng = reinterpret_cast<EngineHandle*>(eng_handle);
    p->tp_size = tp_size;
    p->max_rows = max_rows_per_rank;
    p->n_layers = n_layers;
    p->do_rht = do_rht;
    p->N_gather[0] = 21504 / tp_size;  // 2688 for TP8, 5376 for TP4
    p->N_gather[1] = 28672 / tp_size;  // 3584 for TP8, 7168 for TP4
    p->K_row[0] = 7168 / tp_size;      // 896 for TP8, 1792 for TP4
    p->K_row[1] = 14336 / tp_size;     // 1792 for TP8, 3584 for TP4
    p->first_g = true;
    p->first_rp[0] = true;
    p->first_rp[1] = true;

    const int n_peers = tp_size - 1;
    for (int t = 0; t < tp_size; ++t) {
        RealitaRank& r = p->ranks[t];
        r.dev = devs[t];
        r.tp_idx = t;
        if (tp_size == 8) {
            // PIX-first (3 intra-switch peers), then disjoint 4-pair SYS peers!
            int sw = t >> 2;
            int loc = t & 3;
            for (int pi = 0; pi < 3; ++pi) {
                r.peers[pi] = (sw << 2) | ((loc + 1 + pi) & 3);
            }
            for (int k = 0; k < 4; ++k) {
                r.peers[3 + k] = ((sw ^ 1) << 2) | ((loc + k) & 3);
            }
        } else {
            for (int pi = 0; pi < n_peers; ++pi) {
                r.peers[pi] = (t + 1 + pi) % tp_size;
            }
        }
    }
    // Precompute exact reverse peer indices
    for (int t = 0; t < tp_size; ++t) {
        for (int pi = 0; pi < n_peers; ++pi) {
            int dst = p->ranks[t].peers[pi];
            int found = -1;
            for (int j = 0; j < n_peers; ++j) {
                if (p->ranks[dst].peers[j] == t) { found = j; break; }
            }
            if (found < 0) return -6;
            p->ranks[t].rev_pi[pi] = found;
        }
    }

    for (int t = 0; t < tp_size; ++t) {
        RealitaRank& r = p->ranks[t];
        CHECK_CUDA(cudaSetDevice(r.dev));
        CHECK_CUDA(cudaMalloc(&r.amax_buf, sizeof(float)));
        CHECK_CUDA(alloc_dyn_packet(r.g_send, max_rows_per_rank, 5376));
        for (int pi = 0; pi < n_peers; ++pi) {
            CHECK_CUDA(alloc_dyn_packet(r.g_recv[pi], max_rows_per_rank, 5376));
        }
        for (int key = 0; key < 2; ++key) {
            for (int dst_t = 0; dst_t < tp_size; ++dst_t) {
                CHECK_CUDA(alloc_dyn_packet(r.rp_send[key][dst_t], max_rows_per_rank, p->K_row[key]));
            }
            for (int pi = 0; pi < n_peers; ++pi) {
                CHECK_CUDA(alloc_dyn_packet(r.rp_recv[key][pi], max_rows_per_rank, p->K_row[key]));
            }
        }
        CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_g_q_ready, cudaEventDisableTiming));
        for (int pi = 0; pi < n_peers; ++pi) {
            CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_g_recv_done[pi], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_g_recv_consumed[pi], cudaEventDisableTiming));
        }
        for (int key = 0; key < 2; ++key) {
            for (int dst_t = 0; dst_t < tp_size; ++dst_t) {
                CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_rp_send_ready[key][dst_t], cudaEventDisableTiming));
            }
            for (int pi = 0; pi < n_peers; ++pi) {
                CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_rp_recv_done[key][pi], cudaEventDisableTiming));
                CHECK_CUDA(cudaEventCreateWithFlags(&r.ev_rp_recv_consumed[key][pi], cudaEventDisableTiming));
            }
        }
    }

    if (tp_size > 1) {
        for (int t = 0; t < tp_size; ++t) {
            p->workers[t] = std::thread(worker_loop, p, t);
        }
        p->workers_started = true;
    }

    *out_pipe = p;
    return 0;
}

int realita_tp_bind_buffers(
    void* pipe, int t,
    void* local_norm, void* qkv, void* up,
    void* packed_attention, void* act, void* local_projection,
    void* compute_stream, void* copy_stream
) {
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    if (t < 0 || t >= p->tp_size) return -4;
    RealitaRank& r = p->ranks[t];
    r.local_norm = local_norm;
    r.qkv = qkv;
    r.up = up;
    r.packed_attention = packed_attention;
    r.act = act;
    r.local_projection = local_projection;
    r.compute = reinterpret_cast<cudaStream_t>(compute_stream);
    r.copy = reinterpret_cast<cudaStream_t>(copy_stream);
    return 0;
}

int realita_tp_set_weight_gather(
    void* pipe, int layer, int t, int stage,
    const void* q, const void* sf, const void* s_glob
) {
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    p->w_gather[layer][t][stage] = WeightPtrs{q, sf, s_glob};
    return 0;
}

int realita_tp_set_weight_row(
    void* pipe, int layer, int t, int key, int t_shard,
    const void* q, const void* sf, const void* s_glob
) {
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    p->w_row[layer][t][key][t_shard] = WeightPtrs{q, sf, s_glob};
    return 0;
}

int realita_tp_reset_sync(void* pipe) {
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    p->first_g = true;
    p->first_rp[0] = true;
    p->first_rp[1] = true;
    return 0;
}

int realita_tp_destroy(void* pipe) {
    if (!pipe) return 0;
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    if (p->workers_started) {
        p->job_kind = 3;
        p->epoch.fetch_add(1, std::memory_order_release);
        for (int t = 0; t < p->tp_size; ++t) {
            if (p->workers[t].joinable()) p->workers[t].join();
        }
        p->workers_started = false;
    }
    const int n_peers = p->tp_size - 1;
    for (int t = 0; t < p->tp_size; ++t) {
        RealitaRank& r = p->ranks[t];
        cudaSetDevice(r.dev);
        cudaFree(r.amax_buf);
        free_dyn_packet(r.g_send);
        for (int pi = 0; pi < n_peers; ++pi) free_dyn_packet(r.g_recv[pi]);
        for (int key = 0; key < 2; ++key) {
            for (int dst_t = 0; dst_t < p->tp_size; ++dst_t) free_dyn_packet(r.rp_send[key][dst_t]);
            for (int pi = 0; pi < n_peers; ++pi) free_dyn_packet(r.rp_recv[key][pi]);
        }
        cudaEventDestroy(r.ev_g_q_ready);
        for (int pi = 0; pi < n_peers; ++pi) {
            cudaEventDestroy(r.ev_g_recv_done[pi]);
            cudaEventDestroy(r.ev_g_recv_consumed[pi]);
        }
        for (int key = 0; key < 2; ++key) {
            for (int dst_t = 0; dst_t < p->tp_size; ++dst_t) cudaEventDestroy(r.ev_rp_send_ready[key][dst_t]);
            for (int pi = 0; pi < n_peers; ++pi) {
                cudaEventDestroy(r.ev_rp_recv_done[key][pi]);
                cudaEventDestroy(r.ev_rp_recv_consumed[key][pi]);
            }
        }
    }
    delete p;
    return 0;
}

static inline int dispatch_parallel(RealitaTpPipe* p, int kind, int layer, int stage, bool first, const int* rows_arr, const int* off_arr) {
    const int tp = p->tp_size;
    for (int t = 0; t < tp; ++t) {
        if (rows_arr[t] > p->max_rows || rows_arr[t] <= 0) {
            fprintf(stderr, "[realita_nvfp4] invalid rows_arr[%d]=%d (max=%d)\n", t, rows_arr[t], p->max_rows);
            return -5;
        }
        p->job_rows[t] = rows_arr[t];
        p->job_offs[t] = off_arr[t];
    }
    p->job_kind = kind;
    p->job_layer = layer;
    p->job_stage = stage;
    p->job_first = first;
    p->job_rc.store(0, std::memory_order_relaxed);
    if (tp == 1) {
        CHECK_CUDA(cudaSetDevice(p->ranks[0].dev));
        if (kind == 1) {
            worker_run_gather_p1(p, 0);
            if (p->job_rc.load() == 0) worker_run_gather_p3(p, 0);
        } else {
            worker_run_rp_p1(p, 0);
            if (p->job_rc.load() == 0) worker_run_rp_p3(p, 0);
        }
        return p->job_rc.load();
    }
    for (int i = 0; i < 3; ++i) p->phase_done[i].store(0, std::memory_order_relaxed);
    p->epoch.fetch_add(1, std::memory_order_release);
    spin_wait_eq(p->phase_done[2], tp);
    return p->job_rc.load(std::memory_order_acquire);
}

int realita_tp_gather(void* pipe, int layer, int stage, const int* rows_arr, const int* off_arr) {
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    bool first = p->first_g;
    p->first_g = false;
    return dispatch_parallel(p, 1, layer, stage, first, rows_arr, off_arr);
}

int realita_tp_row_project(void* pipe, int layer, int key, const int* rows_arr, const int* off_arr) {
    auto* p = reinterpret_cast<RealitaTpPipe*>(pipe);
    bool first = p->first_rp[key];
    p->first_rp[key] = false;
    return dispatch_parallel(p, 2, layer, key, first, rows_arr, off_arr);
}


static inline int dispatch_dual_parallel(
    RealitaTpPipe* p0, RealitaTpPipe* p1,
    int kind, int layer, int stage,
    bool first0, bool first1,
    const int* rows0, const int* off0,
    const int* rows1, const int* off1
) {
    RealitaTpPipe* ps[2] = {p0, p1};
    bool firsts[2] = {first0, first1};
    const int* rs[2] = {rows0, rows1};
    const int* os[2] = {off0, off1};
    for (int k = 0; k < 2; ++k) {
        RealitaTpPipe* p = ps[k];
        const int tp = p->tp_size;
        for (int t = 0; t < tp; ++t) {
            if (rs[k][t] > p->max_rows || rs[k][t] <= 0) return -5;
            p->job_rows[t] = rs[k][t];
            p->job_offs[t] = os[k][t];
        }
        p->job_kind = kind;
        p->job_layer = layer;
        p->job_stage = stage;
        p->job_first = firsts[k];
        p->job_rc.store(0, std::memory_order_relaxed);
        for (int i = 0; i < 3; ++i) p->phase_done[i].store(0, std::memory_order_relaxed);
    }
    // Kick BOTH switches simultaneously!
    p0->epoch.fetch_add(1, std::memory_order_release);
    p1->epoch.fetch_add(1, std::memory_order_release);
    spin_wait_eq(p0->phase_done[2], p0->tp_size);
    spin_wait_eq(p1->phase_done[2], p1->tp_size);
    int rc0 = p0->job_rc.load(std::memory_order_acquire);
    int rc1 = p1->job_rc.load(std::memory_order_acquire);
    return rc0 ? rc0 : rc1;
}

int realita_tp_gather_dual(
    void* pipe0, void* pipe1, int layer, int stage,
    const int* rows0, const int* off0,
    const int* rows1, const int* off1
) {
    auto* p0 = reinterpret_cast<RealitaTpPipe*>(pipe0);
    auto* p1 = reinterpret_cast<RealitaTpPipe*>(pipe1);
    bool f0 = p0->first_g; p0->first_g = false;
    bool f1 = p1->first_g; p1->first_g = false;
    return dispatch_dual_parallel(p0, p1, 1, layer, stage, f0, f1, rows0, off0, rows1, off1);
}

int realita_tp_row_project_dual(
    void* pipe0, void* pipe1, int layer, int key,
    const int* rows0, const int* off0,
    const int* rows1, const int* off1
) {
    auto* p0 = reinterpret_cast<RealitaTpPipe*>(pipe0);
    auto* p1 = reinterpret_cast<RealitaTpPipe*>(pipe1);
    bool f0 = p0->first_rp[key]; p0->first_rp[key] = false;
    bool f1 = p1->first_rp[key]; p1->first_rp[key] = false;
    return dispatch_dual_parallel(p0, p1, 2, layer, key, f0, f1, rows0, off0, rows1, off1);
}

}  // extern "C"
