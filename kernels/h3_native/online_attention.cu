#include "h3_attention.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math_constants.h>
#include <cmath>

namespace {
namespace wmma = nvcuda::wmma;
using BFloat = __nv_bfloat16;
constexpr int kDimension = 128;
constexpr int kQueryTile = 32;
constexpr int kKeyTile = 32;
constexpr int kThreads = 128;
constexpr int kBFloatElements = kQueryTile * kDimension + 2 * kKeyTile * kDimension
                                + kQueryTile * kKeyTile;
constexpr int kFloatElements = kQueryTile * kKeyTile + kQueryTile * kDimension
                               + 3 * kQueryTile;
constexpr int kSharedBytes = kBFloatElements * sizeof(BFloat) + kFloatElements * sizeof(float);
static_assert(kSharedBytes <= 48 * 1024);

bool valid_shape(int heads, int queries) {
    return heads > 0 && heads <= 65535 && queries > 0;
}

__global__ void initialize(float* maximum, float* denominator, float* accumulator,
                            size_t rows) {
    const size_t index = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (index < rows) {
        maximum[index] = -CUDART_INF_F;
        denominator[index] = 0.0f;
    }
    for (size_t element = index; element < rows * kDimension;
         element += size_t(gridDim.x) * blockDim.x) {
        accumulator[element] = 0.0f;
    }
}

// No scores matrix is written to global memory. Each CTA owns 32 query rows
// for one head and carries their online softmax state across the supplied KV range.
__global__ void update(const BFloat* query, const BFloat* key, const BFloat* value,
                        float* maximum, float* denominator, float* accumulator,
                        int queries, int keys, int offset, int count, float scale) {
    extern __shared__ __align__(32) unsigned char storage[];
    BFloat* q = reinterpret_cast<BFloat*>(storage);
    BFloat* k = q + kQueryTile * kDimension;
    BFloat* v = k + kKeyTile * kDimension;
    BFloat* probability = v + kKeyTile * kDimension;
    float* scores = reinterpret_cast<float*>(probability + kQueryTile * kKeyTile);
    float* output = scores + kQueryTile * kKeyTile;
    float* row_maximum = output + kQueryTile * kDimension;
    float* row_denominator = row_maximum + kQueryTile;
    float* rescale = row_denominator + kQueryTile;

    const int thread = threadIdx.x;
    const int warp = thread / 32;
    const int query_base = int(blockIdx.x) * kQueryTile;
    const int warp_row = (warp / 2) * 16;
    const int warp_column = (warp % 2) * 16;
    const size_t head_query = size_t(blockIdx.y) * queries;
    const size_t head_key = size_t(blockIdx.y) * keys;

    for (int index = thread; index < kQueryTile * kDimension; index += kThreads) {
        const int row = index / kDimension;
        const int column = index % kDimension;
        const size_t global = (head_query + query_base + row) * kDimension + column;
        q[index] = query_base + row < queries ? query[global] : __float2bfloat16(0.0f);
        output[index] = query_base + row < queries ? accumulator[global] : 0.0f;
    }
    if (thread < kQueryTile) {
        const bool valid = query_base + thread < queries;
        row_maximum[thread] = valid ? maximum[head_query + query_base + thread] : -CUDART_INF_F;
        row_denominator[thread] = valid ? denominator[head_query + query_base + thread] : 0.0f;
    }
    __syncthreads();

    for (int tile = 0; tile < count; tile += kKeyTile) {
        const int valid_keys = min(kKeyTile, count - tile);
        for (int index = thread; index < kKeyTile * kDimension; index += kThreads) {
            const int row = index / kDimension;
            const size_t global = (head_key + offset + tile + row) * kDimension + index % kDimension;
            k[index] = row < valid_keys ? key[global] : __float2bfloat16(0.0f);
            v[index] = row < valid_keys ? value[global] : __float2bfloat16(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_fragment;
        wmma::fill_fragment(score_fragment, 0.0f);
        for (int dimension = 0; dimension < kDimension; dimension += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::col_major> b;
            wmma::load_matrix_sync(a, q + warp_row * kDimension + dimension, kDimension);
            // Column-major [D, K] aliases the row-major [K, D] key tile.
            wmma::load_matrix_sync(b, k + warp_column * kDimension + dimension, kDimension);
            wmma::mma_sync(score_fragment, a, b, score_fragment);
        }
        wmma::store_matrix_sync(scores + warp_row * kKeyTile + warp_column,
                                score_fragment, kKeyTile, wmma::mem_row_major);
        __syncthreads();

        // Four adjacent lanes own one query row. Each shared state element has
        // a single writer; this also makes partial tiles safe under racecheck.
        const int row = thread / 4;
        const int row_lane = thread % 4;
        float local_maximum = -CUDART_INF_F;
        for (int column = row_lane; column < kKeyTile; column += 4) {
            const float score = column < valid_keys ? scores[row * kKeyTile + column] * scale
                                                     : -CUDART_INF_F;
            scores[row * kKeyTile + column] = score;
            local_maximum = fmaxf(local_maximum, score);
        }
        local_maximum = fmaxf(local_maximum, __shfl_xor_sync(0xffffffff, local_maximum, 1));
        local_maximum = fmaxf(local_maximum, __shfl_xor_sync(0xffffffff, local_maximum, 2));
        const float next_maximum = fmaxf(row_maximum[row], local_maximum);
        const float alpha = expf(row_maximum[row] - next_maximum);
        float local_sum = 0.0f;
        for (int column = row_lane; column < kKeyTile; column += 4) {
            const float p = expf(scores[row * kKeyTile + column] - next_maximum);
            probability[row * kKeyTile + column] = __float2bfloat16(p);
            local_sum += p;
        }
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, 1);
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, 2);
        // Shuffle rendezvous does not order shared-memory reads against the
        // single writer's next state. All lanes must finish reading first.
        __syncwarp();
        if (row_lane == 0) {
            rescale[row] = alpha;
            row_maximum[row] = next_maximum;
            row_denominator[row] = row_denominator[row] * alpha + local_sum;
        }
        __syncthreads();

        for (int index = thread; index < kQueryTile * kDimension; index += kThreads) {
            output[index] *= rescale[index / kDimension];
        }
        __syncthreads();

        for (int dimension_tile = warp % 2; dimension_tile < kDimension / 16;
             dimension_tile += 2) {
            const int dimension = dimension_tile * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> result;
            wmma::load_matrix_sync(result, output + warp_row * kDimension + dimension,
                                    kDimension, wmma::mem_row_major);
            for (int key_column = 0; key_column < kKeyTile; key_column += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::row_major> b;
                wmma::load_matrix_sync(a, probability + warp_row * kKeyTile + key_column, kKeyTile);
                wmma::load_matrix_sync(b, v + key_column * kDimension + dimension, kDimension);
                wmma::mma_sync(result, a, b, result);
            }
            wmma::store_matrix_sync(output + warp_row * kDimension + dimension,
                                    result, kDimension, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (int index = thread; index < kQueryTile * kDimension; index += kThreads) {
        const int row = index / kDimension;
        if (query_base + row < queries) {
            accumulator[(head_query + query_base + row) * kDimension + index % kDimension] = output[index];
        }
    }
    if (thread < kQueryTile && query_base + thread < queries) {
        maximum[head_query + query_base + thread] = row_maximum[thread];
        denominator[head_query + query_base + thread] = row_denominator[thread];
    }
}

__global__ void finalize(const float* denominator, const float* accumulator,
                          BFloat* output, size_t elements) {
    const size_t index = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (index < elements) {
        const float normalizer = denominator[index / kDimension];
        output[index] = __float2bfloat16(normalizer > 0.0f ? accumulator[index] / normalizer : 0.0f);
    }
}
}  // namespace

extern "C" int h3_attention_init(float* maximum, float* denominator, float* accumulator,
                                  int heads, int queries, cudaStream_t stream) {
    if (!maximum || !denominator || !accumulator || !valid_shape(heads, queries)) {
        return cudaErrorInvalidValue;
    }
    const size_t rows = size_t(heads) * queries;
    initialize<<<(rows + 255) / 256, 256, 0, stream>>>(maximum, denominator, accumulator, rows);
    return cudaGetLastError();
}

extern "C" int h3_attention_update(const void* query, const void* key, const void* value,
                                    float* maximum, float* denominator, float* accumulator,
                                    int heads, int queries, int keys, int offset, int count,
                                    float scale, cudaStream_t stream) {
    if (!query || !key || !value || !maximum || !denominator || !accumulator
        || !valid_shape(heads, queries) || keys < 0 || offset < 0 || count < 0
        || offset > keys || count > keys - offset || !std::isfinite(scale)) {
        return cudaErrorInvalidValue;
    }
    if (count == 0) return cudaSuccess;
    const dim3 grid((queries + kQueryTile - 1) / kQueryTile, heads);
    update<<<grid, kThreads, kSharedBytes, stream>>>(
        static_cast<const BFloat*>(query), static_cast<const BFloat*>(key),
        static_cast<const BFloat*>(value), maximum, denominator, accumulator,
        queries, keys, offset, count, scale);
    return cudaGetLastError();
}

extern "C" int h3_attention_finalize(const float* denominator, const float* accumulator,
                                      void* output, int heads, int queries, cudaStream_t stream) {
    if (!denominator || !accumulator || !output || !valid_shape(heads, queries)) {
        return cudaErrorInvalidValue;
    }
    const size_t elements = size_t(heads) * queries * kDimension;
    finalize<<<(elements + 255) / 256, 256, 0, stream>>>(
        denominator, accumulator, static_cast<BFloat*>(output), elements);
    return cudaGetLastError();
}

extern "C" int h3_attention_kernel_info(int* registers, int* shared_bytes) {
    if (!registers || !shared_bytes) return cudaErrorInvalidValue;
    cudaFuncAttributes attributes;
    const cudaError_t status = cudaFuncGetAttributes(&attributes, update);
    if (status != cudaSuccess) return status;
    *registers = attributes.numRegs;
    *shared_bytes = kSharedBytes;
    return cudaSuccess;
}

extern "C" const char* h3_cuda_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}
