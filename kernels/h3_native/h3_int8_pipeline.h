#pragma once
#include <cuda_runtime_api.h>
#include <stdint.h>

// Host descriptors only. The caller owns all device buffers and weights.
struct Int8TileRank {
    int device, m, rows, offset, rank, padded_rank;
    float alpha;
    int reserved;
    const void* input;
    void* source_q;
    float* source_s;
    float* maxima;
    void* full_q;
    float* full_s;
    void* tiles;
    const void* weight;
    const float* weight_s;
    const void* lora_a;
    const float* lora_as;
    const void* lora_b;
    const float* lora_bs;
    void* z;
    void* zq;
    float* zs;
    void* projection;
    void* activation;
    const void* residual;
    const void* modulation;
    const int64_t* indices;
    void* output;
    cudaStream_t compute, copy;
    cudaEvent_t producer, complete;
};

extern "C" {
int h3_int8_create(int tile, int maximum_rows, void** context);
int h3_int8_destroy(void* context); // Caller synchronizes all consumers first.
int h3_int8_gather(void* context, Int8TileRank* ranks, int stage);
int h3_int8_project(void* context, Int8TileRank* ranks, int stage);
int h3_int8_rot_max(const void*, float*, int, int, cudaStream_t);
int h3_int8_merge_scale(const float*, float*, int, cudaStream_t);
int h3_int8_quant_shared(const void*, void*, const float*, int, int, cudaStream_t);
int h3_int8_gather_q(const void*, void*, int, int, int, int, cudaStream_t);
}
