#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>

// Q/K/V/output: contiguous BF16 [heads, tokens, 128]. State: FP32.
// The caller owns memory, current device, stream, and producer dependencies.
extern "C" {
int h3_attention_init(float* maximum, float* denominator, float* accumulator,
                      int heads, int queries, cudaStream_t stream);
int h3_attention_update(const void* query, const void* key, const void* value,
                        float* maximum, float* denominator, float* accumulator,
                        int heads, int queries, int keys, int offset, int count,
                        float scale, cudaStream_t stream);
int h3_attention_finalize(const float* denominator, const float* accumulator,
                          void* output, int heads, int queries, cudaStream_t stream);
int h3_attention_kernel_info(int* registers, int* shared_bytes);
int h3_enable_peer(int peer_device);
int h3_copy_peer_async(void* destination, int destination_device, const void* source,
                        int source_device, size_t bytes, cudaStream_t stream);
const char* h3_cuda_error(int status);
}
