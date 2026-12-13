#pragma once
#include <cuda_runtime_api.h>

// Experimental resident-KV core. BF16 contiguous [heads,tokens,128], distinct buffers.
// No allocation or whole-device synchronization; returns CUDA enqueue status.
extern "C" {
int h3_attention_v2(const void* query,const void* key,const void* value,void* output,
                    int heads,int queries,int keys,float scale,cudaStream_t stream);
int h3_attention_v2_info(int* registers,int* dynamic_shared_bytes);
int h3_attention_v2_partial(const void* query,const void* key,const void* value,
                    float* normalized_output,float* logsumexp,int heads,int queries,int keys,
                    float scale,cudaStream_t stream);
int h3_attention_v2_merge(const float* output_a,const float* output_b,
                    const float* logsumexp_a,const float* logsumexp_b,void* output,
                    int heads,int queries,cudaStream_t stream);
}
