#pragma once
#include <cuda_runtime_api.h>
#include <stdint.h>
extern "C" {
int h3_silu_cast(const float*,void*,int,cudaStream_t);
int h3_bias_cast(const float*,const void*,void*,int,int,cudaStream_t);
int h3_norm_mod(const void*,const void*,const void*,const int64_t*,void*,int,int,int,float,cudaStream_t);
int h3_qkv_pack(const void*,const void*,const void*,const void*,const void*,void*,void*,void*,int,int,float,cudaStream_t);
int h3_unpack_heads(const void*,void*,int,int,cudaStream_t);
int h3_swiglu(const void*,void*,int,int,cudaStream_t);
int h3_reduce_residual4(const float*,const float*,const void*,const void*,const int64_t*,void*,int,int,int,int,cudaStream_t);
int h3_channel_gather4(const void*,void*,int,int,cudaStream_t);
int h3_local_residual(const float*,const void*,const void*,const int64_t*,void*,int,int,int,cudaStream_t);
}
