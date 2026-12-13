#pragma once
#include <cuda_runtime_api.h>
// BF16 row-major X[M,K], W[N,K]; Y[M,N] is BF16 or FP32. K must be divisible by 8.
extern "C" int h3_gemm_bf16(const void* x,const void* w,void* y,
                             int m,int n,int k,int output_fp32,cudaStream_t stream);
