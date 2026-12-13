#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cmath>
#include "h3_fused_ops.h"

namespace {
using BF=__nv_bfloat16;
__device__ __forceinline__ float bf(float x){return __bfloat162float(__float2bfloat16(x));}
__device__ __forceinline__ float warp_sum(float x) {
    for(int offset=16;offset;offset/=2)x+=__shfl_down_sync(0xffffffff,x,offset);
    return x;
}
__global__ void silu_cast(const float* input,BF* out,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count){float x=input[i];out[i]=__float2bfloat16(x/(1+expf(-x)));}
}
__global__ void bias_cast(const float* input,const BF* bias,BF* out,int rows,int columns) {
    size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
    if(i<size_t(rows)*columns)out[i]=__float2bfloat16(input[i]+__bfloat162float(bias[i%columns]));
}
__global__ void norm_mod(const BF* input,const BF* weight,const BF* table,const int64_t* indices,
                          BF* output,int hidden,int kind,float eps) {
    __shared__ float sums[8];
    int row=blockIdx.x,tid=threadIdx.x;float sum=0;
    for(int c=tid;c<hidden;c+=256) {float x=__bfloat162float(input[size_t(row)*hidden+c]);sum+=x*x;}
    sum=warp_sum(sum);if(tid%32==0)sums[tid/32]=sum;__syncthreads();
    if(tid<32){sum=tid<8?sums[tid]:0;sum=warp_sum(sum);if(tid==0)sums[0]=rsqrtf(sum/hidden+eps);}
    __syncthreads();float inv=sums[0];size_t table_base=size_t(indices[row])*6*hidden;
    for(int c=tid;c<hidden;c+=256) {
        float x=__bfloat162float(input[size_t(row)*hidden+c]);
        float norm=bf((x*inv)*__bfloat162float(weight[c]));
        float scale=bf(1+__bfloat162float(table[table_base+(kind+1)*hidden+c]));
        float shift=__bfloat162float(table[table_base+kind*hidden+c]);
        output[size_t(row)*hidden+c]=__float2bfloat16(bf(norm*scale)+shift);
    }
}
__global__ void qkv_pack(const BF* input,const BF* qw,const BF* kw,const BF* cosine,const BF* sine,
                          BF* q,BF* k,BF* v,int tokens,int heads,float eps) {
    __shared__ float sums_q[4],sums_k[4];
    __shared__ BF qnorm[128],knorm[128];
    int token=blockIdx.x,head=blockIdx.y,d=threadIdx.x;
    size_t base=(size_t(token)*3*heads+head)*128;
    float qx=__bfloat162float(input[base+d]),kx=__bfloat162float(input[base+heads*128+d]);
    float sq=warp_sum(qx*qx),sk=warp_sum(kx*kx);
    if(d%32==0){sums_q[d/32]=sq;sums_k[d/32]=sk;}__syncthreads();
    if(d<32) {
        sq=warp_sum(d<4?sums_q[d]:0);sk=warp_sum(d<4?sums_k[d]:0);
        if(d==0){sums_q[0]=rsqrtf(sq/128+eps);sums_k[0]=rsqrtf(sk/128+eps);}
    }
    __syncthreads();
    qnorm[d]=__float2bfloat16((qx*sums_q[0])*__bfloat162float(qw[d]));
    knorm[d]=__float2bfloat16((kx*sums_k[0])*__bfloat162float(kw[d]));
    __syncthreads();
    float qo=__bfloat162float(qnorm[d]),ko=__bfloat162float(knorm[d]);
    if(d<96) {
        int partner=d<48?d+48:d-48;float sign=d<48?-1.f:1.f;
        float c=__bfloat162float(cosine[size_t(token)*96+d]),s=__bfloat162float(sine[size_t(token)*96+d]);
        qo=bf(bf(qo*c)+bf(sign*__bfloat162float(qnorm[partner])*s));
        ko=bf(bf(ko*c)+bf(sign*__bfloat162float(knorm[partner])*s));
    }
    size_t target=(size_t(head)*tokens+token)*128+d;
    q[target]=__float2bfloat16(qo);k[target]=__float2bfloat16(ko);v[target]=input[base+2*heads*128+d];
}
__global__ void unpack_heads(const BF* input,BF* output,size_t count,int tokens,int heads) {
    size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
    if(i<count) {
        int d=i%128,head=(i/128)%heads;size_t token=i/(128*heads);
        output[i]=input[(size_t(head)*tokens+token)*128+d];
    }
}
__global__ void swiglu(const BF* input,BF* output,size_t count,int channels) {
    size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
    if(i<count) {
        size_t row=i/channels;int col=i%channels;
        float up=__bfloat162float(input[row*2*channels+col]);
        float gate=__bfloat162float(input[row*2*channels+channels+col]);
        float act=bf(gate/(1+expf(-gate)));output[i]=__float2bfloat16(up*act);
    }
}
__global__ void channel_gather4(const BF* input,BF* output,size_t count,int rows,int channels) {
    size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
    if(i<count) {
        size_t row=i/(4*channels);int col=i%(4*channels);
        output[i]=input[(size_t(col/channels)*rows+row)*channels+col%channels];
    }
}
__global__ void local_residual(const float* input,const BF* residual,const BF* table,
                              const int64_t* indices,BF* output,size_t count,int hidden,int gate) {
    size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
    if(i<count) {
        size_t row=i/hidden;int col=i%hidden;
        float g=__bfloat162float(table[(size_t(indices[row])*6+gate)*hidden+col]);
        output[i]=__float2bfloat16(__bfloat162float(residual[i])+bf(g*bf(input[i])));
    }
}
__global__ void reduce_residual(const float* own,const float* scratch,const BF* residual,
              const BF* table,const int64_t* indices,BF* output,size_t count,int hidden,int local,int gate) {
    size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
    if(i<count) {
        float total=own[i];
        #pragma unroll
        for(int source=0;source<4;++source)if(source!=local)total+=scratch[size_t(source)*count+i];
        size_t row=i/hidden;int c=i%hidden;
        float g=__bfloat162float(table[(size_t(indices[row])*6+gate)*hidden+c]);
        output[i]=__float2bfloat16(__bfloat162float(residual[i])+bf(g*bf(total)));
    }
}
}
extern "C" {
int h3_silu_cast(const float* x,void* y,int n,cudaStream_t s) {
    if(!x||!y||n<1)return cudaErrorInvalidValue;
    silu_cast<<<(n+255)/256,256,0,s>>>(x,static_cast<BF*>(y),n);return cudaGetLastError();
}
int h3_bias_cast(const float* x,const void* b,void* y,int rows,int cols,cudaStream_t s) {
    if(!x||!b||!y||rows<1||cols<1)return cudaErrorInvalidValue;
    bias_cast<<<(size_t(rows)*cols+255)/256,256,0,s>>>(x,static_cast<const BF*>(b),static_cast<BF*>(y),rows,cols);return cudaGetLastError();
}
int h3_norm_mod(const void* x,const void* w,const void* table,const int64_t* indices,void* y,
                 int rows,int hidden,int kind,float eps,cudaStream_t s) {
    if(!x||!w||!table||!indices||!y||rows<1||hidden<1||(kind!=0&&kind!=3)||eps<=0)return cudaErrorInvalidValue;
    norm_mod<<<rows,256,0,s>>>(static_cast<const BF*>(x),static_cast<const BF*>(w),static_cast<const BF*>(table),indices,
                             static_cast<BF*>(y),hidden,kind,eps);return cudaGetLastError();
}
int h3_qkv_pack(const void* x,const void* qw,const void* kw,const void* cosine,const void* sine,
                 void* q,void* k,void* v,int tokens,int heads,float eps,cudaStream_t s) {
    if(!x||!qw||!kw||!cosine||!sine||!q||!k||!v||tokens<1||heads<1||eps<=0)return cudaErrorInvalidValue;
    qkv_pack<<<dim3(tokens,heads),128,0,s>>>(static_cast<const BF*>(x),static_cast<const BF*>(qw),static_cast<const BF*>(kw),
        static_cast<const BF*>(cosine),static_cast<const BF*>(sine),static_cast<BF*>(q),static_cast<BF*>(k),static_cast<BF*>(v),tokens,heads,eps);
    return cudaGetLastError();
}
int h3_unpack_heads(const void* x,void* y,int tokens,int heads,cudaStream_t s) {
    if(!x||!y||tokens<1||heads<1)return cudaErrorInvalidValue;
    size_t n=size_t(tokens)*heads*128;
    unpack_heads<<<(n+255)/256,256,0,s>>>(static_cast<const BF*>(x),static_cast<BF*>(y),n,tokens,heads);return cudaGetLastError();
}
int h3_swiglu(const void* x,void* y,int rows,int channels,cudaStream_t s) {
    if(!x||!y||rows<1||channels<1)return cudaErrorInvalidValue;
    size_t n=size_t(rows)*channels;
    swiglu<<<(n+255)/256,256,0,s>>>(static_cast<const BF*>(x),static_cast<BF*>(y),n,channels);return cudaGetLastError();
}
int h3_reduce_residual4(const float* own,const float* scratch,const void* residual,const void* table,
             const int64_t* indices,void* y,int rows,int hidden,int local,int gate,cudaStream_t s) {
    if(!own||!scratch||!residual||!table||!indices||!y||rows<1||hidden<1||local<0||local>3||(gate!=2&&gate!=5))return cudaErrorInvalidValue;
    size_t n=size_t(rows)*hidden;
    reduce_residual<<<(n+255)/256,256,0,s>>>(own,scratch,static_cast<const BF*>(residual),static_cast<const BF*>(table),indices,
                  static_cast<BF*>(y),n,hidden,local,gate);return cudaGetLastError();
}
int h3_channel_gather4(const void* x,void* y,int rows,int channels,cudaStream_t s) {
    if(!x||!y||rows<1||channels<1)return cudaErrorInvalidValue;
    size_t count=size_t(rows)*4*channels;
    channel_gather4<<<(count+255)/256,256,0,s>>>(static_cast<const BF*>(x),static_cast<BF*>(y),count,rows,channels);
    return cudaGetLastError();
}
int h3_local_residual(const float* x,const void* residual,const void* table,const int64_t* indices,
                      void* y,int rows,int hidden,int gate,cudaStream_t s) {
    if(!x||!residual||!table||!indices||!y||rows<1||hidden<1||(gate!=2&&gate!=5))return cudaErrorInvalidValue;
    size_t count=size_t(rows)*hidden;
    local_residual<<<(count+255)/256,256,0,s>>>(x,static_cast<const BF*>(residual),static_cast<const BF*>(table),
        indices,static_cast<BF*>(y),count,hidden,gate);
    return cudaGetLastError();
}
}
