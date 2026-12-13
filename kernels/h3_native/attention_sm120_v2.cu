// Independent SM120 experiment, dense noncausal BF16 attention D128.
// Explicit mma.sync register mapping follows the NVIDIA PTX ISA m16n8k16 contract.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>
#include <cmath>
#include "h3_attention_v2.h"

namespace {
using BF=__nv_bfloat16;
#ifndef H3_V2_BQ
#define H3_V2_BQ 64
#endif
constexpr int BQ=H3_V2_BQ, BK=64, D=128, Threads=BQ*2;
#ifndef H3_V2_Q_REGISTERS
#define H3_V2_Q_REGISTERS 0
#endif
#ifndef H3_V2_ASYNC
#define H3_V2_ASYNC 0
#endif
#ifndef H3_V2_FAST_EXP
#define H3_V2_FAST_EXP 0
#endif
#ifndef H3_V2_LDMATRIX
#define H3_V2_LDMATRIX 0
#endif
#ifndef H3_V2_SWIZZLE
#define H3_V2_SWIZZLE 1
#endif
#ifndef H3_V2_CARVEOUT
#define H3_V2_CARVEOUT 100
#endif
__device__ __forceinline__ int shared_index(int row,int col,int stride) {
    return row*stride+(H3_V2_SWIZZLE ? (col^((row&7)*8)) : col);
}
#ifndef H3_V2_P_REGISTERS
#define H3_V2_P_REGISTERS 0
#endif
#ifndef H3_V2_SKIP_UNIT_RESCALE
#define H3_V2_SKIP_UNIT_RESCALE 0
#endif
#ifndef H3_V2_PACK_PROB
#define H3_V2_PACK_PROB 0
#endif
#ifndef H3_V2_ONE_BARRIER
#define H3_V2_ONE_BARRIER 0
#endif
constexpr int Shared=((H3_V2_Q_REGISTERS?0:BQ*D)+2*BK*D*(H3_V2_ASYNC?2:1)+(H3_V2_P_REGISTERS?0:BQ*BK))*2;

__device__ __forceinline__ void prefetch_kv(BF* k,BF* v,const BF* key,const BF* value,
                                           size_t head,int keys,int offset) {
    for(int i=threadIdx.x;i<BK*D/8;i+=Threads) {
        int row=i*8/D,col=i*8%D,bytes=offset+row<keys?16:0;
        uint32_t ks=uint32_t(__cvta_generic_to_shared(k+shared_index(row,col,D)));
        uint32_t vs=uint32_t(__cvta_generic_to_shared(v+shared_index(row,col,D)));
        const BF* kg=key+head+size_t(offset+row)*D+col;
        const BF* vg=value+head+size_t(offset+row)*D+col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(ks),"l"(kg),"r"(bytes));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(vs),"l"(vg),"r"(bytes));
    }
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ uint32_t pair(BF a,BF b) {
    return uint32_t(__bfloat16_as_ushort(a)) | (uint32_t(__bfloat16_as_ushort(b))<<16);
}
__device__ __forceinline__ uint32_t probability_pair(float low,float high) {
    uint32_t packed;
    // Same round-to-nearest-even conversion as two scalar BF16 conversions.
    // PTX's first source occupies the high half, matching CUDA's BF16x2 intrinsic.
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(low),"f"(high));
    return packed;
}
__device__ __forceinline__ uint32_t read_pair(const BF* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
__device__ __forceinline__ float exponential(float x) {
    return H3_V2_FAST_EXP?__expf(x):expf(x);
}
__device__ __forceinline__ void load_b_col(uint32_t* b,const BF* p) {
    uint32_t address=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 :"=r"(b[0]),"=r"(b[1]):"r"(address));
}
__device__ __forceinline__ void load_b_row(uint32_t* b,const BF* p) {
    uint32_t address=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 :"=r"(b[0]),"=r"(b[1]):"r"(address));
}
__device__ __forceinline__ void load_a_row(uint32_t* a,const BF* p) {
    uint32_t address=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(address));
}
__device__ __forceinline__ void mma(float* c,const uint32_t* a,const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ float max4(float x) {
    x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
}
__device__ __forceinline__ float sum4(float x) {
    x+=__shfl_xor_sync(0xffffffff,x,1);
    return x+__shfl_xor_sync(0xffffffff,x,2);
}

template<bool Partial>
__global__ void attention(const BF* query,const BF* key,const BF* value,BF* result,
                          float* partial_output,float* logsumexp,
                          int queries,int keys,float scale) {
    extern __shared__ __align__(16) unsigned char raw[];
    BF* q=reinterpret_cast<BF*>(raw);
    BF* kvbase=q+(H3_V2_Q_REGISTERS?0:BQ*D);
    BF* p=kvbase+2*BK*D*(H3_V2_ASYNC?2:1);
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int row0=warp*16+lane/4,row1=row0+8,part=lane%4;
    const int qbase=blockIdx.x*BQ;
    const size_t qhead=size_t(blockIdx.y)*queries*D,khead=size_t(blockIdx.y)*keys*D;
    #if H3_V2_Q_REGISTERS
    uint32_t qregs[8][4];
    #pragma unroll
    for(int dim=0;dim<D;dim+=16) {
        const int col=dim+2*part;
        qregs[dim/16][0]=qbase+row0<queries?read_pair(query+qhead+size_t(qbase+row0)*D+col):0;
        qregs[dim/16][1]=qbase+row1<queries?read_pair(query+qhead+size_t(qbase+row1)*D+col):0;
        qregs[dim/16][2]=qbase+row0<queries?read_pair(query+qhead+size_t(qbase+row0)*D+col+8):0;
        qregs[dim/16][3]=qbase+row1<queries?read_pair(query+qhead+size_t(qbase+row1)*D+col+8):0;
    }
    #else
    for(int i=tid;i<BQ*D;i+=Threads) {
        int row=i/D;
        q[shared_index(i/D,i%D,D)]=qbase+row<queries ? query[qhead+size_t(qbase+row)*D+i%D] : __float2bfloat16(0);
    }
    #endif
    float output[16][4]={};
    float maximum[2]={-CUDART_INF_F,-CUDART_INF_F},denominator[2]={0,0};
    __syncthreads();
    #if H3_V2_ASYNC
    prefetch_kv(kvbase,kvbase+BK*D,key,value,khead,keys,0);
    #endif
    for(int offset=0;offset<keys;offset+=BK) {
        BF* k=kvbase+(H3_V2_ASYNC?((offset/BK)&1)*2*BK*D:0);
        BF* v=k+BK*D;
        #if H3_V2_ASYNC
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if(offset+BK<keys) {
            BF* next=kvbase+(((offset/BK)+1)&1)*2*BK*D;
            prefetch_kv(next,next+BK*D,key,value,khead,keys,offset+BK);
        }
        #else
        for(int i=tid;i<BK*D;i+=Threads) {
            int row=i/D;
            k[shared_index(i/D,i%D,D)]=offset+row<keys ? key[khead+size_t(offset+row)*D+i%D] : __float2bfloat16(0);
            v[shared_index(i/D,i%D,D)]=offset+row<keys ? value[khead+size_t(offset+row)*D+i%D] : __float2bfloat16(0);
        }
        __syncthreads();
        #endif
        float scores[8][4]={};
        #pragma unroll
        for(int dim=0;dim<D;dim+=16) {
            const int col=dim+2*part;
            #if H3_V2_Q_REGISTERS
            uint32_t a[4]={qregs[dim/16][0],qregs[dim/16][1],qregs[dim/16][2],qregs[dim/16][3]};
            #else
            uint32_t a[4]={read_pair(q+shared_index(row0,col,D)),read_pair(q+shared_index(row1,col,D)),
                           read_pair(q+shared_index(row0,col+8,D)),read_pair(q+shared_index(row1,col+8,D))};
            #endif
            #pragma unroll
            for(int tile=0;tile<8;++tile) {
                const int keyrow=tile*8+lane/4;
                #if H3_V2_LDMATRIX
                uint32_t b[2];
                load_b_col(b,k+shared_index(tile*8+lane%8,dim+((lane/8)%2)*8,D));
                #else
                uint32_t b[2]={read_pair(k+shared_index(keyrow,col,D)),read_pair(k+shared_index(keyrow,col+8,D))};
                #endif
                mma(scores[tile],a,b);
            }
        }
        float next[2]={-CUDART_INF_F,-CUDART_INF_F};
        #pragma unroll
        for(int tile=0;tile<8;++tile) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                const int column=tile*8+part*2+(j&1);
                scores[tile][j]=offset+column<keys ? scores[tile][j]*scale : -CUDART_INF_F;
                next[j/2]=fmaxf(next[j/2],scores[tile][j]);
            }
        }
        next[0]=fmaxf(maximum[0],max4(next[0]));next[1]=fmaxf(maximum[1],max4(next[1]));
        const float alpha0=exponential(maximum[0]-next[0]),alpha1=exponential(maximum[1]-next[1]);
        float total[2]={0,0};
        #if H3_V2_P_REGISTERS
        // MMA C fragment rows/columns map directly to the next MMA A fragment.
        // Each pair of 16x8 C tiles forms one 16x16 A tile; no cross-lane exchange.
        uint32_t probabilities[BK/16][4];
        #endif
        #pragma unroll
        for(int tile=0;tile<8;++tile) {
            #if H3_V2_P_REGISTERS
            #if H3_V2_PACK_PROB
            float rounded[4];
            #else
            BF rounded[4];
            #endif
            #endif
            #pragma unroll
            for(int j=0;j<4;++j) {
                float prob=exponential(scores[tile][j]-next[j/2]);
                total[j/2]+=prob;
                #if H3_V2_P_REGISTERS
                #if H3_V2_PACK_PROB
                rounded[j]=prob;
                #else
                rounded[j]=__float2bfloat16(prob);
                #endif
                #else
                p[shared_index(j<2?row0:row1,tile*8+part*2+(j&1),BK)]=__float2bfloat16(prob);
                #endif
            }
            #if H3_V2_P_REGISTERS
            #if H3_V2_PACK_PROB
            probabilities[tile/2][(tile%2)*2]=probability_pair(rounded[0],rounded[1]);
            probabilities[tile/2][(tile%2)*2+1]=probability_pair(rounded[2],rounded[3]);
            #else
            probabilities[tile/2][(tile%2)*2]=pair(rounded[0],rounded[1]);
            probabilities[tile/2][(tile%2)*2+1]=pair(rounded[2],rounded[3]);
            #endif
            #endif
        }
        denominator[0]=denominator[0]*alpha0+sum4(total[0]);
        denominator[1]=denominator[1]*alpha1+sum4(total[1]);
        maximum[0]=next[0];maximum[1]=next[1];
        #if H3_V2_SKIP_UNIT_RESCALE
        // No reduction/rounding change: multiplying a finite FP32 value by one
        // is an identity. Rows that change maximum keep the original rescale.
        if(alpha0!=1.0f || alpha1!=1.0f) {
        #endif
        #pragma unroll
        for(int tile=0;tile<16;++tile) {
            output[tile][0]*=alpha0;output[tile][1]*=alpha0;
            output[tile][2]*=alpha1;output[tile][3]*=alpha1;
        }
        #if H3_V2_SKIP_UNIT_RESCALE
        }
        #endif
        #if !H3_V2_P_REGISTERS
        __syncthreads();
        #endif
        #pragma unroll
        for(int ktile=0;ktile<BK;ktile+=16) {
            const int col=ktile+2*part;
            #if H3_V2_P_REGISTERS
            const uint32_t* a=probabilities[ktile/16];
            #elif H3_V2_LDMATRIX
            uint32_t a[4];
            load_a_row(a,p+shared_index(warp*16+lane%16,ktile+(lane/16)*8,BK));
            #else
            uint32_t a[4]={read_pair(p+shared_index(row0,col,BK)),read_pair(p+shared_index(row1,col,BK)),
                           read_pair(p+shared_index(row0,col+8,BK)),read_pair(p+shared_index(row1,col+8,BK))};
            #endif
            #pragma unroll
            for(int tile=0;tile<16;++tile) {
                const int dim=tile*8+lane/4;
                #if H3_V2_LDMATRIX
                uint32_t b[2];
                load_b_row(b,v+shared_index(ktile+lane%16,tile*8,D));
                #else
                uint32_t b[2]={pair(v[shared_index(col,dim,D)],v[shared_index(col+1,dim,D)]),
                               pair(v[shared_index(col+8,dim,D)],v[shared_index(col+9,dim,D)])};
                #endif
                mma(output[tile],a,b);
            }
        }
        // In the register-P double-buffer path, the next iteration's barrier
        // follows cp.async.wait and precedes any overwrite of this KV buffer.
        // It already joins every current PV consumer; the final iteration has
        // no shared-memory successor. Single-buffer/shared-P paths retain it.
        #if !(H3_V2_ONE_BARRIER && H3_V2_ASYNC && H3_V2_P_REGISTERS)
        __syncthreads();
        #endif
    }
    #pragma unroll
    for(int tile=0;tile<16;++tile) {
        const int dim=tile*8+2*part;
        if(qbase+row0<queries) {
            if constexpr(Partial) {
                partial_output[qhead+size_t(qbase+row0)*D+dim]=output[tile][0]/denominator[0];
                partial_output[qhead+size_t(qbase+row0)*D+dim+1]=output[tile][1]/denominator[0];
            } else {
                result[qhead+size_t(qbase+row0)*D+dim]=__float2bfloat16(output[tile][0]/denominator[0]);
                result[qhead+size_t(qbase+row0)*D+dim+1]=__float2bfloat16(output[tile][1]/denominator[0]);
            }
        }
        if(qbase+row1<queries) {
            if constexpr(Partial) {
                partial_output[qhead+size_t(qbase+row1)*D+dim]=output[tile][2]/denominator[1];
                partial_output[qhead+size_t(qbase+row1)*D+dim+1]=output[tile][3]/denominator[1];
            } else {
                result[qhead+size_t(qbase+row1)*D+dim]=__float2bfloat16(output[tile][2]/denominator[1]);
                result[qhead+size_t(qbase+row1)*D+dim+1]=__float2bfloat16(output[tile][3]/denominator[1]);
            }
        }
    }
    if constexpr(Partial) {
        if(part==0) {
            if(qbase+row0<queries)logsumexp[size_t(blockIdx.y)*queries+qbase+row0]=maximum[0]+logf(denominator[0]);
            if(qbase+row1<queries)logsumexp[size_t(blockIdx.y)*queries+qbase+row1]=maximum[1]+logf(denominator[1]);
        }
    }
}

__global__ void merge(const float* a,const float* b,const float* la,const float* lb,BF* output,size_t rows) {
    size_t row=size_t(blockIdx.x)*8+threadIdx.x/32;
    if(row>=rows)return;
    int lane=threadIdx.x%32;float wa=0,wb=0;
    if(lane==0) {
        float m=fmaxf(la[row],lb[row]);wa=expf(la[row]-m);wb=expf(lb[row]-m);
        float inverse=1/(wa+wb);wa*=inverse;wb*=inverse;
    }
    wa=__shfl_sync(0xffffffff,wa,0);wb=__shfl_sync(0xffffffff,wb,0);
    #pragma unroll
    for(int d=lane;d<D;d+=32)output[row*D+d]=__float2bfloat16(wa*a[row*D+d]+wb*b[row*D+d]);
}
}
extern "C" int h3_attention_v2(const void* q,const void* k,const void* v,void* out,
                                int heads,int queries,int keys,float scale,cudaStream_t stream) {
    if(!q||!k||!v||!out||heads<1||heads>65535||queries<1||keys<1||!std::isfinite(scale))return cudaErrorInvalidValue;
    cudaError_t status=cudaFuncSetAttribute(attention<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,Shared);
    if(status!=cudaSuccess)return status;
    status=cudaFuncSetAttribute(attention<false>,cudaFuncAttributePreferredSharedMemoryCarveout,H3_V2_CARVEOUT);
    if(status!=cudaSuccess)return status;
    attention<false><<<dim3((queries+BQ-1)/BQ,heads),Threads,Shared,stream>>>(
        static_cast<const BF*>(q),static_cast<const BF*>(k),static_cast<const BF*>(v),
        static_cast<BF*>(out),nullptr,nullptr,queries,keys,scale);
    return cudaGetLastError();
}
extern "C" int h3_attention_v2_info(int* registers,int* shared) {
    if(!registers||!shared)return cudaErrorInvalidValue;
    cudaFuncAttributes a;cudaError_t e=cudaFuncGetAttributes(&a,attention<false>);
    if(e==cudaSuccess) {*registers=a.numRegs;*shared=Shared;}
    return e;
}
extern "C" int h3_attention_v2_partial(const void* q,const void* k,const void* v,float* out,float* lse,
                                int heads,int queries,int keys,float scale,cudaStream_t stream) {
    if(!q||!k||!v||!out||!lse||heads<1||heads>65535||queries<1||keys<1||!std::isfinite(scale))return cudaErrorInvalidValue;
    cudaError_t e=cudaFuncSetAttribute(attention<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,Shared);
    if(e!=cudaSuccess)return e;
    e=cudaFuncSetAttribute(attention<true>,cudaFuncAttributePreferredSharedMemoryCarveout,H3_V2_CARVEOUT);
    if(e!=cudaSuccess)return e;
    attention<true><<<dim3((queries+BQ-1)/BQ,heads),Threads,Shared,stream>>>(
        static_cast<const BF*>(q),static_cast<const BF*>(k),static_cast<const BF*>(v),
        nullptr,out,lse,queries,keys,scale);
    return cudaGetLastError();
}
extern "C" int h3_attention_v2_merge(const float* a,const float* b,const float* la,const float* lb,
                                     void* out,int heads,int queries,cudaStream_t stream) {
    if(!a||!b||!la||!lb||!out||heads<1||queries<1)return cudaErrorInvalidValue;
    size_t rows=size_t(heads)*queries;
    merge<<<(rows+7)/8,256,0,stream>>>(a,b,la,lb,static_cast<BF*>(out),rows);
    return cudaGetLastError();
}
