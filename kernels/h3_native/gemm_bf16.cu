#include "h3_gemm.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {
using BF=__nv_bfloat16;
#ifndef H3_GEMM_BK
#define H3_GEMM_BK 64
#endif
#ifndef H3_GEMM_BM
#define H3_GEMM_BM 128
#endif
#ifndef H3_GEMM_BN
#define H3_GEMM_BN 128
#endif
constexpr int BM=H3_GEMM_BM,BN=H3_GEMM_BN,BK=H3_GEMM_BK;
constexpr int WarpCols=BN/64,Threads=(BM/32)*WarpCols*32,Shared=2*(BM+BN)*BK*2;
static_assert(BM%32==0 && BN%64==0 && Threads<=1024);
__device__ __forceinline__ int layout(int row,int col) {return (row*BK+col)^((row&7)*8);}
__device__ __forceinline__ void load_a(uint32_t* a,const BF* p) {
    uint32_t address=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(address));
}
__device__ __forceinline__ void load_b(uint32_t* b,const BF* p) {
    uint32_t address=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        :"=r"(b[0]),"=r"(b[1]):"r"(address));
}
__device__ __forceinline__ void mma(float* c,const uint32_t* a,const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
      :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ void prefetch(BF* a,BF* b,const BF* x,const BF* w,
                                         int m,int n,int k,int row_base,int col_base,int offset) {
    #if H3_GEMM_BM == H3_GEMM_BN
    for(int i=threadIdx.x;i<BM*BK/8;i+=Threads) {
        int row=i*8/BK,col=i*8%BK;
        int remaining=max(0,min(8,k-offset-col));
        int bytes_a=row_base+row<m?remaining*2:0;
        int bytes_b=col_base+row<n?remaining*2:0;
        uint32_t as=uint32_t(__cvta_generic_to_shared(a+layout(row,col)));
        uint32_t bs=uint32_t(__cvta_generic_to_shared(b+layout(row,col)));
        const BF* ax=x+size_t(row_base+row)*k+offset+col;
        const BF* bw=w+size_t(col_base+row)*k+offset+col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(as),"l"(ax),"r"(bytes_a));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(bs),"l"(bw),"r"(bytes_b));
    }
    #else
    // Independent A/B extents permit rectangular output tiles. Preserve K order.
    for(int i=threadIdx.x;i<BM*BK/8;i+=Threads) {
        int row=i*8/BK,col=i*8%BK;
        int remaining=max(0,min(8,k-offset-col));
        int bytes=row_base+row<m?remaining*2:0;
        uint32_t address=uint32_t(__cvta_generic_to_shared(a+layout(row,col)));
        const BF* source=x+size_t(row_base+row)*k+offset+col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(address),"l"(source),"r"(bytes));
    }
    for(int i=threadIdx.x;i<BN*BK/8;i+=Threads) {
        int row=i*8/BK,col=i*8%BK;
        int remaining=max(0,min(8,k-offset-col));
        int bytes=col_base+row<n?remaining*2:0;
        uint32_t address=uint32_t(__cvta_generic_to_shared(b+layout(row,col)));
        const BF* source=w+size_t(col_base+row)*k+offset+col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(address),"l"(source),"r"(bytes));
    }
    #endif
    asm volatile("cp.async.commit_group;");
}
template<bool FloatOutput>
__global__ void gemm(const BF* x,const BF* w,void* out,int m,int n,int k) {
    extern __shared__ __align__(16) unsigned char raw[];
    BF* storage=reinterpret_cast<BF*>(raw);
    const int ntiles=(n+BN-1)/BN,mtiles=(m+BM-1)/BM;
    const int group=blockIdx.x/(8*ntiles),first_m=group*8,group_m=min(8,mtiles-first_m);
    const int inner=blockIdx.x-group*8*ntiles;
    const int row_base=(first_m+inner%group_m)*BM,col_base=(inner/group_m)*BN;
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,warp_row=(warp/WarpCols)*32,warp_col=(warp%WarpCols)*64;
    float accumulator[2][8][4]={};
    prefetch(storage,storage+BM*BK,x,w,m,n,k,row_base,col_base,0);
    for(int offset=0;offset<k;offset+=BK) {
        BF* a=storage+((offset/BK)&1)*(BM+BN)*BK;
        BF* b=a+BM*BK;
        asm volatile("cp.async.wait_group 0;");__syncthreads();
        if(offset+BK<k) {
            BF* next=storage+(((offset/BK)+1)&1)*(BM+BN)*BK;
            prefetch(next,next+BM*BK,x,w,m,n,k,row_base,col_base,offset+BK);
        }
        #pragma unroll
        for(int dim=0;dim<BK;dim+=16) {
            uint32_t aa[2][4],bb[8][2];
            #pragma unroll
            for(int mi=0;mi<2;++mi)
                load_a(aa[mi],a+layout(warp_row+mi*16+lane%16,dim+(lane/16)*8));
            #pragma unroll
            for(int ni=0;ni<8;++ni)
                load_b(bb[ni],b+layout(warp_col+ni*8+lane%8,dim+((lane/8)%2)*8));
            #pragma unroll
            for(int mi=0;mi<2;++mi) {
                #pragma unroll
                for(int ni=0;ni<8;++ni)mma(accumulator[mi][ni],aa[mi],bb[ni]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int mi=0;mi<2;++mi) {
        #pragma unroll
        for(int ni=0;ni<8;++ni) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                const int row=row_base+warp_row+mi*16+lane/4+(j>=2?8:0);
                const int col=col_base+warp_col+ni*8+2*(lane%4)+(j&1);
                if(row<m&&col<n) {
                    size_t index=size_t(row)*n+col;
                    if constexpr(FloatOutput) static_cast<float*>(out)[index]=accumulator[mi][ni][j];
                    else static_cast<BF*>(out)[index]=__float2bfloat16(accumulator[mi][ni][j]);
                }
            }
        }
    }
}
template<bool FloatOutput>
cudaError_t launch(const BF* x,const BF* w,void* out,int m,int n,int k,cudaStream_t stream) {
    cudaError_t e=cudaFuncSetAttribute(gemm<FloatOutput>,cudaFuncAttributeMaxDynamicSharedMemorySize,Shared);
    if(e!=cudaSuccess)return e;
    e=cudaFuncSetAttribute(gemm<FloatOutput>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
    if(e!=cudaSuccess)return e;
    gemm<FloatOutput><<<((m+BM-1)/BM)*((n+BN-1)/BN),Threads,Shared,stream>>>(x,w,out,m,n,k);
    return cudaGetLastError();
}
}
extern "C" int h3_gemm_bf16(const void* x,const void* w,void* out,int m,int n,int k,int fp32,cudaStream_t stream) {
    if(!x||!w||!out||m<1||n<1||k<1||k%8||(fp32!=0&&fp32!=1))return cudaErrorInvalidValue;
    if(fp32)return launch<true>(static_cast<const BF*>(x),static_cast<const BF*>(w),out,m,n,k,stream);
    return launch<false>(static_cast<const BF*>(x),static_cast<const BF*>(w),out,m,n,k,stream);
}
