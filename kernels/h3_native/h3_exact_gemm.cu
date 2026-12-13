// Exact INT8 base/LoRA IMMA; unchanged dequant, BF16 boundaries and add-back.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {
#ifndef EXACT_M
#define EXACT_M 128
#endif
#ifndef EXACT_N
#define EXACT_N 128
#endif
#ifndef BASE_SYMBOL
#define BASE_SYMBOL h3_exact_base
#endif
#ifndef LORA_SYMBOL
#define LORA_SYMBOL h3_exact_lora
#endif
constexpr int M=EXACT_M,N=EXACT_N,K=64,P=80,T=256;
constexpr int WarpRows=M/32,WarpCols=8/WarpRows,J=N/WarpCols/8;
static_assert(M%32==0 && 8%WarpRows==0 && N%(WarpCols*8)==0);
__device__ __forceinline__ void load(const int8_t* x,const int8_t* w,int8_t* a,int8_t* b,int rb,int cb,int kk,int m,int n,int k){
    for(int i=threadIdx.x;i<(M+N)*K/16;i+=T){
        bool left=i<M*K/16;int at=left?i:i-M*K/16,row=at/(K/16),col=(at%(K/16))*16;
        bool valid=left?rb+row<m:cb+row<n;
        const int8_t* src=left?x+size_t(valid?rb+row:0)*k+kk+col:w+size_t(valid?cb+row:0)*k+kk+col;
        int8_t* dst=(left?a:b)+row*P+col;unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(sm),"l"(src),"r"(valid?16:0));
    }
    asm volatile("cp.async.commit_group;");
}
__device__ __forceinline__ uint32_t word(const int8_t* p){return *reinterpret_cast<const uint32_t*>(p);}
__device__ __forceinline__ void mma(int* c,const uint32_t* a,const uint32_t* b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
       :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
template<bool Add,bool F>
__global__ void gemm(const int8_t* x,const int8_t* w,const float* xs,const float* ws,void* out,int m,int n,int k,int stride,int column_offset,float alpha){
    __shared__ __align__(32) int8_t aa[2][M*P],bb[2][N*P];
    int warp=threadIdx.x/32,lane=threadIdx.x%32,rb=blockIdx.y*M,cb=blockIdx.x*N;
    int rm=warp/WarpCols*32,cn=warp%WarpCols*(N/WarpCols),row=lane/4,part=lane%4;
    int acc[2][J][4]={};load(x,w,aa[0],bb[0],rb,cb,0,m,n,k);
    for(int kk=0,slot=0;kk<k;kk+=K,slot^=1){
        asm volatile("cp.async.wait_group 0;");__syncthreads();
        if(kk+K<k)load(x,w,aa[slot^1],bb[slot^1],rb,cb,kk+K,m,n,k);
        #pragma unroll
        for(int z=0;z<K;z+=32){
            uint32_t af[2][4],bf[J][2];
            #pragma unroll
            for(int i=0;i<2;i++){
                const int8_t* a=aa[slot]+(rm+i*16+row)*P+z+part*4;
                af[i][0]=word(a);af[i][1]=word(a+8*P);af[i][2]=word(a+16);af[i][3]=word(a+8*P+16);
            }
            #pragma unroll
            for(int j=0;j<J;j++){
                const int8_t* b=bb[slot]+(cn+j*8+row)*P+z+part*4;
                bf[j][0]=word(b);bf[j][1]=word(b+16);
            }
            #pragma unroll
            for(int i=0;i<2;i++)for(int j=0;j<J;j++)mma(acc[i][j],af[i],bf[j]);
        }
        // The next wait+barrier joins every old-slot consumer before that slot
        // is prefetched again. The final iteration has no shared successor.
    }
    #pragma unroll
    for(int i=0;i<2;i++)for(int j=0;j<J;j++)for(int z=0;z<4;z++){
        int r=rb+rm+i*16+row+(z/2)*8,c=cb+cn+j*8+part*2+(z%2);
        if(r<m&&c<n){
            float value=__fmul_rn(__int2float_rn(acc[i][j][z]),__fmul_rn(xs[r],ws[c]));
            value=__bfloat162float(__float2bfloat16_rn(value));
            const size_t at=size_t(r)*stride+column_offset+c;
            if constexpr(Add) {
                float base;
                if constexpr(F)base=__bfloat162float(__float2bfloat16_rn(static_cast<float*>(out)[at]));
                else base=__bfloat162float(static_cast<__nv_bfloat16*>(out)[at]);
                value=__fadd_rn(base,__fmul_rn(value,alpha));
            }
            __nv_bfloat16 v=__float2bfloat16_rn(value);
            if constexpr(F)static_cast<float*>(out)[at]=__bfloat162float(v);
            else static_cast<__nv_bfloat16*>(out)[at]=v;
        }
    }
}
static int launch(const void* x,const void* w,const float* xs,const float* ws,void* out,
                  int m,int n,int k,int stride,int offset,float alpha,int add,int fp32,cudaStream_t stream) {
    dim3 grid((n+N-1)/N,(m+M-1)/M);
    #define RUN(A,F) gemm<A,F><<<grid,T,0,stream>>>(static_cast<const int8_t*>(x),static_cast<const int8_t*>(w),xs,ws,out,m,n,k,stride,offset,alpha)
    if(add){if(fp32){RUN(true,true);}else{RUN(true,false);}}
    else{if(fp32){RUN(false,true);}else{RUN(false,false);}}
    #undef RUN
    return cudaGetLastError();
}
}
extern "C" int BASE_SYMBOL(const void* x,const void* w,const float* xs,const float* ws,void* out,
                           int m,int n,int k,int stride,int fp32,cudaStream_t stream) {
    if(!x||!w||!xs||!ws||!out||m<1||n<1||k<1||k%64||k>32768||stride<n||(fp32!=0&&fp32!=1))return cudaErrorInvalidValue;
    return launch(x,w,xs,ws,out,m,n,k,stride,0,1.f,0,fp32,stream);
}
extern "C" int LORA_SYMBOL(const void* x,const void* w,const float* xs,const float* ws,void* out,
                           int m,int n,int k,int stride,int offset,float alpha,int add,int fp32,cudaStream_t stream) {
    if(!x||!w||!xs||!ws||!out||m<1||n<1||k<1||k%256||k>32768||offset<0||stride<offset+n||
       (add!=0&&add!=1)||(fp32!=0&&fp32!=1))return cudaErrorInvalidValue;
    return launch(x,w,xs,ws,out,m,n,k,stride,offset,alpha,add,fp32,stream);
}
