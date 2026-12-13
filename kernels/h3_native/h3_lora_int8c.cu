// Independent INT8 ConvRot LoRA. No framework/cuBLAS calls or device allocation.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
namespace {
using BF=__nv_bfloat16;
__device__ __forceinline__ void rot8(float* v) {
    #pragma unroll
    for(int h=0;h<2;++h){float* x=v+h*4;float a=x[0],b=x[1],c=x[2],d=x[3],s=(a+b)+(c+d);
        x[0]=s-2*d;x[1]=s-2*c;x[2]=s-2*b;x[3]=s-2*a;}
    #pragma unroll
    for(int d=0;d<4;++d){float a=v[d],b=v[d+4],c=__shfl_xor_sync(0xffffffff,a,1),e=__shfl_xor_sync(0xffffffff,b,1),s=(a+b)+(c+e);
        v[d]=s-2*e;v[d+4]=s-2*c;}
    #pragma unroll
    for(int r=0;r<8;++r){float a=v[r],b=__shfl_xor_sync(0xffffffff,a,2),c=__shfl_xor_sync(0xffffffff,a,4),d=__shfl_xor_sync(0xffffffff,a,6);v[r]=((a+b)+(c+d))-2*d;}
    #pragma unroll
    for(int r=0;r<8;++r){float a=v[r],b=__shfl_xor_sync(0xffffffff,a,8),c=__shfl_xor_sync(0xffffffff,a,16),d=__shfl_xor_sync(0xffffffff,a,24);v[r]=((a+b)+(c+d))-2*d;}
}
__device__ __forceinline__ void read8(const BF* x,int offset,int k,float* v){
    if(offset+8<=k){uint4 u=*reinterpret_cast<const uint4*>(x+offset);const BF* p=reinterpret_cast<const BF*>(&u);
        #pragma unroll
        for(int i=0;i<8;++i)v[i]=__bfloat162float(p[i]);
    }else{
        #pragma unroll
        for(int i=0;i<8;++i)v[i]=offset+i<k?__bfloat162float(x[offset+i]):0.f;
    }
}
__global__ void rotate_quant(const BF* x,int8_t* q,float* scale,int m,int k,int padded,int stride){
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int row=blockIdx.x*8+warp;row<m;row+=gridDim.x*8){
        const BF* xr=x+size_t(row)*stride;float maximum=0;
        for(int g=0;g<padded;g+=256){float v[8];read8(xr,g+lane*8,k,v);rot8(v);
            #pragma unroll
            for(int i=0;i<8;++i)maximum=fmaxf(maximum,fabsf(v[i]));}
        #pragma unroll
        for(int o=16;o;o>>=1)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,o));
        float s=(maximum*0.0625f)/127.f;if(!lane)scale[row]=s;float denom=fmaxf(s,1e-12f);
        for(int g=0;g<padded;g+=256){float v[8];read8(xr,g+lane*8,k,v);rot8(v);
            union{int2 data;signed char values[8];} u;
            #pragma unroll
            for(int i=0;i<8;++i)u.values[i]=(signed char)__float2int_rn(fminf(127.f,fmaxf(-127.f,(v[i]*0.0625f)/denom)));
            *reinterpret_cast<int2*>(q+size_t(row)*padded+g+lane*8)=u.data;}
    }
}
constexpr int BM=32,BN=64,BK=64;
template<bool Add,bool FloatOut>
__global__ void gemm_add(const int8_t* x,const int8_t* w,const float* xs,const float* ws,void* output,
                         int m,int n,int k,int stride,int column_offset,float alpha){
    __shared__ __align__(32) signed char a[BM*BK],b[BN*BK];
    __shared__ __align__(32) int c[8*256];
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    const int rb=blockIdx.y*BM,cb=blockIdx.x*BN,wm=(warp/4)*16,wn=(warp%4)*16;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,int> acc;
    nvcuda::wmma::fill_fragment(acc,0);
    for(int kk=0;kk<k;kk+=BK){
        for(int i=tid;i<BM*BK/16;i+=256){int row=(i*16)/BK,col=(i*16)%BK;
            int4 v=rb+row<m?*reinterpret_cast<const int4*>(x+size_t(rb+row)*k+kk+col):make_int4(0,0,0,0);
            *reinterpret_cast<int4*>(a+i*16)=v;}
        for(int i=tid;i<BN*BK/16;i+=256){int col=(i*16)/BK,dim=(i*16)%BK;
            int4 v=cb+col<n?*reinterpret_cast<const int4*>(w+size_t(cb+col)*k+kk+dim):make_int4(0,0,0,0);
            *reinterpret_cast<int4*>(b+i*16)=v;}
        __syncthreads();
        #pragma unroll
        for(int d=0;d<BK;d+=16){
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,16,16,16,signed char,nvcuda::wmma::row_major> af;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,16,16,16,signed char,nvcuda::wmma::col_major> bf;
            nvcuda::wmma::load_matrix_sync(af,a+wm*BK+d,BK);
            nvcuda::wmma::load_matrix_sync(bf,b+wn*BK+d,BK);
            nvcuda::wmma::mma_sync(acc,af,bf,acc);
        }
        __syncthreads();
    }
    nvcuda::wmma::store_matrix_sync(c+warp*256,acc,16,nvcuda::wmma::mem_row_major);
    __syncwarp();
    for(int i=lane;i<256;i+=32){
        int row=rb+wm+i/16,col=cb+wn+i%16;
        if(row<m&&col<n){
            float value=__int2float_rn(c[warp*256+i])*(xs[row]*ws[col]);
            value=__bfloat162float(__float2bfloat16_rn(value));
            size_t at=size_t(row)*stride+column_offset+col;
            if constexpr(Add){
                float base;
                if constexpr(FloatOut)base=__bfloat162float(__float2bfloat16_rn(static_cast<float*>(output)[at]));
                else base=__bfloat162float(static_cast<BF*>(output)[at]);
                value=__fadd_rn(base,__fmul_rn(value,alpha));
            }
            BF result=__float2bfloat16_rn(value);
            if constexpr(FloatOut)static_cast<float*>(output)[at]=__bfloat162float(result);
            else static_cast<BF*>(output)[at]=result;
        }
    }
}
}
extern "C" int h3_lora_rot_quant(const void* x,void* q,float* scales,int m,int k,int padded,int stride,cudaStream_t stream){
    if(!x||!q||!scales||m<1||k<1||k%8||padded<k||padded%256||stride<k)return cudaErrorInvalidValue;
    rotate_quant<<<min(65535,(m+7)/8),256,0,stream>>>(static_cast<const BF*>(x),static_cast<int8_t*>(q),scales,m,k,padded,stride);
    return cudaGetLastError();
}
extern "C" int h3_lora_gemm(const void* x,const void* w,const float* xs,const float* ws,void* out,
                            int m,int n,int k,int stride,int offset,float alpha,int add,int fp32,cudaStream_t stream){
    if(!x||!w||!xs||!ws||!out||m<1||n<1||k<1||k%256||k>32768||offset<0||stride<offset+n||
       (add!=0&&add!=1)||(fp32!=0&&fp32!=1))return cudaErrorInvalidValue;
    dim3 grid((n+BN-1)/BN,(m+BM-1)/BM);
    #define LAUNCH(A,F) gemm_add<A,F><<<grid,256,0,stream>>>(static_cast<const int8_t*>(x),static_cast<const int8_t*>(w),xs,ws,out,m,n,k,stride,offset,alpha)
    if(add){if(fp32){LAUNCH(true,true);}else{LAUNCH(true,false);}}
    else{if(fp32){LAUNCH(false,true);}else{LAUNCH(false,false);}}
    #undef LAUNCH
    return cudaGetLastError();
}
