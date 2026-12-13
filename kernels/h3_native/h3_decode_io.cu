#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B=__nv_bfloat16;
#ifdef H3_DECODE_480
constexpr int DEFAULT_LH=30,DEFAULT_LW=52;
#else
constexpr int DEFAULT_LH=48,DEFAULT_LW=84;
#endif
__global__ void normalize(const float* x,const float* mean,const float* std,B* y,int channels,int span,int batches) {
    int n=channels*span*batches;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        int c=(i/span)%channels;
        y[i]=__float2bfloat16_rn(x[i]*std[c]+mean[c]);
    }
}
__global__ void normalize_float(const float* x,const float* mean,const float* std,float* y,int channels,int span,int batches) {
    int n=channels*span*batches;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        int c=(i/span)%channels;y[i]=x[i]*std[c]+mean[c];
    }
}
__global__ void extract_geom(const B* x,B* y,int t0,int y0,int x0,int lt,int lh,int lw) {
    constexpr int n=24*7*16*16;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        int xx=i%16,yy=(i/16)%16,t=(i/256)%7,c=i/(7*256);
        y[i]=x[((c*lt+t+t0)*lh+yy+y0)*lw+xx+x0];
    }
}
__global__ void rope_pair(const B* q,const B* k,const B* co,const B* si,B* oq,B* ok,int tokens) {
    int n=tokens*32*64;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        int d=i%64,t=i/(32*64);
        if(d>=48){oq[i]=q[i];ok[i]=k[i];continue;}
        int paired=i+(d<24?24:-24);float sign=d<24?-1.f:1.f;
        float c=__bfloat162float(co[t*48+d]),s=__bfloat162float(si[t*48+d]);
        B qa=__float2bfloat16_rn(__bfloat162float(q[i])*c);
        B qb=__float2bfloat16_rn(sign*__bfloat162float(q[paired])*s);
        B ka=__float2bfloat16_rn(__bfloat162float(k[i])*c);
        B kb=__float2bfloat16_rn(sign*__bfloat162float(k[paired])*s);
        oq[i]=__float2bfloat16_rn(__bfloat162float(qa)+__bfloat162float(qb));
        ok[i]=__float2bfloat16_rn(__bfloat162float(ka)+__bfloat162float(kb));
    }
}
extern "C" int h3_decode_normalize(const void* x,const void* mean,const void* std,void* y,int c,int span,int b,void* stream) {
    if(!x||!mean||!std||!y||c<1||span<1||b<1)return int(cudaErrorInvalidValue);
    normalize<<<512,256,0,(cudaStream_t)stream>>>((const float*)x,(const float*)mean,(const float*)std,(B*)y,c,span,b);
    return int(cudaGetLastError());
}
extern "C" int h3_decode_extract_geom(const void* x,void* y,int t,int h,int w,int lt,int lh,int lw,void* stream) {
    if(!x||!y||lt<7||lh<16||lw<16||t<0||t>lt-7||h<0||h>lh-16||w<0||w>lw-16)return int(cudaErrorInvalidValue);
    extract_geom<<<168,256,0,(cudaStream_t)stream>>>((const B*)x,(B*)y,t,h,w,lt,lh,lw);
    return int(cudaGetLastError());
}
extern "C" int h3_decode_extract(const void* x,void* y,int t,int h,int w,void* stream) {
    return h3_decode_extract_geom(x,y,t,h,w,37,DEFAULT_LH,DEFAULT_LW,stream);
}
extern "C" int h3_decode_normalize_float(const void* x,const void* mean,const void* std,void* y,int c,int span,int b,void* stream) {
    if(!x||!mean||!std||!y||c<1||span<1||b<1)return int(cudaErrorInvalidValue);
    normalize_float<<<128,256,0,(cudaStream_t)stream>>>((const float*)x,(const float*)mean,(const float*)std,(float*)y,c,span,b);
    return int(cudaGetLastError());
}
extern "C" int h3_decode_rope(const void* q,const void* k,const void* co,const void* si,void* oq,void* ok,int tokens,void* stream) {
    if(!q||!k||!co||!si||!oq||!ok||q==oq||k==ok||tokens<1)return int(cudaErrorInvalidValue);
    rope_pair<<<1024,256,0,(cudaStream_t)stream>>>((const B*)q,(const B*)k,(const B*)co,(const B*)si,(B*)oq,(B*)ok,tokens);
    return int(cudaGetLastError());
}
