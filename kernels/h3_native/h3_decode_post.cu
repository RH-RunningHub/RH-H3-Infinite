// Fixed H3 1344x768 or832x480/5s decoder postprocessing. No framework dependencies.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

using B = __nv_bfloat16;
#ifdef H3_DECODE_480
constexpr int H=480,W=832,NY=3,NX=4;
#define H3_YS {0,112,224}
#define H3_XS {0,192,384,576}
#else
constexpr int H=768,W=1344,NY=4,NX=7;
#define H3_YS {0,160,336,512}
#define H3_XS {0,176,352,528,704,896,1088}
#endif
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float blend(float a, float b, int pos, int extent) {
    // Preserve each BF16 operator boundary of the unfused reference.
    float wb = rbf(float(pos) / float(extent));
    float wa = rbf(1.f - wb);
    return rbf(rbf(a*wa) + rbf(b*wb));
}
__device__ __forceinline__ float tile_at(const B* tiles, int iy, int ix,
                                        int c, int t, int y, int x) {
    int64_t i = (((int64_t(iy*NX+ix)*3+c)*28+t)*256+y)*256+x;
    return __bfloat162float(tiles[i]);
}

__global__ void stitch(const B* tiles, B* out) {
    constexpr int T=28;
    constexpr int ys[NY]=H3_YS;
    constexpr int xs[NX]=H3_XS;
    const int64_t count=int64_t(3)*T*H*W;
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=int64_t(gridDim.x)*blockDim.x) {
        int x=i%W,y=(i/W)%H,t=(i/(W*H))%T,c=i/(int64_t(W)*H*T);
        int iy=0,ix=0;
        #pragma unroll
        for(int k=1;k<NY;k++) if(y>=ys[k]) iy=k;
        #pragma unroll
        for(int k=1;k<NX;k++) if(x>=xs[k]) ix=k;
        int ly=y-ys[iy],lx=x-xs[ix];
        float v=tile_at(tiles,iy,ix,c,t,ly,lx);
        if(iy>0) {
            int extent=ys[iy-1]+256-ys[iy];
            if(ly<extent) v=blend(tile_at(tiles,iy-1,ix,c,t,256-extent+ly,lx),v,ly,extent);
        }
        if(ix>0) {
            int extent=xs[ix-1]+256-xs[ix];
            // Horizontal blend consumes the ORIGINAL left tile, not its vertical blend.
            if(lx<extent) v=blend(tile_at(tiles,iy,ix-1,c,t,ly,256-extent+lx),v,lx,extent);
        }
        out[i]=__float2bfloat16_rn(v);
    }
}

template<bool RGB8>
__global__ void temporal_rgb(const B* clip, const B* previous_tail, void* out,
                             int first, int last, unsigned* invalid) {
    const int frames=last ? 22 : 17;
    const int64_t plane=int64_t(H)*W, count=3*int64_t(frames)*plane;
    const float scale[3]={.229f,.224f,.225f}, bias[3]={.485f,.456f,.406f};
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=int64_t(gridDim.x)*blockDim.x) {
        int c=i/(frames*plane),f=(i/plane)%frames;
        int64_t pixel=i%plane;
        int source_t=f<17 ? f+3 : f-17+23;
        float v=__bfloat162float(clip[(c*28+source_t)*plane+pixel]);
        if(!first && f<5) v=blend(__bfloat162float(previous_tail[(c*5+f)*plane+pixel]),v,f,5);
        v=v*scale[c]+bias[c];
        // fmin/fmax alone would mask NaN and defeat the caller's finite check.
        float rgb=isnan(v) ? v : fminf(1.f,fmaxf(0.f,v));
        if constexpr(RGB8) {
            if(!isfinite(v)) atomicOr(invalid,1u);
            int64_t dst=(int64_t(f)*plane+pixel)*3+c;
            ((uint8_t*)out)[dst]=isfinite(rgb) ? uint8_t(__float2uint_rn(rgb*255.f)) : 0;
        } else ((float*)out)[i]=rgb;
    }
}

extern "C" int h3_decode_stitch(const void* tiles, void* out, void* stream) {
    if(!tiles||!out||tiles==out) return int(cudaErrorInvalidValue);
    stitch<<<4096,256,0,(cudaStream_t)stream>>>((const B*)tiles,(B*)out);
    return int(cudaGetLastError());
}
extern "C" int h3_decode_temporal_rgb(const void* clip, const void* previous_tail,
                                     void* out, int first, int last, void* stream) {
    if(!clip||!out||(!first&&!previous_tail)||first<0||first>1||last<0||last>1)
        return int(cudaErrorInvalidValue);
    temporal_rgb<false><<<4096,256,0,(cudaStream_t)stream>>>((const B*)clip,(const B*)previous_tail,
                                                  out,first,last,nullptr);
    return int(cudaGetLastError());
}
extern "C" int h3_decode_temporal_rgb8(const void* clip, const void* previous_tail,
                                     void* out, void* invalid, int first, int last, void* stream) {
    if(!clip||!out||!invalid||(!first&&!previous_tail)||first<0||first>1||last<0||last>1)
        return int(cudaErrorInvalidValue);
    temporal_rgb<true><<<4096,256,0,(cudaStream_t)stream>>>((const B*)clip,(const B*)previous_tail,
                                                  out,first,last,(unsigned*)invalid);
    return int(cudaGetLastError());
}
