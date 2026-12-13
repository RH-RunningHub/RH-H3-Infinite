// Geometry-parameterized H3 decoder postprocessing for the 480p aspect set.
// Same blend math as kernels/h3_decode_post.cu, but H/W and the tile origins
// come from the caller so one library serves every aspect. No framework deps.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

using B = __nv_bfloat16;

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float blend(float a, float b, int pos, int extent) {
    // Preserve each BF16 operator boundary of the unfused reference.
    float wb = rbf(float(pos) / float(extent));
    float wa = rbf(1.f - wb);
    return rbf(rbf(a*wa) + rbf(b*wb));
}
__device__ __forceinline__ float tile_at(const B* tiles, int nx, int iy, int ix,
                                        int c, int t, int y, int x) {
    int64_t i = (((int64_t(iy*nx+ix)*3+c)*28+t)*256+y)*256+x;
    return __bfloat162float(tiles[i]);
}

__global__ void stitch(const B* tiles, B* out, int H, int W, int ny, int nx,
                       const int* ys, const int* xs) {
    constexpr int T=28;
    const int64_t count=int64_t(3)*T*H*W;
    for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=int64_t(gridDim.x)*blockDim.x) {
        int x=i%W,y=(i/W)%H,t=(i/(W*H))%T,c=i/(int64_t(W)*H*T);
        int iy=0,ix=0;
        for(int k=1;k<ny;k++) if(y>=ys[k]) iy=k;
        for(int k=1;k<nx;k++) if(x>=xs[k]) ix=k;
        int ly=y-ys[iy],lx=x-xs[ix];
        float v=tile_at(tiles,nx,iy,ix,c,t,ly,lx);
        if(iy>0) {
            int extent=ys[iy-1]+256-ys[iy];
            if(ly<extent) v=blend(tile_at(tiles,nx,iy-1,ix,c,t,256-extent+ly,lx),v,ly,extent);
        }
        if(ix>0) {
            int extent=xs[ix-1]+256-xs[ix];
            // Horizontal blend consumes the ORIGINAL left tile, not its vertical blend.
            if(lx<extent) v=blend(tile_at(tiles,nx,iy,ix-1,c,t,ly,256-extent+lx),v,lx,extent);
        }
        out[i]=__float2bfloat16_rn(v);
    }
}

template<bool RGB8>
__global__ void temporal_rgb(const B* clip, const B* previous_tail, void* out,
                             int first, int last, unsigned* invalid, int H, int W) {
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

extern "C" int h3_decode_stitch(const void* tiles, void* out, int H, int W, int ny, int nx,
                                const int* ys, const int* xs, void* stream) {
    if(!tiles||!out||tiles==out||H<1||W<1||ny<1||nx<1||!ys||!xs) return int(cudaErrorInvalidValue);
    stitch<<<4096,256,0,(cudaStream_t)stream>>>((const B*)tiles,(B*)out,H,W,ny,nx,ys,xs);
    return int(cudaGetLastError());
}
extern "C" int h3_decode_temporal_rgb8(const void* clip, const void* previous_tail,
                                     void* out, void* invalid, int first, int last,
                                     int H, int W, void* stream) {
    if(!clip||!out||!invalid||(!first&&!previous_tail)||first<0||first>1||last<0||last>1||H<1||W<1)
        return int(cudaErrorInvalidValue);
    temporal_rgb<true><<<4096,256,0,(cudaStream_t)stream>>>((const B*)clip,(const B*)previous_tail,
                                                  out,first,last,(unsigned*)invalid,H,W);
    return int(cudaGetLastError());
}

__global__ void extract_geom(const B* x, B* y, int t0, int y0, int x0, int LH, int LW) {
    constexpr int n=24*7*16*16;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        int xx=i%16,yy=(i/16)%16,t=(i/256)%7,c=i/(7*256);
        y[i]=x[((c*37+t+t0)*LH+yy+y0)*LW+xx+x0];
    }
}
extern "C" int h3_decode_extract(const void* x, void* y, int t, int h, int w,
                                 int LH, int LW, void* stream) {
    if(!x||!y||t<0||t>30||h<0||h>LH-16||w<0||w>LW-16||LH<16||LW<16) return int(cudaErrorInvalidValue);
    extract_geom<<<168,256,0,(cudaStream_t)stream>>>((const B*)x,(B*)y,t,h,w,LH,LW);
    return int(cudaGetLastError());
}
