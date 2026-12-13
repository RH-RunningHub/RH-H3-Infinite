// Duration-parameterized extraction; old decoder ABI/library stay unchanged.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B=__nv_bfloat16;
__global__ void extract_t(const B* x,B* y,int t0,int y0,int x0,int LT,int LH,int LW){
 const int n=24*7*16*16;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
  int xx=i%16,yy=(i/16)%16,t=(i/256)%7,c=i/(7*256);
  y[i]=x[((c*LT+t+t0)*LH+yy+y0)*LW+xx+x0];
 }
}
extern "C" int h3_decode_extract_t(const void* x,void* y,int t,int h,int w,int LT,int LH,int LW,void* stream){
 if(!x||!y||x==y||LT<7||LH<16||LW<16||t<0||t>LT-7||h<0||h>LH-16||w<0||w>LW-16)return int(cudaErrorInvalidValue);
 extract_t<<<168,256,0,(cudaStream_t)stream>>>((const B*)x,(B*)y,t,h,w,LT,LH,LW);
 return int(cudaGetLastError());
}
