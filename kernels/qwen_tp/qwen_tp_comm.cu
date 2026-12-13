// Push-based one-shot all-reduce for bf16 / fp32 vectors across NG GPUs in ONE process: peer stores into every rank's inbox, a per-(source,slice) epoch flag
// (plain stores - cross-GPU atomics lose updates over the PCIe/SYS path), spin on the own flags, then a fixed-order sum (bitwise identical on all ranks).
// Two inbox parities let a fast rank run one call ahead. All state is device-resident, so a captured CUDA graph replays unchanged.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <chrono>
#define NG 8
#define NBLK 32
#ifndef TIMEOUT_CYCLES
#define TIMEOUT_CYCLES 2000000000LL   // ~0.8 s: a collective normally completes in microseconds; a longer wait means a peer never started (the host guard retries the call)
#endif
struct CommPtrs{void* inbox[NG][2];unsigned* flag[NG];};
static __device__ __forceinline__ unsigned ld_vol(const unsigned* p){unsigned v;asm volatile("ld.volatile.global.u32 %0,[%1];":"=r"(v):"l"(p):"memory");return v;}
template<typename T> struct Cv;
template<> struct Cv<__nv_bfloat16>{static __device__ __forceinline__ float to(__nv_bfloat16 v){return __bfloat162float(v);}static __device__ __forceinline__ __nv_bfloat16 from(float f){return __float2bfloat16(f);}};
template<> struct Cv<float>{static __device__ __forceinline__ float to(float v){return v;}static __device__ __forceinline__ float from(float f){return f;}};
template<typename T> __global__ void ar_kernel(const T* in,T* out,int n,CommPtrs P,int rank,unsigned* seq,unsigned* ticket,unsigned* err){
    constexpr int VEC=16/sizeof(T);
    __shared__ unsigned s_k;
    if(threadIdx.x==0)s_k=ld_vol(seq);
    __syncthreads();
    const unsigned k=s_k;const int par=k&1;
    int chunk=(n+gridDim.x-1)/gridDim.x;chunk=(chunk+VEC-1)/VEC*VEC;const int lo=blockIdx.x*chunk;const int hi=min(n,lo+chunk);
    for(int dst=0;dst<NG;dst++){
        T* d=(T*)P.inbox[dst][par]+(size_t)rank*n;
        for(int i=lo+threadIdx.x*VEC;i<hi;i+=blockDim.x*VEC)*(uint4*)(d+i)=*(const uint4*)(in+i);
    }
    __threadfence_system();__syncthreads();
    if(threadIdx.x<NG)*(volatile unsigned*)&P.flag[threadIdx.x][rank*NBLK+blockIdx.x]=k+1;
    if(threadIdx.x==0){
        long long t0=clock64();
        for(int s=0;s<NG;s++){while(ld_vol(&P.flag[rank][s*NBLK+blockIdx.x])<k+1){if(clock64()-t0>TIMEOUT_CYCLES){atomicExch(err,1u);break;}}}
    }
    __syncthreads();__threadfence();
    const T* mine=(const T*)P.inbox[rank][par];
    for(int i=lo+threadIdx.x*VEC;i<hi;i+=blockDim.x*VEC){
        float acc[VEC];
        #pragma unroll
        for(int j=0;j<VEC;j++)acc[j]=0.f;
        for(int s=0;s<NG;s++){
            uint4 v=__ldcg((const uint4*)(mine+(size_t)s*n+i));const T* h=(const T*)&v;
            #pragma unroll
            for(int j=0;j<VEC;j++)acc[j]+=Cv<T>::to(h[j]);
        }
        uint4 o;T* oh=(T*)&o;
        #pragma unroll
        for(int j=0;j<VEC;j++)oh[j]=Cv<T>::from(acc[j]);
        *(uint4*)(out+i)=o;
    }
    __syncthreads();
    if(threadIdx.x==0){unsigned t=atomicAdd(ticket,1u);if(t==gridDim.x-1){*ticket=0;__threadfence();*seq=k+1;}}
}
// ---- two-level all-reduce for large messages (prefill activations) ---------------------------------------------------------------------------------------
// GPUs 0-3 and 4-7 sit behind separate PCIe switches (PIX inside, SYS between), and the one-shot push above sends every rank's whole message to all 7 peers, 4 of them
// across the slow SYS path. Here each rank owns one quarter of the message: (1) reduce-scatter inside the 4-GPU domain, (2) exchange the fp32 partial of the owned quarter
// with the same-index rank of the other domain, (3) all-gather inside the domain. Cross-domain bytes per rank: M/2 instead of 4M. Same epoch/parity/flag protocol;
// the final value of an element is (sum of the 4 local partials in a fixed order) + (the other domain's identical sum), and fp32 addition of two operands is
// commutative, so both domains produce identical bits and the all-gather copies them: the result is bitwise identical on all 8 ranks.
#define GRP 4
#define HFLAG_BASE 256          // flag slots used by the flat kernel: [0,256); two-level: phase 1 at +0 (4 sources x NBLK), phase 2 at +128, phase 3 at +160
template<typename T> __global__ void arh_kernel(const T* in,T* out,int n,CommPtrs P,int rank,unsigned* seq,unsigned* ticket,unsigned* err){
    constexpr int VEC=16/sizeof(T);
    __shared__ unsigned s_k;
    if(threadIdx.x==0)s_k=ld_vol(seq);
    __syncthreads();
    const unsigned k=s_k;const int par=k&1;
    const int l=rank%GRP,base=rank-l,cp=rank^GRP,q=n/GRP;
    int chunk=(q+gridDim.x-1)/gridDim.x;chunk=(chunk+VEC-1)/VEC*VEC;const int lo=blockIdx.x*chunk;const int hi=min(q,lo+chunk);
    char* mine=(char*)P.inbox[rank][par];
    const T* A=(const T*)mine;                                       // phase 1 inbox: [source l'][quarter position]
    const float* Bf=(const float*)(mine+(size_t)n*sizeof(T));        // phase 2 inbox: the other domain's fp32 partial of my quarter
    const T* Cc=(const T*)(mine+(size_t)n*sizeof(T)+(size_t)n);      // phase 3 inbox: [source l'][quarter position] final values
    // phase 1: push quarter j of my message to local rank j
    for(int j=0;j<GRP;j++){
        T* d=(T*)P.inbox[base+j][par]+(size_t)l*q;const T* s=in+(size_t)j*q;
        for(int i=lo+threadIdx.x*VEC;i<hi;i+=blockDim.x*VEC)*(uint4*)(d+i)=*(const uint4*)(s+i);
    }
    __threadfence_system();__syncthreads();
    if(threadIdx.x<GRP)*(volatile unsigned*)&P.flag[base+threadIdx.x][HFLAG_BASE+l*NBLK+blockIdx.x]=k+1;
    if(threadIdx.x==0){
        long long t0=clock64();
        for(int s=0;s<GRP;s++){while(ld_vol(&P.flag[rank][HFLAG_BASE+s*NBLK+blockIdx.x])<k+1){if(clock64()-t0>TIMEOUT_CYCLES){atomicExch(err,1u);break;}}}
    }
    __syncthreads();__threadfence();
    // phase 2: partial sum of my quarter over the local domain -> the counterpart rank in the other domain (fp32)
    float* Bp=(float*)((char*)P.inbox[cp][par]+(size_t)n*sizeof(T));
    for(int i=lo+threadIdx.x*VEC;i<hi;i+=blockDim.x*VEC){
        float acc[VEC];
        #pragma unroll
        for(int j=0;j<VEC;j++)acc[j]=0.f;
        for(int s=0;s<GRP;s++){
            uint4 v=__ldcg((const uint4*)(A+(size_t)s*q+i));const T* h=(const T*)&v;
            #pragma unroll
            for(int j=0;j<VEC;j++)acc[j]+=Cv<T>::to(h[j]);
        }
        #pragma unroll
        for(int v=0;v<VEC/4;v++)*(float4*)(Bp+i+4*v)=make_float4(acc[4*v],acc[4*v+1],acc[4*v+2],acc[4*v+3]);
    }
    __threadfence_system();__syncthreads();
    if(threadIdx.x==0)*(volatile unsigned*)&P.flag[cp][HFLAG_BASE+128+blockIdx.x]=k+1;
    if(threadIdx.x==0){
        long long t0=clock64();
        while(ld_vol(&P.flag[rank][HFLAG_BASE+128+blockIdx.x])<k+1){if(clock64()-t0>TIMEOUT_CYCLES){atomicExch(err,1u);break;}}
    }
    __syncthreads();__threadfence();
    // phase 3: final = local partial + other domain's partial (recomputed from the same inbox in the same order), written to my output and pushed to the local peers
    for(int i=lo+threadIdx.x*VEC;i<hi;i+=blockDim.x*VEC){
        float acc[VEC];
        #pragma unroll
        for(int j=0;j<VEC;j++)acc[j]=0.f;
        for(int s=0;s<GRP;s++){
            uint4 v=__ldcg((const uint4*)(A+(size_t)s*q+i));const T* h=(const T*)&v;
            #pragma unroll
            for(int j=0;j<VEC;j++)acc[j]+=Cv<T>::to(h[j]);
        }
        #pragma unroll
        for(int v=0;v<VEC/4;v++){
            float4 o=__ldcg((const float4*)(Bf+i+4*v));acc[4*v]+=o.x;acc[4*v+1]+=o.y;acc[4*v+2]+=o.z;acc[4*v+3]+=o.w;
        }
        uint4 o;T* oh=(T*)&o;
        #pragma unroll
        for(int j=0;j<VEC;j++)oh[j]=Cv<T>::from(acc[j]);
        *(uint4*)(out+(size_t)l*q+i)=o;
        for(int j=0;j<GRP;j++){
            if(j==l)continue;
            T* d=(T*)((char*)P.inbox[base+j][par]+(size_t)n*sizeof(T)+(size_t)n)+(size_t)l*q;
            *(uint4*)(d+i)=o;
        }
    }
    __threadfence_system();__syncthreads();
    if(threadIdx.x<GRP&&threadIdx.x!=l)*(volatile unsigned*)&P.flag[base+threadIdx.x][HFLAG_BASE+160+l*NBLK+blockIdx.x]=k+1;
    if(threadIdx.x==0){
        long long t0=clock64();
        for(int s=0;s<GRP;s++){if(s==l)continue;while(ld_vol(&P.flag[rank][HFLAG_BASE+160+s*NBLK+blockIdx.x])<k+1){if(clock64()-t0>TIMEOUT_CYCLES){atomicExch(err,1u);break;}}}
    }
    __syncthreads();__threadfence();
    for(int s=0;s<GRP;s++){
        if(s==l)continue;
        for(int i=lo+threadIdx.x*VEC;i<hi;i+=blockDim.x*VEC)*(uint4*)(out+(size_t)s*q+i)=__ldcg((const uint4*)(Cc+(size_t)s*q+i));
    }
    __syncthreads();
    if(threadIdx.x==0){unsigned t=atomicAdd(ticket,1u);if(t==gridDim.x-1){*ticket=0;__threadfence();*seq=k+1;}}
}
// ---- native graph launcher: 8 persistent C++ threads (one per GPU), no GIL, start barrier -----------------------------------------------------------------
// The 8 per-GPU CUDA graphs of one Qwen job hold collectives that spin until every peer's kernel runs. Launching them from Python pool threads spreads the 8 launches over
// milliseconds (each worker needs the GIL, which the DiT's eager-launch thread holds for 5 ms slices). Here the caller passes the 8 cudaGraphExec_t and 8 cudaStream_t handles, the
// workers wake, rendezvous on a spin gate and call cudaGraphLaunch back to back.
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
struct Launcher{
    cudaGraphExec_t exec[NG];cudaStream_t stream[NG];int rc[NG];long long t_launch_ns[NG];int gen=0,launched=0;bool stop=false;
    std::mutex m,call_m;std::condition_variable cv_job,cv_done;std::atomic<int> gate{0};std::thread th[NG];
};
static Launcher* LN=nullptr;
static void launcher_worker(int r){
    cudaSetDevice(r);int seen=0;
    for(;;){
        {std::unique_lock<std::mutex> lk(LN->m);LN->cv_job.wait(lk,[&]{return LN->gen!=seen||LN->stop;});if(LN->stop)return;seen=LN->gen;}
        LN->gate.fetch_add(1,std::memory_order_acq_rel);
        while(LN->gate.load(std::memory_order_acquire)<NG*seen){}
        auto t0=std::chrono::steady_clock::now();
        LN->rc[r]=(int)cudaGraphLaunch(LN->exec[r],LN->stream[r]);
        LN->t_launch_ns[r]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t0).count();
        {std::lock_guard<std::mutex> lk(LN->m);if(++LN->launched==NG)LN->cv_done.notify_all();}
    }
}
__global__ void busy_kernel(long long cycles){long long t0=clock64();unsigned h=blockIdx.x*2654435761u;long long c=cycles/2+(long long)(h%1000)*cycles/2000;while(clock64()-t0<c){}}
extern "C" {
// two-level variant: same arguments as qwen_ar_launch; needs n % (GRP * elements-per-16-bytes) == 0, returns -3 otherwise
int qwen_arh_launch(int rank,void* stream,int dtype,const void* in,void* out,int n,void** inbox_ptrs,void** flag_ptrs,void* seq,void* ticket,void* err){
    int vec=dtype?4:8;if(n%(GRP*vec)!=0)return -3;
    CommPtrs P;for(int d=0;d<NG;d++){P.inbox[d][0]=inbox_ptrs[d*2];P.inbox[d][1]=inbox_ptrs[d*2+1];P.flag[d]=(unsigned*)flag_ptrs[d];}
    cudaSetDevice(rank);cudaGetLastError();
    if(dtype==0)arh_kernel<__nv_bfloat16><<<NBLK,256,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)in,(__nv_bfloat16*)out,n,P,rank,(unsigned*)seq,(unsigned*)ticket,(unsigned*)err);
    else arh_kernel<float><<<NBLK,256,0,(cudaStream_t)stream>>>((const float*)in,(float*)out,n,P,rank,(unsigned*)seq,(unsigned*)ticket,(unsigned*)err);
    return (int)cudaGetLastError();}
int qwen_launcher_init(){
    if(LN)return 0;LN=new Launcher();for(int r=0;r<NG;r++)LN->th[r]=std::thread(launcher_worker,r);return 0;}
// execs[r] / streams[r]: raw cudaGraphExec_t / cudaStream_t of rank r. Returns 0 or the first CUDA error; launch_ns (optional, NG entries) gets each rank's cudaGraphLaunch duration.
int qwen_launch_all(void** execs,void** streams,long long* launch_ns){
    if(!LN)return -10;std::lock_guard<std::mutex> cl(LN->call_m);std::unique_lock<std::mutex> lk(LN->m);
    for(int r=0;r<NG;r++){LN->exec[r]=(cudaGraphExec_t)execs[r];LN->stream[r]=(cudaStream_t)streams[r];LN->rc[r]=0;}
    LN->launched=0;LN->gen++;LN->cv_job.notify_all();LN->cv_done.wait(lk,[&]{return LN->launched==NG;});
    int bad=0;for(int r=0;r<NG;r++){if(LN->rc[r])bad=LN->rc[r];if(launch_ns)launch_ns[r]=LN->t_launch_ns[r];}
    return bad;}
int qwen_busy_launch(int rank,void* stream,int blocks,long long cycles){cudaSetDevice(rank);busy_kernel<<<blocks,256,0,(cudaStream_t)stream>>>(cycles);return (int)cudaGetLastError();}
int qwen_comm_enable_peers(int ng){
    for(int a=0;a<ng;a++){cudaSetDevice(a);for(int b=0;b<ng;b++){if(a==b)continue;int can=0;cudaDeviceCanAccessPeer(&can,a,b);if(!can){fprintf(stderr,"no P2P %d->%d\n",a,b);return -1;}
        cudaError_t e=cudaDeviceEnablePeerAccess(b,0);if(e!=cudaSuccess&&e!=cudaErrorPeerAccessAlreadyEnabled){fprintf(stderr,"enable %d->%d: %s\n",a,b,cudaGetErrorString(e));return -2;}cudaGetLastError();}}   // clear the sticky 'already enabled' status
    return 0;}
// dtype 0 = bf16, 1 = fp32. inbox_ptrs[dst*2+par] and flag_ptrs[dst] are device pointers on each dst; seq/ticket/err are the calling rank's.
int qwen_ar_launch(int rank,void* stream,int dtype,const void* in,void* out,int n,void** inbox_ptrs,void** flag_ptrs,void* seq,void* ticket,void* err){
    CommPtrs P;for(int d=0;d<NG;d++){P.inbox[d][0]=inbox_ptrs[d*2];P.inbox[d][1]=inbox_ptrs[d*2+1];P.flag[d]=(unsigned*)flag_ptrs[d];}
    cudaSetDevice(rank);cudaGetLastError();int vec=dtype?4:8;int blocks=n<=16384?8:NBLK;int per=(n+blocks-1)/blocks;(void)per;(void)vec;
    if(dtype==0)ar_kernel<__nv_bfloat16><<<blocks,256,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)in,(__nv_bfloat16*)out,n,P,rank,(unsigned*)seq,(unsigned*)ticket,(unsigned*)err);
    else ar_kernel<float><<<blocks,256,0,(cudaStream_t)stream>>>((const float*)in,(float*)out,n,P,rank,(unsigned*)seq,(unsigned*)ticket,(unsigned*)err);
    return (int)cudaGetLastError();}
}
