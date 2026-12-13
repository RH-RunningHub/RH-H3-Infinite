// Source-side ConvRot and native TP4 tile submission. No framework math.
// Compile the unchanged LoRA implementation into this independent library so
// rotation, integer GEMM and BF16 add-back retain the baseline instruction path.
#include "h3_lora_int8c.cu"
#include "h3_int8_pipeline.h"
#include "h3_fused_ops.h"
#include <algorithm>
#include <new>
#include <vector>
static_assert(sizeof(Int8TileRank)==240);

extern "C" int h3_chain_gemm(const void*, const void*, const float*, const float*,
                              void*, int, int, int, int, int, cudaStream_t);
namespace {
__global__ void source_max(const BF* x, float* maxima, int rows, int channels) {
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    for(int row=blockIdx.x*8+warp;row<rows;row+=gridDim.x*8) {
        const BF* xr=x+size_t(row)*channels;
        float maximum=0;
        for(int g=0;g<channels;g+=256) {
            float v[8];read8(xr,g+lane*8,channels,v);rot8(v);
            #pragma unroll
            for(int i=0;i<8;++i)maximum=fmaxf(maximum,fabsf(v[i]));
        }
        for(int o=16;o;o>>=1)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,o));
        if(!lane)maxima[row]=maximum;
    }
}
__global__ void merge_scale(const float* maxima, float* scales, int rows) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows)return;
    float maximum=0;
    for(int p=0;p<4;++p)maximum=fmaxf(maximum,maxima[size_t(p)*rows+row]);
    scales[row]=(maximum*0.0625f)/127.f;
}
__global__ void source_quant(const BF* x, int8_t* q, const float* scales, int rows, int channels) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int row=blockIdx.x*8+warp;row<rows;row+=gridDim.x*8) {
        const BF* xr=x+size_t(row)*channels;
        float denom=fmaxf(scales[row],1e-12f);
        for(int g=0;g<channels;g+=256) {
            float v[8];read8(xr,g+lane*8,channels,v);rot8(v);
            union{int2 data;signed char values[8];} u;
            #pragma unroll
            for(int i=0;i<8;++i)u.values[i]=(signed char)__float2int_rn(fminf(127.f,fmaxf(-127.f,(v[i]*0.0625f)/denom)));
            *reinterpret_cast<int2*>(q+size_t(row)*channels+g+lane*8)=u.data;
        }
    }
}
__global__ void gather_q(const int8_t* tiles,int8_t* full,int source_rows,int first,int rows,int channels) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    int vectors=4*channels/16;
    if(i>=size_t(rows)*vectors)return;
    int col=(i%vectors)*16;
    size_t row=i/vectors;
    const int8_t* p=tiles+(size_t(col/channels)*source_rows+first+row)*channels+col%channels;
    *reinterpret_cast<int4*>(full+i*16)=*reinterpret_cast<const int4*>(p);
}
struct Guard {int device;Guard(){cudaGetDevice(&device);}~Guard(){cudaSetDevice(device);}};
struct Pipeline {
    int tile,capacity,last_gather=-1,last_project=-1;
    std::vector<cudaEvent_t> ready;
    cudaEvent_t produced[4][8]={}, received[4][8]={}, read_done[4][8]={};
};
#define CHECK(call) do {int status=int(call);if(status!=cudaSuccess)return status;}while(0)
static void* byte_at(void* p,size_t n){return static_cast<char*>(p)+n;}
static const void* byte_at(const void* p,size_t n){return static_cast<const char*>(p)+n;}
static cudaEvent_t ready(Pipeline* c,int stage,int d,int tile){return c->ready[(stage*8+d)*c->capacity+tile];}
static int copy(void* dst,int d,const void* src,int s,size_t bytes,cudaStream_t stream) {
    if(d==s)return cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,stream);
    return cudaMemcpyPeerAsync(dst,d,src,s,bytes,stream);
}
static int validate(Pipeline* c,Int8TileRank* rs,int stage) {
    for(int d=0;d<8;++d) {
        auto& r=rs[d];
        if(r.device!=d||r.m<1||r.rows<1||r.offset<0||r.offset+r.rows>r.m||
           r.m>c->tile*(c->capacity-4)||r.rank<1||r.rank%8||r.padded_rank<r.rank||r.padded_rank%256||
           !r.input||!r.source_q||!r.source_s||!r.full_q||!r.full_s||!r.weight||!r.weight_s||
           !r.lora_a||!r.lora_as||!r.lora_b||!r.lora_bs||!r.z||!r.zq||!r.zs||
           !r.output||!r.producer||!r.complete)return cudaErrorInvalidValue;
        if(stage>=2&&(!r.maxima||!r.tiles||!r.projection||!r.residual||!r.modulation||!r.indices))return cudaErrorInvalidValue;
        if(stage==1&&!r.activation)return cudaErrorInvalidValue;
    }
    for(int group=0;group<8;group+=4) {
        int offset=0;
        for(int p=0;p<4;++p) {
            auto& r=rs[group+p];
            if(r.m!=rs[group].m||r.offset!=offset)return cudaErrorInvalidValue;
            offset+=r.rows;
        }
        if(offset!=rs[group].m)return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}
static int project(Int8TileRank& r,const void* q,const float* scale,void* out,int rows,int columns,int k,bool fp32) {
    CHECK(h3_chain_gemm(q,r.weight,scale,r.weight_s,out,rows,columns,k,columns,int(fp32),r.compute));
    if(r.alpha!=0) {
        CHECK(h3_lora_gemm(q,r.lora_a,scale,r.lora_as,r.z,rows,r.rank,k,r.rank,0,1.f,0,0,r.compute));
        CHECK(h3_lora_rot_quant(r.z,r.zq,r.zs,rows,r.rank,r.padded_rank,r.rank,r.compute));
        CHECK(h3_lora_gemm(r.zq,r.lora_b,r.zs,r.lora_bs,out,rows,columns,r.padded_rank,columns,0,r.alpha,1,int(fp32),r.compute));
    }
    return cudaSuccess;
}
static int finish(Pipeline* c,Int8TileRank* rs,int stage) {
    for(int d=0;d<8;++d) {
        CHECK(cudaSetDevice(d));
        CHECK(cudaEventRecord(c->read_done[stage][d],rs[d].copy));
        CHECK(cudaEventRecord(rs[d].complete,rs[d].copy));
    }
    return cudaSuccess;
}
}

extern "C" int h3_int8_rot_max(const void* x,float* maxima,int rows,int channels,cudaStream_t stream) {
    if(!x||!maxima||rows<1||channels<1||channels%256)return cudaErrorInvalidValue;
    source_max<<<std::min(65535,(rows+7)/8),256,0,stream>>>(static_cast<const BF*>(x),maxima,rows,channels);
    return cudaGetLastError();
}
extern "C" int h3_int8_merge_scale(const float* maxima,float* scales,int rows,cudaStream_t stream) {
    if(!maxima||!scales||rows<1)return cudaErrorInvalidValue;
    merge_scale<<<(rows+255)/256,256,0,stream>>>(maxima,scales,rows);
    return cudaGetLastError();
}
extern "C" int h3_int8_quant_shared(const void* x,void* q,const float* scales,int rows,int channels,cudaStream_t stream) {
    if(!x||!q||!scales||rows<1||channels<1||channels%256)return cudaErrorInvalidValue;
    source_quant<<<std::min(65535,(rows+7)/8),256,0,stream>>>(static_cast<const BF*>(x),static_cast<int8_t*>(q),scales,rows,channels);
    return cudaGetLastError();
}
extern "C" int h3_int8_gather_q(const void* tiles,void* full,int source_rows,int first,int rows,int channels,cudaStream_t stream) {
    if(!tiles||!full||source_rows<1||first<0||rows<1||first+rows>source_rows||channels<1||channels%256)return cudaErrorInvalidValue;
    gather_q<<<(size_t(rows)*4*channels/16+255)/256,256,0,stream>>>(static_cast<const int8_t*>(tiles),static_cast<int8_t*>(full),source_rows,first,rows,channels);
    return cudaGetLastError();
}
extern "C" int h3_int8_destroy(void* handle) {
    if(!handle)return cudaErrorInvalidValue;
    Guard guard;auto* c=static_cast<Pipeline*>(handle);int error=0;
    for(int stage=0;stage<4;++stage)for(int d=0;d<8;++d) {
        int e=cudaSetDevice(d);if(e)error=e;
        for(auto event:{c->produced[stage][d],c->received[stage][d],c->read_done[stage][d]})if(event){e=cudaEventDestroy(event);if(e)error=e;}
        for(int t=0;t<c->capacity;++t)if(ready(c,stage,d,t)){e=cudaEventDestroy(ready(c,stage,d,t));if(e)error=e;}
    }
    delete c;return error;
}
extern "C" int h3_int8_create(int tile,int maximum_rows,void** out) {
    if(!out||tile<64||tile%64||maximum_rows<1)return cudaErrorInvalidValue;
    Guard guard;*out=nullptr;auto* c=new(std::nothrow) Pipeline;
    if(!c)return cudaErrorMemoryAllocation;
    c->tile=tile;c->capacity=(maximum_rows+tile-1)/tile+4;
    try{c->ready.resize(4*8*c->capacity,nullptr);}catch(...){delete c;return cudaErrorMemoryAllocation;}
    int error=0;
    for(int stage=0;stage<4&&!error;++stage)for(int d=0;d<8&&!error;++d) {
        error=cudaSetDevice(d);
        for(auto event:{&c->produced[stage][d],&c->received[stage][d],&c->read_done[stage][d]})
            if(!error)error=cudaEventCreateWithFlags(event,cudaEventDisableTiming);
        for(int t=0;t<c->capacity&&!error;++t)error=cudaEventCreateWithFlags(&c->ready[(stage*8+d)*c->capacity+t],cudaEventDisableTiming);
    }
    if(error){h3_int8_destroy(c);return error;}
    *out=c;return cudaSuccess;
}
extern "C" int h3_int8_gather(void* handle,Int8TileRank* rs,int stage) {
    if(!handle||!rs||stage<0||stage>1)return cudaErrorInvalidValue;
    Guard guard;auto* c=static_cast<Pipeline*>(handle);CHECK(validate(c,rs,stage));
    const int k=5376,columns=stage==0?5376:7168;
    for(int d=0;d<8;++d) {
        auto& r=rs[d];CHECK(cudaSetDevice(d));
        // Explicit remote-consumer protection, independent of outer layer closure.
        if(c->last_gather>=0)for(int p=d/4*4;p<d/4*4+4;++p)CHECK(cudaStreamWaitEvent(r.compute,c->read_done[c->last_gather][p],0));
        CHECK(h3_lora_rot_quant(r.input,r.source_q,r.source_s,r.rows,k,k,k,r.compute));
        CHECK(cudaEventRecord(c->produced[stage][d],r.compute));
    }
    for(int d=0;d<8;++d) {
        auto& r=rs[d];CHECK(cudaSetDevice(d));
        CHECK(cudaStreamWaitEvent(r.copy,r.producer,0));
        for(int p=d/4*4;p<d/4*4+4;++p)CHECK(cudaStreamWaitEvent(r.copy,c->produced[stage][p],0));
    }
    int max_rows=0;for(int d=0;d<8;++d)max_rows=std::max(max_rows,rs[d].rows);
    int pieces=(max_rows+c->tile-1)/c->tile;
    if(4*pieces>c->capacity)return cudaErrorInvalidValue;
    for(int turn=0;turn<4;++turn)for(int piece=0;piece<pieces;++piece)for(int d=0;d<8;++d) {
        auto& r=rs[d];int peer=d/4*4+(d%4+turn)%4;auto& src=rs[peer];
        int local=piece*c->tile;if(local>=src.rows)continue;
        int rows=std::min(c->tile,src.rows-local),first=src.offset+local;CHECK(cudaSetDevice(d));
        CHECK(copy(byte_at(r.full_q,size_t(first)*k),d,byte_at(src.source_q,size_t(local)*k),peer,size_t(rows)*k,r.copy));
        CHECK(copy(r.full_s+first,d,src.source_s+local,peer,size_t(rows)*4,r.copy));
        auto event=ready(c,stage,d,turn*pieces+piece);CHECK(cudaEventRecord(event,r.copy));CHECK(cudaStreamWaitEvent(r.compute,event,0));
        void* output=byte_at(r.output,size_t(first)*columns*2);
        CHECK(project(r,byte_at(r.full_q,size_t(first)*k),r.full_s+first,output,rows,columns,k,false));
        if(stage==1)CHECK(h3_swiglu(output,byte_at(r.activation,size_t(first)*(columns/2)*2),rows,columns/2,r.compute));
    }
    CHECK(finish(c,rs,stage));c->last_gather=stage;return cudaSuccess;
}
extern "C" int h3_int8_project(void* handle,Int8TileRank* rs,int stage) {
    if(!handle||!rs||stage<2||stage>3)return cudaErrorInvalidValue;
    Guard guard;auto* c=static_cast<Pipeline*>(handle);CHECK(validate(c,rs,stage));
    const int channels=stage==2?1792:3584,k=channels*4,gate=stage==2?2:5;
    for(int d=0;d<8;++d) {
        auto& r=rs[d];CHECK(cudaSetDevice(d));
        if(c->last_project>=0)for(int p=d/4*4;p<d/4*4+4;++p)CHECK(cudaStreamWaitEvent(r.compute,c->read_done[c->last_project][p],0));
        CHECK(h3_int8_rot_max(r.input,r.maxima+size_t(d%4)*r.m,r.m,channels,r.compute));
        CHECK(cudaEventRecord(c->produced[stage][d],r.compute));
    }
    for(int d=0;d<8;++d) {
        auto& r=rs[d];CHECK(cudaSetDevice(d));CHECK(cudaStreamWaitEvent(r.copy,r.producer,0));
        for(int turn=0;turn<4;++turn) {
            int p=d/4*4+(d%4+turn)%4;
            CHECK(cudaStreamWaitEvent(r.copy,c->produced[stage][p],0));
            if(p!=d)CHECK(copy(r.maxima+size_t(p%4)*r.m,d,rs[p].maxima+size_t(p%4)*r.m,p,size_t(r.m)*4,r.copy));
        }
        CHECK(cudaEventRecord(c->received[stage][d],r.copy));
        CHECK(cudaStreamWaitEvent(r.compute,c->received[stage][d],0));
        CHECK(h3_int8_merge_scale(r.maxima,r.source_s,r.m,r.compute));
        CHECK(h3_int8_quant_shared(r.input,r.source_q,r.source_s,r.m,channels,r.compute));
        // Reuse produced only after all waits for the partial-max generation
        // have been submitted (in the separate loop below).
    }
    // All partial-max waits are already captured before these re-records.
    for(int d=0;d<8;++d){CHECK(cudaSetDevice(d));CHECK(cudaEventRecord(c->produced[stage][d],rs[d].compute));}
    for(int d=0;d<8;++d) {
        CHECK(cudaSetDevice(d));
        for(int p=d/4*4;p<d/4*4+4;++p)CHECK(cudaStreamWaitEvent(rs[d].copy,c->produced[stage][p],0));
    }
    int maximum=0;for(int d=0;d<8;++d)maximum=std::max(maximum,rs[d].rows);
    for(int first=0,tile=0;first<maximum;first+=c->tile,++tile)for(int d=0;d<8;++d) {
        auto& r=rs[d];if(first>=r.rows)continue;
        int rows=std::min(c->tile,r.rows-first);CHECK(cudaSetDevice(d));
        for(int turn=0;turn<4;++turn) {
            int p=d/4*4+(d%4+turn)%4;
            CHECK(copy(byte_at(r.tiles,(size_t(p%4)*r.rows+first)*channels),d,
                byte_at(rs[p].source_q,size_t(r.offset+first)*channels),p,size_t(rows)*channels,r.copy));
        }
        auto event=ready(c,stage,d,tile);CHECK(cudaEventRecord(event,r.copy));CHECK(cudaStreamWaitEvent(r.compute,event,0));
        void* q=byte_at(r.full_q,size_t(first)*k);
        CHECK(h3_int8_gather_q(r.tiles,q,r.rows,first,rows,channels,r.compute));
        float* output=static_cast<float*>(r.projection)+size_t(first)*5376;
        CHECK(project(r,q,r.source_s+r.offset+first,output,rows,5376,k,true));
        CHECK(h3_local_residual(output,byte_at(r.residual,size_t(first)*5376*2),r.modulation,r.indices+first,
            byte_at(r.output,size_t(first)*5376*2),rows,5376,gate,r.compute));
    }
    CHECK(finish(c,rs,stage));c->last_project=stage;return cudaSuccess;
}
