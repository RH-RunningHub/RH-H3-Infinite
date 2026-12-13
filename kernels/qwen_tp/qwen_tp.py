"""Qwen3-VL-32B text tower as an 8-GPU tensor-parallel engine in ONE process, driven by CUDA graphs. Replaces the layer-split HF pipeline (one GPU busy at a time,
~3900 launches per token). Per rank: 8 of 64 q heads, 1 of 8 kv heads, 3200 of 25600 FFN channels, 18992 of 151936 vocab rows. The collective is a push all-reduce
(qwen_tp_comm.cu, plain peer stores + epoch flags). Graphs: one-token greedy decode, bucketed prefill (S padded, causal so padding never leaks), vocab logits.
The KV cache is one slab per rank so a shared prefix (system prompt, reference-image prefix of the H3 conditioner) can be saved and restored with a single copy."""
import ctypes,json,subprocess,time
from pathlib import Path
import torch,torch.nn.functional as F
from safetensors import safe_open
HERE=Path(__file__).resolve().parent
NG=8;H=5120;NL=64;QH=8;KVH=1;HD=128;FF=3200;V=151936;VS=V//NG;EPS=1e-6

def build_lib():
    import os
    from kernels._lib_resolver import resolve_kernel_build_dir, resolve_kernel_so
    extra = [f"-DTIMEOUT_CYCLES={os.environ['QWEN_TP_TIMEOUT']}LL"] if os.environ.get('QWEN_TP_TIMEOUT') else []
    flags = ' '.join(extra)
    cu = HERE / 'qwen_tp_comm.cu'
    if not flags:
        try:
            so = resolve_kernel_so('libqwen_tp_comm.so', env_var='RH_QWEN_TP_COMM_SO')
            stamp = so.with_name('libqwen_tp_comm.flags')
            if so.stat().st_mtime >= cu.stat().st_mtime and (not stamp.exists() or stamp.read_text() == flags):
                return ctypes.CDLL(str(so))
        except FileNotFoundError:
            pass
    build_dir = resolve_kernel_build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    so = build_dir / 'libqwen_tp_comm.so'
    stamp = build_dir / 'libqwen_tp_comm.flags'
    if so.exists() and so.stat().st_mtime >= cu.stat().st_mtime and (not stamp.exists() or stamp.read_text() == flags):
        return ctypes.CDLL(str(so))
    nvcc = os.environ.get('NVCC') or (str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc') if os.environ.get('CUDA_HOME') else 'nvcc')
    arch = os.environ.get('CUDA_ARCH', 'sm_120')
    tmp = so.with_name('libqwen_tp_comm.so.tmp%d' % os.getpid())
    subprocess.run([nvcc, '-O3', f'-arch={arch}', '-shared', '-Xcompiler', '-fPIC', '-cudart', 'static', *extra, '-o', str(tmp), str(cu)], check=True)
    os.replace(tmp, so)
    stamp.write_text(flags)
    return ctypes.CDLL(str(so))

class Comm:
    def __init__(self,lib,dev,max_n):
        self.lib=lib;self.dev=dev;assert lib.qwen_comm_enable_peers(NG)==0
        self.inbox=[torch.zeros(2*NG*max_n*4//2,dtype=torch.bfloat16,device=dev[d]) for d in range(NG)]   # bytes for 2 parities x NG sources x max_n fp32
        self.flags=[torch.zeros(1024,dtype=torch.int32,device=dev[d]) for d in range(NG)]   # [0,256) flat kernel, [256,544) two-level kernel
        self.seq=[torch.zeros(1,dtype=torch.int32,device=dev[d]) for d in range(NG)];self.ticket=[torch.zeros(1,dtype=torch.int32,device=dev[d]) for d in range(NG)];self.err=[torch.zeros(1,dtype=torch.int32,device=dev[d]) for d in range(NG)]
        region=NG*max_n*4
        self.IP=(ctypes.c_void_p*(NG*2))(*[ctypes.c_void_p(self.inbox[d].data_ptr()+p*region) for d in range(NG) for p in range(2)])
        self.FP=(ctypes.c_void_p*NG)(*[ctypes.c_void_p(self.flags[d].data_ptr()) for d in range(NG)])
        self.enabled=True;self.scale=float(__import__('os').environ.get('QWEN_AR_SCALE','1'));self.hier=__import__('os').environ.get('QWEN_AR_HIER','1')=='1';self.hmin=int(__import__('os').environ.get('QWEN_AR_HMIN','81920'))   # two-level all-reduce from 16 tokens (16*5120 elements) up; QWEN_AR_HIER=0 restores the flat push kernel everywhere   # timing experiments only: <1 moves fewer bytes (wrong numerics), 0 skips the reduction
    def allreduce(self,r,t,stream):
        if not self.enabled:return
        dt=0 if t.dtype==torch.bfloat16 else 1;n=t.numel()
        if self.scale<1.0 and n>=4096:
            if self.scale<=0.0:return
            n=max(8,int(n*self.scale)//8*8)
        fn=self.lib.qwen_arh_launch if (self.hier and n>=self.hmin and n%32==0) else self.lib.qwen_ar_launch
        rc=fn(r,ctypes.c_void_p(stream.cuda_stream),dt,ctypes.c_void_p(t.data_ptr()),ctypes.c_void_p(t.data_ptr()),n,self.IP,self.FP,
            ctypes.c_void_p(self.seq[r].data_ptr()),ctypes.c_void_p(self.ticket[r].data_ptr()),ctypes.c_void_p(self.err[r].data_ptr()));assert rc==0,rc
    def errors(self):return [int(e) for e in self.err]

class QwenTP:
    BUCKETS=(32,64,128,256,512)
    def __init__(self,model_dir,max_len=2048,load=True):
        self.model_dir=Path(model_dir);self.max_len=max_len;self.max_prefill=self.BUCKETS[-1]
        self.dev=[torch.device(f'cuda:{d}') for d in range(NG)];self.lib=build_lib()
        self.comm=Comm(self.lib,self.dev,max(self.max_prefill*H,V+64))
        self.hp=[torch.cuda.Stream(device=self.dev[d],priority=int(__import__('os').environ.get('QWEN_TP_PRIO','-1'))) for d in range(NG)]
        self.cfg=json.loads((self.model_dir/'config.json').read_text())['text_config'];self.theta=float(self.cfg['rope_theta'])
        self.index=json.loads((self.model_dir/'model.safetensors.index.json').read_text())['weight_map'];self._open={};self.prefixes={}
        from concurrent.futures import ThreadPoolExecutor
        self.pool=ThreadPoolExecutor(NG)
        self.native=__import__('os').environ.get('QWEN_NATIVE_LAUNCH','1')=='1';self._nat={}   # C++ launcher with start barrier; QWEN_NATIVE_LAUNCH=0 goes back to the Python thread pool
        self._depth=0;self.comm_retries=0;self.max_retry=2;self._inject=int(__import__('os').environ.get('QWEN_TP_INJECT_ERR','0'))
        if self.native:assert self.lib.qwen_launcher_init()==0
        if load:self.load()
    # ---------------- weights ----------------
    def get(self,name):
        f=self.index[name]
        if f not in self._open:self._open[f]=safe_open(str(self.model_dir/f),'pt','cpu')
        return self._open[f].get_tensor(name)
    def load(self):
        t0=time.perf_counter();self.W=[[None]*NL for _ in range(NG)]
        for l in range(NL):
            p=f'model.language_model.layers.{l}.'
            q=self.get(p+'self_attn.q_proj.weight');k=self.get(p+'self_attn.k_proj.weight');v=self.get(p+'self_attn.v_proj.weight');o=self.get(p+'self_attn.o_proj.weight')
            g=self.get(p+'mlp.gate_proj.weight');u=self.get(p+'mlp.up_proj.weight');d=self.get(p+'mlp.down_proj.weight')
            norms={n:self.get(p+n+'.weight') for n in ('input_layernorm','post_attention_layernorm','self_attn.q_norm','self_attn.k_norm')}
            for r in range(NG):
                dv=self.dev[r]
                self.W[r][l]=dict(wqkv=torch.cat([q[r*QH*HD:(r+1)*QH*HD],k[r*HD:(r+1)*HD],v[r*HD:(r+1)*HD]],0).to(dv),wo=o[:,r*QH*HD:(r+1)*QH*HD].contiguous().to(dv),
                    wgu=torch.cat([g[r*FF:(r+1)*FF],u[r*FF:(r+1)*FF]],0).to(dv),wd=d[:,r*FF:(r+1)*FF].contiguous().to(dv),
                    n1=norms['input_layernorm'].to(dv),n2=norms['post_attention_layernorm'].to(dv),qn=norms['self_attn.q_norm'].to(dv),kn=norms['self_attn.k_norm'].to(dv))
        emb=self.get('model.language_model.embed_tokens.weight');lm=self.get('lm_head.weight');fn=self.get('model.language_model.norm.weight')
        self.embed=[emb.to(self.dev[r]) for r in range(NG)];self.lm=[lm[r*VS:(r+1)*VS].contiguous().to(self.dev[r]) for r in range(NG)];self.fnorm=[fn.to(self.dev[r]) for r in range(NG)]
        # rope tables (interleaved mrope equals plain rope when the three position streams are equal, as for text), bf16 like the reference
        P=self.max_len+8192;inv=1.0/(self.theta**(torch.arange(0,HD,2,dtype=torch.float32)/HD));fr=torch.arange(P,dtype=torch.float32)[:,None]*inv[None,:];em=torch.cat([fr,fr],-1)
        self.cos=[em.cos().to(torch.bfloat16).to(self.dev[r]) for r in range(NG)];self.sin=[em.sin().to(torch.bfloat16).to(self.dev[r]) for r in range(NG)]
        self.kslab=[torch.zeros(NL,self.max_len,HD,device=self.dev[r],dtype=torch.bfloat16) for r in range(NG)];self.vslab=[torch.zeros(NL,self.max_len,HD,device=self.dev[r],dtype=torch.bfloat16) for r in range(NG)]
        for d in range(NG):torch.cuda.synchronize(self.dev[d])   # build time only
        self.load_seconds=time.perf_counter()-t0
    # ---------------- shared math ----------------
    @staticmethod
    def rope(x,c,s):return x*c+torch.cat((-x[...,HD//2:],x[...,:HD//2]),-1)*s
    def prefill_math(self,r,S,upto,ids,start,delta,part):
        """Whole prefill of S (padded) rows through `upto` layers; start/delta are device scalars so one graph serves every cache offset. `part` = partial-sum dtype."""
        dv=self.dev[r];x=self.embed[r].index_select(0,ids);rows=torch.arange(S,device=dv);pos=start+rows;rp=pos+delta
        c=self.cos[r].index_select(0,rp)[:,None,:];s=self.sin[r].index_select(0,rp)[:,None,:]
        mask=(torch.arange(self.max_len,device=dv)[None,:]<=pos[:,None])[None,None]
        for l in range(upto):
            w=self.W[r][l];h=F.rms_norm(x,(H,),w['n1'],EPS);qkv=F.linear(h,w['wqkv'])
            q=qkv[:,:QH*HD].reshape(S,QH,HD);k=qkv[:,QH*HD:(QH+1)*HD].reshape(S,1,HD);v=qkv[:,(QH+1)*HD:].reshape(S,1,HD)
            q=F.rms_norm(q,(HD,),w['qn'],EPS);k=F.rms_norm(k,(HD,),w['kn'],EPS);q=self.rope(q,c,s);k=self.rope(k,c,s)
            self.kslab[r][l].index_copy_(0,pos,k[:,0]);self.vslab[r][l].index_copy_(0,pos,v[:,0])
            a=F.scaled_dot_product_attention(q.permute(1,0,2)[None],self.kslab[r][l][None,None],self.vslab[r][l][None,None],attn_mask=mask,enable_gqa=True)
            o=torch.mm(a[0].permute(1,0,2).reshape(S,QH*HD),w['wo'].t(),out_dtype=part);self.comm.allreduce(r,o,self.hp[r]);x=x+o.to(torch.bfloat16)
            h=F.rms_norm(x,(H,),w['n2'],EPS);gu=F.linear(h,w['wgu']);d=torch.mm(F.silu(gu[:,:FF])*gu[:,FF:],w['wd'].t(),out_dtype=part);self.comm.allreduce(r,d,self.hp[r]);x=x+d.to(torch.bfloat16)
        return x
    # ---------------- graph construction ----------------
    def _capture(self,fn):
        """Warm the math up without the collective (a half-launched eager step would stall on it), then capture one graph per rank."""
        self.comm.enabled=False
        for r in range(NG):
            with torch.cuda.device(self.dev[r]),torch.cuda.stream(self.hp[r]):fn(r)
            self.hp[r].synchronize()
        self.comm.enabled=True;gs=[]
        for r in range(NG):
            with torch.cuda.device(self.dev[r]):
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=self.hp[r]):fn(r)
                gs.append(g)
        return gs
    @torch.inference_mode()
    def build_all(self,uptos=(NL,50),warm=True):
        self.ids_buf={};self.start_t=[torch.zeros(1,dtype=torch.long,device=self.dev[r]) for r in range(NG)];self.delta_t=[torch.zeros(1,dtype=torch.long,device=self.dev[r]) for r in range(NG)]
        self.pgraph={};self.phid={}
        for S in self.BUCKETS:
            self.ids_buf[S]=[torch.zeros(S,dtype=torch.long,device=self.dev[r]) for r in range(NG)]
            for upto in uptos:
                out=[None]*NG
                def fn(r,S=S,upto=upto,out=out):out[r]=self.prefill_math(r,S,upto,self.ids_buf[S][r],self.start_t[r],self.delta_t[r],torch.bfloat16)
                self.pgraph[(S,upto)]=self._capture(fn);self.phid[(S,upto)]=out
        # vocab logits of one hidden row
        self.x_row=[torch.zeros(1,H,dtype=torch.bfloat16,device=self.dev[r]) for r in range(NG)];self.lg=[torch.zeros(V+64,dtype=torch.float32,device=self.dev[r]) for r in range(NG)]
        def lfn(r):
            xn=F.rms_norm(self.x_row[r],(H,),self.fnorm[r],EPS);full=torch.zeros(V+64,device=self.dev[r],dtype=torch.float32);full[r*VS:(r+1)*VS]=F.linear(xn,self.lm[r]).float()[0]
            self.comm.allreduce(r,full,self.hp[r]);self.lg[r].copy_(full)
        self.lgraph=self._capture(lfn)
        # one-token greedy decode
        self.pos=[torch.zeros(1,dtype=torch.long,device=self.dev[r]) for r in range(NG)];self.x_in=[torch.zeros(1,H,dtype=torch.bfloat16,device=self.dev[r]) for r in range(NG)];self.tok=[torch.zeros(1,dtype=torch.long,device=self.dev[r]) for r in range(NG)]
        self.pack_idx=[torch.tensor([2*r,2*r+1],device=self.dev[r]) for r in range(NG)]
        self.s_inv=[torch.ones(1,device=self.dev[r]) for r in range(NG)];self.s_gum=[torch.zeros(1,device=self.dev[r]) for r in range(NG)]   # 1/temperature and Gumbel noise scale (0 = greedy), set per generate() call
        for r in range(NG):
            with torch.cuda.device(self.dev[r]):torch.cuda.manual_seed(7919+r)
        def dfn(r):
            dv=self.dev[r];x=self.x_in[r];pos=self.pos[r];rp=pos+self.delta_t[r];c=self.cos[r].index_select(0,rp);s=self.sin[r].index_select(0,rp)
            bias=torch.zeros(1,self.max_len,device=dv,dtype=torch.float32).masked_fill(torch.arange(self.max_len,device=dv)[None,:]>pos[:,None],float('-inf'))
            for l in range(NL):
                w=self.W[r][l];h=F.rms_norm(x,(H,),w['n1'],EPS);qkv=F.linear(h,w['wqkv'])
                q=qkv[:,:QH*HD].reshape(QH,HD);k=qkv[:,QH*HD:(QH+1)*HD].reshape(1,HD);v=qkv[:,(QH+1)*HD:].reshape(1,HD)
                q=F.rms_norm(q,(HD,),w['qn'],EPS);k=F.rms_norm(k,(HD,),w['kn'],EPS);q=self.rope(q,c,s);k=self.rope(k,c,s)
                self.kslab[r][l].index_copy_(0,pos,k);self.vslab[r][l].index_copy_(0,pos,v)
                sc=torch.mm(q,self.kslab[r][l].t(),out_dtype=torch.float32)*(HD**-0.5)+bias;a=torch.mm(torch.softmax(sc,-1).to(torch.bfloat16),self.vslab[r][l])
                o=torch.mm(a.reshape(1,QH*HD),w['wo'].t(),out_dtype=torch.float32);self.comm.allreduce(r,o,self.hp[r]);x=x+o.to(torch.bfloat16)
                h=F.rms_norm(x,(H,),w['n2'],EPS);gu=F.linear(h,w['wgu']);d=torch.mm(F.silu(gu[:,:FF])*gu[:,FF:],w['wd'].t(),out_dtype=torch.float32);self.comm.allreduce(r,d,self.hp[r]);x=x+d.to(torch.bfloat16)
            xn=F.rms_norm(x,(H,),self.fnorm[r],EPS);lg=F.linear(xn,self.lm[r]).float()[0]
            tv,ti=lg.topk(16);u=torch.rand(16,device=dv).clamp_(1e-9,1-1e-6);nz=tv*self.s_inv[r]-self.s_gum[r]*torch.log(-torch.log(u));val,j=nz.max(0);idx=ti.gather(0,j.reshape(1)).reshape(())   # Gumbel-max over each shard's top 16 (greedy when the scale is 0)
            pack=torch.zeros(16,device=dv,dtype=torch.float32).index_copy_(0,self.pack_idx[r],torch.stack([val,(idx+r*VS).float()]));self.comm.allreduce(r,pack,self.hp[r])
            best=pack[0::2].argmax().reshape(1);nxt=pack[1::2].gather(0,best).long();self.tok[r].copy_(nxt);self.x_in[r].copy_(self.embed[r].index_select(0,nxt));pos.add_(1)
        self.dgraph=self._capture(dfn)
        if warm:self.warm_all()
    # ---------------- execution: every device op runs on the engine's own high-priority stream, never on the default stream the DiT may use ----------------
    def _on(self,r):
        class Ctx:
            def __init__(c):c.d=torch.cuda.device(self.dev[r]);c.s=torch.cuda.stream(self.hp[r])
            def __enter__(c):c.d.__enter__();c.s.__enter__()
            def __exit__(c,*a):c.s.__exit__(*a);c.d.__exit__(*a)
        return Ctx()
    def _replay(self,gs,pre=None):
        """Launch the 8 per-GPU graphs from 8 threads: a large graph's launch can block the CPU for seconds (its work queue is full), and a rank stuck in its launch must not
        keep the other ranks from being launched while the first rank spins in a collective. `pre(r)` (input copies) runs in the same thread and stream before the replay."""
        if self.native:
            for r in range(NG):
                with torch.inference_mode(),self._on(r):
                    if pre is not None:pre(r)
            v=self._nat.get(id(gs))
            if v is None:
                ex=(ctypes.c_void_p*NG)(*[ctypes.c_void_p(int(g.raw_cuda_graph_exec())) for g in gs]);st=(ctypes.c_void_p*NG)(*[ctypes.c_void_p(self.hp[r].cuda_stream) for r in range(NG)])
                v=self._nat[id(gs)]=(ex,st,gs)             # gs kept alive so id() stays unique
            ns=(ctypes.c_longlong*NG)();rc=self.lib.qwen_launch_all(v[0],v[1],ns);assert rc==0,rc
            self.launch_ms=[round(x/1e6,2) for x in ns];return
        def one(r):
            t=time.perf_counter()
            with torch.inference_mode(),self._on(r):   # inference mode is thread-local: the pool threads touch the engine's inference tensors
                if pre is not None:pre(r)
                gs[r].replay()
            return round((time.perf_counter()-t)*1000,1)
        self.launch_ms=list(self.pool.map(one,range(NG)))
    def _read_err(self):
        out=[]
        for r in range(NG):
            with torch.inference_mode(),self._on(r):out.append(int(self.comm.err[r].cpu()))
        return out
    def recover(self):
        """After an all-reduce timeout every kernel has finished (each rank either got its flags or gave up): clear flags, epoch counter, ticket and error word on all ranks so the next call starts clean."""
        self.sync()
        for r in range(NG):
            with torch.inference_mode(),self._on(r):
                self.comm.flags[r].zero_();self.comm.seq[r].zero_();self.comm.ticket[r].zero_();self.comm.err[r].zero_()
        self.sync()
    def _guarded(self,fn,*a,**k):
        """Run a whole engine call; if any all-reduce timed out (garbage in that call) recover the comm state and run it again. Nested calls pass through."""
        if self._depth>0:return fn(*a,**k)
        self._depth+=1
        try:
            for attempt in range(self.max_retry+1):
                out=fn(*a,**k);errs=self._read_err()
                if self._inject>0:self._inject-=1;errs[3]=1       # test hook QWEN_TP_INJECT_ERR=n: pretend the first n calls timed out
                if not any(errs):return out
                self.comm_retries+=1;print('QWEN_TP comm timeout, errors',errs,'-> recover and retry',attempt+1,'of',self.max_retry,flush=True);self.recover()
            raise RuntimeError('QWEN_TP all-reduce timed out on every attempt')
        finally:self._depth-=1
    def sync(self):
        for r in range(NG):self.hp[r].synchronize()   # this engine's stream only: a device-wide sync would also wait for the DiT's kernels
    # ---------------- API ----------------
    def cpu(self,t):
        """Device-to-host copy on this engine's stream (a copy on the default stream could queue behind the DiT's work)."""
        with self._on(0):out=t.cpu()
        return out
    @torch.inference_mode()
    def prefill(self,ids,start=0,delta=0,upto=NL):
        """Run `ids` at cache rows [start:start+len); returns hidden [len,H] after `upto` layers (on GPU0). Chunks longer than the largest bucket."""
        outs=[];off=0
        while off<len(ids):
            part=ids[off:off+self.max_prefill];S=next(b for b in self.BUCKETS if b>=len(part));assert start+off+S<=self.max_len,'KV slab too small'
            host=torch.tensor(part+[0]*(S-len(part)),dtype=torch.long);o=off
            def pre(r,S=S,host=host,o=o):
                self.ids_buf[S][r].copy_(host);self.start_t[r].fill_(start+o);self.delta_t[r].fill_(delta)
            self._replay(self.pgraph[(S,upto)],pre);self.sync()
            with self._on(0):outs.append(self.phid[(S,upto)][0][:len(part)].clone())
            off+=len(part)
        self.hp[0].synchronize()
        with self._on(0):return torch.cat(outs,0) if len(outs)>1 else outs[0]
    @torch.inference_mode()
    def logits_of_row(self,h,row=-1):
        """fp32 logits [V] (CPU) for hidden row `row` of h (hidden after all layers)."""
        def pre(r):self.x_row[r].copy_((h[row:row+1] if row!=-1 else h[-1:]).to(self.dev[r]))
        self._replay(self.lgraph,pre);self.sync()
        with self._on(0):out=self.lg[0][:V].clone().cpu()
        return out
    @torch.inference_mode()
    def start_decode(self,first_token,pos,delta=0):
        def pre(r):self.pos[r].fill_(pos);self.delta_t[r].fill_(delta);self.x_in[r].copy_(self.embed[r][first_token].reshape(1,H))
        for r in range(NG):
            with self._on(r):pre(r)
        self.sync()
    @torch.inference_mode()
    def decode_step(self):
        self._replay(self.dgraph);self.hp[0].synchronize();return int(self.tok[0].cpu())
    def start_t_zero(self):
        for r in range(NG):
            with self._on(r):self.start_t[r].zero_();self.delta_t[r].zero_();self.pos[r].zero_()
        self.sync()
    @torch.inference_mode()
    def warm_all(self):
        """Launch every graph once on all ranks: the first launch of a big graph costs seconds per device, which must not happen while another rank spins in a collective."""
        t0=time.perf_counter();self.start_t_zero()
        for key,gs in list(self.pgraph.items())+[('logits',self.lgraph),('decode',self.dgraph)]:
            self._replay(gs);self.sync()
        self.warm_seconds=time.perf_counter()-t0
    # ---------------- prefix KV ----------------
    @torch.inference_mode()
    def save_prefix(self,name,length,layers=NL):
        k=[None]*NG;v=[None]*NG
        for r in range(NG):
            with self._on(r):k[r]=self.kslab[r][:layers,:length].clone();v[r]=self.vslab[r][:layers,:length].clone()
        self.sync();self.prefixes[name]=dict(length=length,layers=layers,k=k,v=v)
    @torch.inference_mode()
    def restore_prefix(self,name,upto=None):
        """Copy a saved prefix back into the slab and return its length; `upto` restores only the first `upto` positions (a conversation rolled back to an earlier turn)."""
        p=self.prefixes[name];n=p['length'] if upto is None else min(int(upto),p['length'])
        for r in range(NG):
            with self._on(r):self.kslab[r][:p['layers'],:n].copy_(p['k'][r][:,:n]);self.vslab[r][:p['layers'],:n].copy_(p['v'][r][:,:n])
        self.sync();return n
    @torch.inference_mode()
    def import_hf_prefix(self,name,ref_kv,h50,delta):
        """ref_kv: list over layers of (k,v) [1,8,P,128] from the HF pass (post-rope); rank r takes kv head r. h50: [1,P,H] layer-50 features of the prefix."""
        P=ref_kv[0][0].shape[2];L=len(ref_kv)
        for r in range(NG):
            with self._on(r):
                for l,(k,v) in enumerate(ref_kv):self.kslab[r][l,:P]=k[0,r].to(self.dev[r]);self.vslab[r][l,:P]=v[0,r].to(self.dev[r])
        self.sync();self.save_prefix(name,P,L);self.prefixes[name]['delta']=delta
    @staticmethod
    def _sample_first(lg,sample,eos):
        """Top-k / temperature sample of the first token (never an end token); the seed makes a retried call reproduce the same choice."""
        import random
        v,i=torch.topk(lg.float(),int(sample.get('topk',8))+len(eos));keep=[(float(a),int(b)) for a,b in zip(v,i) if int(b) not in eos][:int(sample.get('topk',8))]
        m=max(a for a,_ in keep);w=[__import__('math').exp((a-m)/float(sample.get('temp',0.8))) for a,_ in keep]
        return random.Random(sample.get('seed')).choices([b for _,b in keep],weights=w)[0]
    # ---------------- one picture in the prompt (perception) ----------------
    def _layers_eager(self,r,x,pos,c,s,mask,add=None,num_layers=NL):
        """The prefill layer stack of prefill_math, eager, on given input rows and rope tables; `add` = {layer: (rows, features)} adds the deepstack
        features of the picture after that layer (Qwen3-VL adds them after decoder layers 0..2)."""
        S=x.shape[0]
        for l in range(num_layers):
            w=self.W[r][l];h=F.rms_norm(x,(H,),w['n1'],EPS);qkv=F.linear(h,w['wqkv'])
            q=qkv[:,:QH*HD].reshape(S,QH,HD);k=qkv[:,QH*HD:(QH+1)*HD].reshape(S,1,HD);v=qkv[:,(QH+1)*HD:].reshape(S,1,HD)
            q=F.rms_norm(q,(HD,),w['qn'],EPS);k=F.rms_norm(k,(HD,),w['kn'],EPS);q=self.rope(q,c,s);k=self.rope(k,c,s)
            self.kslab[r][l].index_copy_(0,pos,k[:,0]);self.vslab[r][l].index_copy_(0,pos,v[:,0])
            a=F.scaled_dot_product_attention(q.permute(1,0,2)[None],self.kslab[r][l][None,None],self.vslab[r][l][None,None],attn_mask=mask,enable_gqa=True)
            o=torch.mm(a[0].permute(1,0,2).reshape(S,QH*HD),w['wo'].t(),out_dtype=torch.bfloat16);self.comm.allreduce(r,o,self.hp[r]);x=x+o
            h=F.rms_norm(x,(H,),w['n2'],EPS);gu=F.linear(h,w['wgu']);d=torch.mm(F.silu(gu[:,:FF])*gu[:,FF:],w['wd'].t(),out_dtype=torch.bfloat16);self.comm.allreduce(r,d,self.hp[r]);x=x+d
            if add is not None and l in add:x=x.index_add(0,add[l][0],add[l][1])
        return x
    @torch.inference_mode()
    def prefill_mm(self,ids,start,mm,num_layers=NL):
        """Eager prefill of ids[start:] (cache rows start..len(ids)) holding one picture: mm=dict(row, emb [N,H], ds [3 x [N,H]], gh, gw) on the CPU.
        The picture rows take the vision embeddings and 3-D M-RoPE positions (t=row, h=row+i, w=row+j, sections interleaved as in HF
        Qwen3VLTextRotaryEmbedding), the deepstack features are added after layers 0..2, and the text after the picture is shifted by
        delta=max(gh,gw)-N (HF get_rope_index). Returns (hidden [len,H] on GPU0, delta for the decode)."""
        a,N,gh,gw=mm['row'],mm['emb'].shape[0],mm['gh'],mm['gw'];assert gh*gw==N and start<=a and a+N<=len(ids),(start,a,N,gh,gw,len(ids))
        delta=max(gh,gw)-N;n=len(ids)-start;rows=torch.arange(start,len(ids));p3=torch.stack([rows,rows,rows]).clone()
        img=(rows>=a)&(rows<a+N);i=torch.arange(N);p3[0,img]=a;p3[1,img]=a+i//gw;p3[2,img]=a+i%gw;p3[:,rows>=a+N]+=delta
        rs=self.cfg.get('rope_scaling') or self.cfg.get('rope_parameters') or {};sec=rs.get('mrope_section',[24,20,20])
        inv=1.0/(self.theta**(torch.arange(0,HD,2,dtype=torch.float32)/HD));fr=p3[...,None].float()*inv;f=fr[0].clone()
        for d,off in ((1,1),(2,2)):sl=slice(off,sec[d]*3,3);f[:,sl]=fr[d][:,sl]
        em=torch.cat([f,f],-1);cos=em.cos().to(torch.bfloat16);sin=em.sin().to(torch.bfloat16)
        ids_t=torch.tensor(ids[start:],dtype=torch.long);emb=mm['emb'].to(torch.bfloat16);ds=[x.to(torch.bfloat16) for x in mm['ds']];outs=[]
        for o in range(0,n,self.max_prefill):
            m=min(self.max_prefill,n-o);sl=slice(o,o+m);loc=torch.nonzero(img[sl]).flatten();gi=rows[sl][loc]-a;res=[None]*NG
            def one(r):
                with torch.inference_mode(),self._on(r):
                    dv=self.dev[r];x=self.embed[r].index_select(0,ids_t[sl].to(dv));kd=loc.to(dv)
                    if len(loc):x=x.index_copy(0,kd,emb[gi].to(dv))
                    pos=rows[sl].to(dv);c=cos[sl].to(dv)[:,None,:];s=sin[sl].to(dv)[:,None,:]
                    mask=(torch.arange(self.max_len,device=dv)[None,:]<=pos[:,None])[None,None]
                    add={l:(kd,ds[l][gi].to(dv)) for l in range(len(ds))} if len(loc) else None
                    res[r]=self._layers_eager(r,x,pos,c,s,mask,add,num_layers=num_layers)
            list(self.pool.map(one,range(NG)));self.sync()
            with self._on(0):outs.append(res[0].clone())
        self.hp[0].synchronize()
        with self._on(0):return (torch.cat(outs,0) if len(outs)>1 else outs[0]),delta
    @torch.inference_mode()
    def prefill_mm_multi(self,ids,start,mm_blocks,num_layers=NL):
        """Eager prefill of ids[start:] supporting 0..9 images and 0..3 video blocks (official H3 9+3).
        `mm_blocks` is a list of dicts: {row, emb [N,H], ds [3 x [N,H]], gt (default 1), gh, gw} sorted by `row`.
        Computes exact Qwen3-VL 3D M-RoPE positions (matching HF `get_rope_index`) and accumulates `delta`."""
        n=len(ids)-start;rows=torch.arange(start,len(ids));p3=torch.empty((3,n),dtype=torch.long)
        blocks=sorted(mm_blocks,key=lambda b:int(b['row']))
        img_mask=torch.zeros(n,dtype=torch.bool);emb_parts=[];ds_parts=[[] for _ in range(3)]
        cum_delta=0;cursor=start
        for b in blocks:
            a=int(b['row']);gt=int(b.get('gt',1));gh=int(b['gh']);gw=int(b['gw']);N=int(b['emb'].shape[0])
            assert gt*gh*gw==N and cursor<=a and a+N<=len(ids),(cursor,a,gt,gh,gw,N,len(ids))
            if a>cursor:
                sl_t=slice(cursor-start,a-start);vals=torch.arange(cursor,a)+cum_delta
                p3[0,sl_t]=vals;p3[1,sl_t]=vals;p3[2,sl_t]=vals
            sl_v=slice(a-start,a+N-start);base=a+cum_delta;idx=torch.arange(N)
            p3[0,sl_v]=base+idx//(gh*gw);p3[1,sl_v]=base+(idx//gw)%gh;p3[2,sl_v]=base+idx%gw
            img_mask[sl_v]=True;emb_parts.append(b['emb'].to(torch.bfloat16))
            b_ds=b.get('ds') or []
            for l_i in range(min(3,len(b_ds))):ds_parts[l_i].append(b_ds[l_i].to(torch.bfloat16))
            cum_delta+=max(gt,gh,gw)-N;cursor=a+N
        if cursor<len(ids):
            sl_t=slice(cursor-start,n);vals=torch.arange(cursor,len(ids))+cum_delta
            p3[0,sl_t]=vals;p3[1,sl_t]=vals;p3[2,sl_t]=vals
        rs=self.cfg.get('rope_scaling') or self.cfg.get('rope_parameters') or {};sec=rs.get('mrope_section',[24,20,20])
        inv=1.0/(self.theta**(torch.arange(0,HD,2,dtype=torch.float32)/HD));fr=p3[...,None].float()*inv;f=fr[0].clone()
        for d,off in ((1,1),(2,2)):sl=slice(off,sec[d]*3,3);f[:,sl]=fr[d][:,sl]
        em=torch.cat([f,f],-1);cos=em.cos().to(torch.bfloat16);sin=em.sin().to(torch.bfloat16)
        ids_t=torch.tensor(ids[start:],dtype=torch.long)
        emb_all=torch.cat(emb_parts,0) if emb_parts else None
        ds_all=[torch.cat(parts,0) for parts in ds_parts if parts] if emb_parts else []
        # Map every visual token in `0..n` to its compact index in `emb_all`
        vis_idx_full=torch.full((n,),-1,dtype=torch.long)
        if emb_all is not None:vis_idx_full[img_mask]=torch.arange(emb_all.shape[0])
        outs=[]
        for o in range(0,n,self.max_prefill):
            m=min(self.max_prefill,n-o);sl=slice(o,o+m);loc=torch.nonzero(img_mask[sl]).flatten();gi=vis_idx_full[sl][loc];res=[None]*NG
            def one(r):
                with torch.inference_mode(),self._on(r):
                    dv=self.dev[r];x=self.embed[r].index_select(0,ids_t[sl].to(dv));kd=loc.to(dv)
                    if len(loc) and emb_all is not None:x=x.index_copy(0,kd,emb_all[gi].to(dv))
                    pos=rows[sl].to(dv);c=cos[sl].to(dv)[:,None,:];s=sin[sl].to(dv)[:,None,:]
                    mask=(torch.arange(self.max_len,device=dv)[None,:]<=pos[:,None])[None,None]
                    add={l:(kd,ds_all[l][gi].to(dv)) for l in range(len(ds_all))} if (len(loc) and ds_all) else None
                    res[r]=self._layers_eager(r,x,pos,c,s,mask,add,num_layers=num_layers)
            list(self.pool.map(one,range(NG)));self.sync()
            with self._on(0):outs.append(res[0].clone())
        self.hp[0].synchronize()
        with self._on(0):return (torch.cat(outs,0) if len(outs)>1 else outs[0]),cum_delta
    @torch.inference_mode()
    def generate(self,ids,max_new,eos=(),cancel=None,delta=0,prefix=None,sample=None,prefix_upto=None,mm=None):
        """Greedy, except the FIRST token when `sample=dict(topk,temp,seed)` is given (a different opening word sends the whole line another way). (Restore prefix,) prefill the rest,
        then one graph replay per token. Returns (new token ids, stats)."""
        t0=time.perf_counter();start=self.restore_prefix(prefix,prefix_upto) if prefix else 0
        h,delta=self.prefill_mm(ids,start,mm) if mm else (self.prefill(ids[start:],start,delta),delta);lg=self.logits_of_row(h);first=int(lg.argmax()) if not sample else self._sample_first(lg,sample,eos);t1=time.perf_counter();out=[first]
        inv,gum=((1.0/max(1e-3,float(sample.get('temp',0.8))),1.0) if sample else (1.0,0.0))
        for r in range(NG):
            with self._on(r):self.s_inv[r].fill_(inv);self.s_gum[r].fill_(gum)
        if first in eos or max_new<=1:return out,dict(prefill_s=t1-t0,decode_s=0.0,n=len(out))
        self.start_decode(first,len(ids),delta);ts=[]
        for _ in range(max_new-1):
            if cancel is not None and cancel():break
            t=time.perf_counter();tk=self.decode_step();ts.append(time.perf_counter()-t);out.append(tk)
            if tk in eos:break
        return out,dict(prefill_s=t1-t0,decode_s=sum(ts),n=len(out),ms_per_token=1000*sum(ts)/max(1,len(ts)))

def _wrap_guard(name):
    raw=getattr(QwenTP,name)
    def w(self,*a,**k):return self._guarded(raw,self,*a,**k)
    w.__name__=name;w.__doc__=raw.__doc__;setattr(QwenTP,name,w)
for _n in ('prefill','prefill_mm','prefill_mm_multi','logits_of_row','generate'):_wrap_guard(_n)
