"""Isolated BF16 tile services and paged cache writes, with no full attention call."""
import torch
import triton
import triton.language as tl

@triton.jit
def tile(Q,K,V,O, L:tl.constexpr, R:tl.constexpr, MODE:tl.constexpr, M:tl.constexpr, N:tl.constexpr):
    c=tl.program_id(0)
    i=tl.arange(0,M)
    j=tl.arange(0,N)
    d=tl.arange(0,128)
    q=tl.load(Q+c*M*128+i[:,None]*128+d[None,:],mask=i[:,None]<R,other=0)
    acc=tl.full((M,128),0,tl.float32)
    sums=tl.full((M,),0,tl.float32)
    for block in range(triton.cdiv(L,N)):
        t=block*N+j
        if MODE==0:
            k=tl.load(K+c*L*128+t[:,None]*128+d[None,:],mask=t[:,None]<L,other=0)
            score=tl.dot(q,tl.trans(k))*.1275
            maxima=tl.max(tl.where(t[None,:]<L,score,-float("inf")),1)
            weights=tl.exp2(score-maxima[:,None])
            sums+=tl.sum(tl.where(t[None,:]<L,weights,0.),1)
        else:
            v=tl.load(V+c*L*128+t[:,None]*128+d[None,:],mask=t[:,None]<L,other=0)
            # Feed PV a synthetic BF16 probability tile; no score product or exponent here.
            weights=((i[:,None]+j[None,:]+block)%7).to(tl.bfloat16)
            acc+=tl.dot(weights,v)
    if MODE==0:
        tl.store(O+c*M*128+i*128,sums,mask=i<R)
    else:
        tl.store(O+c*M*128+i[:,None]*128+d[None,:],acc,mask=i[:,None]<R)

@triton.jit
def merge(P,O,S:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,128)
    top=-float("inf")
    norm=0.
    val=tl.full((128,),0,tl.float32)
    for s in range(S):
        offset=(row*S+s)*130
        m=tl.load(P+offset)
        z=tl.maximum(m,top)
        a=tl.exp(top-z)
        b=tl.exp(m-z)
        val=val*a+tl.load(P+offset+2+d)*b
        norm=norm*a+tl.load(P+offset+1)*b
        top=z
    tl.store(O+row*128+d,val/norm)

def sample(fn):
    from statistics import median
    fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(12): fn()
    for _ in range(3):graph.replay()
    times=[]
    for _ in range(7):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();graph.replay();b.record();b.synchronize()
        times.append(a.elapsed_time(b)*1000/12)
    return times

def collect(dest):
    from harness.native import persist
    import vllm._custom_ops
    import triton
    from pathlib import Path
    from harness.native import sha
    torch.manual_seed(1)
    kw=dict(device="cuda",dtype=torch.bfloat16)
    samples=[]
    def add(name,axes,fn):
        samples.append(dict(probe=name,**axes,samples_us=sample(fn)))
    for c in (1,8,32,148,296,592):
        for l in (1,8,16,64,256,1024):
            k=torch.randn(c,l,128,**kw)
            v=torch.randn_like(k)
            for r in (1,8,32,128):
                m=max(16,r)
                q=torch.randn(c,m,128,**kw)
                out=torch.empty_like(q)
                for mode,name in enumerate(("qk_stats","pv")):
                    add(name,dict(ctas=c,tokens=l,rows=r),lambda:tile[(c,)](q,k,v,out,l,r,mode,m,32,num_warps=4))
        for s in (1,2,4,8,16,64):
            part=torch.rand(c,s,130,device="cuda",dtype=torch.float32)
            out=torch.empty(c,128,**kw)
            add("merge",dict(rows=c,splits=s),lambda:merge[(c,)](part,out,s))
    for tokens in (1,8,32,148,512,2048,8192):
        for g in (1,4,16,64):
            k=torch.randn(tokens,g,128,**kw);v=torch.randn_like(k)
            pages=triton.cdiv(tokens,64)
            cache=torch.zeros((pages,g,64,256),**kw)
            key,value=cache.transpose(1,2).split(128,dim=-1)
            slots=torch.arange(tokens,device="cuda",dtype=torch.long)
            scale=torch.ones((),device="cuda",dtype=torch.float32)
            add("kv_update",dict(tokens=tokens,kv_heads=g),lambda:torch.ops._C_cache_ops.reshape_and_cache_flash(k,v,key,value,slots,"auto",scale,scale))
    persist(dest,dict(device=str(torch.cuda.get_device_properties(0)),torch=str(torch.__version__),triton=triton.__version__,source_sha256=sha(Path(__file__)),samples=samples))

if __name__=="__main__":
    import sys
    collect(sys.argv[1])
