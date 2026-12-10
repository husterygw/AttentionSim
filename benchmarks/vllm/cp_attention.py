"""Fixed two-rank causal MHA schedules using ATen FlashAttention and NCCL."""
from types import SimpleNamespace
import torch
import torch.distributed as dist
from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce


class Case:
    def __init__(self,mode,b,h,length,dim=128):
        self.mode,self.b,self.h,self.n,self.d=mode,b,h,length,dim
        self.rank=dist.get_rank();self.group=SimpleNamespace(world_size=2,device_group=dist.group.WORLD)
        # Global construction is a benchmark fixture. Timed kernels consume
        # rank-local contiguous tensors and only the explicitly gathered history.
        gen=torch.Generator(device="cuda").manual_seed(534)
        def tensor(n):
            return torch.randn(b,h,n,dim,device="cuda",dtype=torch.bfloat16,generator=gen)
        qn=2*length if mode=="pcp" else 1
        self.qglobal=tensor(qn)
        self.kglobal=tensor(2*length);self.vglobal=tensor(2*length)
        if mode=="pcp":
            region=slice(self.rank*length,(self.rank+1)*length)
            self.q=self.qglobal[:,:,region].contiguous()
            k,v=self.kglobal[:,:,region],self.vglobal[:,:,region]
        else:
            self.q=self.qglobal
            # Round-robin 1-token interleave; the single query sees all history.
            k,v=self.kglobal[:,:,self.rank::2],self.vglobal[:,:,self.rank::2]
        self.send=torch.stack((k,v)).contiguous();self.recv=torch.empty((4,b,h,length,dim),device="cuda",dtype=k.dtype)
        self.gather()
        self.partial=self.flash(self.send,mode=="pcp")
        self.other=self.flash(self.recv[:2],False)

    def flash(self,kv,causal):
        out,lse,*_=torch.ops.aten._scaled_dot_product_flash_attention(self.q,kv[0],kv[1],0.,causal)
        return out,lse[:,:,:self.q.shape[2]]

    def gather(self):
        dist.all_gather_into_tensor(self.recv,self.send)

    @staticmethod
    def merge(a,b):
        y,z=a;t,w=b
        lse=torch.logaddexp(z,w)
        return ((z-lse).exp().unsqueeze(-1)*y+(w-lse).exp().unsqueeze(-1)*t).to(y.dtype)

    def scatter(self,partial):
        y,z=partial
        return dcp_a2a_lse_reduce(y.squeeze(2),z.squeeze(2),self.group)

    def run(self):
        if self.mode=="dcp":
            return self.scatter(self.flash(self.send,False))
        self.gather()
        local=self.flash(self.send,True)
        if self.rank==0:return local[0]
        remote=self.flash(self.recv[:2],False)
        return self.merge(local,remote)

    def verify(self):
        actual=self.run()
        heads=[0,self.h//2-1] if self.mode=="dcp" else [0,self.h-1]
        worst=0.
        for i in {0,self.b-1}:
            for j in heads:
                global_h=j+self.rank*self.h//2 if self.mode=="dcp" else j
                for t in ({0,self.n-1} if self.mode=="pcp" else {0}):
                    stop=2*self.n if self.mode=="dcp" else self.rank*self.n+t+1
                    k=self.kglobal[i,global_h,:stop].double()
                    q=self.q[i,global_h,t].double();v=self.vglobal[i,global_h,:stop].double()
                    ref=(k@q*self.d**-.5).softmax(0)@v
                    y=actual[i,j].double() if self.mode=="dcp" else actual[i,j,t].double()
                    torch.testing.assert_close(y,ref,atol=.006,rtol=.025)
                    worst=max(worst,(y-ref).abs().max().item())
        return worst
