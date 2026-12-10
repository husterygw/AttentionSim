"""Fixed two-rank NCCL all-gather then stable partial-O/LSE merge (FP32)."""
import torch
import torch.distributed as dist


class PartialMerge:
    def __init__(self, rows, dim):
        rank=dist.get_rank()
        device=torch.cuda.current_device()
        gen=torch.Generator(device=device).manual_seed(321+rank)
        self.local=torch.randn(rows,dim+1,device=device,generator=gen)
        self.local[:,0]*=8
        self.local[::3,0]=-torch.inf
        self.local[1::5,0]=1000 if rank else -1000
        self.all=torch.empty((2*rows,dim+1),device=device)
        self.parts=self.all.view(2,rows,dim+1)
        self.gather()
        torch.cuda.synchronize()

    def gather(self):
        dist.all_gather_into_tensor(self.all,self.local)

    def merge(self):
        logits=self.parts[:,:,0]
        maximum=logits.amax(dim=0).clamp_min(torch.finfo(logits.dtype).min)
        weights=(logits-maximum).exp()
        denom=weights.sum(dim=0)
        out=(weights.unsqueeze(-1)*self.parts[:,:,1:]).sum(dim=0)/denom.clamp_min(1).unsqueeze(-1)
        return out, maximum+denom.log()

    def run(self):
        self.gather()
        return self.merge()

    def verify(self):
        actual,lse=self.run()
        a,b=self.parts.double()
        ref=torch.logaddexp(a[:,0],b[:,0])
        wa=torch.nan_to_num((a[:,0]-ref).exp(),nan=0)
        wb=torch.nan_to_num((b[:,0]-ref).exp(),nan=0)
        torch.testing.assert_close(lse.double(),ref,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(actual.double(),wa[:,None]*a[:,1:]+wb[:,None]*b[:,1:],atol=3e-5,rtol=3e-5)
