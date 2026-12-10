"""Two-rank vLLM DCP head-scatter via one packed NCCL all-to-all."""
from types import SimpleNamespace
import torch
import torch.distributed as dist
from vllm.v1.attention.ops import dcp


class DCP:
    def __init__(self,b,h,d):
        self.b,self.h,self.d=b,h,d
        gen=torch.Generator(device="cuda").manual_seed(43+dist.get_rank())
        self.x=torch.randn(b,h,d,device="cuda",dtype=torch.bfloat16,generator=gen)
        self.lse=torch.randn(b,h,device="cuda",generator=gen)*8
        self.lse[::5]=1000 if dist.get_rank() else -1000
        self.group=SimpleNamespace(world_size=2,device_group=dist.group.WORLD)
        self.send,self.recv=dcp._dcp_a2a_send_recv_buffers((2,b,h//2,d+2),self.x.device,self.x.dtype)
        self.pack();self.exchange()

    def pack(self):
        dcp._dcp_a2a_pack_send(self.x,self.lse,self.send,2,self.h//2,self.d,2)

    def exchange(self):
        dist.all_to_all_single(self.recv.view(-1),self.send.view(-1),async_op=True).wait()

    def combine(self):
        return dcp._dcp_a2a_unpack_combine(self.recv,self.d,2,True,True)

    def run(self):
        return dcp.dcp_a2a_lse_reduce(self.x,self.lse,self.group,return_lse=True)

    def verify(self):
        y,z=self.run()
        xs=[torch.empty_like(self.x) for _ in range(2)]
        ls=[torch.empty_like(self.lse) for _ in range(2)]
        dist.all_gather(xs,self.x);dist.all_gather(ls,self.lse)
        lo=dist.get_rank()*self.h//2
        weights=torch.stack(ls).double()[:,:,lo:lo+self.h//2]
        ref=(torch.stack(xs).double()[:,:,lo:lo+self.h//2]*weights.softmax(0).unsqueeze(-1)).sum(0)
        torch.testing.assert_close(y.double(),ref,atol=.018,rtol=.02)
        torch.testing.assert_close(z.double(),weights.logsumexp(0),atol=.0001,rtol=.0001)
