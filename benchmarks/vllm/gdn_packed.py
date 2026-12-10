"""Serial Qwen3.5 packed recurrent decode and BF16 linear boundaries."""
import torch
from torch.nn import functional as F
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule_packed_decode


class Case:
    def __init__(self,b,h,hidden):
        torch.manual_seed(121)
        bf=dict(device="cuda",dtype=torch.bfloat16)
        k=16;channels=(2*k+h)*128
        self.b,self.h,self.channels=b,h,channels
        self.x=torch.randn(b,hidden,**bf)*.3
        self.w=torch.randn(channels+h*128,hidden,**bf)*hidden**-.5
        self.aux=torch.randn(2*h,hidden,**bf)*hidden**-.5
        self.o=torch.randn(hidden,h*128,**bf)*(h*128)**-.5
        self.weight=torch.randn(channels,4,**bf)*.2
        self.history=torch.randn(b+1,3,channels,**bf).transpose(1,2)*.1
        self.state=torch.randn(b+1,h,128,128,device="cuda")*.03
        self.A=torch.linspace(-.2,.2,h,device="cuda");self.dt=torch.linspace(-.1,.1,h,**bf)
        self.ids=torch.arange(1,b+1,device="cuda",dtype=torch.int32)
        self.norm=torch.linspace(.7,1.3,128,**bf)
        self.out=torch.empty(b,1,h,128,**bf)
        self.flat=torch.empty(b,channels,**bf)
        self.data=self.project();self.conv(self.data[0])

    def project(self):
        x,z=F.linear(self.x,self.w).split([self.channels,self.h*128],-1)
        beta,g=F.linear(self.x,self.aux).chunk(2,-1)
        return x,z.reshape(self.b,self.h,128),g,beta

    def conv(self,x):
        return causal_conv1d_update(x,self.history,self.weight,activation="silu",
            conv_state_indices=self.ids,validate_data=True,out=self.flat)

    def core(self,x,g,beta):
        out,_=fused_recurrent_gated_delta_rule_packed_decode(x,g,beta,self.A,self.dt,128**-.5,self.state,self.out,
                                                            self.ids,True)
        return out[:,0]

    def run(self):
        x,z,g,beta=self.project()
        out=self.core(self.conv(x),g,beta)
        return F.linear(rms_norm_gated(out,self.norm,None,z).flatten(1),self.o)

    def verify(self):
        old=self.state.clone();prior=self.history.clone()
        out=self.run()
        x,z,g,beta=self.data
        seq=torch.cat((prior[1:].transpose(1,2),x[:,None,:]),1)
        torch.testing.assert_close(self.history[1:].transpose(1,2),seq[:,1:])
        conv=F.silu((seq.double()*self.weight.T.double()).sum(1)).bfloat16().double()
        q,k,v=conv.split((2048,2048,self.h*128),-1)
        k=F.normalize(k.reshape(self.b,16,128),dim=-1).repeat_interleave(self.h//16,dim=1)
        q=F.normalize(q.reshape(self.b,16,128),dim=-1).repeat_interleave(self.h//16,dim=1)
        decay=(-self.A.double().exp()*F.softplus(g.double()+self.dt.double())).exp()
        state=old[1:].double()*decay[:,:,None,None]
        delta=(v.view_as(k)-(state@k.unsqueeze(-1)).squeeze(-1))*beta.double().sigmoid().unsqueeze(-1)
        state+=delta.unsqueeze(-1)*k.unsqueeze(-2)
        y=(state@q.unsqueeze(-1)).squeeze(-1)*128**-.5
        ref=y*(y.square().mean(-1,keepdim=True)+1e-6).rsqrt()*self.norm.double()*F.silu(z.double())
        torch.testing.assert_close(self.state[1:].double(),state,atol=.003,rtol=.035)
        torch.testing.assert_close(out.double(),F.linear(ref.bfloat16().double().flatten(1),self.o.double()),atol=.012,rtol=.06)
        self.state.copy_(old);self.history.copy_(prior)
        return (self.out[:,0].double()-y).abs().max().item()
