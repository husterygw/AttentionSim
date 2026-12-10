"""BF16 Kimi K3 serial projection path and native fused decode kernel."""
import torch
from torch.nn import functional as F
from vllm import _custom_ops as ops


class Case:
    def __init__(self,b,h,hidden=7168):
        torch.manual_seed(2027)
        device="cuda";bf=dict(dtype=torch.bfloat16,device=device)
        self.b,self.h,self.hidden=b,h,hidden
        d=h*128
        self.x=torch.randn(b,hidden,**bf)*.3
        self.padding=(-(4*d+128+h))%16
        self.w=torch.randn(4*d+128+h+self.padding,hidden,**bf)*hidden**-.5
        self.f=torch.randn(d,128,**bf)*128**-.5
        self.o=torch.randn(hidden,d,**bf)*d**-.5
        self.weight=torch.randn(3,4,d,device=device)*.2
        self.conv=torch.randn(b+1,3,3*d,**bf).transpose(1,2)*.1
        self.state=torch.randn(b+1,h,128,128,device=device)*.03
        self.ids=torch.arange(1,b+1,device=device,dtype=torch.int32)
        self.norm=torch.linspace(.7,1.3,128,device=device)
        self.A=torch.linspace(-.2,.2,h,device=device)
        self.dt=torch.linspace(-.1,.1,d,device=device)
        self.out=torch.empty(1,b,h,128,**bf)
        self.projected=self.project()

    def project(self):
        b,h=self.b,self.h;d=h*128
        qkv,gate,fa,beta,_=F.linear(self.x,self.w).split([3*d,d,128,h,self.padding],-1)
        return qkv,F.linear(fa,self.f).view(1,b,h,128),beta.unsqueeze(0),gate.view(b,h,128)

    def core(self,args=None):
        x,g,beta,gate=self.projected if args is None else args
        return ops.fused_kda_decode(x,self.weight,None,self.conv,g,beta,self.A,self.dt,
            self.ids,self.state,out=self.out,lower_bound=-5.,output_gate=gate,norm_weight=self.norm,norm_eps=1e-5)

    def run(self):
        return F.linear(self.core(self.project()).reshape(self.b,-1),self.o)

    def verify(self):
        n=self.b;h=self.h
        history=self.conv.clone()
        before=self.state.clone()
        actual=self.run()
        qkv,g,beta,gate=self.projected
        frames=torch.cat((history[1:].transpose(1,2),qkv.unsqueeze(1)),1)
        torch.testing.assert_close(self.conv[1:].transpose(1,2),frames[:,1:])
        weight=self.weight.transpose(0,1).reshape(4,-1)
        mixed=F.silu((frames.double()*weight.double()).sum(1)).bfloat16().double()
        q,k,v=(a.reshape(n,h,128) for a in mixed.chunk(3,-1))
        q=F.normalize(q,dim=-1)*128**-.5;k=F.normalize(k,dim=-1)
        gamma=(-5.*((g[0].double()+self.dt.view(h,128))*self.A.exp()[:,None]).sigmoid()).exp()
        state=before[1:].double()*gamma.unsqueeze(-2)
        residual=(v-(state@k.unsqueeze(-1)).squeeze(-1))*beta[0].double().sigmoid().unsqueeze(-1)
        state+=residual.unsqueeze(-1)*k.unsqueeze(-2)
        out=(state@q.unsqueeze(-1)).squeeze(-1)
        out=out*(out.square().mean(-1,keepdim=True)+1e-5).rsqrt()*self.norm*gate.double().sigmoid()
        torch.testing.assert_close(self.state[1:].double(),state,atol=.004,rtol=.055)
        torch.testing.assert_close(self.out[0].double(),out,atol=.012,rtol=.05)
        torch.testing.assert_close(actual.double(),F.linear(out.bfloat16().double().flatten(1),self.o.double()),
                                   atol=.014,rtol=.06)
        self.state.copy_(before);self.conv.copy_(history)
        return (self.out[0].double()-out).abs().max().item()
