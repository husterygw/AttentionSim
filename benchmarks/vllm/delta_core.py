"""Prepared FLA recurrent and chunk kernels shipped with vLLM, FP32 V-major state."""
import torch
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.kda import chunk_kda, fused_recurrent_kda


class DeltaCase:
    def __init__(self,family,b,q,h,route,seed=2301):
        self.family,self.route=family,route
        torch.manual_seed(seed)
        shp=(b,q,h,128)
        opts={"device":"cuda","dtype":torch.bfloat16}
        self.q,self.k=(torch.nn.functional.normalize(torch.randn(shp,**opts).float(),dim=-1).bfloat16() for _ in range(2))
        self.v=torch.randn(shp,**opts)*.2
        self.g=-torch.rand(shp if family=="kda" else shp[:-1],device="cuda")*.15
        self.beta=torch.rand(shp[:-1],**opts)
        self.state=torch.randn((b+1,h,128,128),device="cuda")*.01
        self.ids=torch.arange(1,b+1,dtype=torch.int32,device="cuda")[:,None]+torch.arange(q,device="cuda",dtype=torch.int32)[None,:]*0
        self.ids=self.ids.contiguous()
        self.saved=self.state.clone()
        self.input_v = self.v.clone()

    def run(self):
        kw=dict(q=self.q,k=self.k,v=self.v,g=self.g,beta=self.beta,scale=128**-.5,
                use_qk_l2norm_in_kernel=False)
        if self.route=="chunk":
            fn=chunk_kda if self.family=="kda" else chunk_gated_delta_rule
            return fn(**kw,initial_state=self.state[1:],output_final_state=True)
        fn=fused_recurrent_kda if self.family=="kda" else fused_recurrent_gated_delta_rule
        return fn(**kw,initial_state=self.state,ssm_state_indices=self.ids,inplace_final_state=True)

    def verify(self):
        self.state.copy_(self.saved)
        self.v.copy_(self.input_v)
        out,state=self.run()
        worst=0.
        for i in sorted({0,len(out)-1}):
            for head in sorted({0,out.shape[2]-1}):
                s=self.saved[i+1,head].double()
                expected=[]
                for j in range(out.shape[1]):
                    k=self.k[i,j,head].double()
                    s=s*self.g[i,j,head].double().exp()
                    delta=(self.input_v[i,j,head].double()-s@k)*self.beta[i,j,head].double()
                    s+=delta[:,None]*k
                    expected.append(s@self.q[i,j,head].double()*128**-.5)
                ref=torch.stack(expected)
                actual=out[i,:,head].double()
                native_state=state[i+(self.route!="chunk"),head].double()
                torch.testing.assert_close(actual,ref,atol=.0006,rtol=.045)
                torch.testing.assert_close(native_state,s,atol=.003,rtol=.06)
                worst=max(worst,(actual-ref).abs().max().item(),(native_state-s).abs().max().item())
        self.state.copy_(self.saved)
        self.v.copy_(self.input_v)
        return worst
