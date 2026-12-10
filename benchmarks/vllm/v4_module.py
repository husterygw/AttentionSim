"""Single-rank V4-Flash module as instantiated by AIConfigurator's vLLM collector."""
from contextlib import ExitStack,contextmanager
from functools import partial
from unittest.mock import patch
import torch
from collector.vllm import collect_dsv4_attn as collector
from vllm.models.deepseek_v4.attention import fused_q_kv_rmsnorm


@contextmanager
def layer(variant):
    with collector._tp_simulation(1), collector._create_dsv4_attention_module(
        model_path="sgl-project/DeepSeek-V4-Flash-FP8",attn_kind=variant,batch_size=32,seq_len=4096,
        tp_size=1,is_context=True,device="cuda:0",query_len=128) as result:
        yield result


@contextmanager
def invocation(module,config,b,q,past):
    common=collector._make_common_metadata(batch_size=b,seq_len=past+q,is_context=q>1,
                                           device="cuda:0",query_len=q)
    meta=collector._build_metadata_and_bind_caches(module,config,common,device="cuda:0")
    hidden=torch.randn(b*q,config.model_config.hf_config.hidden_size,device="cuda",dtype=torch.bfloat16)*.1
    with collector.set_current_vllm_config(config),collector.set_forward_context(meta,config),torch.inference_mode():
        fn=partial(module,common.positions,hidden,None)
        events={}
        def record(name,original,*args,**kw):
            events[name]=partial(original,*args,**kw)
            return original(*args,**kw)
        with ExitStack() as st:
            for name in ("attention_impl","forward_mqa","_o_proj"):
                st.enter_context(patch.object(module,name,partial(record,name,getattr(module,name))))
            output=fn()
        if not torch.isfinite(output).all().item():
            raise ValueError("nonfinite module output")
        def inputs():
            a,*other=module.attn_gemm_parallel_execute(hidden)
            qr,kv=a.split([module.q_lora_rank,module.head_dim],-1)
            return fused_q_kv_rmsnorm(qr,kv,module.q_norm.weight.data,module.kv_norm.weight.data,module.eps),other
        def prep():
            with patch.object(module,"forward_mqa",lambda *args,**kwargs:None):
                events["attention_impl"]()
        yield fn,dict(inputs=inputs,prepare=prep,project_out=events["_o_proj"]),output
