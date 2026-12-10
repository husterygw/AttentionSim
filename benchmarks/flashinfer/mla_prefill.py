"""Production default prefill selector and prepared first-prompt MLA core on B200."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from harness.collect.mla_parity import make_config
from vllm.config import set_current_vllm_config
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.attention.backends.mla.prefill import get_mla_prefill_backend
from vllm.v1.attention.backends.utils import split_decodes_and_prefills


@contextmanager
def environment(quant_config=None):
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized
    if 'B200' not in torch.cuda.get_device_name():
        raise ValueError('requires B200')
    with TemporaryDirectory() as folder:
        config=make_config(Path(folder),32768,quant_config=quant_config)
        with set_current_vllm_config(config):
            if not is_workspace_manager_initialized():
                init_workspace_manager(torch.device('cuda:0'))
            yield config


def classify(cfg,b,h,q):
    top=get_attn_backend(576,torch.bfloat16,'auto',use_mla=True,num_heads=h)
    builder=top.get_builder_cls()
    common=SimpleNamespace(max_query_len=q,num_reqs=b,num_actual_tokens=b*q,
                           query_start_loc_cpu=torch.arange(b+1,dtype=torch.int32)*q)
    nd,np,_,_=split_decodes_and_prefills(common,decode_threshold=builder.reorder_batch_threshold,
                                         require_uniform=False,treat_short_extends_as_decodes=True)
    if (nd,np) not in ((b,0),(0,b)):raise ValueError('expected uniform route')
    return top.get_name(), 'decode' if nd else 'prefill'


def operator(cfg,b,h,length):
    top,phase=classify(cfg,b,h,length)
    if phase!='prefill':
        from benchmarks.flashinfer.mla import operator as decode
        run,verify,selector=decode(b,h,1)
        return run,verify,dict(phase=phase,backend=top,selector=selector)
    cls=get_mla_prefill_backend(cfg)
    impl=cls(h,192**-.5,512,128,64,128,cfg)
    opts=dict(device='cuda',dtype=torch.bfloat16)
    q=torch.randn(b*length,h,192,**opts)
    k=torch.randn_like(q)
    # forward_mha takes V as the second view of a fused K-content/V projection.
    v=torch.randn(b*length,h,256,**opts)[...,128:]
    starts=torch.arange(b+1,dtype=torch.int32,device='cuda')*length
    impl.prepare_metadata(SimpleNamespace(query_start_loc=starts,max_query_len=length,
                          query_lens_cpu=torch.full((b,),length,dtype=torch.int32),
                          output_dtype=torch.bfloat16))
    def run():
        return impl.run_prefill_new_tokens(q=q,k=k,v=v,return_softmax_lse=False)
    def verify(out):
        if tuple(out.shape)!=(b*length,h,128):
            raise ValueError(f'unexpected prefill output shape {out.shape}')
        for i in sorted({0,b-1}):
            for head in sorted({0,h-1}):
                for t in sorted({0,min(127,length-1),length//2,length-1}):
                    base=i*length
                    keys=k[base:base+t+1,head].double()
                    prob=(keys@q[base+t,head].double()*192**-.5).softmax(0)
                    ref=prob@v[base:base+t+1,head].double()
                    torch.testing.assert_close(out[base+t,head].double(),ref,rtol=.025,atol=.009)
    return run,verify,dict(phase=phase,backend=cls.get_name(),layer_backend=top,
                          fa_version=getattr(impl,'vllm_flash_attn_version',None),
                          pads_v=getattr(impl,'requires_v_padding',None),
                          q_stride=list(q.stride()),k_stride=list(k.stride()),v_stride=list(v.stride()),
                          v_storage_offset=v.storage_offset(), qk_width=192,v_width=128)
