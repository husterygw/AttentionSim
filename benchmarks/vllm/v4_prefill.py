"""Native V4.0 gather, combine indices and BF16 FlashMLA sparse prefill."""
from contextlib import ExitStack
from functools import partial
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch
import torch
import vllm.models.deepseek_v4.nvidia.flashmla as backend
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata
from vllm.v1.worker.workspace import init_workspace_manager
from benchmarks.vllm.v4_decode import pool


class Case:
    def __init__(self,variant,requests,topk=512):
        r={"hca":128,"csa":4,"swa":1}[variant]
        torch.manual_seed(713)
        b=len(requests)
        self.reqs=requests
        positions=[t for p,q in requests for t in range(p,p+q)]
        lens=[p+q for p,q in requests]
        queries=[q for p,q in requests]
        gather=[q+min(p,127) for p,q in requests]
        starts=torch.tensor([0,*accumulate(queries)],dtype=torch.int32)
        self.pos=torch.tensor(positions,device="cuda")
        self.q=torch.randn(len(positions),64,512,dtype=torch.bfloat16,device="cuda")
        self.sink=torch.linspace(-2,6,64,device="cuda")
        self.out=torch.empty_like(self.q)
        self.window,_,self.raw_vals,self.raw_table=pool(lens,[0]*b,64,max(lens))
        self.extra=self.meta=None
        counts=[n//r for n in lens]
        width=(max(128,1<<(max(1,max(counts))-1).bit_length()) if r==128 else topk)
        entries=torch.full((len(positions),width if r>1 else 1),-1,device="cuda",dtype=torch.int32)
        if r>1:
            self.extra,_,self.vals,self.table=pool(counts,[0]*b,256//r,max(1,max(counts)))
            j=0
            for p,q in requests:
                for t in range(p,p+q):
                    count=(t+1)//r
                    ids=(torch.randperm(count,device="cuda")[:width] if variant=="csa" else torch.arange(count,device="cuda"))
                    entries[j,:len(ids)]=ids
                    j+=1
            self.meta=SimpleNamespace(c128a_prefill_topk_indices=entries,block_table=self.table,block_size=256)
        self.entries=entries
        self.r=r
        self.layer=SimpleNamespace(compress_ratio=r,window_size=128,max_image_tokens=0,
            max_num_batched_tokens=len(positions),PREFILL_CHUNK_SIZE=4,scale=512**-.5,
            topk_indices_buffer=entries,attn_sink=self.sink)
        self.swa=SimpleNamespace(num_prefills=b,num_prefill_tokens=len(positions),num_decodes=0,num_decode_tokens=0,
            prefill_seq_lens_cpu=torch.tensor(lens),prefill_query_lens_cpu=torch.tensor(queries),
            prefill_seq_lens=torch.tensor(lens,device="cuda",dtype=torch.int32),prefill_window_size=128,
            prefill_max_model_len=max(lens),prefill_max_num_batched_tokens=len(positions),
            prefill_gather_lens=torch.tensor(gather,device="cuda",dtype=torch.int32),
            block_table=self.raw_table,block_size=64,query_start_loc=starts.cuda(),query_start_loc_cpu=starts,
            prefill_left_visible=None,prefill_right_visible=None)
        self.swa.get_prefill_chunk_plan=partial(DeepseekSparseSWAMetadata.get_prefill_chunk_plan,self.swa)

    def run(self):
        backend.DeepseekV4FlashMLAAttention._forward_prefill(self.layer,self.q,self.pos,self.extra,self.window,
                                                           self.out,self.meta,self.swa)

    def stages(self):
        stages=[]
        def record(fn,name,*args,**kw):
            result=fn(*args,**kw)
            stages.append((name,partial(fn,*args,**kw)))
            return result
        with ExitStack() as st:
            for name in ("dequantize_and_gather_k_cache","combine_topk_swa_indices","flash_mla_sparse_fwd"):
                fn=getattr(backend,name)
                st.enter_context(patch.object(backend,name,partial(record,fn,name)))
            self.run()
        return stages

    def verify(self):
        self.run()
        j=0
        worst=0.
        for i,(p,q) in enumerate(self.reqs):
            for t in sorted({0,q//2,q-1}):
                pos=p+t
                local=torch.arange(max(0,pos-127),pos+1,device="cuda")
                raw=self.raw_vals[self.raw_table[i,local//64].long()*64+local%64]
                if self.extra is not None:
                    ids=self.entries[j+t];ids=ids[ids>=0].long()
                    block=256//self.r
                    comp=self.vals[self.table[i,ids//block].long()*block+ids%block]
                    raw=torch.cat((raw,comp))
                kv=raw.double()
                logits=self.q[j+t,[0,31,63]].double()@kv.T/512**.5
                scores=torch.cat((logits,self.sink[[0,31,63],None].double()),-1)
                ref=scores.softmax(-1)[:,:-1]@kv
                actual=self.out[j+t,[0,31,63]].double()
                torch.testing.assert_close(actual,ref,rtol=.025,atol=.007)
                worst=max(worst,(actual-ref).abs().max().item())
            j+=q
        return worst
