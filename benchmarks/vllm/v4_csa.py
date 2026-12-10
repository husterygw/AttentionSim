"""Prepared C4A selector output to native global-map + FlashMLA decode."""
from math import ceil
from types import SimpleNamespace
import torch
from benchmarks.vllm.v4_decode import Case as Window, pool


class Case(Window):
    def __init__(self,past,topk):
        raw=[min(128,n+1) for n in past]
        super().__init__(raw,None,[(n+1-r)%64 for n,r in zip(past,raw)])
        counts=[(p+1)//4 for p in past]
        self.extra,_,values,table=pool(counts,[0]*len(past),64,max(1,max(counts)))
        local=torch.full((len(past),topk),-1,dtype=torch.int32,device="cuda")
        physical=torch.full_like(local,-1)
        for i,n in enumerate(counts):
            ids=torch.randperm(n,device="cuda",dtype=torch.int32)[:topk]
            local[i,:len(ids)]=ids
            physical[i,:len(ids)]=table[i,ids.long()//64]*64+ids%64
        self.inputs.append((physical,values,[min(n,topk) for n in counts]))
        self.swa.tile_sched_c4a=self.sched
        self.swa.token_to_req_indices=torch.arange(len(past),dtype=torch.int32,device="cuda")
        self.layer.compress_ratio=4
        self.layer.topk_indices_buffer=local
        self.meta=SimpleNamespace(block_table=table,block_size=256)
