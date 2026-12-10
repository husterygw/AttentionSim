"""Packed MXFP8 SWA and NVFP4 compressed pages for the V4.1 FlashMLA entry."""
from math import ceil
from types import SimpleNamespace
import torch
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from benchmarks.vllm.v4_decode import Case as Base


def packed(counts,block,fp4):
    pages=[max(1,ceil(n/block)) for n in counts]
    total=sum(pages)
    payload,scales=(256,32) if fp4 else (512,16)
    stride=ceil(block*(payload+scales)/512)*512
    storage=torch.empty(total,stride,device="cuda",dtype=torch.uint8)
    data=storage[:,:block*payload].view(total,block,payload)
    sf=storage[:,block*payload:block*(payload+scales)].view(total,block,scales)
    scale=2.**torch.randint(-3,1,(total,block,scales),device="cuda").float()
    if fp4:
        code=torch.randint(16,(total,block,512),device="cuda",dtype=torch.uint8)
        data.copy_(code[:,:,::2] | (code[:,:,1::2]<<4))
        sf.copy_(scale.to(torch.float8_e4m3fn).view(torch.uint8))
        mag=torch.tensor([0,.5,1,1.5,2,3,4,6],device="cuda")
        values=mag[(code%8).long()]*torch.where(code<8,1.,-1.)
    else:
        value=torch.randn(total,block,512,device="cuda").to(torch.float8_e4m3fn)
        data.copy_(value.view(torch.uint8));sf.copy_(scale.log2()+127)
        values=value.float()
    values=(values*scale.repeat_interleave(512//scales,dim=-1)).bfloat16().flatten(0,1)
    table=torch.zeros(len(counts),max(pages),dtype=torch.int32,device="cuda")
    order=torch.randperm(total,device="cuda",dtype=torch.int32)
    offset=0
    for i,n in enumerate(pages):
        table[i,:n]=order[offset:offset+n];offset+=n
    return storage.as_strided((total,block,payload+scales),(stride,payload+scales,1)),values,table


class Case(Base):
    def __init__(self,past,ratio,width):
        raw=[min(p+1,128) for p in past]
        super().__init__(raw,None,[0]*len(raw))
        self.cls=DeepseekV4FlashMLAAttention
        cache,vals,table=packed(raw,64,False)
        ids=self.swa.decode_swa_indices[:,0]
        for i,n in enumerate(raw):
            x=torch.arange(n,device="cuda")
            ids[i,:n]=table[i,x//64]*64+x%64
        self.inputs=[(ids,vals,raw)]
        self.layer.swa_cache_layer.kv_cache=cache
        self.layer.compress_ratio=ratio
        self.swa.tile_sched_c1a=self.swa.tile_sched_c2a=self.sched
        self.swa.token_to_req_indices=torch.arange(len(raw),device="cuda",dtype=torch.int32)
        if ratio:
            count=[(p+1)//ratio for p in past]
            block=256//ratio
            self.extra,vals,table=packed(count,block,True)
            local=torch.full((len(raw),width),-1,device="cuda",dtype=torch.int32)
            physical=local.clone()
            for i,n in enumerate(count):
                x=torch.randperm(n,device="cuda",dtype=torch.int32)[:width]
                local[i,:len(x)]=x
                physical[i,:len(x)]=table[i,x.long()//block]*block+x%block
            self.inputs.append((physical,vals,[min(n,width) for n in count]))
            self.layer.topk_indices_buffer=local
            self.meta=SimpleNamespace(block_table=table,block_size=256)
