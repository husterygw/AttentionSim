"""Production V4 compressor kernels after the joint KV/gate projection."""
from math import ceil
from types import SimpleNamespace

import torch
from vllm.models.deepseek_v4.compressor import _SAVE_PARTIAL_STATES_KERNEL
from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
    _SPARSE_ATTN_COMPRESSOR_CUTEDSL_KERNEL,
)


class Case:
    def __init__(self, ratio, requests, seed=731):
        torch.manual_seed(seed)
        self.ratio = ratio
        width = 512 * (1 + (ratio == 4))
        positions, owners, slots, dest = [], [], [], []
        state_pages = []
        out_slots = []
        for i,(past,q) in enumerate(requests):
            first = max(0, past-2*ratio)//8
            stop = ceil((past+q)/8)
            state_pages.append((first,stop))
            lo = past//ratio
            out_slots.append((lo, max(1,(past+q)//ratio-lo)))
            for t in range(past,past+q):
                positions.append(t)
                owners.append(i)
        device="cuda"
        def ints(values, dtype=torch.int64):
            return torch.tensor(values, device=device,dtype=dtype)
        table=torch.zeros(len(requests),max(e for _,e in state_pages),device=device,dtype=torch.int32)
        n_pages=sum(e-a for a,e in state_pages)
        order=torch.randperm(n_pages,device=device,dtype=torch.int32)
        off=0
        for i,(a,e) in enumerate(state_pages):
            table[i,a:e]=order[off:off+e-a]
            off+=e-a
        pos=ints(positions)
        req=ints(owners,torch.int32)
        slot=table[req.long(),pos//8].long()*8+pos%8
        out_page=256//ratio
        count=0
        out_base=[]
        for lo,n in out_slots:
            out_base.append(count)
            count+=ceil(n/out_page)*out_page
        for t,i in zip(positions,owners):
            dest.append(out_base[i]+(t+1)//ratio-1-out_slots[i][0] if (t+1)%ratio==0 else -1)
        state=torch.randn(n_pages,8,2*width,device=device,dtype=torch.float32)*0.2
        self.kv_score=torch.randn(len(pos),2*width,device=device,dtype=torch.bfloat16)
        kv,score=self.kv_score.chunk(2,-1)
        ape=torch.randn(ratio,width,device=device)*0.1
        stride=ceil(out_page*584/576)*576
        store=torch.full((count//out_page,stride),85,dtype=torch.uint8,device=device)
        cache=store.as_strided((count//out_page,out_page,584),(stride,584,1))
        angle=torch.arange(max(positions)+1,device=device)[:,None]*torch.linspace(0.0001,.02,32,device=device)[None,:]
        rotary=torch.cat((angle.cos(),angle.sin()),-1)
        weight=torch.linspace(.8,1.2,512,dtype=torch.bfloat16,device=device)
        self.save_args=dict(kv=kv,score=score,ape=ape,positions=pos,state_cache=state,
                            slot_mapping=slot,block_size=8,state_width=width,compress_ratio=ratio,pdl_kwargs={"launch_pdl":False})
        self.commit_args=dict(state_cache=state,num_actual=len(pos),token_to_req_indices=req,positions=pos,
            slot_mapping=slot,block_table=table,block_size=8,state_width=width,cos_sin_cache=rotary,
            kv_cache=cache,k_cache_metadata=SimpleNamespace(slot_mapping=ints(dest)),pdl_kwargs={"launch_pdl":False},
            head_dim=512,rope_head_dim=64,compress_ratio=ratio,overlap=ratio==4,use_fp4_cache=False,
            rms_norm_weight=weight,rms_norm_eps=1e-6,quant_block=64,token_stride=576,scale_dim=8)
        self.positions,self.owners,self.dest,self.store=positions,owners,dest,store

    def save(self):
        _SAVE_PARTIAL_STATES_KERNEL(**self.save_args)

    def commit(self):
        _SPARSE_ATTN_COMPRESSOR_CUTEDSL_KERNEL(**self.commit_args)

    def run(self, graph_boundary=True):
        self.save()
        if graph_boundary or self.ratio==4 or any(d>=0 for d in self.dest):
            self.commit()

    def verify(self):
        self.run()
        a=self.commit_args
        state=a["state_cache"]
        kv,gate=self.kv_score.chunk(2,-1)
        slot=a["slot_mapping"]
        torch.testing.assert_close(state[slot//8,slot%8,:kv.shape[1]],kv.float())
        torch.testing.assert_close(state[slot//8,slot%8,kv.shape[1]:],
                                  gate.float()+self.save_args["ape"][a["positions"]%self.ratio])
        mask=torch.zeros_like(self.store,dtype=torch.bool)
        page=256//self.ratio
        worst=0.
        valid=[i for i,d in enumerate(self.dest) if d>=0]
        for i in valid:
            d=self.dest[i]; j=d%page; pg=d//page
            mask[pg,j*576:(j+1)*576]=True
            mask[pg,page*576+j*8:page*576+(j+1)*8]=True
        assert (self.store[~mask]==85).all().item()
        for idx in sorted({0,len(valid)//2,len(valid)-1}) if valid else []:
            i=valid[idx]; t=self.positions[i]; owner=self.owners[i]
            start=t+1-self.ratio*(1+(self.ratio==4))
            x=torch.arange(max(start,0),t+1,device="cuda")
            rows=state[a["block_table"][owner,x//8].long(),x%8].double()
            w=kv.shape[1]
            part=(x>=t+1-self.ratio).long()*512 if self.ratio==4 else torch.zeros_like(x)
            cols=part[:,None]+torch.arange(512,device="cuda")
            value=rows.gather(1,cols)
            weights=rows.gather(1,cols+w).softmax(0)
            pooled=(value*weights).sum(0)
            norm=pooled*(pooled.square().mean()+1e-6).rsqrt()*a["rms_norm_weight"].double()
            co,si=a["cos_sin_cache"][t//self.ratio*self.ratio].double().chunk(2)
            u,v=norm[448::2].clone(),norm[449::2].clone()
            norm[448::2],norm[449::2]=u*co-v*si,u*si+v*co
            pg,j=divmod(self.dest[i],page)
            packed=self.store[pg,j*576:(j+1)*576]
            scale=self.store[pg,page*576+j*8:page*576+j*8+7].double()-127
            actual=torch.cat([packed[:448].view(torch.float8_e4m3fn).double()*scale.exp2().repeat_interleave(64),
                              packed[448:].view(torch.bfloat16).double()])
            torch.testing.assert_close(actual,norm,rtol=.075,atol=.004)
            worst=max(worst,(actual-norm).abs().max().item())
        return worst
