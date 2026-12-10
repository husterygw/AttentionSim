"""Warm graph timings for the C4A local-to-physical mapping kernel alone."""
import argparse
from pathlib import Path
import torch
from vllm.models.deepseek_v4.common.ops.cache_utils import compute_global_topk_indices_and_lens as map_indices
from harness.native import persist
from harness.collect.v4_decode import sample


def collect():
    if torch.cuda.get_device_name()!="NVIDIA B200":
        raise ValueError("requires B200")
    rows=[]
    for b in (1,7,29,113):
        for k in (128,512,1024,2048):
            table=torch.randperm(b*64,device="cuda",dtype=torch.int32).view(b,64)
            ids=torch.randint(4096,(b,k),device="cuda",dtype=torch.int32)
            ranks=torch.arange(b,device="cuda",dtype=torch.int32)
            mask=torch.ones(b,device="cuda",dtype=torch.bool)
            fn=lambda:map_indices(ids,ranks,table,64,mask)
            mapped,lens=fn()
            torch.testing.assert_close(mapped,table[ranks[:,None],ids.long()//64]*64+ids%64)
            assert (lens==k).all().item()
            rows.append(dict(b=b,k=k,samples_us=sample(fn)))
    return dict(device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    persist(p.parse_args().out,collect())
