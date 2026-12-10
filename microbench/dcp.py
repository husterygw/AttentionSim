"""Two-rank B200 DCP primitives and complete head-scatter verification."""
import argparse
import os
from pathlib import Path
import json
import torch
import torch.distributed as dist
from benchmarks.vllm.dcp import DCP
from harness.collect.graph_time import sample
from harness.native import persist,sha


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("probes","measure"))
    p.add_argument("out",type=Path)
    p.add_argument("--exchange",action="store_true")
    a=p.parse_args();torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",device_id=torch.device("cuda",torch.cuda.current_device()))
    try:
        if dist.get_world_size()!=2 or torch.cuda.get_device_name()!="NVIDIA B200":
            raise ValueError("requires two B200s")
        if a.action=="probes":
            cases=[(b,h,d) for b in (1,13,73,193) for h in (4,16) for d in (128,512)]
            lock_id=None
        else:
            from harness.validation.dcp import freeze,LOCK
            if a.exchange:
                from harness.validation.dcp_exchange import freeze,LOCK
            f=json.loads(LOCK.read_text())
            if f!=freeze():raise ValueError("forecast mismatch")
            cases=[(r["tokens"],r["heads"],r["value_dim"]) for r in f["cases"]]
            lock_id=sha(LOCK)
        rows=[]
        for b,h,d in cases:
            c=DCP(b,h,d);c.verify()
            names=("pack","exchange","combine") if a.action=="probes" else ("run",)
            obs={}
            for name in names:
                v=sample(getattr(c,name));both=[None,None];dist.all_gather_object(both,v)
                obs[name]=[max(x,y) for x,y in zip(*both,strict=True)]
            rows.append(dict(tokens=b,heads=h,value_dim=d,samples_us=obs))
        ids=[None,None]
        dist.all_gather_object(ids,str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))
        if dist.get_rank()==0:
            persist(a.out,dict(rows=rows,lock_sha256=lock_id,uuids=ids,torch=torch.__version__,nccl=torch.cuda.nccl.version()))
    finally:
        dist.destroy_process_group()


if __name__=="__main__":main()
