"""Two-rank prepared local attention, collective and full-schedule measurements."""
import argparse
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from benchmarks.vllm.cp_attention import Case
from harness.collect.graph_time import sample
from harness.native import persist,sha


def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=("probes","measure"));p.add_argument("out",type=Path)
    a=p.parse_args();torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",device_id=torch.device("cuda",torch.cuda.current_device()))
    try:
        if dist.get_world_size()!=2 or torch.cuda.get_device_name()!="NVIDIA B200":raise ValueError("requires B200 pair")
        if a.action=="probes":
            cases=[(m,b,h,n) for m in ("dcp","pcp") for b,h in ((1,4),(2,8),(3,16))
                   for n in ((23,97,383,1537) if m=="dcp" else (11,41,107,227))]
            lock=None
        else:
            from harness.validation.cp_attention import freeze,LOCK
            f=json.loads(LOCK.read_text())
            if f!=freeze():raise ValueError("forecast mismatch")
            cases=[(c["mode"],c["batch"],c["heads"],c["local_length"]) for c in f["cases"]];lock=sha(LOCK)
        rows=[]
        for m,b,h,n in cases:
            c=Case(m,b,h,n);err=c.verify()
            if a.action=="measure":
                funcs={"full":c.run}
            elif m=="dcp":
                funcs={"local":lambda:c.flash(c.send,False),"scatter":lambda:c.scatter(c.partial)}
            else:
                funcs={"gather":c.gather,"causal":lambda:c.flash(c.send,True),"remote":lambda:c.flash(c.recv[:2],False),
                       "merge":lambda:c.merge(c.partial,c.other)}
            obs={}
            for name,fn in funcs.items():
                samples=sample(fn);both=[None,None];dist.all_gather_object(both,samples)
                obs[name]=[max(pair) for pair in zip(*both,strict=True)]
            rows.append(dict(mode=m,batch=b,heads=h,local_length=n,samples_us=obs,max_abs=err))
        ids=[None,None];dist.all_gather_object(ids,str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))
        if dist.get_rank()==0:
            persist(a.out,dict(rows=rows,rank_uuids=ids,torch=torch.__version__,nccl=torch.cuda.nccl.version(),lock_sha256=lock))
    finally:
        dist.destroy_process_group()


if __name__=="__main__":main()
