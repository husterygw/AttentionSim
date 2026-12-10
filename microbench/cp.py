"""Run with torchrun --standalone --nproc-per-node=2 on a B200 NVLink pair."""
import argparse
import os
from pathlib import Path
import torch
import torch.distributed as dist
from benchmarks.vllm.cp_merge import PartialMerge
from harness.collect.v4_decode import sample
from harness.native import persist,sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("probes","holdout"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--lock",type=Path)
    args=parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",device_id=torch.device("cuda",torch.cuda.current_device()))
    try:
        if dist.get_world_size()!=2 or torch.cuda.get_device_name()!="NVIDIA B200":
            raise RuntimeError("expected two B200 ranks")
        if args.action=="holdout":
            import json
            from harness.validation.cp_merge import freeze
            lock=json.loads(args.lock.read_text())
            if freeze()!=lock:
                raise ValueError("incompatible frozen forecast")
            cases=[(x["rows"],x["value_dim"]) for x in lock["cases"]]
        else:
            cases=[(n,d) for d in (64,128,512) for n in (1,19,73,293,1181,3137)]
        rows=[]
        for n,d in cases:
            case=PartialMerge(n,d)
            case.verify()
            row={}
            fns={"gather":case.gather,"merge":case.merge} if args.action=="probes" else {"full":case.run}
            for name,fn in fns.items():
                samples=sample(fn)
                both=[None,None]
                dist.all_gather_object(both,samples)
                row[name]=[max(a,b) for a,b in zip(*both,strict=True)]
            rows.append(dict(rows=n,value_dim=d,samples_us=row))
        uuids=[None,None]
        dist.all_gather_object(uuids,str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))
        if dist.get_rank()==0:
            persist(args.out,dict(rows=rows,rank_uuids=uuids,device="NVIDIA B200",torch=torch.__version__,
                                  nccl=torch.cuda.nccl.version(),lock_sha256=sha(args.lock) if args.lock else None))
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
