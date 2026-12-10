"""Blind vLLM forward_mha, prepared-core and cache-update + forward measurements."""
import argparse
from pathlib import Path
from statistics import median
import torch
import vllm
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_chunk as bench
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_prefill import environment
from harness.collect.mla_measure import launches
from harness.native import persist, sha
from harness.validation.mla_eval import verified

def successive(cfg):
    # Keep physical pages and weights alive while the append starts move through them.
    table=torch.randperm(12,device="cuda",dtype=torch.int32).view(1,-1)
    cache=torch.randn(12,64,576,**bench.OPTS)
    state=(table,cache,bench.Projection(2))
    past=65
    expected=cache[table[0].long()].reshape(-1,576)[:past].clone()
    rows=[]
    for q in (17,384,137):
        op=bench.Operator(cfg,(1,2,past,q),workspace=256,state=state)
        expected=torch.cat([expected,op.packed])
        err=op.verify()
        past+=q
        torch.testing.assert_close(cache[table[0].long()].reshape(-1,576)[:past],expected,atol=0,rtol=0)
        rows.append(dict(shape=op.shape,chunks=op.plan(),max_abs=err))
    return rows

def run(lock,out,work):
    lock=verified(lock)
    torch.manual_seed(1876)
    meta=dict(forecast_id=lock["id"],device=torch.cuda.get_device_name(),
              uuid=str(torch.cuda.get_device_properties(0).uuid),torch=torch.__version__,
              vllm=vllm.__version__,operator_sha256=sha(bench.__file__),collector_sha256=sha(__file__))
    rows=[]
    with environment() as cfg:
        chain=successive(cfg)
        for i,item in enumerate(lock["rows"]):
            cp=work/digest(meta)/f"{i}.json"
            if cp.exists():
                row=verified(cp)["row"]
            else:
                torch.manual_seed(3805+i)
                op=bench.Operator(cfg,item["shape"])
                chunks=op.plan()
                if chunks!=item["schedule"]["chunks"]:
                    raise ValueError("history planner mismatch")
                err=op.verify()
                trace=launches(op.forward)
                if not trace:
                    raise ValueError("empty vLLM trace")
                times={k:samples(getattr(op,fn)) for k,fn in
                       (("core","core"),("forward_mha","forward"),("total","total"))}
                row=dict(shape=op.shape,chunks=chunks,max_abs=err,samples_us=times,launches=trace)
                persist(cp,dict(row=row,id=digest(dict(row=row))))
                del op
            rows.append(row)
            print(i+1,item["shape"],round(median(row["samples_us"]["forward_mha"]),2),flush=True)
    doc=dict(**meta,successive=chain,rows=rows)
    persist(out,dict(doc,id=digest(doc)))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("lock","out","work"):
        ap.add_argument(k,type=Path)
    args=ap.parse_args()
    run(args.lock,args.out,args.work)
