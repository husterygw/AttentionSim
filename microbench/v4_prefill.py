"""Separate gather, index composition and sparse-MMA probes on production kernels."""
import argparse
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.v4_prefill import Case,init_workspace_manager
from harness.collect.v4_decode import sample
from harness.native import persist


def collect():
    if torch.cuda.get_device_name()!="NVIDIA B200" or vllm.__version__!="0.32.0":
        raise ValueError("expected B200 vLLM 0.32.0")
    init_workspace_manager(torch.device("cuda",0))
    rows=[]
    for v in ("swa","hca","csa"):
        for b,q in ((1,3),(1,29),(1,113),(1,277),(3,11),(3,91),(5,47),(5,139)):
            for past in (0,367,1961):
                case=Case(v,[(past,q)]*b)
                stages=case.stages()
                samples=[sample(fn) for _,fn in stages]
                rows.append(dict(variant=v,b=b,q=q,past=past,
                    stages=[dict(name=k,samples_us=x) for (k,_),x in zip(stages,samples,strict=True)]))
            print(v,b,q,flush=True)
    return dict(rows=rows,device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                vllm=vllm.__version__,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    with torch.inference_mode():
        persist(p.parse_args().out,collect())
