"""Native projection, state/selector and WO compound primitives in vLLM 0.24."""
import argparse
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.v4_module import collector,layer,invocation
from harness.collect.graph_time import sample
from harness.native import persist


def collect():
    if not vllm.__version__.startswith("0.24.0") or torch.cuda.get_device_name()!="NVIDIA B200":
        raise ValueError("requires collector-compatible B200 vLLM 0.24")
    collector._init_cuda("cuda:0");rows=[]
    try:
        for v in ("hca","csa"):
            with layer(v) as (m,c):
                for b,q in ((1,1),(7,1),(27,1),(1,7),(3,31),(3,73),(7,81)):
                    for past in (0,127,979):
                        with invocation(m,c,b,q,past) as (_,stages,out):
                            samples={k:sample(fn) for k,fn in stages.items()}
                            rows.append(dict(variant=v,b=b,q=q,past=past,stages_us=samples))
                    print(v,b,q,flush=True)
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
    return dict(rows=rows,device=torch.cuda.get_device_name(),vllm=vllm.__version__,torch=torch.__version__,
                uuid=str(torch.cuda.get_device_properties(0).uuid),weights="collector dummy FP8 block")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    persist(p.parse_args().out,collect())
