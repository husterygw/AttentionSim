"""Time the fused conv/delta/norm stage separately from the three projections."""
import argparse
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.kda_fused import Case
from harness.collect.v4_decode import sample
from harness.native import persist


def collect():
    if torch.cuda.get_device_name()!="NVIDIA B200" or vllm.__version__!="0.32.0":
        raise ValueError("requires B200 and vLLM 0.32.0")
    rows=[]
    for h in (12,24,48,96):
        for b in (1,3,9,23,57):
            case=Case(b,h,hidden=256)
            case.verify()
            rows.append(dict(b=b,h=h,samples_us=sample(case.core)))
    return dict(rows=rows,device=torch.cuda.get_device_name(),torch=torch.__version__,vllm=vllm.__version__,
                uuid=str(torch.cuda.get_device_properties(0).uuid))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    with torch.inference_mode():
        persist(p.parse_args().out,collect())
