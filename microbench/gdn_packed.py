"""Isolated merged QKV convolution and packed GDN recurrent state probes."""
from pathlib import Path
from argparse import ArgumentParser
import torch
import vllm
from benchmarks.vllm.gdn_packed import Case
from harness.collect.graph_time import sample
from harness.native import persist


def collect():
    if torch.cuda.get_device_name()!="NVIDIA B200" or vllm.__version__!="0.32.0":raise ValueError("B200 vLLM 0.32 required")
    rows=[]
    for h in (16,32,48,64):
        for b in (1,7,19,53):
            c=Case(b,h,256);err=c.verify()
            x,z,g,beta=c.data
            rows.append(dict(b=b,h=h,max_abs=err,conv=sample(lambda:c.conv(x)),core=sample(lambda:c.core(c.flat,g,beta))))
    return dict(rows=rows,uuid=str(torch.cuda.get_device_properties(0).uuid),vllm=vllm.__version__,torch=torch.__version__)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("out",type=Path)
    with torch.inference_mode():persist(p.parse_args().out,collect())
