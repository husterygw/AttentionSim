"""Separate state-write and compression/quantization service probes."""
import argparse
from pathlib import Path

import torch
import vllm
from benchmarks.vllm.v4_compressor import Case
from harness.collect.v4_decode import sample
from harness.native import persist


def collect():
    prop=torch.cuda.get_device_properties(0)
    if prop.name!="NVIDIA B200" or vllm.__version__!="0.32.0":
        raise RuntimeError("expected B200 and vLLM 0.32.0")
    rows=[]
    for r in (4,128):
        for b in (1,7,23,59,113,193,383):
            for commits in sorted({0,1,b//3,b}):
                req=[(r-1 if i<commits else r-2,1) for i in range(b)]
                case=Case(r,req)
                case.run()
                rows.append({"ratio":r,"tokens":b,"commits":commits,"save_us":sample(case.save),
                             "commit_us":sample(case.commit)})
            print(r,b,flush=True)
    return {"device":prop.name,"sm":prop.multi_processor_count,"uuid":str(prop.uuid),
            "torch":torch.__version__,"vllm":vllm.__version__,"samples":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    with torch.inference_mode():
        persist(p.parse_args().out,collect())
