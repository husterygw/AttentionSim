"""Isolate CSA pooling of both channel halves across a compression boundary."""
import argparse
from pathlib import Path
import torch
from benchmarks.vllm.v4_compressor import Case
from harness.collect.v4_decode import sample
from harness.native import persist

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    if torch.cuda.get_device_name()!="NVIDIA B200":
        raise RuntimeError("requires B200")
    rows=[]
    with torch.inference_mode():
        for n in (1,7,23,59,113,193,383):
            case=Case(4,[(7,1)]*n)
            case.verify()
            rows.append({"streams":n,"commit_us":sample(case.commit)})
    persist(parser.parse_args().out,{"samples":rows,"device":torch.cuda.get_device_name()})
