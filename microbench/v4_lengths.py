"""Measure the compressed prefill sequence-length conversion in isolation."""
import argparse
from pathlib import Path
import torch
from harness.collect.v4_decode import sample
from harness.collect.mla_gated import capture,trace
from tempfile import TemporaryDirectory
from harness.native import persist

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    rows=[]
    if torch.cuda.get_device_name()!="NVIDIA B200":
        raise ValueError("requires B200")
    for b in (1,9,37,113):
        x=torch.arange(b,dtype=torch.int32,device="cuda")*71+1
        fn=lambda:x//128
        torch.testing.assert_close(fn().cpu(),x.cpu()//128)
        with TemporaryDirectory() as tmp:
            events=trace(capture(fn),Path(tmp))
        rows.append(dict(batch=b,samples_us=sample(fn),kernels=[e["name"] for e in events]))
    persist(p.parse_args().out,dict(rows=rows,device=torch.cuda.get_device_name()))
