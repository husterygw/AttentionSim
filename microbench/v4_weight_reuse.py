"""Paired isolated V4 stage measurements with and without intervening weight traffic."""
import argparse
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.v4_module import collector, layer, invocation
from harness.native import persist


def service(fn, pressure):
    graph=torch.cuda.CUDAGraph()
    start,end=(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2))
    with torch.cuda.graph(graph):
        if pressure is not None:
            pressure.add_(1)
        start.record(); fn(); end.record()
    samples=[]
    for i in range(9):
        graph.replay();end.synchronize()
        if i>1:samples.append(start.elapsed_time(end)*1000)
    return samples


def collect():
    collector._init_cuda("cuda:0");rows=[]
    try:
        for v in ("hca","csa"):
            with layer(v) as (m,c):
                groups={"inputs":0,"prepare":0,"project_out":0}
                for name,t in m.named_parameters():
                    stage=("project_out" if name.startswith(("wo_a.","wo_b.")) else "inputs" if
                           name.startswith(("fused_wqa_wkv.","q_norm.","kv_norm.")) or "fused_wkv_wgate" in name or
                           "indexer.weights_proj" in name else "prepare")
                    groups[stage]+=t.numel()*t.element_size()
                for b,q in ((1,1),(9,1),(1,21),(3,67)):
                    with invocation(m,c,b,q,381) as (_,stages,out):
                        for k,fn in stages.items():
                            footprint=sum(groups.values())-groups[k]
                            scratch=torch.empty((footprint+3)//4,device="cuda",dtype=torch.float32)
                            scratch.zero_()
                            hot=service(fn,None)
                            displaced=service(fn,scratch)
                            rows.append(dict(variant=v,stage=k,b=b,q=q,sibling_weight_bytes=footprint,
                                             stage_weight_bytes=groups[k],hot_us=hot,displaced_us=displaced))
    finally:
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
    return dict(rows=rows,device=torch.cuda.get_device_name(),vllm=vllm.__version__,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path)
    persist(p.parse_args().out,collect())
