"""Prepared recurrence and separate chunk prepare / state propagation probes."""
from contextlib import ExitStack
from functools import partial
from importlib import import_module
from unittest.mock import patch
from pathlib import Path
import argparse

import torch
import vllm
from benchmarks.vllm.delta_core import DeltaCase
from harness.collect.v4_decode import sample
from harness.native import persist


def chunk_stages(case):
    module = import_module("vllm.third_party.flash_linear_attention.ops." +
                           ("kda" if case.family=="kda" else "chunk"))
    state_name = "chunk_gated_delta_rule_fwd_h"
    output_name = "chunk_gla_fwd_o_gk" if case.family=="kda" else "chunk_fwd_o"
    state, output = getattr(module,state_name),getattr(module,output_name)
    args = {}
    def record(name, fn, **kw):
        args[name]=kw
        return fn(**kw)
    with ExitStack() as stack:
        for name,fn in ((state_name,state),(output_name,output)):
            stack.enter_context(patch.object(module,name,partial(record,name,fn)))
        case.run()
    class Prepared(Exception):
        pass
    def stop(**kw):
        raise Prepared
    with patch.object(module,state_name,stop):
        def prepare():
            try:
                case.run()
            except Prepared:
                pass
        prepare_samples=sample(prepare)
    def propagate():
        h,v,_=state(**args[state_name])
        kw=dict(args[output_name], h=h,v=v)
        output(**kw)
    return {"prepare":prepare_samples,"propagate":sample(propagate)}


def collect(family):
    if torch.cuda.get_device_name()!="NVIDIA B200" or vllm.__version__!="0.32.0":
        raise RuntimeError("requires B200 / vLLM 0.32.0")
    rows=[]
    for route,streams,steps in (("recurrent",(1,13,73,271,1153,2501),(1,5)),
                                ("chunk",(1,7,37,149),(11,64,147,511))):
        for h in streams:
            for q in steps:
                case=DeltaCase(family,1,q,h,route)
                case.run()
                if route=="chunk":
                    stages=chunk_stages(case)
                else:
                    stages={"recurrence":sample(case.run)}
                rows.append(dict(route=route,streams=h,q=q,stages_us=stages))
                print(route,h,q,flush=True)
    return {"device":torch.cuda.get_device_name(),"vllm":vllm.__version__,"torch":torch.__version__,
            "uuid":str(torch.cuda.get_device_properties(0).uuid),"family":family,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=("kda","gdn"))
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with torch.inference_mode():
        persist(a.out,collect(a.family))
