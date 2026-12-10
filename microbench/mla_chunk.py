"""Measure independent BF16 MLA history primitives, without timing a composed forward."""
import argparse
from pathlib import Path
from statistics import median
import torch
from benchmarks.flashinfer.mla_chunk import Operator, mla
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_prefill import environment
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from attention_sim.hardware.loader import digest

def primitive_shapes():
    # Rotate geometry on independent axes, with both short and long noncausal sweeps.
    for i in range(112):
        h = 1 << (i % 8)
        b = (1,2,4,1,2)[(i//8+i)%5]
        p = (48,160,480,880,1920,3840,6400,8320,12352,16448,96,960,3264,6720)[(i//8+3*(i%8))%14]
        if b*p*h > 1100000:
            b=1
        q = (13,80,176,320,704,1152,96,224,448)[(i//8+2*(i%8))%9]
        yield b,h,p,q

def operations(op):
    chunk = op.context.chunks[0]
    n,h = chunk.num_context_tokens, op.shape[1]
    workspace=op.context.workspace[:n]
    latent, rope = workspace[:,:512],workspace[:,None,512:]
    kv = op.project(latent)[0].view(n,h,256)
    partial, lse = op.suffix()
    other, other_lse = op.history_attention(0)
    return dict(
        gather=lambda:op.gather(chunk),
        projection=lambda:op.project(latent),
        concat=lambda:op.impl._concat_k_nope_k_pe(kv[:,:,:128],rope),
        history=lambda:op.history_attention(0),
        merge=lambda:mla.merge_attn_states(output=op.out,prefix_output=other,prefix_lse=other_lse,
                                           suffix_output=partial,suffix_lse=lse),
    )

def run(out,work):
    suite=verified("configs/suites/mla/chunk.json")
    blocked={tuple(x["shape"]) for x in suite["rows"]}
    rows=[]
    with environment() as cfg:
        for i,shape in enumerate(primitive_shapes()):
            assert shape not in blocked
            cp=work/f"{i}.json"
            if cp.exists():
                row=verified(cp)["row"]
            else:
                torch.manual_seed(2235+i)
                op=Operator(cfg,shape)
                assert len(op.history)==1
                stages=operations(op)
                row=dict(shape=shape,partition="validation" if i%5==0 else "calibration",
                         samples_us={k:samples(fn) for k,fn in stages.items()})
                del stages,op
                persist(cp,dict(row=row,id=digest(dict(row=row))))
            rows.append(row)
            print(i+1,shape,flush=True)
    doc=dict(device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
             source_sha256=sha(__file__),suite_id=suite["id"],rows=rows)
    persist(out,dict(doc,id=digest(doc)))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("work",type=Path)
    args=ap.parse_args()
    run(args.out,args.work)
