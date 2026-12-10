"""Kimi K3 FlashKDA / Qwen3.5 FLA chunk prefill, separated BF16 projections."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.projections import linear_us,gemm_profile
from attention_sim.problem import integer


def demands(b,q,h):
    work=b*q*h
    return dict(conv=[1,work],gate=[1,work],core=[1,ceil(q/64),b*h*ceil(q/64),work])


def predict(s,path=None):
    f=s["family"];h=integer(s["heads"],"heads")
    if (f not in ("kda","gdn") or s["route"]!="native_prefill" or s["boundary"] not in ("module","core")
        or set(s)-{"family","heads","requests","route","boundary","target_spec","hidden_size","layout","page_size"}):
        raise ValueError("requires native BF16 serial prefill")
    req=s["requests"]
    if not req or any(not isinstance(r.get("id"),str) or not r["id"] or set(r)-{"id","past_tokens","query_tokens"}
                      for r in req) or len({r["id"] for r in req})!=len(req):
        raise ValueError("invalid delta module requests")
    lengths={integer(r.get("query_tokens",1),"query_tokens") for r in req}
    for r in req:integer(r.get("past_tokens",0),"past_tokens",0)
    if len(lengths)!=1:
        return dict(status="unsupported",reason="requires uniform prompt lengths")
    q=lengths.pop();b=len(req);n=b*q;d=h*128
    if b>8 or q>256 or n>1024 or h not in ((12,24,48) if f=="kda" else (16,)):
        return dict(status="unsupported",reason="outside profiled equal-head prefill service")
    p=read_profile(f+"_prompt.json",path)
    if p["kind"]!=f+"_native_prompt":raise ValueError("wrong prefill profile")
    target=s.get("target_spec","b200")
    if target!="b200" and s["boundary"]=="module":
        return dict(status="unsupported",reason="serial module projections require a target GEMM backend")
    platforms=read_profile("dsa_portable.json")["targets"]
    if target not in platforms:raise ValueError("unknown SM100 target")
    x=demands(b,q,h)
    src,dst=platforms["b200"],platforms[target]
    x["core"][2]*=src["sm"]/dst["sm"];x["core"][3]*=src["dense_bf16_flops_s"]/dst["dense_bf16_flops_s"]
    names=("core",) if s["boundary"]=="core" else ("conv","core","gate")
    stages={k:sum(a*w for a,w in zip(x[k],p["stages"][k],strict=True)) for k in names}
    state=b*h*128*128*4
    if state>dst["l2_bytes"]:stages["core"]=max(stages["core"],2*state/(dst["dram_bytes_s"]/1e6))
    profiles={"native":p["id"]}
    if s["boundary"]=="module":
        hidden=integer(s.get("hidden_size",7168 if f=="kda" else 1024),"hidden_size")
        width=4*d
        if f=="kda":width=ceil((width+128+h)/16)*16
        stages.update(input_projection=linear_us(n,width,hidden),gate_projection=linear_us(n,d,128) if f=="kda"
                      else linear_us(n,h*2,hidden),output_projection=linear_us(n,hidden,d))
        profiles["gemm"]=gemm_profile()["id"]
    return dict(status="estimated",boundary=s["boundary"],family=f,target_spec=target,
                route="flashkda" if f=="kda" else "fla_chunk",latency_us=sum(stages.values()),service_us=stages,
                state_bytes=state,conv_state_bytes=b*3*d*3*2,profile_ids=profiles,
                native_parameters_used=sum(sum(w>0 for w in p["stages"][k]) for k in names))
