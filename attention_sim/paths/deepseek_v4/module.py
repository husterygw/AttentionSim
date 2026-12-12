"""V4-Flash FP8 block attention module, TP1, collector vLLM 0.24 graph."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4 import lengths as v4_lengths, prepared_decode as v4_decode
from attention_sim.problem import integer


def features(variant,b,q,p):
    n=b*q
    ratio=4 if variant=="csa" else 128
    commit=b*((p+q)//ratio-p//ratio)
    candidates=(p+q)//ratio
    return {"inputs":[1,n], "project_out":[1,n],
            "prepare":[1,n,float(q>1),commit,n*candidates/1024 if variant=="csa" else 0]}


def predict(s,path=None):
    if (set(s)-{"family","variant","requests","boundary","layout","page_size","target_spec"} or
        s.get("variant") not in ("csa","hca") or s.get("boundary")!="module"):
        raise ValueError("requires TP1 V4-Flash FP8-block module")
    req=s["requests"]; v=s["variant"]
    if not req or any(set(r)-{"id","past_tokens","query_tokens"} or not isinstance(r.get("id"),str)
                      or not r["id"] for r in req) or len({r["id"] for r in req})!=len(req):
        raise ValueError("expected distinct module requests")
    lengths={(integer(r.get("query_tokens",1),"query_tokens"),integer(r["past_tokens"],"past_tokens",0)) for r in req}
    if len(lengths)!=1:
        return dict(status="unsupported",reason="module compound probes cover uniform requests")
    q,p=lengths.pop(); b=len(req)
    if b>32 or b*q>768 or p+q>4096:
        return dict(status="unsupported",reason="module probe envelope exceeded")
    target=s.get("target_spec","b200")
    if target!="b200":
        return dict(status="unsupported",reason="multi-stream quantized projection efficiencies need target service bounds")
    profile=read_profile("v4_module.json",path)
    if profile["kind"]!="v4_module_stages":raise ValueError("incompatible module profile")
    core_spec=dict(s,boundary="core");core_spec.pop("target_spec",None)
    core=(v4_decode.predict(core_spec) if q==1 and v=="hca" else v4_lengths.predict(core_spec))
    x=features(v,b,q,p)
    groups=profile["variants"][v]
    stages={k:sum(a*w for a,w in zip(f,groups[k],strict=True)) for k,f in x.items()}
    stages["attention_core"]=core["latency_us"]
    # Separately captured stages each include one eighth graph dispatch.
    stages["shared_graph_timing_us"]=-3*read_profile("compressor_timing.json")["graph_intercept_us"]/8
    return dict(status="estimated",variant=v,boundary="module",target_spec=target,
                latency_us=sum(stages.values()),service_us=stages,profile_id=profile["id"],
                active_module_coefficients=sum(sum(w>0 for w in f) for f in groups.values()),
                scope="vLLM 0.24, single rank, FP8 block projections, prepared metadata, warm CUDA Graph")


