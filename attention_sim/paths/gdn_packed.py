"""Explicit Qwen3.5 non-interleaved packed decode, K heads 16, FP32 state."""
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.projections import linear_us,gemm_profile
from attention_sim.problem import integer


def predict(s,path=None):
    if (s.get("family")!="gdn" or s.get("route")!="packed_decode" or s["boundary"] not in ("module","core")
        or set(s)-{"family","route","boundary","heads","requests","hidden_size","target_spec","layout","page_size"}):
        raise ValueError("requires BF16 Qwen3.5 packed decode")
    h=integer(s["heads"],"heads")
    req=s["requests"]
    if not req or any(not isinstance(r.get("id"),str) or not r["id"] or set(r)-{"id","query_tokens","past_tokens"} or
                      integer(r.get("query_tokens",1),"query_tokens")!=1 for r in req) or len({r["id"] for r in req})!=len(req):
        raise ValueError("expected distinct single-token requests")
    for r in req:integer(r.get("past_tokens",0),"past_tokens",0)
    b=len(req)
    if h not in (16,32,48,64) or b>64:
        return dict(status="unsupported",reason="expected Hk=16, Hv=16/32/48/64, batch <=64")
    target=s.get("target_spec","b200")
    if s["boundary"]=="module" and target!="b200":
        return dict(status="unsupported",reason="module projections require a target BF16 GEMM backend")
    targets=read_profile("dsa_portable.json")["targets"]
    if target not in targets:raise ValueError("unknown SM100 target")
    dst=targets[target];src=targets["b200"]
    p=read_profile("gdn_packed.json",path)
    if p["kind"]!="gdn_packed":raise ValueError("incompatible packed profile")
    state=b*h*128*128*4
    a,w=p["stages"]["core"]
    t=a+w*b*h*src["sm"]/dst["sm"]
    if state>dst["l2_bytes"]:t=max(t,2*state/(dst["dram_bytes_s"]/1e6))
    stages=dict(core=t);ids={"packed":p["id"]}
    if s["boundary"]=="module":
        n=(32+h)*128;d=h*128;hidden=integer(s.get("hidden_size",1024),"hidden_size")
        a,w=p["stages"]["conv"]
        gate=read_profile("gdn_prompt.json")
        ga,gw=gate["stages"]["gate"]
        stages.update(conv=a+w*b*n,gate=ga+gw*b*h,input_projection=linear_us(b,n+d,hidden),
                      gate_projection=linear_us(b,2*h,hidden),output_projection=linear_us(b,hidden,d))
        ids.update(gate=gate["id"],gemm=gemm_profile()["id"])
    return dict(status="estimated",family="gdn",route="packed_decode",boundary=s["boundary"],target_spec=target,
                latency_us=sum(stages.values()),service_us=stages,profile_ids=ids,state_bytes=state,
                conv_state_bytes=b*(32+h)*128*3*2,new_calibrated_parameters=4 if s["boundary"]=="module" else 2)
