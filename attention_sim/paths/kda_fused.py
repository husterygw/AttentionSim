"""Serial BF16 Kimi K3 projections and the NVIDIA fused non-spec decode path."""
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer
from attention_sim.microarch.projections import linear_us,gemm_profile


def predict(s,path=None):
    allowed={"family","boundary","route","heads","hidden_size","requests","layout","page_size","target_spec"}
    if set(s)-allowed or s.get("route")!="native_fused" or s["boundary"] not in ("core","module"):
        raise ValueError("requires non-spec native K3 BF16 decode")
    req=s["requests"]
    if (not req or any(set(r)-{"id","past_tokens","query_tokens"} or integer(r.get("query_tokens",1),"query_tokens")!=1 or
        not isinstance(r.get("id"),str) or not r["id"] for r in req) or len({r["id"] for r in req})!=len(req)):
        raise ValueError("expected one query per distinct request")
    for r in req: integer(r.get("past_tokens",0),"past_tokens",0)
    h=integer(s["heads"],"heads"); b=len(req); d=h*128
    hidden=integer(s.get("hidden_size",7168),"hidden_size")
    if h not in (12,24,48,96) or b>64:
        return dict(status="unsupported",reason="native fused route requires local heads 12/24/48/96 and B<=64")
    p=read_profile("kda_fused.json",path)
    if p["kind"]!="kda_fused_native":
        raise ValueError("incompatible fused KDA profile")
    target=s.get("target_spec","b200")
    targets=read_profile("dsa_portable.json")["targets"]
    if target not in targets:
        raise ValueError("unknown SM100 target")
    src,dst=targets["b200"],targets[target]
    state=b*h*128*128*4
    t=p["startup_us"]+p["stream_us"]*b*h*src["sm"]/dst["sm"]
    if state>dst["l2_bytes"]:
        t=max(t,2*state/(dst["dram_bytes_s"]/1e6))
    stages={"conv_decay_delta_readout_gate":t}
    ids={"fused":p["id"]}
    if s["boundary"]=="module":
        if target!="b200":
            return dict(status="unsupported",reason="BF16 projection backend requires a target GEMM model")
        n=4*d+128+h; n+=-n%16
        stages.update(qkvgfab_projection=linear_us(b,n,hidden),decay_projection=linear_us(b,d,128),
                      output_projection=linear_us(b,hidden,d))
        ids["gemm"]=gemm_profile()["id"]
    return dict(status="estimated",family="kda",target_spec=target,boundary=s["boundary"],route="native_fused",
                latency_us=sum(stages.values()),service_us=stages,state_bytes=state,conv_state_bytes=b*3*d*3*2,
                profile_ids=ids,new_calibrated_parameters=2,
                scope="rank-local serial BF16 non-spec, FP32 state, graph, no TP collective")
