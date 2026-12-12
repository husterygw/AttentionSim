"""Native two-rank vLLM BF16 DCP partial-O/LSE all-to-all head scatter."""
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


def predict(s,path=None):
    if (s.get("ranks",2)!=2 or s.get("target_spec","b200")!="b200" or
        set(s)-{"family","boundary","ranks","target_spec","tokens","heads","value_dim","layout","page_size"}):
        raise ValueError("requires two B200 ranks, BF16, NV18")
    b,h,d=(integer(s[k],k) for k in ("tokens","heads","value_dim"))
    if h%2 or d not in (128,512) or h*b>4096:
        return dict(status="unsupported",reason="requires even query heads, D=128/512, at most 4096 rows")
    payload=b*h*(2*d+4)
    p=read_profile("dcp.json",path)
    if p["kind"]!="dcp_a2a":
        raise ValueError("incompatible DCP profile")
    stages={k:sum(i*j for i,j in zip([1,payload],v,strict=True)) for k,v in p["stages"].items()}
    # Separate graph measurements include a timing intercept for each stage.
    stages["shared_graph_timing_us"]=-2*read_profile("compressor_timing.json")["graph_intercept_us"]/8
    return dict(status="estimated",boundary="dcp_head_scatter",latency_us=sum(stages.values()),
                service_us=stages,profile_id=p["id"],send_buffer_bytes=payload,remote_payload_bytes=payload//2,
                output_heads=h//2,calibrated_active=sum(sum(w>0 for w in v) for v in p["stages"].values())+1)
