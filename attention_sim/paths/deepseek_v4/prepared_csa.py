"""Prepared C4A selection to global slots, then one joint local/compressed softmax."""
from attention_sim.hardware.loader import read_profile,load
from attention_sim.paths.deepseek_v4.prepared_decode import demands, shape
from attention_sim.problem import integer


def predict(spec,base_path=None,profile_path=None):
    geometry=dict(spec,variant="hca")
    width=integer(geometry.pop("topk",512),"topk")
    _,past=shape(geometry)
    if width not in (128,512,1024,2048) or len(past)>128 or max(past)>=1048576:
        return dict(status="unsupported",reason="C4A requires topk 128/512/1024/2048 and at most 128 requests")
    base=load(base_path)
    p=read_profile("v4_decode.json",profile_path)
    if p.get("kind")!="v4_decode_head64" or p["base_id"]!=base["id"]:
        raise ValueError("incompatible V4 core profile")
    raw=[min(n+1,128) for n in past]
    selected=[min((n+1)//4,width) for n in past]
    route,splits,main,merge=demands(raw,selected,width,base["sm"],p["packed_bytes_per_us"])
    shared=read_profile("dsa_portable.json")["parameters"]
    stages={"map_indices":shared["map_start_us"]+len(past)*(width/1024)/shared["map_rows_us"],
            "sparse_attention":sum(x*y for x,y in zip(main,p[route],strict=True)),
            "combine":sum(x*y for x,y in zip(merge,p["merge"],strict=True)) if route=="split" else 0.}
    count=sum(raw)+sum(selected)
    return dict(status="estimated",variant="csa",boundary="core",profile_id=p["id"],
                backend="FLASHMLA_SPARSE_DSV4",latency_us=sum(stages.values()),service_us=stages,
                window_entries=raw,selected_entries=selected,candidate_entries=[(n+1)//4 for n in past],
                route=route,splits_per_request=splits,sink_terms=len(past)*64,
                qk_pv_flops=4*512*64*count,data_scale_payload_bytes=584*count,
                new_calibrated_parameters=0)
