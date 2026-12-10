"""Prepared vLLM FLA KDA/GDN, BF16 inputs and FP32 V-major recurrent state."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer

DIM = 128
CHUNK = 64


def features(route,streams,q,src,dst):
    chunks=ceil(q/CHUNK)
    capacity=src["sm"]/dst["sm"]
    scalar=src["scalar_flops_s"]/dst["scalar_flops_s"]
    mma=src["dense_bf16_flops_s"]/dst["dense_bf16_flops_s"]
    # FP32 state stays private to a (request,head). Capacity of the target
    # selects the traffic bound separately from the fixed kernel's issue costs.
    if route=="recurrent":
        return {"recurrence":[1,q,streams*capacity,streams*q*scalar]}
    if route!="chunk":
        raise ValueError("expected recurrent or chunk route")
    # 16-wide subtiles within a 64-token triangular solve. The longest
    # per-request state propagation chain contains ceil(q/64) chunks.
    return {"prepare":[1,min(4,ceil(q/16)),streams*chunks*capacity,streams*q*mma],
            "propagate":[1,chunks,streams*chunks*capacity,streams*q*mma]}


def predict(spec,path=None):
    allowed={"family","boundary","route","requests","heads","state_dtype","head_dim","target_spec",
             "layout","page_size","cache"}
    if (set(spec)-allowed or spec.get("family") not in ("kda","gdn") or
        spec.get("boundary")!="core" or spec.get("state_dtype","fp32")!="fp32" or
        spec.get("head_dim",128)!=128 or spec.get("cache","hot")!="hot"):
        raise ValueError("requires prepared equal-head BF16 FLA core, warm FP32 state, D=128")
    requests=spec["requests"]
    if not requests or any(set(r)-{"id","query_tokens","past_tokens"} for r in requests):
        raise ValueError("invalid recurrent request")
    ids=[r["id"] for r in requests]
    if not all(isinstance(i,str) and i for i in ids) or len(set(ids))!=len(ids):
        raise ValueError("expected unique request identities")
    for r in requests:
        integer(r.get("past_tokens",0),"past_tokens",0)
    lengths={integer(r.get("query_tokens",1),"query_tokens") for r in requests}
    if len(lengths)!=1:
        return dict(status="unsupported",reason="fixed-length FLA route requires uniform query lengths")
    q=lengths.pop()
    streams=integer(spec["heads"],"heads")*len(ids)
    route=spec["route"]
    if route not in ("chunk","recurrent"):
        raise ValueError("unknown delta route")
    if (route=="chunk" and (q>512 or streams>192)) or (route=="recurrent" and (q>5 or streams>2501)):
        return dict(status="unsupported",reason="outside the fixed FLA service envelope")
    family=spec["family"]
    profile=read_profile(family+"_delta.json",path)
    if profile["family"]!=family:
        raise ValueError("wrong delta profile")
    targets=read_profile("dsa_portable.json")["targets"]
    target=spec.get("target_spec","b200")
    if target not in targets:
        raise ValueError("unknown SM100 target")
    src,dst=targets["b200"],targets[target]
    stage=features(route,streams,q,src,dst)
    times={k:sum(x*y for x,y in zip(f,profile["stages"][k],strict=True)) for k,f in stage.items()}
    state=streams*DIM*DIM*4
    writes=q if route=="recurrent" else 1
    traffic=state*(1+writes)
    # Multiple sequential updates reuse the same slot. The compulsory spill
    # lower bound counts one read and write per invocation on a streaming replay.
    dram_floor=2*state/(dst["dram_bytes_s"]/1e6) if state>dst["l2_bytes"] else 0.
    key="recurrence" if route=="recurrent" else "propagate"
    times[key]=max(times[key],dram_floor)
    total=sum(times.values())
    return dict(status="estimated",family=family,boundary="core",route=route,
                target_spec=target,profile_id=profile["id"],latency_us=total,service_us=times,
                state_bytes=state,logical_state_io_bytes=traffic,dram_floor_us=dram_floor,
                state_versions_per_stream=q if route=="recurrent" else ceil(q/CHUNK),
                calibrated_active=sum(sum(v>0 for v in profile["stages"][s]) for s in stage),
                scope="local B200 fixed FLA" if target=="b200" else "conditional fixed-kernel scenario",
                transfer_assumptions="same FLA tile, per-SM issue, serial dependency latency and launch cost")
