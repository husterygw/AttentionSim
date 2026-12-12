"""Fixed two-rank MHA schedules: DCP interleaved decode, PCP contiguous causal."""
from math import ceil,log2
from attention_sim.problem import integer
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.parallel.dcp_exchange import predict as scatter


def features(mode,b,h,n):
    streams=b*h
    if mode=="dcp":
        return {"local":[1,ceil(n/64),streams*n]}
    tiles=ceil(n/64)
    packet=streams*n*128*4
    return {"causal":[1,tiles,streams*tiles*(tiles+1)/2],"remote":[1,tiles,streams*tiles*tiles],
            "gather":[1,log2(1+packet/4096),packet],"merge":[1,streams*n]}


def predict(s,path=None):
    if (s.get("mode") not in ("dcp","pcp") or s.get("ranks",2)!=2 or s.get("target_spec","b200")!="b200"
        or set(s)-{"family","boundary","ranks","target_spec","mode","batch","heads","local_length","layout","page_size"}):
        raise ValueError("requires two NV18 B200 ranks and the fixed MHA schedule")
    mode=s["mode"];b,h,n=(integer(s[k],k) for k in ("batch","heads","local_length"))
    if h%2 or b*h>64 or n>(2048 if mode=="dcp" else 256):
        return dict(status="unsupported",reason="two-rank schedule envelope exceeded")
    p=read_profile("cp_attention.json",path)
    if p["kind"]!="cp_mha":raise ValueError("incompatible CP MHA profile")
    stages={k:sum(a*w for a,w in zip(x,p["stages"][k],strict=True)) for k,x in features(mode,b,h,n).items()}
    if mode=="dcp":
        stages["scatter"]=scatter(dict(tokens=b,heads=h,value_dim=128))["latency_us"]
        rank_paths=[list(stages),list(stages)]
    else:
        rank_paths=[["gather","causal"],["gather","causal","remote","merge"]]
    costs=[sum(stages[k] for k in path)-(len(path)-1)*read_profile("compressor_timing.json")["graph_intercept_us"]/8
           for path in rank_paths]
    return dict(status="estimated",boundary="distributed_core",route=mode,latency_us=max(costs),
                stage_us=stages,rank_critical_us=costs,profile_id=p["id"],head_dim=128,
                visible_pairs=b*h*(2*n if mode=="dcp" else (2*n)*(2*n+1)//2),
                remote_bytes_per_rank=b*h*(2*128+4)//2 if mode=="dcp" else b*h*n*128*4,
                schedule="replicated query, interleaved KV, head scatter" if mode=="dcp" else
                         "contiguous Q/KV, KV all-gather, causal local and earlier-rank prefix, stable merge")
