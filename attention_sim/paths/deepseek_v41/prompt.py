"""V4.1 prepared prefill. Gather native packed rows before joint sparse attention."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


def predict(spec,path=None):
    ratio=spec["compress_ratio"]
    k=spec.get("topk",512)
    if (type(ratio) is not int or ratio not in (0,1,2) or k not in (128,512,1024,2048)
            or spec.get("boundary")!="core" or spec.get("page_size",64)!=64
            or spec.get("layout","paged")!="paged" or
            set(spec)-{"family","compress_ratio","topk","boundary","requests","target_spec","page_size","layout"}):
        raise ValueError("requires paged prepared V4.1 sparse prefill")
    req=spec["requests"]
    ids=[r["id"] for r in req]
    if not ids or len(set(ids))!=len(ids) or not all(isinstance(i,str) and i for i in ids):
        raise ValueError("expected distinct request IDs")
    if any(set(r)-{"id","query_tokens","past_tokens"} for r in req):
        raise ValueError("unexpected request field")
    requests=[(integer(r.get("past_tokens",0),"past_tokens",0),integer(r.get("query_tokens",1),"query_tokens")) for r in req]
    total=sum(q for _,q in requests)
    longest=max(p+q for p,q in requests)
    if total>1024 or longest>4096:
        return dict(status="unsupported",reason="maximum 1024 query tokens and 4096 visible positions")
    rates=read_profile("v4_prefill.json",path)
    if rates["kind"]!="v4_prefill_stages":
        raise ValueError("incompatible prefill profile")
    hw=read_profile("dsa_portable.json")
    target=spec.get("target_spec","b200")
    src=hw["targets"]["b200"]
    dst=hw["targets"][target]
    raw=[min(p,127)+q for p,q in requests]
    comp=[(p+q)//ratio if ratio else 0 for p,q in requests]
    area_limit=4*((ceil(longest/ratio) if ratio else 0)+128+total)
    stages=dict(gather=0.,indices=0.,sparse=0.,length=0.)
    start=chunks=pairs=traffic=0
    while start<len(req):
        end=start+1
        while end<len(req):
            group=slice(start,end+1)
            if (end-start+1)*(max(raw[group])+max(comp[group]))>area_limit:
                break
            end+=1
        group=slice(start,end)
        visible=[min(t+1,128)+(min((t+1)//ratio,k) if ratio else 0)
                 for p,q in requests[group] for t in range(p,p+q)]
        tile_counts=[ceil(v/64) for v in visible]
        rows=len(visible)
        # Source payload and written BF16 rows both consume gather bandwidth.
        for counts,size in ((raw[group],528),(comp[group],288)) if ratio else ((raw[group],528),):
            bytes_read=sum(counts)*size
            traffic+=bytes_read
            scale=src["sm"]/dst["sm"] if sum(counts)*(size+1024)<=dst["l2_bytes"] else src["dram_bytes_s"]/dst["dram_bytes_s"]
            features=[1,sum(counts)*(size+1024)/1608*scale,max(counts)]
            stages["gather"]+=sum(a*b for a,b in zip(features,rates["stages"]["gather"],strict=True))
        features=[1,rows*src["sm"]/dst["sm"],rows*ceil(((k if ratio else 0)+128)/128)*src["scalar_flops_s"]/dst["scalar_flops_s"]]
        stages["indices"]+=sum(a*b for a,b in zip(features,rates["stages"]["indices"],strict=True))
        features=[1,max(tile_counts),sum(tile_counts)*src["dense_bf16_flops_s"]/dst["dense_bf16_flops_s"],rows*src["sm"]/dst["sm"]]
        stages["sparse"]+=sum(a*b for a,b in zip(features,rates["stages"]["sparse"],strict=True))
        stages["length"]+=hw["parameters"]["launch_us"] if ratio else 0.
        pairs+=sum(visible)
        start=end
        chunks+=1
    stages["shared_graph_timing_us"]=-((4 if ratio else 3)*chunks-1)*read_profile("compressor_timing.json")["graph_intercept_us"]/8
    return dict(status="estimated",family="deepseek_v41",boundary="core",target_spec=target,service_us=stages,
                latency_us=sum(stages.values()),chunks=chunks,packed_gather_bytes=traffic,qk_pv_flops=pairs*64*4*512,
                profile_id=rates["id"],new_calibrated_parameters=0,scope="prepared indices; conditional fixed schedule on transfer")
