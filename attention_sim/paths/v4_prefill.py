"""V4.0 BF16 sparse prefill, from prepared query and paged packed caches."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer

RATIO={"swa":1,"hca":128,"csa":4}


def geometry(variant,requests):
    ratio=RATIO[variant]
    ends=[p+q for p,q in requests]
    widths=[min(p,127)+q for p,q in requests]
    comp=[s//ratio if ratio>1 else 0 for s in ends]
    k=512 if variant=="csa" else max(128,1<<(max(1,max(comp))-1).bit_length()) if ratio>1 else 0
    # Native chunk planner bounds the batched workspace by its reserved area.
    tokens=sum(q for _,q in requests)
    limit=4*((ceil(max(ends)/ratio) if ratio>1 else 0)+128+tokens)
    lo=0
    while lo<len(ends):
        hi=lo+1
        while hi<len(ends) and (hi+1-lo)*(max(widths[lo:hi+1])+max(comp[lo:hi+1]))<=limit:
            hi+=1
        rows=sum(q for _,q in requests[lo:hi])
        paired=[min(t+1,128)+(min((t+1)//ratio,k) if ratio>1 else 0)
                for p,q in requests[lo:hi] for t in range(p,p+q)]
        tiles=sum(ceil(n/64) for n in paired)
        stages=[]
        if ratio>1:
            stages.append(("gather", [1,sum(comp[lo:hi]),max(comp[lo:hi])]))
        stages.append(("gather",[1,sum(widths[lo:hi]),max(widths[lo:hi])]))
        stages.append(("indices",[1,rows,rows*ceil((k+128)/128)]))
        stages.append(("sparse",[1,max(map(lambda n:ceil(n/64),paired)),tiles,rows]))
        yield stages,rows,sum(paired),sum(widths[lo:hi])+sum(comp[lo:hi]),(hi-lo)*(max(widths[lo:hi])+max(comp[lo:hi]))
        lo=hi


def predict(spec,path=None):
    variant=spec.get("variant")
    if (variant not in RATIO or spec.get("boundary")!="core" or
        set(spec)-{"family","boundary","variant","requests","layout","page_size","topk","target_spec"} or
        spec.get("page_size",64)!=64 or spec.get("layout","paged")!="paged" or
        ("topk" in spec and (variant!="csa" or spec["topk"]!=512))):
        raise ValueError("requires prepared V4-Flash sparse prefill, CSA topk=512")
    req=spec["requests"]
    ids=[r["id"] for r in req]
    if not ids or not all(isinstance(i,str) and i for i in ids) or len(ids)!=len(set(ids)):
        raise ValueError("expected unique requests")
    if any(set(r)-{"id","query_tokens","past_tokens"} for r in req):
        raise ValueError("unexpected request option")
    pairs=[(integer(r.get("past_tokens",0),"past_tokens",0),integer(r["query_tokens"],"query_tokens")) for r in req]
    if sum(q for p,q in pairs)>1024 or max(p+q for p,q in pairs)>4096:
        return dict(status="unsupported",reason="prepared prefill envelope: 1024 queries, 4096 visible tokens")
    p=read_profile("v4_prefill.json",path)
    if p["kind"]!="v4_prefill_stages":
        raise ValueError("incompatible prefill profile")
    targets=read_profile("dsa_portable.json")["targets"]
    target=spec.get("target_spec","b200")
    if target not in targets:
        raise ValueError("unknown SM100 target")
    src,dst=targets["b200"],targets[target]
    services={}
    total_pairs=gather_entries=workspace=chunks=0
    for stages,rows,n,entries,area in geometry(variant,pairs):
        total_pairs+=n; gather_entries+=entries; workspace=max(workspace,area*1024); chunks+=1
        for name,x in stages:
            if name=="gather":
                # Paged source + expanded workspace fit or spill jointly.
                bw=(src["dram_bytes_s"]/dst["dram_bytes_s"] if area*1608>dst["l2_bytes"] else src["sm"]/dst["sm"])
                x=[x[0],x[1]*bw,x[2]]
            elif name=="indices":
                x=[x[0],x[1]*src["sm"]/dst["sm"],x[2]*src["scalar_flops_s"]/dst["scalar_flops_s"]]
            else:
                x=[x[0],x[1],x[2]*src["dense_bf16_flops_s"]/dst["dense_bf16_flops_s"],x[3]*src["sm"]/dst["sm"]]
            t=sum(a*b for a,b in zip(x,p["stages"][name],strict=True))
            services[name]=services.get(name,0.)+t
    return dict(status="estimated",family="deepseek_v4",variant=variant,boundary="core",target_spec=target,
                latency_us=sum(services.values()),service_us=services,workspace_chunks=chunks,
                gathered_entries=gather_entries,bf16_workspace_capacity_bytes=workspace,
                qk_pv_flops=total_pairs*64*4*512,sink_terms=64*sum(q for _,q in pairs),
                profile_id=p["id"],calibrated_active=sum(sum(w>0 for w in p["stages"][k]) for k in services),
                scope="B200 native prefill" if target=="b200" else "conditional fixed-kernel estimate")
