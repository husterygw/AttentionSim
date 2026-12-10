"""V4 main compressor after the joint KV/gate projection, before attention."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


def workload(requests,ratio):
    names=set()
    n=c=reads=0
    after=[]
    for r in requests:
        if not isinstance(r.get("id"),str) or not r["id"] or r["id"] in names or set(r)-{"id","past_tokens","query_tokens"}:
            raise ValueError("expected unique requests with past_tokens and query_tokens")
        names.add(r["id"])
        past=integer(r["past_tokens"],"past_tokens",0)
        q=integer(r.get("query_tokens",1),"query_tokens")
        start,end=past//ratio,(past+q)//ratio
        n+=q
        c+=end-start
        reads+=(end-start)*ratio*(1+(ratio==4))
        if ratio==4 and start==0 and end>0:
            reads-=ratio
        after.append(end)
    if not n:
        raise ValueError("empty batch")
    return n,c,reads,after


def predict(spec,path=None):
    allowed={"family","boundary","variant","requests","target_spec","execution","layout","page_size"}
    if set(spec)-allowed or spec.get("variant") not in ("csa","hca") or spec.get("layout","paged")!="paged" or spec.get("page_size",64)!=64:
        raise ValueError("expected V4 CSA/HCA main compressor with private paged state")
    r=4 if spec["variant"]=="csa" else 128
    n,c,reads,after=workload(spec["requests"],r)
    execution=spec.get("execution","full")
    if execution not in ("full","eager_device"):
        raise ValueError("execution must be full or eager_device")
    target=spec.get("target_spec","b200")
    shared=read_profile("dsa_portable.json")
    if target not in shared["targets"]:
        raise ValueError("unknown SM100-family target")
    src,dst=shared["targets"]["b200"],shared["targets"][target]
    p=read_profile("v4_compressor.json",path)
    if p["kind"]!="v4_main_compressor":
        raise ValueError("incompatible compressor profile")
    stage=p["ratios"][str(r)]
    # Bandwidth for independent state streams. Hot read capacity scales with
    # SM count at fixed per-SM clock/service; off-chip capacity follows DRAM.
    state_bytes=reads*512*8
    write_bytes=n*(1+(r==4))*512*8
    bw_ratio=(dst["dram_bytes_s"]/src["dram_bytes_s"] if state_bytes+write_bytes>dst["l2_bytes"]
              else dst["sm"]/src["sm"])
    def times(clock,memory):
        sched=n*src["sm"]/dst["sm"]
        save=stage["save_us"]/clock
        commit=0.
        if execution=="full" or r==4 or c:
            empty=(stage["empty_us"]+stage.get("guard_us_per_token",0)*sched)/clock
            active=(stage["active_us"]/clock+state_bytes*stage.get("read_us_per_byte",0)/memory) if c else 0.
            commit=max(active,empty)
        return save,commit
    save,commit=times(1.,bw_ratio)
    time=save+commit
    return {"status":"estimated","family":"deepseek_v4","variant":spec["variant"],"boundary":"compressor",
            "target_spec":target,"profile_id":p["id"],"execution":execution,"latency_us":time,
            "service_us":{"state_update":save,"pool_norm_rope_store":commit},"new_commits":c,
            "visible_compressed_after":after,"logical_state_read_bytes":state_bytes,"state_write_bytes":write_bytes,
            "committed_payload_bytes":584*c,"calibrated_active":1+((execution=="full" or r==4 or c>0)*(1+("guard_us_per_token" in stage)+(c>0)*(1+("read_us_per_byte" in stage)))),
            "calibrated_profile_total":sum(map(len,p["ratios"].values())),
            "scope":"B200 warm device" if target=="b200" else "fixed kernel, conditional pre-silicon estimate",
            "latency_scenario_us":[sum(times(1.25,1.25*bw_ratio)),sum(times(.75,.5*bw_ratio))] if target!="b200" else [time,time]}
