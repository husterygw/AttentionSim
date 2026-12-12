"""V4.1 dense-logit hierarchy. Excludes score generation and final token top-k."""
from math import ceil,log2
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


def features(rows,width,mode):
    if mode=="full":
        return [1,log2(1+ceil(width/64)),rows*width*4]
    return [1,rows*width*4]


def predict(s,path=None):
    if s.get("boundary")!="candidate_blocks" or set(s)-{
        "family","boundary","rows","width","candidate_blocks","block_size","mode","target_spec","layout","page_size"}:
        raise ValueError("expected V4.1 candidate block boundary")
    rows=integer(s["rows"],"rows");width=integer(s["width"],"width");kept=integer(s["candidate_blocks"],"candidate_blocks")
    mode=s["mode"]
    if mode not in ("full","reindex","reuse"):raise ValueError("expected full, reindex or reuse")
    if s.get("block_size",64)!=64 or rows>128 or width>16384 or kept>32:
        return dict(status="unsupported",reason="block size 64, rows<=128, width<=16384 and kept<=32")
    hw=read_profile("dsa_portable.json")["targets"]
    target=s.get("target_spec","b200")
    if target not in hw:raise ValueError("unknown SM100 target")
    if mode=="reuse":
        return dict(status="estimated",boundary="candidate_blocks",route=mode,latency_us=0.,active_parameters=0,
                    scope="shared reference to existing valid candidate IDs only")
    p=read_profile("v41_candidates.json",path)
    if p["kind"]!="v41_candidate_blocks":raise ValueError("incompatible candidate profile")
    f=features(rows,width,mode)
    src,dst=hw["b200"],hw[target]
    f[-1]*=src["sm"]/dst["sm"] if 4*rows*width<=dst["l2_bytes"] else src["dram_bytes_s"]/dst["dram_bytes_s"]
    if mode=="full":f[1]*=(src["scalar_flops_s"]/src["sm"])/(dst["scalar_flops_s"]/dst["sm"])
    t=sum(a*b for a,b in zip(f,p["stages"][mode],strict=True))
    return dict(status="estimated",boundary="candidate_blocks",route=mode,target_spec=target,latency_us=t,
                service_us={mode:t},active_parameters=sum(w>0 for w in p["stages"][mode]),profile_id=p["id"],
                scope="candidate IDs from prepared dense logits; same kernel assumed on transfer")
