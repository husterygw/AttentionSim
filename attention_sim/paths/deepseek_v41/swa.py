"""Account for finite query CTA waves in the V4.1 window-only prefill kernel."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v41 import prompt as v41_prompt


def predict(spec,path=None):
    result=v41_prompt.predict(spec,path)
    if result["status"]!="estimated" or spec["compress_ratio"]!=0:
        return result
    profile=read_profile("v41_swa.json")
    hw=read_profile("dsa_portable.json")["targets"][result["target_spec"]]
    req=spec["requests"]
    lengths=[r.get("query_tokens",1) for r in req]
    widths=[q+min(r.get("past_tokens",0),127) for q,r in zip(lengths,req)]
    area=4*(128+sum(lengths))
    waves=0
    start=0
    while start<len(req):
        end=start+1
        while end<len(req) and (end-start+1)*max(widths[start:end+1])<=area:
            end+=1
        waves+=ceil(sum(lengths[start:end])/hw["sm"])
        start=end
    chunks=result["chunks"]
    first,next_wave=profile["sparse_us"]
    # Wave duration scales with per-SM tensor throughput at fixed 128-token window.
    src=read_profile("dsa_portable.json")["targets"]["b200"]
    per_sm=(src["dense_bf16_flops_s"]/src["sm"])/(hw["dense_bf16_flops_s"]/hw["sm"])
    times=dict(result["service_us"],indices=chunks*profile["indices_us"],
               sparse=chunks*first+(waves-chunks)*next_wave*per_sm)
    return dict(result,latency_us=sum(times.values()),service_us=times,swa_profile_id=profile["id"],
                sparse_waves=waves,new_calibrated_parameters=3)
