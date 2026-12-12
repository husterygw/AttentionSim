"""V4-Flash module stage composition under sibling-weight cache pressure."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4 import module as v4_module


def predict(s,path=None):
    target=s.get("target_spec","b200")
    base=v4_module.predict(dict(s,target_spec="b200"),path)
    if base["status"]!="estimated":
        return base
    p=read_profile("v4_weights.json")
    targets=read_profile("dsa_portable.json")["targets"]
    if target not in targets:
        raise ValueError("unknown SM100 target")
    weights=sum(p["stage_weight_bytes"][s["variant"]].values())
    source=targets["b200"];dest=targets[target]
    bandwidth=source["dram_bytes_s"]/dest["dram_bytes_s"]
    compute=source["dense_bf16_flops_s"]/dest["dense_bf16_flops_s"]
    occupancy=source["sm"]/dest["sm"]
    correction=weights*p["exposed_us_per_weight_byte"]
    local=dict(base["service_us"],sibling_weight_displacement=correction)
    if target=="b200":
        return dict(base,latency_us=sum(local.values()),service_us=local,weight_profile_id=p["id"],
                    model_weight_bytes=weights,active_module_coefficients=base["active_module_coefficients"]+1)
    # Unknown compute/transfer overlap and cache hit ratio: each unseparated
    # stage spans launch-limited to slowest relevant resource ratio. The
    # measured sibling displacement gives a separate, identifiable DRAM term.
    factors=[1.,compute,occupancy,bandwidth]
    rest=base["latency_us"]
    lo=rest*min(factors)+correction*min(1.,bandwidth)
    hi=rest*max(factors)+max(correction*bandwidth,weights/(dest["dram_bytes_s"]/1e6))
    return dict(status="scenario",boundary="module",target_spec=target,source_us=sum(local.values()),
                latency_scenario_us=[lo,hi],model_weight_bytes=weights,weight_profile_id=p["id"],
                assumptions=["same legal quantized kernels and TP1 schedule","target FP8/BF16 peak ratio held fixed",
                             "cold refill upper scenario streams all layer weights once",
                             "interval spans named resource scenarios; no statistical coverage"])
