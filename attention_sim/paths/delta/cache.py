"""Rotating non-speculative state. Calibrate the exposed part of a compulsory refill."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.delta import prepared as delta


def predict(spec,path=None):
    if spec.get("cache")!="rotating" or spec.get("route")!="recurrent":
        raise ValueError("requires FLA recurrence with rotating distinct request pools")
    hot=delta.predict(dict(spec,cache="hot"),path)
    if hot["status"]!="estimated":
        return hot
    p=read_profile("delta_cache.json")
    src=read_profile("dsa_portable.json")["targets"][hot["target_spec"]]
    state=hot["state_bytes"]
    q=spec["requests"][0].get("query_tokens",1)
    if state>src["l2_bytes"]:
        return dict(status="unsupported",reason="resident control must fit in target L2")
    transfer=2*state/(src["dram_bytes_s"]/1e6)
    # q serial updates increase compute available to hide the refill.
    extra=p["first_miss_us"]+p["exposed_fraction"]*transfer/q
    total=max(transfer,hot["latency_us"]+extra)
    return dict(hot,cache="rotating",latency_us=total,service_us=dict(resident=hot["latency_us"],
                exposed_refill=total-hot["latency_us"]),dram_floor_us=transfer,calibrated_active=hot["calibrated_active"]+2,
                refill_profile_id=p["id"],scope="same Q/K/V, each iteration selects a different FP32 state pool spanning >=2x L2")
