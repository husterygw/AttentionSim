"""Multi-token verification with one writable FP32 checkpoint per draft position."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.delta import prepared as delta


def predict(spec,path=None):
    s=dict(spec,route="recurrent")
    result=delta.predict(s,path)
    if result["status"]!="estimated":
        return result
    q=spec["requests"][0].get("query_tokens",1)
    if q<2:
        raise ValueError("draft verification requires at least two tokens")
    dst=read_profile("dsa_portable.json")["targets"][result["target_spec"]]
    state=result["state_bytes"]
    capacity=q*state
    # Rotating replay reuses each draft pool. Above L2, all distinct
    # checkpoints must be written and one prior prefix must be read.
    floor=(q+1)*state/(dst["dram_bytes_s"]/1e6) if capacity>dst["l2_bytes"] else 0.
    t=max(result["latency_us"],floor)
    return dict(result,route="speculative",latency_us=t,service_us={"recurrence":t},
                checkpoint_capacity_bytes=capacity,dram_floor_us=floor,new_calibrated_parameters=0)
