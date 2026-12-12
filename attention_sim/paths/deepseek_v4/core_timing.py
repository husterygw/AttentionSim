"""Compose device stage times for a single graph replay of the V4.0 core."""
from math import ceil
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4 import prepared_csa as v4_csa, prefill as v4_prefill


def predict(spec,base_path=None,profile_path=None):
    graph=read_profile("compressor_timing.json")
    intercept=graph["graph_intercept_us"]/8
    prefill=any(r.get("query_tokens",1)>1 for r in spec["requests"])
    if prefill:
        if base_path is not None:
            raise ValueError("prefill requires its own runtime profile")
        result=v4_prefill.predict(spec,profile_path)
    else:
        result=v4_csa.predict(spec,base_path,profile_path)
    if result["status"]!="estimated":
        return result
    stages=dict(result["service_us"])
    if prefill:
        stages_per_chunk=3 if spec["variant"]=="swa" else 4
        stages["shared_graph_timing_us"]=-(stages_per_chunk*result["workspace_chunks"]-1)*intercept
    else:
        p=read_profile("csa_map.json")
        # The native mapping CTA processes 1024 indices per pass.
        stages["map_indices"]=p["first_us"]+(ceil(spec.get("topk",512)/1024)-1)*p["next_us"]
        stages["shared_graph_timing_us"]=-intercept
        result["map_profile_id"]=p["id"]
        result["new_calibrated_parameters"]=2
    return dict(result,latency_us=sum(stages.values()),service_us=stages,timing_profile_id=graph["id"])
