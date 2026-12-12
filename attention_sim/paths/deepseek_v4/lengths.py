"""Include the integer-divide kernel that supplies compressed gather lengths."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4 import core_timing as v4_core_timing


def predict(spec, base_path=None, profile_path=None):
    result=v4_core_timing.predict(spec,base_path,profile_path)
    if (result["status"]!="estimated" or spec["variant"]=="swa" or
            not any(r.get("query_tokens",1)>1 for r in spec["requests"])):
        return result
    primitive=read_profile("dsa_portable.json")
    service=result["workspace_chunks"]*primitive["parameters"]["launch_us"]
    stages=dict(result["service_us"],compressed_length_conversion=service)
    return dict(result,latency_us=sum(stages.values()),service_us=stages,
                calibrated_active=result["calibrated_active"]+2,
                length_service_profile_id=primitive["id"])
