"""Propagate source holdout model discrepancy separately from hardware scenarios."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4.module_weights import predict as predict_weights


def predict(spec,path=None):
    result=predict_weights(spec,path)
    if result["status"]!="scenario" or path is not None:
        return result
    profile=read_profile("v4_module_residual.json")
    lo,hi=result["latency_scenario_us"]
    delta=profile["relative_residual"]
    return dict(result,source_adjusted_scenario_us=[lo*(1-delta),hi*(1+delta)],
                residual_profile_id=profile["id"],source_holdout_shapes=profile["n"],
                residual_scope="source holdout discrepancy under exchangeability; target coverage requires measurements")
