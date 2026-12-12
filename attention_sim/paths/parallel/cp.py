"""Two-rank block ownership and communication of normalized FP32 partials."""
from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


def owned_keys(lo, hi, rank, ranks, interleave):
    """Count the intersection of a causal/window interval with this rank's keys."""
    if not (0 <= lo <= hi and 0 <= rank < ranks and interleave > 0):
        raise ValueError("invalid interval or rank ownership")
    def prefix(n):
        cycles, tail = divmod(n,ranks*interleave)
        return cycles*interleave+min(interleave,max(0,tail-rank*interleave))
    return prefix(hi)-prefix(lo)


def predict(spec,path=None):
    if set(spec)-{"family","boundary","rows","value_dim","ranks","target_spec","layout","page_size"}:
        raise ValueError("unexpected CP merge option")
    if spec.get("boundary")!="partial_merge" or spec.get("ranks",2)!=2 or spec.get("target_spec","b200")!="b200":
        raise ValueError("CP merge requires two B200 ranks on NV18")
    rows=integer(spec["rows"],"rows")
    dim=integer(spec["value_dim"],"value_dim")
    if rows>3137 or dim not in (64,128,512):
        return dict(status="unsupported",reason="merge probes cover 1–3137 rows and D=64/128/512")
    nbytes=4*rows*(dim+1)
    p=read_profile("cp_merge.json",path)
    if p["kind"]!="nccl_two_rank_partial_merge":
        raise ValueError("incompatible CP profile")
    stages={name:stage["startup_us"] + nbytes*stage["us_per_payload_byte"]
            for name,stage in p["stages"].items()}
    return dict(status="estimated",boundary="partial_merge",route="all_gather_stable_merge",
                latency_us=sum(stages.values()),service_us=stages,profile_id=p["id"],
                per_rank_payload_bytes=nbytes,per_rank_gathered_bytes=2*nbytes,
                calibrated_active=4,topology="2 B200, NV18",dtype="fp32")


