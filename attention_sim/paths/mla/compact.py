"""Alternative absorbed decode with byte-based partials and compact head-BMM curves."""

from math import ceil

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.mla_worker import estimate
from attention_sim.paths.mla import decode as mla, fp8 as mla_fp8, projected as mla_projected


def predict(spec, budget=None):
    boundary = spec.get("boundary", "core")
    if boundary not in ("core", "projected_decode"):
        raise ValueError("compact MLA supports core and projected_decode")
    dtype = spec.get("kv_dtype", "bf16")
    if dtype not in ("bf16", "fp8", "fp8_e4m3"):
        raise ValueError("unsupported KV dtype")
    b, h, k = mla.shape(dict(spec, boundary="core", kv_dtype="bf16"))
    if h not in (1, 2, 4, 8, 16, 32, 64, 128):
        return dict(status="unsupported", reason="unsupported head count")
    base = load()
    from attention_sim.problem import integer

    sm = base["sm"] if budget is None else integer(budget, "sm_budget")
    if sm > base["sm"]:
        raise ValueError("launch budget exceeds GPU")
    compact = read_profile("mla_compact.json")
    prep = read_profile("mla_fp8_worker.json")
    worker = read_profile("mla_worker.json") if dtype == "bf16" else prep
    r = estimate(b, h, k, sm, base, worker)
    s = r["schedule"]
    qt = s["head_tile"]
    parts = s["splits"]
    services = r["service_us"].copy()
    if parts > 1:
        heads = b * ceil(h / qt) * qt
        # Shared BF16 partial output and float2 statistics in both KV precisions.
        mb = heads * (1032 * parts + 1024) / 1e6
        services["split_merge"] = sum(
            start + slope * mb for start, slope in compact["partial"].values()
        )
        if s["merge"] == "separate":
            services["split_merge"] += worker["launch_us"]
    core = worker["launch_us"] + sum(services.values())
    elapsed = core
    if boundary == "projected_decode":
        io = mla_fp8.boundaries(core, "bf16" if dtype == "bf16" else "fp8", b, h, prep)
        services.update(
            q_prepare=io["q_prepare"],
            kv_update=io["kv_update"],
            **mla_projected.projection_times(compact, b, h),
        )
        elapsed = worker["launch_us"] + sum(services.values())
    return dict(
        r,
        service_model="compact",
        boundary=boundary,
        core_us=core,
        latency_us=elapsed,
        service_us=services,
        dominant=max(services, key=services.get),
        compact_profile_id=compact["id"],
        validation_scope="experimental compact services, calibrated on isolated B200 probes",
    )
