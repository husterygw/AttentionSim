"""Physical lower bounds for worker routes without a matched target trace."""

from functools import lru_cache
from math import ceil

from attention_sim.hardware.loader import read_profile


@lru_cache(maxsize=1)
def target_specs():
    return read_profile("dsa_portable.json")["targets"]


def work(case, boundary):
    from attention_sim.paths.sm100.worker_attention_services import (
        causal_capped,
        sparse_visits,
    )

    b, q, p = (case[key] for key in ("b", "q", "p"))
    kind = case["kind"]
    if boundary not in ("core", "gated_core"):
        return None
    if kind == "dense":
        visits = b * q * (2 * p + q + 1) // 2
        bytes_per_element = 1 if case["cache"] == "fp8" else 2
        rows_bytes = 2 * 128 * case["kv_heads"] * bytes_per_element
        return (4 * 32 * 128 * visits, b * (p + q) * rows_bytes, bytes_per_element)
    if kind in ("gdn", "kda"):
        heads = 32 if kind == "gdn" else 96
        # One input FP32 state per head. Subsequent reads or writeback
        # can overlap and are not required for a compulsory-read bound.
        return (0, b * heads * 128**2 * 4, 0)
    if kind == "mla":
        visits = b * q * (2 * p + q + 1) // 2
        # The timed core reads expanded BF16 key/value tensors, including V.
        return (2 * 128 * (192 + 128) * visits, 0, 2)
    if kind == "gated":
        visits = b * (p + q)
        return (2 * case["heads"] * (576 + 512) * visits, visits * 1152, 2)
    if kind == "dsa":
        visits = b * causal_capped(q, p, 2048)
        # The worker input lacks physical indices. Repeated logical
        # visits cannot establish the number of distinct physical rows.
        width = 1 if case["cache"] == "fp8" else 2
        return (2 * case["heads"] * (576 + 512) * visits, 0, width)
    if kind in ("v4", "v41") and q > 1:
        window, compressed = sparse_visits(case)
        # Every token in the union of causal windows has a BF16 entry
        # in the gathered workspace. Compressed indices may repeat.
        window_rows = b * (q + min(p, 127))
        return (4 * 64 * 512 * (window + compressed), window_rows * 1024, 2)
    return None


def scenario(local, case, sku):
    specs = target_specs()
    if sku not in ("b300", "dv100p", "dv105"):
        return {"status": "unsupported", "reason": "unknown same-architecture target"}
    resource_work = work(case, local["boundary"])
    if resource_work is None:
        return {
            "status": "unsupported",
            "reason": "this worker boundary lacks a target resource model",
        }
    flops, input_bytes, element_bytes = resource_work
    target = specs[sku]
    resident_bytes = min(input_bytes, target["l2_bytes"])
    dram_bytes = input_bytes - resident_bytes
    # FP8-cache paths can issue BF16 or FP8 MMA. The higher planning
    # peak is used only as a conditional optimistic compute floor.
    peak = target["dense_bf16_flops_s"] * (2 if element_bytes == 1 else 1)
    floors = {
        "tensor": 1e6 * flops / peak,
        "dram_read": 1e6 * dram_bytes / target["dram_bytes_s"],
    }
    result = {
        key: value
        for key, value in local.items()
        if key not in ("latency_us", "service_us", "status")
    }
    result.update(
        status="scenario",
        target_spec=sku,
        source_latency_us=local["latency_us"],
        latency_lower_bound_us=max(floors.values()),
        resource_lower_bounds_us=floors,
        work={
            "logical_tensor_flops": flops,
            "accounted_unique_input_bytes": input_bytes,
            "optimistic_l2_resident_bytes": resident_bytes,
            "compulsory_dram_read_bytes": dram_bytes,
        },
        transfer={
            "assumptions": [
                "same kernel semantics and numerical path",
                "up to the full target L2 available at launch",
                "FP8 planning ceiling of 2x BF16"
                if element_bytes == 1
                else "target BF16 peak used where tensor work is known",
            ],
            "unmeasured": [
                "target dispatch and residency",
                "kernel-stage service and overlap",
            ],
            "bottleneck": "undetermined",
            "target_sm": target["sm"],
        },
    )
    if case["kind"] in ("gdn", "kda"):
        heads = 32 if case["kind"] == "gdn" else 96
        state_heads = case["b"] * heads
        result["work"]["state_heads"] = state_heads
        result["work"]["serial_tokens_per_request"] = case["q"]
        result["work"]["state_head_waves"] = ceil(state_heads / target["sm"])
        if case["q"] == 1:
            from attention_sim.paths.sm100 import worker_attention

            if case["kind"] == "gdn":
                startup, _ = read_profile("gdn_packed.json")["stages"]["core"]
            else:
                startup = worker_attention.profile()["services"]["kda-decode"][
                    "startup"
                ]
            source = specs["b200"]
            # The fitted service mixes instruction issue and state access.
            # Show separate invariant-per-SM and scalar-limited scenarios.
            wave_ratio = ceil(state_heads / target["sm"]) / ceil(
                state_heads / source["sm"]
            )
            relative_scalar = (target["scalar_flops_s"] / target["sm"]) / (
                source["scalar_flops_s"] / source["sm"]
            )
            parallel = (local["latency_us"] - startup) * wave_ratio
            scenarios = {
                "invariant_per_sm_service": startup + parallel,
                "scalar_limited_service": startup + parallel / relative_scalar,
            }
            floor = result["latency_lower_bound_us"]
            result["latency_scenario_us"] = [
                max(floor, min(scenarios.values())),
                max(floor, max(scenarios.values())),
            ]
            result["transfer"]["assumptions"].append(
                "same launch cost; state-head waves; invariant or scalar-limited per-SM service"
            )
    return result
