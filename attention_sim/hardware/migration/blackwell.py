"""B200 to B300 specification scenario and archive timing boundary."""

import math
from attention_sim.paths.sm100 import fp8_kv
from attention_sim.microarch import grouped_merge
from attention_sim.microarch import page_pipeline
from attention_sim.microarch import paired_split
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.hardware.loader import load, digest
from attention_sim.hardware.loader import paired_profile, page_profile


def derived(profile, **changes):
    body = {k: v for k, v in profile.items() if k != "id"}
    body.update(changes)
    return dict(body, id=digest(body))


def packages(specs, capacity):
    base = load()
    waves = vllm_b200.runtime_profile()
    fp = fp8_kv.load()
    merge = grouped_merge.load()
    paired = paired_profile()
    pages = page_profile()
    a, b = specs
    if (
        a["compute"]["sm_count"] != b["compute"]["sm_count"]
        or any(
            a["compute"]["dense_flops_per_s"][d] != b["compute"]["dense_flops_per_s"][d]
            for d in ("bf16", "fp8")
        )
        or a["on_chip"]["l2_bytes"] != b["on_chip"]["l2_bytes"]
    ):
        raise ValueError(
            "this scenario assumes identical SM count, BF16/FP8 peaks and L2 capacity"
        )
    scale = b["hbm"]["nominal_bytes_per_s"] / a["hbm"]["nominal_bytes_per_s"]
    target = derived(
        base,
        device="b300",
        sm=b["compute"]["sm_count"],
        l2=b["on_chip"]["l2_bytes"],
        hbm={k: v * scale for k, v in base["hbm"].items()},
        global_bytes=capacity,
    )
    tw = derived(waves, base_id=target["id"], device="B300 spec transfer")
    return [
        (base, waves, fp, merge, paired, pages),
        (
            target,
            tw,
            derived(fp, bf16_profile_id=tw["id"]),
            derived(merge, bf16_profile_id=tw["id"]),
            derived(paired, waves_id=tw["id"]),
            derived(pages, waves_id=tw["id"]),
        ),
    ]


def predict(key, package):
    phase, b, h, g, q, p, window, dtype, backend = key
    base, waves, fp, merge, paired, pages = package
    sh = [b, h, g, q, p]
    if min(b, h, g, q) < 1 or h % g or p < 0:
        raise ValueError("invalid archive geometry")
    if backend != "vllm_flashinfer_trtllm" + ("decode" if q == 1 else "prefill"):
        return None, "route_mismatch"
    low = dtype == "fp8"
    size = b * math.ceil((p + q) / 64) * 64 * g * (256 if low else 512) + b * q * h * (
        640 if low else 512
    )
    if size > base["global_bytes"]:
        return None, "capacity"
    plan = (
        fp8_kv.estimate(sh, window, base, waves, fp)
        if low
        else vllm_b200.estimate(sh, window, base, waves)
    )
    try:
        plan = grouped_merge.apply(plan, sh, "fp8" if low else "bf16", waves, merge)
    except ValueError as exc:
        if str(exc) == "grouped merge outside calibrated domain":
            return None, "outside_merge_domain"
        raise
    if not low:
        plan = paired_split.estimate(plan, sh, window, base, waves, paired)
        if (b * g, plan["splits"]) in ((32, 2), (32, 4), (64, 2)) and q + p >= 8192:
            plan = page_pipeline.estimate(plan, sh, window, base, waves, pages)
    return plan["combined_us"] - plan["service_us"].get("quant_q", 0), "ok"
