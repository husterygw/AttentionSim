"""Calibrate worker decode phases from named kernels, independent of layer timings."""

from collections import defaultdict
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import worker_services as model
from harness.calibration.mla_worker_module import fit
from harness.validation.mla_eval import verified


def build(path):
    source = verified(path)
    if source["vllm"] != "0.32.0" or source["device"] != "NVIDIA B200":
        raise ValueError("expected local B200 worker primitives")
    main = defaultdict(lambda: defaultdict(list))
    reductions = []
    hot = {(r["cache"], r["b"], r["length"]): r for r in source["warm_core"]}
    for row in source["conditioned_core"]:
        b, k, cache = (row[key] for key in ("b", "length", "cache"))
        dry = hot[cache, b, k]
        if (
            row["page_size"] != 32
            or row["capture_max_length"] != 8192
            or dry["main"]["kernel"] != row["main"]["kernel"]
        ):
            raise ValueError("conditioned MLA kernel differs from the prepared route")
        split = model.has_external_reduction(b)
        if len(row["reductions"]) != int(split) or len(dry["reductions"]) != int(split):
            raise ValueError(
                "observed reduction does not match the H128 Q64 dispatch rule"
            )
        main[cache]["external" if split else "internal"].append(
            (model.main_features(b, k, cache), row["main"]["us"])
        )
        if split:
            reductions.append(
                (model.reduction_features(b, k), row["reductions"][0]["us"])
            )
    pairs = defaultdict(lambda: defaultdict(list))
    for r in source["projection"]:
        g, b = r["gemm"], r["b"]
        isolated_quant = r["quant"][0]
        hot_gemm = r["gemm_hot"][0]
        siblings = r["projection_siblings"]
        if (
            len(siblings) != 2
            or siblings[0]["kernel"] != isolated_quant["kernel"]
            or siblings[1]["kernel"] != hot_gemm["kernel"]
        ):
            raise ValueError("output stages differ under cache conditioning")
        stages = pairs[g]
        stages["quant"].append((model.quant_features(b, g), siblings[0]["us"]))
        stages["gemm"].append((model.output_features(b), siblings[1]["us"]))
        stages["cold"].append(max(0, r["gemm_displaced"][0]["us"] - siblings[1]["us"]))
    output = {}
    for g, s in sorted(pairs.items()):
        packed = 1 + 1 / 128**2 if g == "fp8_block" else 0.5 + 1 / 16
        # Output plus A/Q weights and the BF16 absorbed K/V weights.
        footprint = round(
            packed * (7168 * 16384 + 7168 * 2112 + 1536 * 24576)
            + 2 * model.HEADS * 2 * 128 * 512
        )
        output[g] = {
            "quant": fit(s["quant"]),
            "gemm": fit(s["gemm"]),
            "extra_cold_us": median(s["cold"]),
            "working_set_bytes": footprint,
        }
    profile = {
        "runtime": "vllm 0.32.0",
        "device": "b200",
        "source_id": source["id"],
        "core": {
            cache: {name: fit(group) for name, group in sorted(items.items())}
            for cache, items in sorted(main.items())
        },
        "reduction": fit(reductions),
        "output": output,
    }
    return dict(profile, id=digest(profile))
