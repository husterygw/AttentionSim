"""Check the compact runtime against local B200 CUDA Graph measurements."""

import argparse
from collections import defaultdict
from statistics import median
import json

import numpy as np
from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.paths.dsa import decode_services, prefill_core, indexer
from attention_sim.runtime import predict
from harness.validation import (
    dsa_followup,
    dsa_indexer,
    dsa_module,
    dsa_prefill_core,
    dsa_prefill_indexer,
)
from harness.validation.dsa_sparse_core import RAW, verified, score, operands, problem
from harness.validation.m7 import REPORTS
from harness.validation.projection_release import dsa, additional_dsa
from harness.validation.runtime_parameters import audit

OUT = REPORTS / "audit/dsa_release.json"
EXTRA = RAW.parent / "resource/dsa_decode"


def metrics(errors, primitive=False):
    p50, p90 = map(float, np.percentile(errors, [50, 90]))
    passed = (p50 <= 10 and p90 <= 20) if primitive else (p50 < 15 and p90 < 30)
    return dict(n=len(errors), p50=p50, p90=p90, maximum=max(errors), passed=passed)


def branches():
    groups, stages = defaultdict(list), defaultdict(list)

    def record(k, estimate, actual, primitive=False):
        (stages if primitive else groups)[k].append(abs(estimate / actual - 1) * 100)

    for name in ("", "prefill_index_"):
        rows = verified(RAW / f"{name}holdout.json")["rows"]
        for row in rows:
            b, n = row["shape"]
            if not name:
                y = indexer.predict(dsa_indexer.spec(b, n))
                observed = {k: median(v) for k, v in row["samples_us"].items()}
                key = "decode"
                total = observed["indexer"]
                if y["route"]["topk"] != row["route"]:
                    raise ValueError("Top-K dispatch drift")
            else:
                mode = row["mode"]
                y = predict(dsa_prefill_indexer.problem(b, n, mode, row["budget"]))
                observed = {k: median(v) for k, v in row["stages_us"].items()}
                key = "prefill/" + mode
                total = median(row["samples_us"]) if row["samples_us"] else 0.0
                if (
                    y["route"] != row["route"]
                    or y["geometry"]["chunk_requests"] != row["executed_chunks"]
                ):
                    raise ValueError("indexer dispatch drift")
                if not total:
                    if y["latency_us"] != 0:
                        raise ValueError("unexpected indexer launch")
                    continue
            record(key + "/indexer", y["latency_us"], total)
            for k, v in y["service_us"].items():
                record(key + "/" + k, v, observed[k], True)
    for row in verified(RAW / "prefill_core_holdout.json")["rows"]:
        b, n = row["shape"]
        y = prefill_core.predict(dsa_prefill_core.problem(b, n))
        if y["route"] != row["route"]:
            raise ValueError("prefill route drift")
        record("prefill/" + row["route"], y["latency_us"], median(row["samples_us"]))
        if row["route"] == "sparse_mqa":
            trace = dsa_prefill_core.trace_services(b, n, row)
            record(
                "prefill/observed_locality",
                sum(trace.values()),
                median(row["samples_us"]),
            )
            record(
                "prefill/observed_attention",
                trace["attention"],
                median(row["stages_us"]["attention"]),
                True,
            )
            for k, v in y["service_us"].items():
                record("prefill/" + k, v, median(row["stages_us"][k]), True)
    mapping = verified(EXTRA / "mapping.json")
    if (mapping["device"], mapping["vllm"]) != ("NVIDIA B200", "0.32.0"):
        raise ValueError("unexpected mapping protocol")
    for r in mapping["rows"]:
        y = prefill_core.predict(dsa_prefill_core.problem(r["b"], r["n"]))
        record(
            "prefill/remap_repeat",
            y["service_us"]["mapping"],
            median(r["samples"]),
            True,
        )
    for row in verified(RAW / "module_holdout.json")["rows"]:
        spec = dsa_module.observed_request(row)
        y = predict(spec)
        if y["selection"] != "supplied":
            raise ValueError("missing physical layout")
        record("module/observed_ids", y["latency_us"], median(row["samples_us"]))
    for row in verified(RAW / "prefill_module_holdout.json")["rows"]:
        b, n = row["shape"]
        y = predict(
            dict(
                dsa_prefill_core.problem(b, n),
                graph_mode=row["mode"],
                boundary="module",
            )
        )
        if y["route"] != row["route"]:
            raise ValueError("module dispatch drift")
        record(
            "module/" + row["mode"] + "/" + y["route"]["main"],
            y["latency_us"],
            median(row["samples_us"]),
        )
    return dict(
        latency={k: metrics(v) for k, v in groups.items()},
        stages={k: metrics(v, True) for k, v in stages.items()},
    )


def sparse():
    result = {}
    profile = read_profile(decode_services.PROFILE)
    for name in ("sparse", "sparse_capacity", "fresh"):
        fresh = name == "fresh"
        lock = EXTRA / "forecast.json" if fresh else RAW / f"{name}_inputs.json"
        data = EXTRA / "measured.json" if fresh else RAW / f"{name}_holdout.json"
        actual = verified(data)
        if actual["device"] != "NVIDIA B200" or actual["vllm"] != "0.32.0":
            raise ValueError("wrong sparse worker")
        if fresh and verified(lock) != dsa_followup.freeze():
            raise ValueError(
                "new sparse prediction differs from the pre-measurement lock"
            )
        panel = score(lock, data)
        checks = {}
        for k, group in panel["groups"].items():
            for stage, r in group.items():
                checks[k + "/" + stage] = (
                    r["p50"] < 15 and r["p90"] < 30
                    if stage == "core"
                    else r["p50"] <= 10 and r["p90"] <= 20
                )
        for k, r in panel["direction"].items():
            if r["significant"]:
                checks["direction/" + k] = r["correct"] / r["significant"] >= 0.85
        probes = defaultdict(list)
        if not fresh:
            for r in verified(RAW / f"{name}_primitives.json")["rows"]:
                cost = decode_services.estimate(
                    r["b"], r["h"], r["k"], r["features"], profile
                )
                for field, s in r["samples_us"].items():
                    key = {
                        "mapping": "index_mapping",
                        "gather": "gather",
                        "fused": "fused_attention",
                    }[field]
                    probes[r["backend"] + "/" + key].append(
                        100 * abs(cost[key] / median(s) - 1)
                    )
        primitives = {k: metrics(v, True) for k, v in probes.items()}
        result[name] = dict(
            forecast_id=panel["forecast_id"],
            raw_id=panel["raw_id"],
            groups=panel["groups"],
            direction=panel["direction"],
            checks=checks,
            calibration_residuals=primitives,
            passed=all(checks.values())
            and all(v["passed"] for v in primitives.values()),
        )
    return result


def explicit_parameters():
    def stats(samples):
        def bounds(key):
            values = [r[key] for r in samples]
            return [min(values), median(values), max(values)]

        return dict(
            n=len(samples),
            service=bounds("service"),
            critical=bounds("critical"),
            read=bounds("read"),
            distinct_fields=len({k for r in samples for k in r["service_fields"]}),
        )

    groups = defaultdict(list)
    for row in verified(RAW / "module_holdout.json")["rows"]:
        groups["module"].append(audit(dsa_module.observed_request(row)))
    for lock in (
        RAW / "sparse_inputs.json",
        RAW / "sparse_capacity_inputs.json",
        EXTRA / "forecast.json",
    ):
        for row in verified(lock)["rows"]:
            _, h, n = row["shape"]
            groups[decode_services.backend(h)].append(
                audit(problem(h, n, *operands(row)))
            )
    return {k: stats(rows) for k, rows in groups.items()}


def inventory():
    def count(obj):
        if isinstance(obj, list):
            return sum(map(count, obj))
        if isinstance(obj, dict):
            return sum(map(count, obj.values()))
        return int(type(obj) in (int, float) and obj != 0)

    return {
        key: count(read_profile("dsa_" + key + ".json"))
        for key in (
            "decode_services",
            "scan",
            "index_stages",
            "prefill_stages",
            "masked",
        )
    }


def scenarios():
    specs = target_specs()
    src = specs["b200"]
    core = read_profile("dsa_prefill_stages.json")
    dec = read_profile(decode_services.PROFILE)

    def run(target):
        values = {}
        for h in (8, 16, 32, 64, 128):
            costs = decode_services.estimate(
                96,
                h,
                2048,
                [8.0, 0.0, 0, 0],
                dec,
                "device",
                specs={"b200": src, "device": target},
            )
            values[str(h)] = costs["index_mapping"] + costs["fused_attention"]
        values["prefill"] = sum(
            prefill_core.sparse_stages(2, 3072, None, 6144, core, src, target).values()
        )
        return values

    base = run(src)
    reference = {}
    for h in (8, 16, 32, 64, 128):
        values, _ = decode_services.services(96, h, 2048, [8.0, 0.0, 0, 0])
        reference[str(h)] = values["index_mapping"] + values["fused_attention"]
    reference["prefill"] = prefill_core.predict(dsa_prefill_core.problem(2, 3072))[
        "latency_us"
    ]
    if base != reference:
        raise ValueError("identity mismatch")
    changes = {}
    for key in (
        "sm",
        "dense_bf16_flops_s",
        "scalar_flops_s",
        "dram_bytes_s",
        "l2_bytes",
        "l2_rate_multiplier",
    ):
        target = dict(src)
        target[key] = 2 * src.get(key, 1)
        if key == "sm":
            # Keep rates per SM fixed as we add another set of SMs.
            target["dense_bf16_flops_s"] *= 2
            target["scalar_flops_s"] *= 2
        values = run(target)
        if any(v > base[k] + 1e-8 for k, v in values.items()):
            raise ValueError("inverted sensitivity: " + key)
        changes[key] = {k: v - base[k] for k, v in values.items()}
    slow = run(dict(src, dram_bytes_s=src["dram_bytes_s"] / 32))
    if any(slow[k] <= base[k] for k in base):
        raise ValueError("missing HBM bound")
    return dict(
        times_us={sku: run(spec) for sku, spec in specs.items()},
        doubled_delta_us=changes,
        slow_hbm_delta_us={k: v - base[k] for k, v in slow.items()},
    )


def standalone():
    """Cross-check the independent event solver, outside the module switch."""
    groups = defaultdict(list)
    for row in verified(RAW / "prefill_core_holdout.json")["rows"]:
        if row["route"] != "sparse_mqa":
            continue
        y = predict(dsa_prefill_core.problem(*row["shape"]))
        groups["core"].append(
            100 * abs(y["latency_us"] / median(row["samples_us"]) - 1)
        )
        for k in ("mapping", "attention"):
            groups[k].append(
                100 * abs(y["service_us"][k] / median(row["stages_us"][k]) - 1)
            )
    return {k: metrics(v, k != "core") for k, v in groups.items()}


def report():
    result = branches()
    result["sparse"] = sparse()
    result["scenarios"] = scenarios()
    result["explicit_parameters"] = explicit_parameters()
    result["inventory"] = inventory()
    result["shape_only"] = {
        **dsa(),
        **{"additional/" + k: v for k, v in additional_dsa().items()},
    }
    result["passed"] = all(
        row["passed"]
        for section in ("latency", "stages", "sparse", "shape_only")
        for row in result[section].values()
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument(
        "--standalone",
        action="store_true",
        help="print the separate event solver diagnostics",
    )
    args = cli.parse_args()
    if args.standalone:
        print(json.dumps(standalone(), indent=2))
        raise SystemExit(0)
    data = report()
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.check:
        if OUT.read_text() != text:
            raise ValueError("stale DSA results")
    else:
        OUT.write_text(text)
    if not data["passed"]:
        raise ValueError("DSA branch failed")
