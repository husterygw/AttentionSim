"""Calibrate native stages independently and score the locked B200 worker panel."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.sm100.worker_attention_services import (
    V4_FLOPS_PER_VISIT,
    V4_PACKED_BYTES_PER_ROW,
    demands,
    linear,
    mqa_demands,
    mqa_launch,
    prediction,
    sparse_prefill_work,
)
from harness.calibration.mla_worker_module import fit
from harness.collect.worker_attention_followup import (
    DSA_INDEX,
    DSA_MAIN,
    FLASH_KDA,
    GATED_CORE,
    MEGA_MAIN,
    MLA_CORE,
    V4_MAIN,
)
from harness.native import sha
from harness.scoring import summary
from harness.suites.worker_attention_followup import panels
from harness.validation.worker_attention import direction


ROOT = Path(__file__).resolve().parents[2]
PATTERNS = {
    "dsa": DSA_MAIN,
    "gated": GATED_CORE,
    "kda": FLASH_KDA,
    "v41": MEGA_MAIN,
    "v4": V4_MAIN,
}
V4_REDUNDANT = ("v4-swa-prefill", "v4-c4-prefill")
V41_PREFILL = ("v41-swa-prefill", "v41-c1-prefill", "v41-c2-prefill")


def read(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def coefficients(data):
    keys = sorted(data[0][0])
    if len(data) < 3 * len(keys):
        raise ValueError("too few independent primitive measurements")
    weights = fit([([values[k] for k in keys], t) for values, t in data])
    return {k: w for k, w in zip(keys, weights, strict=True) if w > 0}


def mqa_calibration(records, policy):
    groups = defaultdict(list)
    signatures = defaultdict(set)
    for row in records:
        if row.get("error") or row.get("cache_state") != policy:
            continue
        c = row["case"]
        dispatch, slots = mqa_launch(c["b"])
        actual = row["stages"][0]
        grid = actual["launch"].get("grid")
        if grid != [slots, 1, c["b"]] or ("Cga" in actual["kernel"]) != (
            dispatch == "cga"
        ):
            raise ValueError(f"unexpected MQA grid {grid} for {c}")
        key = f"{c['cohort']}/{dispatch}"
        signatures[c["cohort"]].add(tuple(s["kernel"] for s in row["stages"]))
        groups[key].append(row)
    tables = {}
    for key, rows in sorted(groups.items()):

        def build(ramp):
            entries = [(mqa_demands(r["case"], ramp), r["latency_us"]) for r in rows]
            weights = coefficients(entries)
            loss = sum((linear(weights, f) / y - 1) ** 2 for f, y in entries)
            return loss, {"ramp": ramp, "weights": weights}

        ramps = (2, 4, 8, 16) if key.endswith("/cga") else (0,)
        _, tables[key] = min((build(ramp) for ramp in ramps), key=lambda x: x[0])
    return tables, signatures


def native_stages(record):
    kind = record["case"]["kind"]
    events = record["stages"]
    if kind == "mla":
        series = [s for s in events if MLA_CORE.search(s["kernel"])]
        if len(series) < 3 or "merge_attn_states" not in series[-1]["kernel"]:
            return {}
        return {
            "current": series[:1],
            "history": [s for s in series[1:-1] if "FlashAttention" in s["kernel"]],
            "merge": [s for s in series if "FlashAttention" not in s["kernel"]],
            "core": series,
        }
    if kind not in PATTERNS:
        return {}
    parts = {"core": [s for s in events if PATTERNS[kind].search(s["kernel"])]}
    if kind == "dsa":
        index = [s for s in events if DSA_INDEX.search(s["kernel"])]
        if index:
            parts["indexer"] = index
    return parts


def standard_calibration(records):
    observations = defaultdict(lambda: defaultdict(list))
    signatures = defaultdict(lambda: defaultdict(set))
    for row in records:
        if row.get("error"):
            continue
        case = row["case"]
        if row.get("vllm") != "0.32.0":
            raise ValueError("unexpected primitive vLLM version")
        name = case["cohort"]
        for stage, stages in native_stages(row).items():
            if not stages:
                continue
            if stage == "core" and case["kind"] == "mla":
                pattern = MLA_CORE
            elif stage in ("core", "indexer"):
                pattern = DSA_INDEX if stage == "indexer" else PATTERNS[case["kind"]]
            else:
                pattern = None
            if pattern:
                signatures[name][stage].add(
                    tuple(pattern.search(s["kernel"])[0] for s in stages)
                )
            if case["kind"] == "mla" and stage == "core":
                continue
            observations[name][stage].append(
                (demands(case, stage), sum(s["us"] for s in stages))
            )
    services = {}
    for name, stages in sorted(observations.items()):
        services[name] = {}
        for stage, points in sorted(stages.items()):
            if len(points) >= 3 * len(points[0][0]):
                services[name][stage] = coefficients(points)
    return services, signatures


def sparse_prefill_candidates(services, records):
    candidates = {}
    for group in V4_REDUNDANT:
        values = services[group]["core"]
        candidates[group] = {
            "launch": values["launch"],
            "row_waves": values["row_waves"],
            "kv_visits_k": (
                values.get("pair_gflop", 0) * V4_FLOPS_PER_VISIT / 1e6
                + values.get("kv_mb", 0) * V4_PACKED_BYTES_PER_ROW / 1000
            ),
        }
    observations = defaultdict(list)
    for row in records:
        case = row["case"]
        if row.get("error") or case["cohort"] not in V41_PREFILL:
            continue
        stages = native_stages(row)["core"]
        if len(stages) == 1:
            observations[case["cohort"]].append(
                (sparse_prefill_work(case), stages[0]["us"])
            )
    for group, points in observations.items():
        candidates[group] = coefficients(points)
    return candidates


def measurements(row, boundary, signatures, *, alternate=False):
    case = row["case"]
    if row.get("error"):
        raise ValueError(row["error"])
    if row.get("vllm") != "0.32.0" or row.get("capture_max_length") != 8192:
        raise ValueError("unexpected vLLM version or graph capture range")
    page = {
        "dense": 16,
        "mla": 32,
        "gated": 5760,
        "dsa": 64,
        "kda": 8192,
        "v41": 128,
        "v4": 4,
    }.get(case["kind"])
    if case["kind"] == "kda" and case["phase"] == "chunk":
        page = 16
    if case["kind"] == "v4" and not case["ratio"]:
        page = 64
    if row.get("page_size") != page:
        raise ValueError(
            f"unexpected worker KV block size {row.get('page_size')}, expected {page}"
        )
    if row.get("audit_fast_start", False) != alternate or len(row["samples"]) != 3:
        raise ValueError("unexpected startup and repeat configuration")
    if case["phase"] == "decode" and row["graph_mode"] != "FULL_AND_PIECEWISE":
        raise ValueError("decode graph mode changed")
    n, times = 0, []
    for ranks in row["samples"]:
        (rank,) = ranks
        if case["cohort"].startswith("mqa-"):
            result = rank["core"]
            signature = tuple(s["kernel"] for s in result["timeline"])
            times.append(result["busy_us"])
            n += signature in signatures
            continue
        if case["kind"] == "kda" and case["phase"] == "chunk" and boundary == "core":
            tail = (case["q"] - 1) % 16 + 1
            expected = [q * case["b"] for q in (case["q"] - tail, tail) if q]
            if expected != [step[1] for step in rank["schedule"]]:
                raise ValueError(f"alignment changed: {rank['schedule']}")
            stages = rank["steps"]
        else:
            if boundary not in rank:
                raise ValueError("native boundary is absent from worker step")
            stages = [rank[boundary]]
        key = "span_us" if case["kind"] == "gated" and boundary == "module" else "us"
        times.append(sum(stage[key] for stage in stages))
        native = [rank["core"]] if boundary == "module" else stages
        n += all(tuple(item["route"]) in signatures for item in native)
    return times, n


def evaluate(planned, raw, frozen, mqa_signatures, signatures, *, alternate=False):
    by_id = {r["case"]["id"]: r for r in raw}
    groups = defaultdict(list)
    for case in planned:
        groups[case["cohort"]].append(case)
    output = {}
    for group, cases in sorted(groups.items()):
        boundaries = ["core"]
        if cases[0]["kind"] == "dsa":
            boundaries += ["indexer"]
        if cases[0]["kind"] in ("mla", "gated"):
            boundaries += ["module"]
        for boundary in boundaries:
            pairs, errors, actual, matched = [], {}, 0, 0
            name = f"{group}/{boundary}"
            routes = (
                mqa_signatures.get(group, set())
                if group.startswith("mqa-")
                else (
                    signatures.get(group, {}).get(
                        "core" if boundary == "module" else boundary, set()
                    )
                )
            )
            for case in cases:
                key = case["id"]
                try:
                    row = by_id[key]
                    if row["case"] != case:
                        raise ValueError("worker input differs from frozen case")
                    times, hits = measurements(
                        row, boundary, routes, alternate=alternate
                    )
                    actual += 1
                    stages = prediction(case, boundary, frozen)
                    matched += hits
                    pairs.append(
                        dict(
                            case=case,
                            predicted_us=sum(stages.values()),
                            actual_us=median(times),
                            samples_us=times,
                        )
                    )
                except (KeyError, ValueError) as error:
                    reason = (
                        "worker run unavailable"
                        if key not in by_id
                        else "independent stage calibration unavailable"
                        if isinstance(error, KeyError)
                        else str(error)
                    )
                    errors[key] = reason
            metrics = summary(pairs)
            pairs_direction = direction(pairs)
            resolved = pairs_direction["resolved"]
            passed = (
                len(pairs) == len(cases)
                and matched == 3 * len(cases)
                and metrics["p50"] < 15
                and metrics["p90"] < 30
                and resolved > 0
                and pairs_direction["correct"] / resolved >= 0.85
            )
            output[name] = {
                **metrics,
                "planned": len(cases),
                "measured": actual,
                "kernel_route_matches": matched,
                "directions": pairs_direction,
                "passed": passed and not alternate,
                "rejected": errors,
            }
            if passed and not alternate:
                frozen["verified"][name] = {
                    key: [min(c[key] for c in cases), max(c[key] for c in cases)]
                    for key in ("b", "q", "p")
                }
    return output


def archive_diagnostics(raw):
    result = defaultdict(Counter)
    for row in raw:
        case = row["case"]
        if case["kind"] not in {"dcp", "pcp", "v4"} and not case.get("draft_tokens"):
            continue
        key = case["cohort"]
        if row.get("error"):
            result[key]["rejected"] += 1
        elif case.get("draft_tokens"):
            result[key]["matched"] += 1
            result[key]["speculative_steps"] += sum(
                len(r[0]["spec_steps"]) for r in row["samples"]
            )
        else:
            result[key]["matched"] += 1
    return {k: dict(v) for k, v in sorted(result.items())}


def auxiliary_scores(raw, auxiliary):
    collective = defaultdict(lambda: defaultdict(list))
    for row in auxiliary.get("collectives", []):
        key = (row["operation"], row["dtype"])
        collective[key][str(row["bytes_per_rank"])].append(row["timing"]["us"])
    tables = {
        k: {n: max(values) for n, values in pts.items()}
        for k, pts in collective.items()
    }
    pairs, missing, intervals = defaultdict(list), Counter(), defaultdict(list)
    transitions = defaultdict(lambda: defaultdict(list))
    for record in auxiliary.get("state", []):
        heads = 32 if record["family"] == "gdn" else 96
        work = (
            record["batch"]
            * heads
            * 128**2
            * 4
            * (record["draft_query_tokens"] + 1)
            / 1e6
        )
        transitions[record["family"]][record["accepted_prefix"]].append(
            ({"launch": 1.0, "state_mb": work}, record["stage"]["us"])
        )
    state_services = {
        f: {a: coefficients(v) for a, v in by_accept.items()}
        for f, by_accept in transitions.items()
    }
    for row in raw:
        case = row["case"]
        group = case["cohort"]
        if row.get("error"):
            continue
        b, q, kind = (case[k] for k in ("b", "q", "kind"))
        if kind in {"dcp", "pcp"}:
            if kind == "dcp":
                expected = [
                    ("gather", "torch.bfloat16", b * 16 * 128 * 2),
                    ("gather", "torch.float32", b * 32 * 4),
                    ("scatter", "torch.bfloat16", b * 16 * 128 * 2),
                ]
            else:
                local = b * ceil(q / 2)
                expected = [
                    ("gather", "torch.bfloat16", local * 512 * 2),
                    ("gather", "torch.bfloat16", local * 64 * 2),
                ]
            try:
                components = []
                for op, dtype, payload in expected:
                    table = tables[op, dtype]
                    if not min(map(int, table)) <= payload <= max(map(int, table)):
                        raise ValueError("payload outside the independent NCCL panel")
                    components.append(curve(table, payload))
            except (KeyError, ValueError):
                missing[group] += 1
                continue
            measured = [
                max(rank["collective"]["us"] for rank in ranks)
                for ranks in row["samples"]
            ]
            critical = [
                max(rank["rank_interval"]["span_us"] for rank in ranks)
                for ranks in row["samples"]
            ]
            pairs[group].append(
                dict(
                    case=case,
                    actual_us=median(measured),
                    predicted_us=sum(components),
                    distributed_critical_us=median(critical),
                )
            )
        elif case.get("draft_tokens") and kind in state_services:
            q = case["draft_tokens"] + 1
            heads = 32 if kind == "gdn" else 96
            work = {"launch": 1.0, "state_mb": b * heads * 128**2 * 4 * (q + 1) / 1e6}
            options = [
                linear(weights, work) for weights in state_services[kind].values()
            ]
            actual = median(
                step["us"]
                for ranks in row["samples"]
                for step in ranks[0]["spec_steps"]
            )
            intervals[group].append(
                dict(
                    case=case,
                    measured_us=actual,
                    interval_us=[min(options), max(options)],
                )
            )
    communication = {
        k: {
            **summary(rows),
            "outside_probe_range": missing[k],
            "median_distributed_critical_us": median(
                x["distributed_critical_us"] for x in rows
            ),
        }
        for k, rows in sorted(pairs.items())
    }
    speculative = {
        k: {
            **summary(
                [
                    dict(
                        predicted_us=median(x["interval_us"]),
                        actual_us=x["measured_us"],
                    )
                    for x in rows
                ]
            ),
            "inside_accepted_prefix_interval": sum(
                x["interval_us"][0] <= x["measured_us"] <= x["interval_us"][1]
                for x in rows
            ),
            "cases": rows,
        }
        for k, rows in sorted(intervals.items())
    }
    return {
        "collective_only": communication,
        "speculative_core_only": speculative,
        "v4_probe_attempts": auxiliary.get("v4_probes", []),
        "native_failures": auxiliary.get("native_failures", {}),
    }


def build_and_score(primitive, holdout, alternate, auxiliary=None, resources=None):
    source, raw, alternate_raw = read(primitive), read(holdout), read(alternate)
    planned = panels()
    pinned = planned["mqa_holdout"] + [
        c
        for c in planned["worker"]
        if c["kind"] in {"mla", "gated", "dsa", "v4", "v41", "kda"}
        and not c.get("draft_tokens")
    ]
    keys = {c["id"] for c in pinned}
    if any(r["case"]["id"] in keys for r in source):
        raise ValueError("independent primitive intersects frozen worker case")
    mqa_rows = [x for x in source if x["case"]["cohort"].startswith("mqa-")]
    primitives = [x for x in source if not x["case"]["cohort"].startswith("mqa-")]
    mqa, mqa_signatures = mqa_calibration(mqa_rows, "after_kv_write")
    services, signatures = standard_calibration(primitives)
    frozen = {
        "schema": 1,
        "device": "b200",
        "vllm": "0.32.0",
        "source_sha256": sha(primitive),
        "mqa": mqa,
        "services": services,
        "verified": {},
    }
    prefill_candidates = sparse_prefill_candidates(services, primitives)
    candidate_profile = {
        **frozen,
        "services": {
            **services,
            **{group: {"core": weights} for group, weights in prefill_candidates.items()},
        },
        "verified": {},
    }
    physical_scores = evaluate(
        [case for case in pinned if case["cohort"] in prefill_candidates],
        raw,
        candidate_profile,
        mqa_signatures,
        signatures,
    )
    for group, weights in prefill_candidates.items():
        if physical_scores[f"{group}/core"]["passed"]:
            services[group]["core"] = weights
    cohorts = evaluate(pinned, raw, frozen, mqa_signatures, signatures)
    alternate_scores = evaluate(
        [c for c in pinned if c["kind"] in ("v4", "v41")],
        alternate_raw,
        frozen,
        mqa_signatures,
        signatures,
        alternate=True,
    )
    sensitivity = {}
    for state in ("cold", "resident"):
        trial, routes = mqa_calibration(mqa_rows, state)
        sensitivity[state] = evaluate(
            planned["mqa_holdout"],
            raw,
            {**frozen, "mqa": trial, "verified": {}},
            routes,
            {},
        )
    allowed = {k.rsplit("/", 1)[0] for k in frozen["verified"]}
    frozen["mqa"] = {
        k: v for k, v in frozen["mqa"].items() if k.split("/")[0] in allowed
    }
    frozen["services"] = {
        group: {
            stage: fit_values
            for stage, fit_values in by_stage.items()
            if stage != "indexer" or f"{group}/indexer" in frozen["verified"]
        }
        for group, by_stage in frozen["services"].items()
        if group in allowed
    }
    extended = None
    if resources is not None:
        from harness.validation.worker_resources import v41_extended_scores

        extended = v41_extended_scores(read(resources), frozen)
        frozen["service_aliases"] = {}
        for group, limits in extended["verified_chunk_envelopes"].items():
            reference = group.replace("-chunk", "-prefill")
            if f"{reference}/core" not in frozen["verified"]:
                continue
            frozen["service_aliases"][group] = reference
            frozen["verified"][f"{group}/core"] = limits
        frozen["resource_sha256"] = sha(resources)
    frozen["id"] = digest(frozen)
    report = dict(
        profile_id=frozen["id"],
        panel_id=digest(planned),
        worker_sha256=sha(holdout),
        cohorts=cohorts,
        sparse_prefill_candidates=physical_scores,
        alternate_startup=alternate_scores,
        mqa_residency_comparison=sensitivity,
        route_diagnostics=archive_diagnostics(raw),
    )
    if extended is not None:
        report["v41_extended"] = extended
    if auxiliary is not None:
        report["isolated_diagnostics"] = auxiliary_scores(raw, read(auxiliary))
        report["auxiliary_sha256"] = sha(auxiliary)
    return frozen, report


def released():
    raw = ROOT / "data/raw/b200/worker_attention"
    return build_and_score(
        raw / "followup_primitives.json.gz",
        raw / "followup_worker.json.gz",
        raw / "followup_alternate.json.gz",
        raw / "followup_auxiliary.json.gz",
        raw / "resources.json.gz",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("primitive", "worker", "alternate", "profile", "report"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--auxiliary", type=Path)
    parser.add_argument("--resources", type=Path)
    args = parser.parse_args()
    profile, report = build_and_score(
        args.primitive, args.worker, args.alternate, args.auxiliary, args.resources
    )
    for path, data in ((args.profile, profile), (args.report, report)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
