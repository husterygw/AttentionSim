"""Replay resource interventions and frozen worker confirmations."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.collectives import rendezvous
from attention_sim.paths.sm100 import worker_attention_services as services
from attention_sim.schedules.mla_chunk import history_chunks
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.worker_attention import direction
from harness.validation.worker_attention_followup import (
    DSA_INDEX,
    MEGA_MAIN,
    V41_PREFILL,
    V4_REDUNDANT,
    coefficients,
    measurements,
    mqa_calibration,
    read,
)


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/worker_attention"


def sparse_scores(evidence):
    locked = evidence["locked_sparse_us"]
    rows, rejected, gathers = defaultdict(list), defaultdict(dict), defaultdict(list)
    for record in evidence["sparse_worker"]:
        case = record["case"]
        group, key = case["cohort"], case["id"]
        if record.get("error"):
            rejected[group][key] = record["error"]
            continue
        samples = record["samples"]
        expected = (
            "fused_norm_rope_attn_rope_cast_fwd"
            if group in V41_PREFILL
            else "sparse_attn_fwd_kernel"
        )
        if (
            record.get("vllm") != "0.32.0"
            or record.get("audit_fast_start")
            or record.get("capture_max_length") != 8192
            or len(samples) != 3
            or any(
                len(pair) != 1 or pair[0]["core"]["route"] != [expected]
                for pair in samples
            )
        ):
            rejected[group][key] = "worker runtime or core signature differs from lock"
            continue
        durations = [pair[0]["core"]["us"] for pair in samples]
        rows[group].append(
            {
                "case": case,
                "predicted_us": locked[key],
                "actual_us": median(durations),
                "samples_us": durations,
            }
        )
        stages = [pair[0].get("kv_prepare") for pair in samples]
        if all(stages):
            gathers[group].append(median(stage["us"] for stage in stages))
    result = {}
    for group in V4_REDUNDANT + V41_PREFILL:
        values = rows[group]
        motion = direction(values)
        stats = summary(values)
        result[group] = {
            **stats,
            "planned": 24,
            "directions": motion,
            "passed": len(values) == 24
            and stats["p50"] < 15
            and stats["p90"] < 30
            and motion["resolved"] > 0
            and motion["correct"] / motion["resolved"] >= 0.85,
            "rejected": rejected[group],
            "worker_gather_matches": len(gathers[group]),
            "worker_gather_median_us": median(gathers[group])
            if gathers[group]
            else None,
        }
    return result


def gather_scores(rows):
    formats = defaultdict(list)
    for record in rows:
        for stage in record.get("stages", []):
            formats[stage["format"]].append(stage)
    return {
        dtype: {
            "shapes": len(stages),
            "packed_bytes": [
                min(s["packed_input_bytes"] for s in stages),
                max(s["packed_input_bytes"] for s in stages),
            ],
            "workspace_bytes": [
                min(s["workspace_output_bytes"] for s in stages),
                max(s["workspace_output_bytes"] for s in stages),
            ],
            "median_us": median(sum(t["us"] for t in s["stages"]) for s in stages),
            "kernels": sorted({t["kernel"] for s in stages for t in s["stages"]}),
        }
        for dtype, stages in sorted(formats.items())
    }


def v41_decode_candidates(records):
    groups = defaultdict(list)
    for row in records:
        case = row["case"]
        if case["kind"] != "v41" or case["phase"] != "decode" or row.get("error"):
            continue
        core = [k for k in row["stages"] if MEGA_MAIN.search(k["kernel"])]
        if len(core) == 1:
            volume = services.demands(case, "core")["kv_mb"]
            groups[case["cohort"]].append(
                ({"launch": 1.0, "packed_mb": volume}, core[0]["us"])
            )
    return {group: coefficients(entries) for group, entries in groups.items()}


def v41_extended_scores(evidence, frozen=None):
    if frozen is None:
        frozen = read_profile("worker_attention_services.json")
    models = {
        "cold": v41_decode_candidates(read(RAW / "followup_primitives.json.gz")),
        "resident": v41_decode_candidates(evidence["v41_resident"]),
    }
    scores, rejected, corrected = defaultdict(list), defaultdict(dict), defaultdict(int)
    for row in evidence["v41_extended"]:
        case = row["case"]
        group, key = case["cohort"], case["id"]
        if row.get("error"):
            rejected[group][key] = row["error"]
            continue
        samples = [rank[0] for rank in row["samples"]]
        if (
            row["vllm"] != "0.32.0"
            or row["page_size"] != 128
            or row["audit_fast_start"]
            or len(samples) != 3
            or not all(
                s["core"]["route"]
                in (
                    ["fused_norm_rope_attn_rope_cast_fwd"],
                    ["fused_norm_rope_attn_rope_cast_decode"],
                )
                for s in samples
            )
        ):
            rejected[group][key] = "unexpected V4.1 worker runtime or kernel"
            continue
        observed = [s["core"]["us"] for s in samples]
        geometry = [
            s.get("effective_geometry", {"p": case["p"], "q": case["q"]})
            for s in samples
        ]
        if any(g != geometry[0] for g in geometry):
            rejected[group][key] = "worker geometry changed between repeats"
            continue
        actual_case = {**case, **geometry[0]}
        corrected[group] += actual_case != case
        if case["phase"] == "chunk":
            reference = group.replace("-chunk", "-prefill")
            weights = frozen["services"][reference]["core"]
            demands = services.sparse_prefill_work(actual_case)
            estimates = {"prefill_bf16_workspace": services.linear(weights, demands)}
        else:
            mb = services.demands(actual_case, "core")["kv_mb"]
            estimates = {
                policy: services.linear(
                    weights[group], {"launch": 1.0, "packed_mb": mb}
                )
                for policy, weights in models.items()
                if group in weights
            }
        for name, estimate in estimates.items():
            scores[group, name].append(
                {
                    "case": actual_case,
                    "predicted_us": estimate,
                    "actual_us": median(observed),
                    "samples_us": observed,
                }
            )
    chunks = {}
    for (group, name), rows in sorted(scores.items()):
        if name != "prefill_bf16_workspace":
            continue
        stats, drift = summary(rows), direction(rows)
        if (
            len(rows) == 24 and stats["p50"] < 15 and stats["p90"] < 30
            and drift["resolved"] > 0 and drift["correct"] / drift["resolved"] >= .85
        ):
            chunks[group] = {
                key: [min(row["case"][key] for row in rows), max(row["case"][key] for row in rows)]
                for key in ("b", "q", "p")
            }
    return {
        "scores": {
            f"{group}/{name}": {**summary(rows), "directions": direction(rows)}
            for (group, name), rows in sorted(scores.items())
        },
        "corrected_worker_shapes": dict(corrected),
        "rejected": dict(rejected),
        "verified_chunk_envelopes": chunks,
    }


def recurrence_scores(raw):
    lock = ROOT / "reports/b200/delta/cache_frozen.json"
    if raw["lock_sha256"] != sha(lock):
        raise ValueError("recurrence intervention lock mismatch")
    values, detected = defaultdict(list), defaultdict(list)
    for case, row in zip(
        json.loads(lock.read_text())["cases"], raw["rows"], strict=True
    ):
        if any(case[key] != row[key] for key in ("family", "b", "q", "heads")):
            raise ValueError("recurrence intervention geometry mismatch")
        family = row["family"]
        samples = row["samples_us"]
        paired = [
            r - h for h, r in zip(samples["hot"], samples["rotating"], strict=True)
        ]
        observed = median(paired)
        mad = median(abs(x - observed) for x in paired)
        expected = case["prediction"]["service_us"]["exposed_refill"]
        if abs(observed) > max(0.25, 3 * mad):
            detected[family].append(expected * observed > 0)
        values[family].append(
            {
                "predicted_us": case["prediction"]["latency_us"],
                "actual_us": median(samples["rotating"]),
            }
        )
    return {
        name: {**summary(rows), "direction": [sum(detected[name]), len(detected[name])]}
        for name, rows in sorted(values.items())
    }


def dsa_reuse_scores(raw):
    lock = ROOT / "reports/b200/dsa/reuse_frozen.json"
    if raw["lock_sha256"] != sha(lock):
        raise ValueError("DSA physical intervention lock mismatch")
    pairs, errors, differences = defaultdict(dict), defaultdict(list), []
    for case, row in zip(
        json.loads(lock.read_text())["cases"], raw["rows"], strict=True
    ):
        names = ("rows", "k", "shuffled", "private")
        if any(case[k] != row[k] for k in names):
            raise ValueError("DSA intervention geometry mismatch")
        result = case["prediction"]
        elapsed = median(row["samples_us"])
        ref = result["service_us"]["shared_attention"]
        label = "private" if row["private"] else "shared"
        for name, prediction in (
            ("physical", result["latency_us"]),
            ("without_refill", ref),
        ):
            errors[f"{label}/{name}"].append(
                {"predicted_us": prediction, "actual_us": elapsed}
            )
        key = tuple(row[k] for k in names[:-1])
        pairs[key][row["private"]] = (elapsed, result["latency_us"], row["samples_us"])
    for shared, private in ((value[False], value[True]) for value in pairs.values()):
        observed, predicted = private[0] - shared[0], private[1] - shared[1]
        noise = max(
            0.25,
            0.03 * shared[0],
            *(
                3 * median(abs(t - item[0]) for t in item[2])
                for item in (shared, private)
            ),
        )
        if abs(observed) > noise:
            differences.append(observed * predicted > 0)
    return {
        "errors": {k: summary(rows) for k, rows in sorted(errors.items())},
        "decisive_directions": [sum(differences), len(differences)],
        "without_refill_decisive_directions": [0, len(differences)],
    }


def workspace_scores(rows):
    by_workspace = defaultdict(list)
    for row in rows:
        if row.get("error"):
            continue
        case = row["case"]
        workspace = case["workspace"]
        expected = history_chunks(case["b"], case["p"], workspace, page_size=32)
        kernels = [
            s for s in row["stages"] if "FlashAttentionForwardSm100" in s["kernel"]
        ]
        # One causal suffix launch precedes the history launches.
        by_workspace[workspace].append(
            (len(expected), len(kernels) - 1, sum(s["us"] for s in kernels[1:]))
        )
    return {
        str(w): {
            "cases": len(rows),
            "chunk_counts_match": sum(a == b for a, b, _ in rows),
            "observed_chunks": [min(b for _, b, _ in rows), max(b for _, b, _ in rows)],
            "median_history_us": median(t for _, _, t in rows),
        }
        for w, rows in sorted(by_workspace.items())
    }


def dsa_index_work(case):
    b, q, p = (case[k] for k in ("b", "q", "p"))
    # The indexer scans the causal prefix, not just the emitted top-K.
    scanned = b * q * (2 * p + q + 1) // 2
    return {
        "gather": {"launch": 1, "packed_mb": b * (p + q) * 132 / 1e6},
        "logits": {"launch": 1, "dot_gflop": 2 * 64 * 128 * scanned / 1e9},
        "topk": {"launch": 1, "scores_m": scanned / 1e6},
    }


def dsa_index_candidate(group):
    records = read(RAW / "followup_primitives.json.gz")
    groups = defaultdict(list)
    for row in records:
        case = row["case"]
        if case["cohort"] != group or row.get("error"):
            continue
        stages = [s for s in row["stages"] if DSA_INDEX.search(s["kernel"])]
        if len(stages) != 3:
            continue
        if not all(
            name in stage["kernel"]
            for name, stage in zip(
                ("indexer_k_quant_cache", "mqa_logits", "topKPerRow"),
                stages,
                strict=True,
            )
        ):
            continue
        work = dsa_index_work(case)
        for name, stage in zip(work, stages, strict=True):
            groups[name].append((work[name], stage["us"]))
    return {name: coefficients(rows) for name, rows in groups.items()}


def dsa_index_scores(evidence):
    locked = evidence["locked_dsa_index"]
    rows, rejected = [], {}
    parts = defaultdict(list)
    fits = dsa_index_candidate("dsa-bf16-h128-chunk")
    for record in evidence["dsa_worker"]:
        case = record["case"]
        key = case["id"]
        if record.get("error"):
            rejected[key] = record["error"]
            continue
        samples = record["samples"]
        if len(samples) != 3 or any(
            len(r) != 1 or "indexer" not in r[0] for r in samples
        ):
            rejected[key] = "indexer boundary missing from real worker"
            continue
        names = [rank[0]["indexer"]["route"] for rank in samples]
        if any(
            len(parts) != 3
            or not all(
                tag.lower() in item.lower()
                for tag, item in zip(
                    ("indexer_k_quant_cache", "mqa_logits", "topk"), parts, strict=True
                )
            )
            for parts in names
        ):
            rejected[key] = "worker indexer uses another kernel sequence"
            continue
        times = [rank[0]["indexer"]["us"] for rank in samples]
        per_step = [rank[0]["indexer_steps_us"] for rank in samples]
        for i, (stage, work) in enumerate(dsa_index_work(case).items()):
            parts[stage].append({
                "predicted_us": services.linear(fits[stage], work),
                "actual_us": median(record[i] for record in per_step),
            })
        rows.append(
            {
                "case": case,
                "predicted_us": locked[key],
                "actual_us": median(times),
                "samples_us": times,
            }
        )
    return {
        **summary(rows), "directions": direction(rows), "rejected": rejected,
        "stages": {stage: summary(observations) for stage, observations in parts.items()},
    }


def speculative_work(rows):
    measured = defaultdict(list)
    for row in rows:
        family, b, q = (row[key] for key in ("family", "batch", "draft_query_tokens"))
        heads = 32 if family == "gdn" else 96
        state = b * heads * 128**2 * 4
        measured[family].append(
            {
                "batch": b,
                "accepted_prefix": row["accepted_prefix"],
                "source_state_bytes": state,
                "candidate_state_write_bytes": q * state,
                "actual_core_us": row["stage"]["us"],
            }
        )
    return dict(measured)


def gated_scores(raw):
    lock = json.loads((ROOT / "reports/b200/mla/gated_fork_frozen.json").read_text())
    if raw["forecast_id"] != lock["id"]:
        raise ValueError("gated module lock mismatch")
    results = defaultdict(list)
    for case, row in zip(lock["rows"], raw["rows"], strict=True):
        if row["shape"] != case["shape"]:
            raise ValueError("gated module geometry mismatch")
        for key in ("released_us", "fork_us"):
            results[f"{case['mode']}/{key}"].append(
                {"predicted_us": case[key], "actual_us": median(row["samples_us"])}
            )
    return {key: summary(rows) for key, rows in sorted(results.items())}


def collective_scores(ranks):
    pairs = defaultdict(list)
    wait = defaultdict(list)
    baselines = {}
    for a, b in zip(*ranks, strict=True):
        key = tuple(a[k] for k in ("operation", "dtype", "bytes_per_rank"))
        if any(
            a[k] != b[k]
            for k in (
                "operation",
                "dtype",
                "bytes_per_rank",
                "delayed_rank",
                "delay_cycles",
            )
        ):
            raise ValueError("rank experiments differ")
        name = key[0]
        durations = [row["timing"]["us"] for row in (a, b)]
        delayed = a["delayed_rank"]
        if delayed is None:
            # With two ranks, the later arriving rank observes less waiting.
            baselines[key] = min(durations)
            continue
        ready = [a["delay_us"], b["delay_us"]]
        prediction = rendezvous(ready, baselines[key])
        pairs[name].extend(
            {"predicted_us": value, "actual_us": actual}
            for value, actual in zip(
                prediction["rank_interval_us"], durations, strict=True
            )
        )
        wait[name].append(durations[1 - delayed] > durations[delayed])
    return {
        k: {**summary(rows), "early_rank_slower": [sum(wait[k]), len(wait[k])]}
        for k, rows in sorted(pairs.items())
    }


def mqa_scores(records):
    notes = defaultdict(list)
    primitive = read(RAW / "followup_primitives.json.gz")
    for policy in ("resident", "cold", "after_kv_write"):
        frozen, signatures = mqa_calibration(primitive, policy)
        for row in records:
            if row["cache_state"] != policy:
                continue
            case = row["case"]
            dispatch, splits = services.mqa_launch(case["b"])
            key = f"{case['cohort']}/{dispatch}"
            item = frozen[key]
            kernel = row["stages"][0]
            if tuple(k["kernel"] for k in row["stages"]) not in signatures[
                case["cohort"]
            ] or kernel["launch"]["grid"] != [splits, 1, case["b"]]:
                raise ValueError("unexpected MQA service signature")
            notes[f"{key}/{policy}"].append(
                {
                    "case": case,
                    "actual_us": row["latency_us"],
                    "samples_us": kernel["samples_us"],
                    "predicted_us": services.linear(
                        item["weights"], services.mqa_demands(case, item["ramp"])
                    ),
                }
            )
    return {
        key: {**summary(rows), "directions": direction(rows)}
        for key, rows in sorted(notes.items())
    }


def mqa_worker_scores(records):
    frozen, signatures = mqa_calibration(
        read(RAW / "followup_primitives.json.gz"), "after_kv_write"
    )
    observations, rejected = defaultdict(list), defaultdict(dict)
    for row in records:
        case = row["case"]
        group = case["cohort"]
        try:
            times, matches = measurements(row, "core", signatures[group])
            if matches != len(times):
                raise ValueError("worker kernel signature differs from the primitive")
            estimate = services.prediction(case, "core", {"mqa": frozen})
            observations[group].append(
                {
                    "case": case,
                    "predicted_us": sum(estimate.values()),
                    "actual_us": median(times),
                    "samples_us": times,
                }
            )
        except ValueError as error:
            rejected[group][case["id"]] = str(error)
    result = {}
    for group in ("mqa-bf16", "mqa-fp8"):
        rows = observations[group]
        within = [r for r in rows if 128 <= r["case"]["p"] <= 4160]
        result[group] = {
            **summary(rows),
            "directions": direction(rows),
            "rejected": rejected[group],
            "within_original_history_range": {
                **summary(within),
                "directions": direction(within),
            },
        }
    return result


def b300_scores(path):
    scores, direction_hits = defaultdict(list), defaultdict(list)
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "ok":
                continue
            actual_a, actual_b, pred_a, pred_b = (
                float(row[key])
                for key in (
                    "actual_b200_us",
                    "actual_b300_us",
                    "pred_b200_us",
                    "pred_b300_us",
                )
            )
            speedup = actual_a / actual_b
            predicted_speedup = pred_a / pred_b
            for key in ("all", f"{row['phase']}/{row['kv_cache_dtype']}"):
                scores[key].append(
                    (actual_b, pred_b, actual_a, speedup, predicted_speedup)
                )
                if abs(speedup - 1) > 0.03:
                    direction_hits[key].append(
                        (speedup - 1) * (predicted_speedup - 1) > 0
                    )

    def errors(rows, pred, actual):
        return summary(
            [{"predicted_us": r[pred], "actual_us": r[actual]} for r in rows]
        )

    return {
        key: {
            "target": errors(rows, 1, 0),
            "source_measurement_baseline": errors(rows, 2, 0),
            "paired_speedup": errors(rows, 4, 3),
            "predicted_speedup_median": median(r[4] for r in rows),
            "measured_speedup_median": median(r[3] for r in rows),
            "direction_above_3pct": [
                sum(direction_hits[key]),
                len(direction_hits[key]),
            ],
        }
        for key, rows in sorted(scores.items())
    }


def inventory():
    baseline = read_profile("worker_attention.json")
    followup = read_profile("worker_attention_services.json")
    early = {k: len(v) for k, v in baseline["services"].items()}
    native = {
        f"{g}/{s}": len(v)
        for g, stages in followup["services"].items()
        for s, v in stages.items()
    }
    mqa = {
        k: len(v["weights"]) + int(bool(v["ramp"])) for k, v in followup["mqa"].items()
    }
    return {
        "first_profile": {"total": sum(early.values()), "by_service": early},
        "followup_profile": {
            "total": sum(native.values()) + sum(mqa.values()),
            "by_service": {**native, **mqa},
        },
        "gdn_packed_reused_core": len(
            read_profile("gdn_packed.json")["stages"]["core"]
        ),
        "module_scope": "route-local coefficients only; projection GEMM and glue are reused",
    }


def scenario_examples():
    from attention_sim.paths.sm100 import worker_attention, worker_attention_services

    def predict(spec):
        # This historical study reports specification bounds, not kernel scenarios.
        native = worker_attention_services.lookup(spec)
        return worker_attention.predict(spec) if native is None else native

    cases = (
        ("dense_prefill", 4, 128, 0, {"family": "dense", "q_heads": 32, "kv_heads": 8}),
        ("fp8_mqa", 4, 1, 512, {"family": "dense", "kv_heads": 1, "kv_dtype": "fp8"}),
        ("mla_history", 4, 96, 512, {"family": "mla"}),
        (
            "gated_mla",
            4,
            1,
            512,
            {"family": "mla", "boundary": "gated_core", "q_heads": 96},
        ),
        ("dsa", 4, 96, 512, {"family": "dsa", "q_heads": 128}),
        ("gdn_decode", 8, 1, 1023, {"family": "gdn"}),
        ("kda_decode", 16, 1, 1023, {"family": "kda"}),
        ("v4_csa", 4, 768, 0, {"family": "deepseek_v4", "variant": "csa"}),
        ("v41_c2", 4, 768, 0, {"family": "deepseek_v41", "compress_ratio": 2}),
    )
    examples = {}
    for label, b, q, p, extras in cases:
        spec = {
            "execution": "vllm_worker",
            "boundary": "core",
            "requests": [
                {"id": str(i), "query_tokens": q, "past_tokens": p} for i in range(b)
            ],
            **extras,
        }
        examples[label] = {
            sku: predict({**spec, "target_spec": sku})
            for sku in ("b200", "b300", "dv100p", "dv105")
        }
    return examples


def audit(evidence_path, archive_path):
    evidence = read(evidence_path)
    return {
        "source_sha256": sha(evidence_path),
        "archive_rows_sha256": sha(archive_path),
        "inventory": inventory(),
        "sparse_worker": sparse_scores(evidence),
        "v41_independent_gather": gather_scores(evidence["gather"]),
        "v41_extended_diagnostic": v41_extended_scores(evidence),
        "mqa_independent_core": mqa_scores(evidence["mqa"]),
        "mqa_worker": mqa_worker_scores(evidence["mqa_worker"]),
        "mqa_bf16_native_fallback": {
            "observed_shapes": len(evidence["mqa_fallback"]),
            "signatures": [
                list(names) for names in sorted({
                    tuple(stage["kernel"] for stage in row["kernel_sequence"])
                    for row in evidence["mqa_fallback"]
                })
            ],
        },
        "mla_workspace": workspace_scores(evidence["mla_workspace"]),
        "mla_gated_recheck": gated_scores(evidence["gated_fork"]),
        "dsa_page_reuse": dsa_reuse_scores(evidence["dsa_reuse"]),
        "dsa_split_indexer": dsa_index_scores(evidence),
        "recurrent_state": recurrence_scores(evidence["delta_cache"]),
        "speculative_state": speculative_work(evidence["speculative_state"]),
        "collective_delay": collective_scores(evidence["cp"]),
        "b300_legacy_dense": b300_scores(archive_path),
        "worker_target_examples": scenario_examples(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    persist(args.output, audit(args.evidence, args.archive))
