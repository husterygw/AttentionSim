"""Per-boundary MLA release gates, reference checks and noise-screened interventions."""

import csv
import gzip
from collections import defaultdict
from statistics import median

from harness.native import persist
from harness.validation.mla_archive import stats
from harness.validation.mla_confirmation import LOCK, RAW, ROOT
from harness.validation.mla_eval import verified
from harness.validation.mla_module import LOCK as MODULE
from harness.validation.mla_residency import LOCK as COMPACT


def direction(rows):
    keep = [(pa / pb, ma / mb) for pa, pb, ma, mb in rows if abs(ma / mb - 1) >= 0.10]
    correct = sum((p - 1) * (m - 1) > 0 for p, m in keep)
    return dict(
        pairs=len(rows),
        informative=len(keep),
        correct=correct,
        passed=bool(keep and correct / len(keep) >= 0.85),
        ratio_error=stats(keep),
    )


def score():
    metrics = defaultdict(list)
    directions = defaultdict(list)
    notes = {}
    lock = verified(LOCK)
    for suite in ("chunk", "decode", "gated"):
        obs = verified(RAW / f"confirm_{suite}.json")
        expected = [r for r in lock["rows"] if r["suite"] == suite]
        if (
            lock["id"] != obs["forecast_id"]
            or [r["case"] for r in obs["rows"]] != expected
        ):
            raise ValueError("native confirmation mismatch")
        paired = {}
        for row in obs["rows"]:
            c, r = row["case"], row["result"]
            f = c["forecast"]
            if suite == "chunk":
                if r["segments"] != c["segments"]:
                    raise ValueError("chunk schedule mismatch")
                for key in f:
                    pair = (f[key], median(r["us"][key]))
                    metrics[f"chunk/{c['dtype']}/{c['workspace']}/{key}"].append(pair)
                    k = (tuple(c["shape"]), c["dtype"], key)
                    if c["workspace"] == 512:
                        paired[k] = pair
                    else:
                        a, m = paired[k]
                        directions[f"workspace/{c['dtype']}/{key}"].append(
                            (a, pair[0], m, pair[1])
                        )
            elif suite == "decode":
                for d in ("bf16", "fp8"):
                    metrics[f"decode/{d}"].append((f[d], median(r[d]["us"])))
                directions["decode/precision"].append(
                    (
                        f["bf16"],
                        f["fp8"],
                        median(r["bf16"]["us"]),
                        median(r["fp8"]["us"]),
                    )
                )
            else:
                for s, t in f.items():
                    metrics[f"gated/{c['mode']}/{s}"].append((t, median(r["us"][s])))
        if suite == "decode":
            notes["fp8_reference"] = obs["diagnostics"]
    module = verified(MODULE)
    raw = verified(RAW / "module_confirmation.json")
    if raw["suite_id"] != module["suite_id"] or len(raw["rows"]) != len(module["rows"]):
        raise ValueError("module suite mismatch")
    with gzip.open(ROOT / "reports/migration/b200_to_b300/mla/module_archive_rows.csv.gz", "rt") as f:
        catalog = {
            (
                r["phase"],
                int(r["batch_size"]),
                int(r["num_heads"]),
                int(r["isl"]),
                int(r["step"]),
                r["mla_dtype"],
                r["kv_cache_dtype"],
                r["gemm_type"],
            ): float(r["b200_real_us"])
            for r in csv.DictReader(f)
        }
    groups = defaultdict(dict)
    skip = defaultdict(int)
    for pred, r in zip(module["rows"], raw["rows"], strict=True):
        c = r["case"]
        if c != pred["case"] or not r["graph"]:
            raise ValueError("native module route mismatch")
        t = r["archive_protocol_us"]
        g = median(r["samples_us"])
        phase = c["phase"]
        if c["split"] == "archive_anchor":
            d = lambda v: "bfloat16" if v == "bf16" else v
            key = (
                phase,
                c["b"],
                c["h"],
                c["q"],
                c["p"] + int(phase == "generation"),
                d(c["compute"]),
                d(c["cache"]),
                d(c["gemm"]),
            )
            if key in catalog:
                metrics[f"local_vs_archive/{phase}"].append((t, catalog[key]))
            else:
                skip["unmatched_archive_anchor"] += 1
            continue
        if pred["forecast"]["status"] != "estimated":
            skip[pred["forecast"]["reason"]] += 1
            continue
        value = pred["forecast"]["latency_us"]
        metrics[f"module/{phase}"].append((value, t))
        metrics[
            "/".join(("module", phase, c["compute"], c["cache"], c["gemm"]))
        ].append((value, t))
        metrics[f"graph_protocol_difference/{phase}"].append((g, t))
        groups[(phase, c["b"], c["h"], c["q"], c["p"], c["compute"], c["cache"])][
            c["gemm"]
        ] = (value, t)
    for key, by in groups.items():
        if "bf16" not in by:
            continue
        for gemm in ("fp8_block", "nvfp4"):
            if gemm in by:
                directions[f"module/{key[0]}/bf16_vs_{gemm}"].append(
                    (by["bf16"][0], by[gemm][0], by["bf16"][1], by[gemm][1])
                )
    cl = verified(COMPACT)
    cr = verified(RAW / "compact_confirmation.json")
    if cl["id"] != cr["forecast_id"]:
        raise ValueError("compact lock mismatch")
    lookup = {tuple(c["shape"]): c for c in cl["rows"]}
    pairs = {}
    witness = []
    for r in cr["rows"]:
        c = lookup[tuple(r["shape"])]
        d = r["dtype"]
        sm = str(r["sm"])
        f = c["forecast"][d][sm]
        m = median(r["core_us"])
        if r["split"] == "blind" and r["placement"] == "private":
            metrics[f"compact/{d}/sm{sm}"].append((f["core"], m))
            pairs.setdefault((tuple(r["shape"]), d), {})[sm] = (f["core"], m)
        else:
            witness.append(
                dict(
                    dtype=d,
                    sm=r["sm"],
                    placement=r["placement"],
                    real_us=m,
                    private_prediction_us=f["core"]
                    if r["placement"] == "private"
                    else None,
                    kernels=[[e["name"], e["us"]] for e in r["kernel_trace"]],
                )
            )
    for (_, d), t in pairs.items():
        directions[f"compact/{d}/budget"].append(
            (t["32"][0], t["148"][0], t["32"][1], t["148"][1])
        )
    notes["private_shared"] = witness
    return dict(
        errors={k: stats(v) for k, v in sorted(metrics.items())},
        interventions={k: direction(v) for k, v in sorted(directions.items())},
        exclusions=dict(skip),
        diagnostics=notes,
    )


if __name__ == "__main__":
    persist(ROOT / "reports/b200/mla/native_acceptance_score.json", score())
