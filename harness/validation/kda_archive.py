"""Pair AIConfigurator Kimi K3 native kernel observations by full request geometry."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.runtime import predict
from harness.native import persist, sha
from harness.scoring import summary

ROUTES = {
    ("generation", "fused_kda_decode"): "native_fused",
    ("generation", "fused_recurrent_kda"): "recurrent",
    ("context", "flashkda_fwd"): "native_prefill",
}


def compare(root):
    import pyarrow.parquet as pq

    by_target = {}
    sources = {}
    for target in ("b200", "b300"):
        file = root / f"{target}_sxm/kda/vllm/0.1.dev19262/kda_perf.parquet"
        sources[target] = sha(file)
        observations = defaultdict(list)
        for row in pq.read_table(file).to_pylist():
            route = ROUTES.get((row["phase"], row["kernel_source"]))
            if (
                route
                and row["d_conv"] == 4
                and row["d_model"] == 7168
                and row["num_k_heads"] == row["num_v_heads"]
                and row["head_k_dim"] == row["head_v_dim"] == 128
                and row["num_tokens"] == row["batch_size"] * row["seq_len"]
            ):
                key = (route, row["batch_size"], row["seq_len"], row["num_k_heads"])
                observations[key].append(1000 * row["latency"])
        by_target[target] = observations
    groups = defaultdict(list)
    excluded = defaultdict(int)
    for key in sorted(by_target["b200"].keys() & by_target["b300"].keys()):
        route, b, q, h = key
        spec = dict(
            family="kda",
            boundary="core",
            route=route,
            heads=h,
            requests=[dict(id=str(i), query_tokens=q) for i in range(b)],
        )
        if route == "native_fused" and q != 1:
            excluded[route] += 1
            continue
        row = dict(batch=b, query=q, heads=h)
        for dev in by_target:
            pred = predict(dict(spec, target_spec=dev))
            if pred["status"] != "estimated":
                excluded[route] += 1
                break
            row[dev] = dict(
                predicted_us=pred["latency_us"], actual_us=median(by_target[dev][key])
            )
        else:
            groups[route].append(row)
    metrics = {}
    for route, rows in groups.items():
        metrics[route] = {dev: summary([r[dev] for r in rows]) for dev in by_target}
        ratios = [
            dict(
                predicted_us=r["b200"]["predicted_us"] / r["b300"]["predicted_us"],
                actual_us=r["b200"]["actual_us"] / r["b300"]["actual_us"],
            )
            for r in rows
        ]
        ratio = summary(ratios)
        ratio["median_absolute_ratio"] = ratio.pop("median_absolute_us")
        metrics[route]["paired_speedup"] = ratio
    return dict(
        source="AIConfigurator KDA archive; Kimi-K3 BF16, per kernel; version differs from local build",
        comparison="identical B, Q, local heads and kernel; archived duplicates median aggregated; no target fitting",
        hashes=sources,
        excluded_outside_model=dict(excluded),
        scores=metrics,
        rows=dict(groups),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, compare(args.root))
