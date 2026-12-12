"""Independent same-shape GDN archive comparison using the frozen FLA model."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.paths.delta.prepared import predict
from harness.native import persist, sha
from harness.scoring import summary


def compare(root):
    import pyarrow.parquet as pq

    data = {}
    files = {}
    for device in ("b200", "b300"):
        path = root / (device + "_sxm") / "vllm/0.24.0/gdn_perf.parquet"
        files[device] = sha(path)
        rows = defaultdict(list)
        for r in pq.read_table(path).to_pylist():
            if (
                r["phase"] == "context"
                and r["kernel_source"] == "chunk_gated_delta_rule_triton"
                and r["num_k_heads"] == r["num_v_heads"] == 16
                and r["head_k_dim"] == r["head_v_dim"] == 128
            ):
                rows[(r["batch_size"], r["seq_len"])].append(1000 * r["latency"])
        data[device] = rows
    comparisons = []
    out_of_scope = 0
    for b, q in sorted(data["b200"].keys() & data["b300"].keys()):
        if q > 512 or b * 16 > 192:
            out_of_scope += 1
            continue
        s = dict(
            family="gdn",
            route="chunk",
            boundary="core",
            heads=16,
            requests=[dict(id=str(i), query_tokens=q) for i in range(b)],
        )
        row = dict(b=b, q=q)
        for dev in data:
            row[dev + "_predicted_us"] = predict(dict(s, target_spec=dev))["latency_us"]
            row[dev + "_archive_us"] = median(data[dev][b, q])
        comparisons.append(row)

    def score(dev):
        return summary(
            [
                dict(
                    b=r["b"],
                    q=r["q"],
                    actual_us=r[dev + "_archive_us"],
                    predicted_us=r[dev + "_predicted_us"],
                )
                for r in comparisons
            ]
        )

    speed = summary(
        [
            dict(
                b=r["b"],
                q=r["q"],
                actual_us=r["b200_archive_us"] / r["b300_archive_us"],
                predicted_us=r["b200_predicted_us"] / r["b300_predicted_us"],
            )
            for r in comparisons
        ]
    )
    speed["median_absolute_ratio"] = speed.pop("median_absolute_us")
    return dict(
        boundary="context, Triton chunk GDN, Hk=Hv=16, D=128; median per (B,Q)",
        scope="archive vLLM 0.24 vs local 0.32; timing/state contract not independently established",
        hashes=files,
        excluded_outside_model=out_of_scope,
        b200=score("b200"),
        b300=score("b300"),
        paired_speedup=speed,
        rows=comparisons,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, compare(a.root))
