"""Compare B200 module points and B300 physical scenarios with matched ops_simu tables."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.paths.deepseek_v4.module_interval import predict
from harness.native import persist, sha
from harness.scoring import summary


def compare(workspace):
    import pyarrow.parquet as pq
    import yaml

    root = workspace / "ops_simu/data/dsv4_attention/configs"
    data = {}
    hashes = {}
    for dev in ("b200", "b300"):
        cfg = yaml.safe_load((root / (dev + "_vllm_0_24_0.yaml")).read_text())["data"]
        groups = defaultdict(list)
        for name, meta in cfg["tables"].items():
            path = workspace / cfg["source_root"] / meta["path"]
            hashes[dev + "/" + name] = sha(path)
            if hashes[dev + "/" + name] != meta["sha256"]:
                raise ValueError("archive fingerprint mismatch")
            for r in pq.read_table(path).to_pylist():
                if not (
                    r["framework"] == "VLLM"
                    and r["version"] == "0.24.0"
                    and r["tp_size"] == 1
                    and r["num_heads"] == 64
                    and r["model"] == "sgl-project/DeepSeek-V4-Flash-FP8"
                    and r["gemm_type"] == "fp8_block"
                    and r["kv_cache_dtype"] == "fp8"
                    and r["kernel_source"] == "FLASHMLA_SPARSE_DSV4"
                ):
                    continue
                q = r["isl"]
                b = r["batch_size"]
                p = r["step"]
                if (q == 1) != (name.endswith("generation")):
                    continue
                groups[(name, b, q, p)].append(r["latency"] * 1000)
        data[dev] = groups
    groups = defaultdict(list)
    outside = 0
    for key in sorted(data["b200"].keys() & data["b300"].keys()):
        name, b, q, p = key
        if b > 32 or b * q > 768 or q + p > 4096:
            outside += 1
            continue
        spec = dict(
            family="deepseek_v4",
            boundary="module",
            variant=name.split("_")[0],
            requests=[dict(id=str(i), past_tokens=p, query_tokens=q) for i in range(b)],
        )
        source = predict(spec)["latency_us"]
        scenario = predict(dict(spec, target_spec="b300"))
        lo, hi = scenario["latency_scenario_us"]
        groups[name].append(
            dict(
                b=b,
                q=q,
                past=p,
                b200_us=median(data["b200"][key]),
                b300_us=median(data["b300"][key]),
                b200_predicted_us=source,
                b300_scenario_us=[lo, hi],
                b300_source_adjusted_us=scenario["source_adjusted_scenario_us"],
            )
        )
    scores = {}
    for name, rows in groups.items():
        local = summary(
            [
                dict(predicted_us=r["b200_predicted_us"], actual_us=r["b200_us"])
                for r in rows
            ]
        )
        gaps = []
        inside = 0
        for r in rows:
            lo, hi = r["b300_scenario_us"]
            t = r["b300_us"]
            inside += lo <= t <= hi
            gaps.append(dict(predicted_us=min(max(t, lo), hi), actual_us=t))
        scores[name] = dict(
            n=len(rows),
            b200=local,
            b300_interval_contains=inside,
            source_adjusted_contains=sum(
                r["b300_source_adjusted_us"][0]
                <= r["b300_us"]
                <= r["b300_source_adjusted_us"][1]
                for r in rows
            ),
            b300_nearest_endpoint_error=summary(gaps),
            b300_copy_b200_point_baseline=summary(
                [
                    dict(predicted_us=r["b200_predicted_us"], actual_us=r["b300_us"])
                    for r in rows
                ]
            ),
        )
    return dict(
        scope="vLLM 0.24 TP1 DeepSeek-V4-Flash-FP8 whole module, paired archive shape only; graph protocol may differ",
        interval_metric="zero inside; otherwise nearest endpoint distance divided by measured latency; not a point APE",
        excluded_outside_model=outside,
        hashes=hashes,
        scores=scores,
        rows=dict(groups),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, compare(args.workspace))
