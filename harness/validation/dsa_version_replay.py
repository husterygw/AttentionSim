"""Score paired timings and derive kernel activity unions from separate Kineto traces."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def activity_span(events):
    end = total = 0
    for e in sorted(events, key=lambda x: x["ts"]):
        begin, finish = e["ts"], e["ts"] + e["dur"]
        total += max(0, finish - max(begin, end))
        end = max(end, finish)
    return total


def kernels(path):
    with gzip.open(path) as f:
        events = json.load(f)["traceEvents"]
    start = next(
        e
        for e in events
        if e.get("cat") == "user_annotation" and e["name"] == "dsa.forward"
    )
    calls = {
        e["args"]["correlation"]: e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver")
        and "correlation" in e.get("args", {})
    }
    scopes = [
        e
        for e in events
        if e.get("cat") in ("user_annotation", "cpu_op") and e.get("dur")
    ]
    seen = Counter()
    rows = []
    for e in sorted(events, key=lambda a: a.get("ts", 0)):
        if e.get("cat") not in ("kernel", "gpu_memset", "gpu_memcpy"):
            continue
        c = calls.get(e["args"].get("correlation"))
        stack = []
        if c is not None:
            stack = [
                s["name"]
                for s in scopes
                if c["tid"] == s["tid"] and s["ts"] <= c["ts"] < s["ts"] + s["dur"]
            ]
        key = (e["name"], e["args"]["stream"])
        rows.append(
            {"ts": e["ts"], "dur": e["dur"], "id": (*key, seen[key]), "stack": stack}
        )
        seen[key] += 1
    if not rows:
        raise ValueError(f"no GPU activity: {path}")
    return rows, start["dur"]


def group(name, stack, after_core):
    module = " ".join(s.lower() for s in stack if s.startswith("dsa.module/"))
    name = name.lower()
    if "sparse_attn_fwd" in name or "sparse_prefill_fwd" in name:
        return "sparse_attention"
    if any(
        s in name
        for s in ("topkperrow", "top_k_per_row", "mqa_logits", "gather_indexer")
    ):
        return "index_scan_topk"
    if any(
        s in name for s in ("index_remap", "logical_to_physical", "index_to_global")
    ):
        return "index_remap"
    if "o_proj" in module or after_core and "aten::bmm" in stack:
        return "value_output_projection"
    if (
        "aten::mm" in stack
        or "aten::bmm" in stack
        or any(s in name for s in ("gemm", "nvjet"))
    ):
        return "input_query_index_projection"
    if (
        any(
            s in name
            for s in (
                "rope",
                "norm",
                "concat",
                "quant",
                "rotary",
                "cache",
                "fused_q_cutedsl",
            )
        )
        or "k_norm" in module
        or "aten::cat" in stack
        or ("indexer" in module and "aten::mul" in stack)
    ):
        return "norm_rope_quant_cache_concat"
    if "aten::fill_" in stack:
        return "buffer_fill"
    return "other"


def analyze_trace(folder, n):
    plain, host_span = kernels(folder / f"{n}-plain.json.gz")
    tags, _ = kernels(folder / f"{n}-tagged.json.gz")
    annotated = {e["id"]: e for e in tags}
    groups = defaultdict(list)
    tagged_groups = defaultdict(list)
    after = False
    detail = []
    for e in plain:
        name, stream, _ = e["id"]
        tagged = annotated.get(e["id"])
        stack = tagged["stack"] if tagged else e["stack"]
        label = group(name, stack, after)
        groups[label].append(e)
        if tagged:
            tagged_groups[label].append(tagged)
        after |= label == "sparse_attention"
        detail.append(
            {
                "name": name,
                "stream": stream,
                "start_us": e["ts"] - plain[0]["ts"],
                "dur_us": e["dur"],
                "group": label,
                "scopes": stack,
            }
        )
    busy = activity_span(plain)
    span = max(e["ts"] + e["dur"] for e in plain) - plain[0]["ts"]
    stages = {
        k: {
            "count": len(v),
            "union_us": activity_span(v),
            "tagged_matched_union_us": activity_span(tagged_groups[k]),
        }
        for k, v in groups.items()
    }
    return {
        "count": len(plain),
        "matched_tags": sum(e["id"] in annotated for e in plain),
        "gpu_span_us": span,
        "gpu_busy_us": busy,
        "inter_kernel_gap_us": span - busy,
        "host_forward_us": host_span,
        "group_overlap_us": sum(v["union_us"] for v in stages.values()) - busy,
        "stages": stages,
        "kernels": detail,
    }


def summarize(root, archive_csv):
    with archive_csv.open() as f:
        archive = {
            int(r["prompt"]): float(r["archive_b200_ms"])
            for r in csv.DictReader(f)
            if r["batch"] == "1"
        }
    rows = []
    traces = {}
    gpu_uuids = set()
    for n in (128, 512, 3072, 8192):
        row = {"prompt": n, "archive_ms": archive[n]}
        for mode in ("local032", "aligned032", "archive024"):
            folder = root / mode
            obs = json.loads((folder / f"{n}.json").read_text())
            gpu_uuids.add(obs["uuid"])
            if obs["n"] != n or any(len(s) != 7 for s in obs["samples"].values()):
                raise ValueError(
                    f"unexpected shape or sample count in {folder}/{n}.json"
                )
            if mode == "archive024":
                row["original_helper_ms"] = obs["archive_helper_ms"]
            for k, samples in obs["samples"].items():
                dev = [s["device_ms"] for s in samples]
                value = median(dev)
                row[f"{mode}_{k}_ms"] = value
                row[f"{mode}_{k}_mad_ms"] = median(abs(t - value) for t in dev)
                host = [s["host_ms"] for s in samples]
                host_median = median(host)
                row[f"{mode}_{k}_host_ms"] = host_median
                row[f"{mode}_{k}_host_mad_ms"] = median(
                    abs(t - host_median) for t in host
                )
            traces[f"{mode}/{n}"] = analyze_trace(folder, n)
        row["timing_ms"] = row["local032_loop_ms"] - row["local032_local_ms"]
        row["fixture_ms"] = row["aligned032_loop_ms"] - row["local032_loop_ms"]
        row["stack_path_ms"] = row["archive024_loop_ms"] - row["aligned032_loop_ms"]
        row["historical_residual_ms"] = archive[n] - row["archive024_loop_ms"]
        if (
            abs(
                sum(
                    row[k]
                    for k in (
                        "timing_ms",
                        "fixture_ms",
                        "stack_path_ms",
                        "historical_residual_ms",
                    )
                )
                - (archive[n] - row["local032_local_ms"])
            )
            > 1e-8
        ):
            raise ValueError("difference decomposition mismatch")
        rows.append(row)
    if len(gpu_uuids) != 1:
        raise ValueError("cross-stack replay requires the same physical GPU")
    return rows, traces


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--archive",
        type=Path,
        default=Path("reports/b200/dsa/b200_eager_timing_attribution.csv"),
    )
    a = p.parse_args()
    rows, traces = summarize(a.root, a.archive)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "measurements.csv").open("x") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with gzip.open(a.out / "kernel_timeline.json.gz", "wt") as f:
        json.dump(traces, f, allow_nan=False)
    with (a.out / "stages.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "mode",
                "prompt",
                "stage",
                "activities",
                "plain_union_us",
                "tagged_matched_union_us",
            )
        )
        for case, trace in traces.items():
            mode, n = case.split("/")
            for label, stage in trace["stages"].items():
                writer.writerow(
                    (
                        mode,
                        n,
                        label,
                        stage["count"],
                        stage["union_us"],
                        stage["tagged_matched_union_us"],
                    )
                )
