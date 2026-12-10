"""Frozen-spec B200→B300 scenario for legacy dense vLLM attention tables."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import median

from attention_sim.paths.sm100 import fp8_kv
from attention_sim.microarch import grouped_merge
from attention_sim.microarch import page_pipeline
from attention_sim.microarch import paired_split
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.hardware.migration import blackwell
from attention_sim.hardware.migration.blackwell import packages, predict
from .native import sha, persist

ROOT = Path(__file__).resolve().parents[1]
COLS = (
    "batch_size",
    "num_heads",
    "num_key_value_heads",
    "isl",
    "step",
    "window_size",
    "kv_cache_dtype",
    "kernel_source",
)


def init_worker(specs, capacity):
    global models
    models = packages(specs, capacity)
    # Same frozen launch/tile probes are used at many tile offsets and archive geometries.
    original = vllm_b200.pipeline
    scopes = {id(x): x for base, *_ in models for x in base["routes"].values()}

    @lru_cache(maxsize=65536)
    def cached(scope, *args):
        return original(scopes[scope], *args)

    vllm_b200.pipeline = lambda scope, *args: cached(id(scope), *args)


def worker(key):
    return key, [predict(key, p) for p in models]


def archive(folder, sku):
    import pyarrow.parquet as pq
    import yaml

    cfg = yaml.safe_load((folder / "configs" / f"{sku}_vllm_0_24_0.yaml").read_text())
    obs = {}
    sources = {}
    excluded = Counter()
    for phase in ("context", "generation"):
        path = (
            folder
            / "calibration"
            / (sku + "_sxm")
            / "vllm/0.24.0"
            / (phase + "_attention_perf.parquet")
        )
        sources[phase] = sha(path)
        if sources[phase] != cfg["data"][phase + "_sha256"]:
            raise ValueError("archive checksum mismatch")
        for r in pq.read_table(path).to_pylist():
            if (r["device"], r["version"], r["op_name"], r["framework"].lower()) != (
                cfg["device"],
                "0.24.0",
                phase + "_attention",
                "vllm",
            ):
                raise ValueError("archive identity mismatch")
            if (
                r["attn_dtype"] != "bfloat16"
                or r["kv_cache_dtype"] not in ("bfloat16", "fp8")
                or r["head_dim"] != 128
                or r["beam_width"] != 1
            ):
                excluded[phase] += 1
                continue
            key = (phase, *(r[k] for k in COLS))
            if key in obs or not math.isfinite(r["latency"]) or r["latency"] <= 0:
                raise ValueError("invalid measurement")
            obs[key] = r["latency"] * 1000
    return obs, sources, dict(excluded)


def percentiles(vals):
    vals = sorted(vals)

    def q(p):
        x = (len(vals) - 1) * p
        i = int(x)
        return vals[i] + (x - i) * (vals[min(i + 1, len(vals) - 1)] - vals[i])

    return [q(0.5), q(0.9)]


def run(out, jobs, folder):
    config = json.loads((ROOT / "configs/migration/b200_to_b300.json").read_text())
    specs = config["specs"]
    capacity = config["target_capacity"]
    a, ha, xa = archive(folder, "b200")
    b, hb, xb = archive(folder, "b300")
    local = json.loads((ROOT / "data/raw/b200/fp8_holdout.json").read_text())["rows"]
    local_keys = {(r["phase"], *r["shape"], r["window"]) for r in local}
    groups = defaultdict(list)
    skips = Counter()
    speeds = defaultdict(list)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "paired.csv.gz"
    with (
        gzip.open(raw, "xt") as stream,
        ProcessPoolExecutor(
            max_workers=jobs, initializer=init_worker, initargs=(specs, capacity)
        ) as pool,
    ):
        csvout = csv.writer(stream)
        csvout.writerow(
            [
                "phase",
                *COLS,
                "actual_b200_us",
                "actual_b300_us",
                "pred_b200_us",
                "pred_b300_us",
                "status",
            ]
        )
        for key, ((p0, status0), (p1, status1)) in pool.map(
            worker, sorted(b), chunksize=128
        ):
            src = a.get(key)
            tar = b[key]
            phase, bb, h, g, q, p, w, dtype, _ = key
            label = f"{phase}/{dtype}"
            status = (
                status1
                if status1 != "ok"
                else status0
                if status0 != "ok"
                else "unpaired"
                if src is None
                else "ok"
            )
            csvout.writerow([*key, src, tar, p0, p1, status])
            if src is not None:
                speeds[label].append(src / tar)
            if status != "ok":
                skips[status] += 1
                continue
            for group in (
                "all",
                label,
                "kernel/"
                + key[-1].removeprefix("vllm_flashinfer_trtllm")
                + "/"
                + dtype,
                label + "/" + ("MHA" if h == g else "MQA" if g == 1 else "GQA"),
                *(["local128/" + label] if key[:7] in local_keys else []),
            ):
                groups[group].append(
                    (p0 / src, p1 / tar, (p0 / p1) / (src / tar), p0 / p1, src / tar)
                )
    stats = {}
    for label, values in groups.items():
        cols = list(zip(*values))
        stats[label] = dict(
            n=len(values),
            **{
                k: percentiles([100 * abs(x - 1) for x in col])
                for col, k in zip(cols, ["source_ape", "target_ape", "speedup_ape"])
            },
            predicted_speedup_median=median(cols[3]),
            measured_speedup_median=median(cols[4]),
            target_signed_error_median_pct=100 * (median(cols[1]) - 1),
        )
    persist(
        out / "summary.json",
        dict(
            specs=specs,
            evaluator_sha256=sha(__file__),
            migration_sha256=sha(blackwell.__file__),
            source_solver_sha256={
                m.__name__: sha(m.__file__)
                for m in (vllm_b200, fp8_kv, grouped_merge, paired_split, page_pipeline)
            },
            target_capacity=capacity,
            scenario_profile_ids=[
                [p["id"] for p in pack] for pack in packages(specs, capacity)
            ],
            archive_sha256=[ha, hb],
            skipped=skips,
            filtered_before_scoring=[xa, xb],
            in_scope_rows=[len(a), len(b)],
            paired_archive_rows=len(a.keys() & b.keys()),
            measured_speedups={k: median(v) for k, v in speeds.items()},
            groups=stats,
            rows_sha256=sha(raw),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--archive-root", type=Path, default=ROOT.parent / "ops_simu/data/attention"
    )
    args = parser.parse_args()
    run(args.out, args.jobs, args.archive_root)
