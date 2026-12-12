"""Build B200 stage parameters, freeze independent V4 shapes, and score observations."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest, load
from attention_sim.paths.deepseek_v4.prepared_decode import demands
from attention_sim.paths.deepseek_v4.prepared_decode import predict
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/v4/decode_primitives.json"
PROFILE = ROOT / "data/profiles/b200/v4_decode.json"
SUITE = ROOT / "configs/suites/v4/decode.json"
LOCK = ROOT / "reports/b200/v4/decode_frozen.json"
OBS = ROOT / "data/raw/b200/v4/decode_holdout.json"


def suite(archive):
    import pyarrow.parquet as pq

    columns = [
        "isl",
        "tp_size",
        "num_heads",
        "local_num_heads",
        "batch_size",
        "step",
        "compress_ratio",
        "kernel_source",
    ]
    table = pq.read_table(archive, columns=columns)
    groups = {}
    for row in table.to_pylist():
        if (
            row["isl"],
            row["tp_size"],
            row["local_num_heads"],
            row["compress_ratio"],
            row["kernel_source"],
        ) != (1, 1, 64, 128, "FLASHMLA_SPARSE_DSV4"):
            continue
        groups.setdefault(row["batch_size"], set()).add(row["step"])
    cases = []
    for b, steps in sorted(groups.items()):
        if b > 128:
            continue
        ordered = sorted(s for s in steps if b * (128 + (s + 1) // 128) <= 131072)
        for idx in sorted({round(t * (len(ordered) - 1) / 6) for t in range(7)}):
            cases.append({"source": "archive", "past": [ordered[idx]] * b})
    # Window rollover, compressed commit, index width dispatch and nonuniform batches.
    for past in (
        [126],
        [127],
        [129],
        [255],
        [65534],
        [65535],
        [65662],
        [65663],
        [0, 126, 127, 128, 254, 255, 256],
        [8193, 37, 65663],
        [262142, 128, 127, 3],
    ):
        if not any(c["past"] == past for c in cases):
            cases.append(
                {
                    "source": "boundary" if len(set(past)) == 1 else "ragged",
                    "past": past,
                }
            )
    return {
        "source_file": archive.name,
        "source_sha256": sha(archive),
        "archive_rows": table.num_rows,
        "shape_columns": columns,
        "cases": cases,
    }


def fit(x, y):
    """Relative least squares with nonnegative service costs, at most five features."""
    x = np.asarray(x) / np.asarray(y)[:, None]
    best = float("inf")
    for k in range(1, x.shape[1] + 1):
        for ix in combinations(range(x.shape[1]), k):
            weights = np.linalg.lstsq(x[:, ix], np.ones(len(x)), rcond=None)[0]
            err = np.sum((x[:, ix] @ weights - 1) ** 2)
            if np.all(weights >= 0) and err < best:
                best = err
                result = np.zeros(x.shape[1])
                result[list(ix)] = weights
    return result.tolist()


def profile(raw):
    data = json.loads(raw.read_text())
    rates = {
        name: max(
            r["entries"] * 584 / median(r["samples_us"])
            for r in data["gather"]
            if r["page"] == page
        )
        for name, page in [("swa", 64), ("hca", 2)]
    }
    features = {key: [] for key in ("direct", "split", "merge")}
    times = {key: [] for key in features}
    for r in data["tiles"]:
        b = r["batch"]
        route, splits, main, merge = demands(
            [r["raw_count"]] * b,
            [r["extra_count"] or 0] * b,
            r["extra_width"] or 0,
            data["sm"],
            rates,
        )
        if r["splits"] != (
            np.cumsum([0] + splits).tolist() if route == "split" else None
        ):
            raise ValueError("CPU split scheduler differs from native planner")
        for i, (stage, demand) in enumerate(
            [(route, main)] + ([("merge", merge)] if route == "split" else [])
        ):
            observed = []
            for trace in r["traces"]:
                if len(trace) != (2 if route == "split" else 1) or (
                    "combine" in trace[i]["name"].lower()
                ) != (i == 1):
                    raise ValueError("unexpected native trace")
                observed.append(trace[i]["us"])
            features[stage].append(demand)
            times[stage].append(median(observed))
    p = {
        "kind": "v4_decode_head64",
        "device": "b200",
        "base_id": load()["id"],
        "raw_sha256": sha(raw),
        "packed_bytes_per_us": rates,
        **{k: fit(features[k], times[k]) for k in features},
    }
    return dict(p, id=digest(p))


def spec(variant, past):
    return {
        "family": "deepseek_v4",
        "boundary": "core",
        "variant": variant,
        "requests": [
            {"id": str(i), "past_tokens": v, "query_tokens": 1}
            for i, v in enumerate(past)
        ],
    }


def freeze():
    cases = []
    for c in json.loads(SUITE.read_text())["cases"]:
        for v in ("swa", "hca"):
            result = predict(spec(v, c["past"]))
            cases.append(
                dict(
                    c,
                    variant=v,
                    core_us=result["core_us"],
                    route=result["route"],
                    splits=result["splits_per_request"],
                )
            )
    return {
        "suite_sha256": sha(SUITE),
        "profile_sha256": sha(PROFILE),
        "solver_sha256": sha(ROOT / "attention_sim/paths/deepseek_v4/prepared_decode.py"),
        "cases": cases,
    }


def score(lock, obs):
    frozen = json.loads(lock.read_text())
    if frozen != freeze():
        raise ValueError("current solver does not reproduce frozen predictions")
    raw = json.loads(obs.read_text())
    if sha(lock) != raw["frozen_sha256"] or len(frozen["cases"]) != len(raw["rows"]):
        raise ValueError("holdout not paired to freeze")
    rows = []
    for c, r in zip(frozen["cases"], raw["rows"], strict=True):
        if (
            c["past"] != r["past"]
            or c["variant"] != r["variant"]
            or len(r["samples_us"]) != 7
            or r["backend"] != "FLASHMLA_SPARSE_DSV4"
            or c["splits"] != r["splits"]
            or (c["route"] == "split") != (len(r["trace"]) == 2)
        ):
            raise ValueError("shape or schedule mismatch")
        actual = median(r["samples_us"])
        rows.append(
            dict(c, measured_us=actual, ape=100 * abs(c["core_us"] / actual - 1))
        )

    def summary(group):
        errors = [r["ape"] for r in group]
        return {
            "n": len(group),
            "p50": float(np.percentile(errors, 50)),
            "p90": float(np.percentile(errors, 90)),
            "max": max(errors),
        }

    result = {
        v: summary([r for r in rows if r["variant"] == v]) for v in ("swa", "hca")
    }
    return {
        "by_variant": result,
        "by_route": {
            f"{v}_{route}": summary(group)
            for v in result
            for route in ("direct", "split")
            if (group := [r for r in rows if (r["variant"], r["route"]) == (v, route)])
        },
        "worst_reference_abs": max(r["max_abs"] for r in raw["rows"]),
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["suite", "profile", "freeze", "score"])
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--primitives", type=Path, default=RAW)
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--observations", type=Path, default=OBS)
    a = p.parse_args()
    if a.action == "suite" and not a.archive:
        p.error("suite requires --archive pointing to the B200 HCA parquet")
    persist(
        a.out,
        {
            "suite": lambda: suite(a.archive),
            "profile": lambda: profile(a.primitives),
            "freeze": freeze,
            "score": lambda: score(a.lock, a.observations),
        }[a.action](),
    )
