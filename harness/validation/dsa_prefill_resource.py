"""Freeze resource and reference forecasts, then compare with native B200 measurements."""
import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.microarch.dsa_prefill_resource import estimate as first_estimate, fused, profiles
from attention_sim.paths.dsa.prefill_core import predict
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_prefill_indexer import RAW, REPORT
from harness.validation.dsa_resource_cases import COUNTS, VARIANTS, operands
from harness.validation.mla_eval import verified


def freeze():
    old = {tuple(r["shape"]) for r in verified(RAW / "prefill_core_holdout.json")["rows"]}
    probes = {(r["batch"], r["length"]) for r in verified(RAW / "prefill_core_primitives.json")["rows"]}
    shapes = [(1, n) for n in (11, 126, 127, 129, 258, 771, 2079, 3001, 4073, 4121, 5937)]
    shapes += [(3, 59), (11, 131), (23, 257), (2, 3501), (3, 2155), (77, 31), (122, 61)]
    if (old | probes).intersection(shapes):
        raise ValueError("fresh shapes overlap earlier core measurements")
    rows = []
    for b, n in shapes:
        spec = problem(b, n)
        rows.append(dict(shape=[b, n], source="fresh", seed=9443 + b + n,
                         curve=predict(spec), prediction=first_estimate(b, n, None, b*n)))
    base, profile = profiles()
    cases = []
    for rows_count in (37, 148, 296):
        for k in COUNTS:
            for variant in VARIANTS:
                _, _, slots = operands(rows_count, k, variant)
                near = float(np.mean(np.abs(np.diff(slots, axis=1)) <= 8))
                estimates = fused([k] * rows_count, np.unique(slots).size, near, base, profile["rates"])
                cases.append(dict(rows=rows_count, k=k, variant=variant, prediction=estimates))
    from attention_sim.microarch import dsa_prefill_resource
    doc = dict(rows=rows, interventions=cases, profile_id=profile["id"], model_sha=sha(dsa_prefill_resource.__file__),
               targets=dict(p50=15, p90=30, min_decisive=20, direction_pct=85),
               noise_rule="max(3% of faster time, three times larger within-case MAD)")
    return dict(doc, id=digest(doc))


def score_times(rows):
    errors = {}
    for actual, predictions in rows:
        for method, p in predictions.items():
            observed = dict(linked=actual["samples_us"], **actual["stages_us"])
            for stage, pred in dict(linked=p["latency_us"], **p["service_us"]).items():
                t = median(observed[stage])
                errors.setdefault(f"{method}/{stage}", []).append(abs(pred / t - 1) * 100)
    return {key: dict(n=len(vals), p50=float(np.percentile(vals, 50)), p90=float(np.percentile(vals, 90)))
            for key, vals in errors.items()}


def directions(lock, actual, row_axis=(37, 148, 296), counts=COUNTS):
    forecasts = {(r["rows"], r["k"], r["variant"]):r["prediction"] for r in lock["interventions"]}
    measured = {(r["rows"], r["k"], r["variant"]):r["samples_us"] for r in actual["rows"]}
    if measured.keys() != forecasts.keys() or len(measured) != len(actual["rows"]):
        raise ValueError("incomplete intervention grid")
    results = []
    for a, samples in measured.items():
        rows, k, variant = a
        pairs = []
        if variant == "ordered":
            pairs += [("order", (rows, k, "shuffle")), ("pages", (rows, k, "pages"))]
        if k + 1 in counts:
            pairs.append(("tile" if k % 128 == 0 else "within_tile", (rows, k+1, variant)))
        if rows != row_axis[-1]:
            pairs.append(("parallel_rows", (row_axis[row_axis.index(rows) + 1], k, variant)))
        for kind, b in pairs:
            t1, t2 = median(samples), median(measured[b])
            mad = max(median(abs(x - median(xs)) for x in xs) for xs in (samples, measured[b]))
            delta = forecasts[b]["attention_us"] - forecasts[a]["attention_us"]
            tol = max(min(t1,t2)*0.03, 3*mad)
            sign = lambda x: 1 if x > tol else -1 if x < -tol else 0
            results.append(dict(kind=kind, a=list(a), b=list(b), delta_us=t2-t1, predicted_delta_us=delta,
                                tolerance_us=tol, observed=sign(t2-t1), predicted=sign(delta)))
    stats = {}
    for key in ("all", "order", "pages", "tile", "within_tile", "parallel_rows"):
        group = [r for r in results if key == "all" or r["kind"] == key]
        decisive = [r for r in group if r["observed"]]
        correct = sum(r["observed"] == r["predicted"] for r in decisive)
        stats[key] = dict(total=len(group), decisive=len(decisive), correct=correct,
                          noise=len(group)-len(decisive), false_moves=sum(bool(r["predicted"]) and not r["observed"] for r in group))
    return dict(summary=stats, pairs=results)


def score(lock, fresh, cases):
    lock, fresh, cases = map(verified, (lock, fresh, cases))
    if fresh["forecast_id"] != cases["forecast_id"] or fresh["forecast_id"] != lock["id"]:
        raise ValueError("wrong forecast ID")
    from attention_sim.microarch import dsa_prefill_resource
    if sha(dsa_prefill_resource.__file__) != lock["model_sha"] or profiles()[1]["id"] != lock["profile_id"]:
        raise ValueError("resource replay differs from frozen model")
    new = []
    for a, f in zip(fresh["rows"], lock["rows"], strict=True):
        if a["shape"] != f["shape"] or a["route"] != "sparse_mqa":
            raise ValueError("inconsistent shape/route")
        new.append((a, dict(curve=f["curve"], resource=f["prediction"])))
    old = []
    for a in verified(RAW / "prefill_core_holdout.json")["rows"]:
        if a["route"] == "sparse_mqa":
            spec = problem(*a["shape"])
            old.append((a, dict(curve=predict(spec), resource=first_estimate(*a["shape"], None, np.prod(a["shape"]).item()))))
    groups = dict(archive=old, fresh=new, fresh_long=[v for v in new if v[0]["shape"][1]>2048])
    doc = dict(forecast_id=lock["id"], measurement_id=fresh["id"], cases_id=cases["id"],
               accuracy={k:score_times(v) for k,v in groups.items()}, directions=directions(lock, cases))
    return dict(doc, id=digest(doc))


def counters(files):
    rows = []
    expected = {f"gather_{tier}_{order}" for tier in ("resident", "streaming")
                for order in ("ordered", "shuffled")}
    expected.update(f"fused_148_{k}_{v}" for k in (128, 129, 512) for v in VARIANTS)
    expected.update(("cache_warm", "cache_cold"))
    expected.update(f"native_1_{n}/{stage}" for n in (127, 3072) for stage in ("attention", "mapping"))
    for f in files:
        with f.open() as stream:
            for row in csv.DictReader(line for line in stream if line.startswith('"')):
                label, _, kernel = row["Kernel Name"].partition("/")
                if label.startswith("native_"):
                    if "head128::sparse_attn_fwd_kernel" in kernel:
                        label += "/attention"
                    elif "index_remap" in kernel:
                        label += "/mapping"
                    else:
                        raise ValueError(f"unexpected native kernel: {kernel}")
                if label not in expected:
                    continue
                metrics = {key: float(row[key]) for key in (
                    "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
                    "dram__bytes_read.sum", "dram__bytes_write.sum",
                    "sm__ops_path_tensor_src_bf16_dst_fp32.sum"
                ) if key in row and row[key] not in ("", "n/a")}
                if not {"dram__bytes_read.sum", "lts__t_sectors_op_read.sum"} <= metrics.keys():
                    raise ValueError(f"missing transaction counters: {label}")
                rows.append(dict(range=label, **metrics))
    if len(rows) != len(expected) or {r["range"] for r in rows} != expected:
        raise ValueError("incomplete or duplicated Nsight Compute ranges")
    doc = dict(rows=rows, source_sha=[sha(f) for f in files])
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "score", "counters"))
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="*", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        if a.files:
            p.error("freeze accepts only an output path")
        result = freeze()
    elif a.action == "score":
        inputs = a.files or [
            REPORT / "prefill_resource_frozen.json",
            RAW / "prefill_resource_holdout.json",
            RAW / "prefill_resource_cases.json",
        ]
        if len(inputs) != 3:
            p.error("score requires a forecast, a native holdout and an intervention file")
        result = score(*inputs)
    else:
        result = counters(a.files)
    persist(a.out, result)
