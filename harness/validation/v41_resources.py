"""Release check for the fixed-budget single-layer resource model."""

import argparse
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.deepseek_v41 import resources as model
from harness.calibration.v41_resources import DATA, RAW, build
from harness.calibration.v41_worker_module import spec
import itertools
from harness.validation.dsa_resource import percentiles
from harness.validation.worker_paged_decode import compare, direction_summary

PANEL = RAW / "v41_layout"

from harness.validation.m7 import REPORTS, read
from microbench.v41_layout import BUDGET, check_config, save
from microbench.v41_worker_module import ROLES

OUTPUT = REPORTS / "audit/v41_resources.json"


CONTEXT = ((0, 2), (1, 5), (6, 8), (7, 9), (10, 11), (12, 13))
BATCH = ((2, 21), (3, 23), (6, 17), (8, 14), (12, 22))
ROLE_PAIRS = (
    ("swa", "c2_reuse"),
    ("c2_reuse", "c2_full_state"),
    ("c2_reuse", "c2_full_publish"),
    ("c1_reuse", "c1_reindex"),
    ("c1_reindex", "c1_full"),
)


def independent():
    for n in (42, 162, 514, 1026, 1822, 4066, 7974):
        for b in (1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 20, 23, 24, 25, 28, 31, 32):
            if (n + 2) * b > BUDGET:
                continue
            yield {"past": [n] * b, "roles": list(ROLES)}
            if b in (1, 2, 4, 8, 16, 24, 32):
                yield {"past": [n + 1] * b, "roles": ["c2_full"]}
    for b in (3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32):
        yield {"past": [1206 - 157 * (i % 8) for i in range(b)], "roles": list(ROLES)}


def freeze(p):
    hw = load_resource()
    old = inputs()
    used = {
        tuple(r["past"])
        for doc in (
            old,
            read(RAW / "v41_module/probes.json"),
            read(RAW / "v41_module/worker.json"),
            read(RAW / "v41_padding/stages.json"),
        )
        for r in doc["rows"]
    }
    for f in ("v41_indexer/probes", "v41_compressor/probes"):
        used.update(
            tuple(x["past_tokens"] for x in r["spec"]["requests"])
            for r in read(RAW / (f + ".json"))["rows"]
        )
    used.update(
        (r["past"],) * r["batch"] for r in read(RAW / "v41_decode/probe.json")["rows"]
    )
    rows = []
    for entry in independent():
        shape = tuple(entry["past"])
        if shape in used or len(shape) * (max(shape) + 1) > BUDGET:
            raise ValueError(f"invalid new shape {shape}")
        used.add(shape)
        preds = {}
        for role in entry["roles"]:
            out = model.predict(spec(role, shape), hw, profile=p)
            preds[role] = out["latency_us"]
        rows.append(dict(entry, forecasts=preds))
    return {
        "profile_id": p["id"],
        "tokens": BUDGET,
        "reference": old["id"],
        "rows": rows,
        "panels": {"independent": {"rows": rows}},
    }


def observe(doc):
    stats = defaultdict(list)
    observations = {}
    for row in doc["rows"]:
        for role, data in row["native"].items():
            past = data["past"]
            w = data["witness"]
            for k in ("sm_mhz", "mem_mhz", "power_mw", "temp_c"):
                stats[k].append(w[k])
            ratio = model.layer.parse(spec(role, past), doc["graph_batches"])[0].ratio
            if len(w["swa_pages"]) != len(past) or not all(w["swa_pages"]):
                raise ValueError("unverified SWA layout")
            visits = 0
            if ratio:
                block = 128 // ratio
                for n, pages, ids in zip(past, w["pages"], w["indices"], strict=True):
                    visible = (n + 1) // ratio
                    if (
                        len(ids) != min(visible, 512)
                        or len(set(ids)) != len(ids)
                        or any(i < 0 or i >= visible for i in ids)
                        or len(pages) != (visible + block - 1) // block
                    ):
                        raise ValueError("invalid native Top-K record")
                    visits += sum(
                        len({pages[i // block] for i in ids[j : j + 64]})
                        for j in range(0, len(ids), 64)
                    )
                stats["compressed_tile_pages_per_row"].append(visits / len(past))
            if len(set(past)) == 1:
                observations[role, len(past), past[0]] = {
                    "us": median(data["samples_us"]),
                    "pages": digest([w["swa_pages"], w.get("pages")]),
                    "topk": digest(w.get("indices", [])),
                    "visits": visits,
                }
    return observations, {
        k: {"min": min(v), "median": median(v), "max": max(v)} for k, v in stats.items()
    }


def aggregate(panels, key):
    result = {}
    for label in sorted({k for p in panels.values() for k in p[key]}):
        records = [p[key][label] for p in panels.values() if label in p[key]]
        result[label] = {
            arm: {
                k: sum(r[arm][k] for r in records)
                for k in ("correct", "decisive", "unresolved")
            }
            for arm in records[0]
        }
    return result


def metrics(values):
    return dict(n=len(values), **percentiles(values))


def errors(points):
    return {
        name: {
            arm: metrics([100 * abs(v[arm] / ref - 1) for v, ref in rows])
            for arm in rows[0][0]
        }
        for name, rows in points.items()
    }


def contrasts(points):
    out = {}
    for axis, pairs in points.items():
        directions = {}
        for arm in pairs[0]["predicted_delta_us"]:
            verdict = direction_summary(pairs, arm)
            if not verdict["decisive"]:
                verdict["passed"] = None
            directions[arm] = dict(
                verdict,
                unresolved=sum(
                    x["decisive"] and abs(x["predicted_delta_us"][arm]) <= x["noise_us"]
                    for x in pairs
                ),
            )
        out[axis] = directions
    return out


def score_panel(name, obs, profile, primary, predictions):

    values = defaultdict(list)
    cases = {}
    changes = defaultdict(list)
    if (
        obs["protocol"] != "v41_module_holdout"
        or obs["graph_batches"] != profile["graph_batches"]
        or obs["vllm"] != "0.32.0"
        or obs["device"] != "NVIDIA B200"
        or obs["config"] != model.layer.DIMENSIONS
    ):
        raise ValueError("worker changed")
    for j, r in enumerate(obs["rows"]):
        past = r["past"]
        for role in r["roles"]:
            o = r["native"][role]
            d, mode, _ = model.layer.parse(spec(role, past), profile["graph_batches"])
            route = model.layer.route(d, mode)
            pred = predictions[j][role]
            samples = o["samples_us"]
            if (
                o["graph_batch"] != d.graph_batch
                or sorted(o["past"]) != sorted(past)
                or len(samples) != 7
            ):
                raise ValueError("unexpected worker graph")
            if name == "primary":
                q = primary[j]
                if not q["primary"] and role != "c2_full":
                    cases[route, q["shape"], "publish"] = samples, pred, d.graph_batch
                    continue
                key = (route, q["shape"])
            else:
                key = (route, len(past), past[0])
            values[route].append((pred, median(samples)))
            if name == "primary" or len(set(past)) == 1:
                cases[key] = samples, pred, d.graph_batch

    def pair(axis, x, y):
        a, t, m = cases[x]
        b, u, h = cases[y]
        if axis == "batch" and m == h:
            axis = "same_padding"
        comparison = compare(a, b, t, u)
        changes[axis].append(comparison)
        if axis == "same_padding" and x[1] + 1 == y[1] == m:
            changes["last_row_subset"].append(comparison)

    if name == "primary":
        for route in values:
            for axis, family in (("context", CONTEXT), ("batch", BATCH)):
                for a, b in family:
                    pair(axis, (route, a), (route, b))
        for i in range(len(primary) // 2):
            if i % 3 != 1:
                pair("parity", ("c2_full_state", i), ("c2_full_publish", i))
            for a, b in ROLE_PAIRS:
                x = (a, i, "publish") if b == "c2_full_publish" else (a, i)
                pair("role", x, (b, i))
    else:
        by_batch = defaultdict(list)
        for role, b, n in cases:
            key = (role, b, n)
            if n % 2 == 0:
                by_batch[role, n].append(b)
            if role == "c2_full_state" and ("c2_full_publish", b, n + 1) in cases:
                pair("parity", key, ("c2_full_publish", b, n + 1))
            if name == "fresh":
                for x, y in ROLE_PAIRS:
                    if role == x and (y, b, n) in cases:
                        pair("role", key, (y, b, n))
        for (role, n), sizes in by_batch.items():
            sizes.sort()
            for a, b in itertools.pairwise(sizes):
                if (name == "fresh" and not obs.get("round")) or b == a + 1:
                    pair("batch", (role, a, n), (role, b, n))
        if name == "fresh":
            lengths = defaultdict(list)
            for role, b, n in cases:
                lengths[role, b].append(n)
            for (role, b), seq in lengths.items():
                seq.sort()
                for a, z in itertools.pairwise(seq):
                    pair("context", (role, b, a), (role, b, z))
    all_roles = [point for group in values.values() for point in group]
    return {
        "overall": errors({"module": all_roles})["module"],
        "latency": errors(values),
        "directions": contrasts(changes),
    }


def inputs():
    doc = read(PANEL / "cases.json")
    return dict(
        doc,
        id=doc["source_id"],
        rows=[r for panel in doc["panels"].values() for r in panel["rows"]],
    )


def sensitivity(parsed, work, p, inv):
    """Perturb each scalar on the same geometry. No graph or layout switches."""

    def run():
        y = model.services(parsed, work, p["parameters"], inv)
        return y, model.layer.schedule(y, parsed[1], {})[1].makespan_us

    t, base = run()
    active = []
    critical = []
    for group, values in p["parameters"].items():
        for k, v in values.items():
            try:
                values[k] = v * 1.0001
                other, latency = run()
            finally:
                values[k] = v
            field = group + "." + k
            if not isclose(base, latency, rel_tol=1e-12, abs_tol=1e-12):
                critical.append(field)
                active.append(field)
            elif any(
                not isclose(a, other[name], rel_tol=1e-12, abs_tol=1e-12)
                for name, a in t.items()
            ):
                active.append(field)
    return base, active, critical


def stages(p, inv):
    raw = read(PANEL / "probe.json")
    if raw["frozen_id"] != inputs()["id"]:
        raise ValueError("unbound stage observations")
    errors = defaultdict(list)
    for row in raw["rows"]:
        for role, x in row["native"].items():
            parsed = model.layer.parse(spec(role, row["past"]), p["graph_batches"])
            w = model.geometry(parsed, p, inv)
            t = model.services(parsed, w, p["parameters"], inv)
            s = model.layer.schedule(t, parsed[1], {})[1].intervals
            a = x["consumer"]
            # Same stage boundaries as the independent consumer trace.
            spans = {
                "input": s["norm"].start_us,
                "norm": t["norm"],
                "prepare": s["indexer" if "indexer" in s else "core"].start_us
                - s["norm"].end_us,
                "core": t["core"],
                "output": t["output_grouped"] + t["output_b"],
            }
            if "indexer" in t:
                spans["indexer"] = t["indexer"]
                spans["index_to_core"] = t["index_to_core"]
            for k, v in spans.items():
                errors[k].append(100 * abs(v / a[k] - 1))
    return {k: metrics(v) for k, v in errors.items()}


def evaluate(profile, lock, native, *, fresh=False):
    inv = load_resource()["inventory"]
    check_config(native["worker"], BUDGET)
    if (
        native["frozen_id"] != lock["id"]
        or lock["tokens"] != BUDGET
        or native["trial"] is not None
    ):
        raise ValueError("unbound module evaluation")
    if fresh and (
        lock["profile_id"] != profile["id"] or digest(freeze(profile)) != lock["id"]
    ):
        raise ValueError("fresh forecast changed")
    _, telemetry = observe(native)
    primary = inputs()["primary"]
    points = defaultdict(list)
    hist = defaultdict(Counter)
    critical = Counter()
    use = Counter()
    panels = {}
    largest = {}
    j = 0
    for name, panel in lock["panels"].items():
        rows = panel["rows"]
        observed = native["rows"][j : j + len(rows)]
        predictions = []
        for i, (r, o) in enumerate(zip(rows, observed, strict=True)):
            if (
                o["past"] != r["past"]
                or o["roles"] != r["roles"]
                or set(o["native"]) != set(r["roles"])
            ):
                raise ValueError("reordered native observations")
            j += 1
            forecast = {}
            for role in r["roles"]:
                parsed = model.layer.parse(
                    spec(role, r["past"]), profile["graph_batches"]
                )
                d, mode, _ = parsed
                work = model.geometry(parsed, profile, inv)
                route = model.layer.route(d, mode)
                value, fields, keys = sensitivity(parsed, work, profile, inv)
                hist[route][str(len(fields))] += 1
                critical[str(len(keys))] += 1
                use.update(fields)
                if len(fields) > largest.get("count", -1):
                    largest = {
                        "count": len(fields),
                        "fields": fields,
                        "critical": keys,
                        "role": role,
                        "past": r["past"],
                    }
                if fresh and r["forecasts"][role] != value:
                    raise ValueError("new prediction changed after freeze")
                forecast[role] = {"resources": value}
                samples = o["native"][role]["samples_us"]
                if len(samples) != 7 or not all(isfinite(x) and x > 0 for x in samples):
                    raise ValueError("invalid native timing")
                if name != "primary" or primary[i]["primary"] or role == "c2_full":
                    points[route].append((forecast[role], median(samples)))
            predictions.append(forecast)
        kind = name if name in ("primary", "closure", "compact") else "fresh"
        subset = dict(native, rows=observed, frozen_id=panel.get("source", lock["id"]))
        scores = score_panel(kind, subset, profile, primary, predictions)
        panels[name] = {
            "latency": {k: v["resources"] for k, v in scores["latency"].items()},
            "directions": {
                k: {"resources": v["resources"]}
                for k, v in scores["directions"].items()
            },
        }
    if j != len(native["rows"]) or j != len(lock["rows"]):
        raise ValueError("panel size mismatch")
    scores = errors(
        {**points, "overall": [x for rows in points.values() for x in rows]}
    )
    return {
        "native_id": native["id"],
        "lock_id": lock["id"],
        "errors": scores,
        "panels": panels,
        "directions": aggregate(panels, "directions"),
        "telemetry": telemetry,
        "counts": {
            "calls": critical.total(),
            "by_route": hist,
            "critical": critical,
            "largest": largest,
            "used": use,
            "min": min(int(k) for h in hist.values() for k in h),
        },
    }


def gates(p, results):
    count = sum(map(len, p["parameters"].values()))
    failures = []
    expected = {
        "swa",
        "c1_full",
        "c1_reuse",
        "c1_reindex",
        "c2_full_state",
        "c2_full_publish",
        "c2_reuse",
        "overall",
    }
    for label, data in results.items():
        if set(data["errors"]) != expected:
            raise ValueError("missing route")
        for name, arms in data["errors"].items():
            r = arms["resources"]
            if not (r["p50"] < 15 and r["p90"] < 30):
                failures.append(label + "/" + name)
        if data["counts"]["largest"]["count"] > 22:
            failures.append(label + "/budget")
    return {
        "passed": not failures and count <= 22,
        "failures": failures,
        "stored": count,
        "diagnostics_only": ["stages", "directions", "bottleneck"],
    }


def scenarios(p):
    """Report the two memory policies on known fixed graph boundaries."""
    from attention_sim.hardware.migration.resource import (
        POLICIES,
        check_target,
        target_specs,
    )

    hw = load_resource()
    specs = target_specs()
    examples = {}
    for role in ROLES:
        for past in ([516, 516], [1918] * 15, [777] * 32):
            req = spec(role, past)
            base = model.predict(req, hw, profile=p)
            estimates = {}
            for name in ("b300", "dv100p", "dv105"):
                dst = specs[name]
                check_target(dst, smem=230400 if req["compress_ratio"] else 228352)
                estimates[name] = {
                    policy: model.scenario(
                        req, hw, specs["b200"], dst, policy, profile=p
                    )["latency_us"]
                    for policy in POLICIES
                }
            examples[f"{role}/{len(past)}/{past[0]}"] = dict(
                b200=base["latency_us"], **estimates
            )
    return {
        "scope": "conditional_same_schedule",
        "specs": specs,
        "latency_us": examples,
    }


def report(p, root=DATA):
    if p != build(root / "hardware.json"):
        raise ValueError("resource profile differs from primitive evidence")
    lock = inputs()
    new = read(root / "lock.json")
    if new["reference"] != lock["id"]:
        raise ValueError("reference panel changed")
    results = {}
    for name, l, path in (("regression", lock, PANEL), ("fresh", new, root)):
        native = read(path / "native.json")
        if name == "regression":
            device = native["uuid"], native["worker"]
        elif device != (native["uuid"], native["worker"]):
            raise ValueError("device or runtime changed")
        results[name] = evaluate(p, l, native, fresh=name == "fresh")
    return dict(
        profile_id=p["id"],
        worker=device[1],
        device=device[0],
        **results,
        gates=gates(p, results),
        transfer=scenarios(p),
        stage_errors=stages(p, load_resource()["inventory"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", action="store_true")
    a = parser.parse_args()
    p = read(a.profile) if a.profile else model.load(load_resource())
    if a.freeze:
        save(a.freeze, freeze(p))
        return
    content = (
        json.dumps(report(p, a.data), sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    if a.check:
        if OUTPUT.read_text() != content:
            raise ValueError("stale V4.1 release audit")
    else:
        (a.out or OUTPUT).write_text(content)


if __name__ == "__main__":
    main()
