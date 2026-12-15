"""Frozen per-shape predictions and real Worker evidence for M8.4."""

import gzip
import json
from collections import Counter
from math import isfinite
from statistics import median

from attention_sim import Options, commit_speculative, predict
from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.paths.delta.projection import WEIGHTS
from attention_sim.paths.delta.speculative import KERNELS, PROFILE
from harness.calibration.speculative import RAW, build
from harness.validation.delta_module import MM, errors
from harness.validation.evidence import forecast_digest
from harness.validation.worker_paged_decode import compare, direction_summary

QUERIES = (2, 3, 4, 5, 8)
BATCHES = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 20, 24, 32, 40, 48, 64)


def panel():
    return [(b, 128) for b in BATCHES] + [(b, 512) for b in (2, 8, 16)] + [(b, 2048) for b in (1, 4)]


def prediction(f, q, b, p, *, target="b200", boundary="module", requests=None, trace=False):
    spec = dict(
        family=f,
        phase="speculative",
        execution="vllm_worker",
        boundary=boundary,
        draft_tokens=q - 1,
        target_spec=target,
        requests=requests or [dict(id=str(i), past_tokens=p, query_tokens=q) for i in range(b)],
    )
    y = predict(spec, options=Options(model="resource", trace=trace))
    if y["status"] not in ("estimated", "scenario"):
        raise ValueError(y)
    return y


def forecast(f, q, *, expected=None):
    return forecast_digest(
        [(b, p, prediction(f, q, b, p), prediction(f, q, b, p, boundary="core")) for b, p in panel()], expected
    )


def native(f, q, b, cache):
    mode = cache if cache not in ("last", "mixed") else "hot"
    return predict(
        dict(
            family=f,
            phase="speculative",
            draft_tokens=q - 1,
            cache=mode,
            requests=[
                dict(
                    id=str(i),
                    past_tokens=128,
                    previous_accepted_tokens=q if cache == "last" else i % q + 1 if cache == "mixed" else 1,
                )
                for i in range(b)
            ],
        ),
        options=Options(model="resource"),
    )


def native_forecast(*, expected=None):
    return forecast_digest(
        [
            (f, q, b, mode, native(f, q, b, mode))
            for f in KERNELS
            for q in QUERIES
            for b in (1, 3, 8, 16, 32, 64)
            for mode in ("hot", "cold", "rotating", "last", "mixed")
        ], expected
    )


def verify(s, y, b, q):
    f = y["family"]
    geo = y["geometry"]
    gb = geo["graph_batch"]
    if (s["mode"], s["graphs"], s["gb"], s["m"]) != ("FULL", 1, gb, geo["projection_rows"]):
        raise ValueError("unexpected graph padding")
    if (
        s["cu"] != [min(i, b) * q for i in range(gb + 1)]
        or len(s["previous"]) != gb
        or any(not 1 <= a <= q for a in s["previous"][:b])
    ):
        raise ValueError("invalid prefix metadata")
    slots = s["slots"]
    active = [j for row in slots[:b] for j in row]
    if (
        len(slots) != gb
        or any(len(row) != q for row in slots)
        or len(set(active)) != b * q
        or min(active) <= 0
        or any(any(row) for row in slots[b:])
    ):
        raise ValueError("aliased checkpoint or invalid padding")
    events = s["events"]
    if not events or len({e["stream"] for e in events}) != 1 or events[0]["start"] != 0:
        raise ValueError("invalid stream")
    work = []
    end = busy = 0
    for e in events:
        start, us = e["start"], e["us"]
        if not isfinite(us) or us <= 0 or not isfinite(start) or start < 0:
            raise ValueError("invalid timing")
        busy += max(0, start + us - max(start, end))
        end = max(end, start + us)
        if "splitKreduce" in e["name"]:
            if not work or not work[-1]["name"].startswith(MM):
                raise ValueError("unexpected splitK")
        else:
            work.append(e)
    kda = f == "kda"
    keys = [MM, MM]
    if not kda:
        keys += ["triton_poi_fused_zeros"]
    keys += ["_causal_conv1d_update_kernel", KERNELS[f]]
    if kda:
        keys += ["layer_norm_gated_fwd_kernel"]
    keys += [MM]
    for key, e in zip(keys, work, strict=True):
        if not (e["name"].startswith(key) if key == MM else key in e["name"]):
            raise ValueError((key, e["name"]))
        if key == KERNELS[f]:
            if e["grid"] != geo["grid"] or e["block"] != [32 if kda else 256, 1, 1]:
                raise ValueError("core geometry changed")
            core = e["us"]
        if key == "_causal_conv1d_update_kernel":
            if e["grid"] != [gb, 144 if kda else 32, 1]:
                raise ValueError("conv geometry changed")
            conv = e["us"]
    return dict(core=core, module=end, busy=busy, conv=conv)


def audit(doc, controls=False):
    f, q, meta = doc["family"], doc["q"], doc["meta"]
    (cache,) = meta["cache"].values()
    h, dim = (96, 36864) if f == "kda" else (32, 8192)
    size = h * 65536 + (q + 2) * dim * 2
    if (
        doc["vllm"] != "0.32.0"
        or doc["device"] != "b200"
        or meta["recovery"]
        or cache["dtype"] != "(torch.bfloat16, torch.float32)"
        or cache["block_size"] != 8192
        or cache["bytes_per_page"] != size
        or meta["weights"] != [list(w) for w in WEIGHTS[f].values()]
        or meta["layout"]
        != [[[q + 2, dim], [size // 2, dim, 1]], [[h, 128, 128], [size // 4, 16384, 128, 1]]]
    ):
        raise ValueError("unexpected Worker configuration")
    if doc["forecast"] != forecast(f, q, expected=doc["forecast"]):
        # Old observations carry a full pre-compression prediction digest.
        # Reconstruct that forecast before rescoring the same raw worker calls.
        from harness.validation.delta_reference import frozen
        with frozen():
            if doc["forecast"] != forecast(f, q, expected=doc["forecast"]):
                raise ValueError("stale forecast")
    rows = []
    cases = [(3, 128), (8, 128), (16, 128)] if controls else panel()
    for (b, p), row in zip(cases, doc["rows"], strict=True):
        if (b, p) != (row["b"], row["p"]) or len(row["samples"]) != 5:
            raise ValueError("missing configuration")
        y = prediction(f, q, b, p)
        core = prediction(f, q, b, p, boundary="core")
        if core["latency_us"] != y["core_us"]:
            raise ValueError("inconsistent core")
        times = []
        counts = Counter()
        for pair in row["samples"]:
            first, second = pair
            try:
                measurements = [verify(s, y, b, q) for s in pair]
            except ValueError as exc:
                raise ValueError(f"{f} {b=} {p=} {q=} {exc}") from exc
            if first["slots"] != second["slots"] or first["previous"][:b] != [1] * b:
                raise ValueError("slot mapping changed across consecutive verification rounds")
            take = second["previous"][:b]
            if controls and set(take) != {1, q}:
                raise ValueError("control failed to exercise mixed offsets")
            counts.update(take)
            requests = commit_speculative(y, {str(i): n for i, n in enumerate(take)})
            z = prediction(f, q, b, p, requests=requests, trace=True)
            if z["latency_us"] != y["latency_us"] or [r["read_slot"] + 1 for r in z["state_events"]] != take:
                raise ValueError("accepted prefix mismatch")
            for i, event in enumerate(z["state_events"]):
                if (
                    event["conv_offset"] != take[i] - 1
                    or event["read_version"] != p + take[i]
                    or second["slots"][i][event["read_slot"]] != first["slots"][i][take[i] - 1]
                ):
                    raise ValueError("state or convolution history selection changed")
            times.append({key: median(t[key] for t in measurements) for key in measurements[0]})
        rows.append(
            dict(
                family=f,
                b=b,
                p=p,
                q=q,
                accepted=dict(sorted(counts.items())),
                predicted=dict(
                    core=y["core_us"],
                    module=y["latency_us"],
                    busy=y["latency_us"],
                    conv=y["service_us"]["conv"],
                ),
                samples={k: [r[k] for r in times] for k in times[0]},
                parameters={k: len(v) for k, v in y["parameters"].items()},
                total=y["calibrated_parameters"],
                new=y["new_calibrated_parameters"],
                core_count=core["calibrated_parameters"],
            )
        )
    return rows


def metrics(rows, key):
    return errors([dict(resource=r["predicted"][key], actual=median(r["samples"][key])) for r in rows])


def directions(rows, key):
    by = {(r["b"], r["p"], r["q"]): r for r in rows}
    pairs = []
    for (b, p, q), r in by.items():
        for axis, b2, q2 in [("batch", b * 2, q), ("length", b, 2 * q), ("workset", 4 * b, q)]:
            t = by.get((b2, p, q2))
            if not t:
                continue
            if axis == "workset":
                h = 96 if r["family"] == "kda" else 32
                if not b * q * h * 65536 <= target_specs()["b200"]["l2_bytes"] < b2 * q * h * 65536:
                    continue
            pairs.append(
                dict(
                    axis=axis,
                    b=b,
                    p=p,
                    q=q,
                    to=[b2, q2],
                    **compare(
                        r["samples"][key],
                        t["samples"][key],
                        {key: r["predicted"][key]},
                        {key: t["predicted"][key]},
                    ),
                )
            )
    return dict(
        **direction_summary(pairs, key),
        by_axis={
            a: direction_summary([r for r in pairs if r["axis"] == a], key)
            for a in ("batch", "length", "workset")
        },
        pairs=pairs,
    )


def read_worker(root, f, q, controls=False):
    name = "mixed_" + f if controls else f + str(q)
    with gzip.open(root / (name + ".json.gz")) as file:
        doc = json.load(file)
    if (doc["family"], doc["q"]) != (f, q):
        raise ValueError("wrong worker evidence")
    return audit(doc, controls)


def native_score(root):
    doc = json.loads((root / "native.json").read_text())
    if (doc["device"], doc["vllm"], doc["forecast"]) != ("NVIDIA B200", "0.32.0", native_forecast(expected=doc["forecast"])):
        raise ValueError("stale native evidence")
    cases = [(f, q, b) for f in KERNELS for q in QUERIES for b in (1, 3, 8, 16, 32, 64)]
    groups = {}
    comparisons = {f: [] for f in KERNELS}
    for (f, q, b), row in zip(cases, doc["rows"], strict=True):
        if (row["family"], row["q"], row["b"]) != (f, q, b) or row["pools"] < 2:
            raise ValueError("unexpected native case")
        for mode in ("hot", "cold", "rotating", "last", "mixed"):
            samples = row["samples"][mode]
            if len(samples) != 5 or any(not isfinite(x) or x <= 0 for x in samples):
                raise ValueError("invalid native sample")
            groups.setdefault(f + "_" + mode, []).append(
                dict(actual=median(samples), resource=native(f, q, b, mode)["latency_us"])
            )
        for mode in ("cold", "rotating"):
            pair = compare(
                row["samples"]["hot"],
                row["samples"][mode],
                {"core": groups[f + "_hot"][-1]["resource"]},
                {"core": groups[f + "_" + mode][-1]["resource"]},
            )
            comparisons[f].append(dict(b=b, q=q, mode=mode, **pair))
    return {k: errors(v) for k, v in groups.items()}, {
        f: dict(**direction_summary(v, "core"), pairs=v) for f, v in comparisons.items()
    }


def score(root=RAW):
    profile = build(root)
    if profile != read_profile(PROFILE):
        raise ValueError("stale calibration")
    checks = json.loads((root / "check.json").read_text())
    if [(r["family"], r["q"], r["heads"], r["b"], r["rounds"]) for r in checks] != [
        (f, q, h, 4, 4) for f, h in [("kda", 96), ("gdn", 32)] for q in QUERIES
    ]:
        raise ValueError("incomplete FP64 checks")
    for row in checks:
        for key, limit in (("state", 0.00025), ("output", 0.004), ("conv", 0.01)):
            if not 0 <= row["max_abs"][key] <= limit:
                raise ValueError(f"invalid numerical check for {key}")
    timings, cache_directions = native_score(root)
    report = dict(
        profile_id=profile["id"],
        state=checks,
        native=timings,
        cache_directions=cache_directions,
        worker={},
        scenarios={},
        controls={},
    )
    allrows = []
    for f in KERNELS:
        rows = [r for q in QUERIES for r in read_worker(root, f, q)]
        allrows.extend(rows)
        w = report["worker"][f] = dict(rows=rows)
        for key in ("core", "module"):
            w[key] = dict(
                timing=metrics(rows, key),
                by_q={q: metrics([r for r in rows if r["q"] == q], key) for q in QUERIES},
                directions=directions(rows, key),
            )
        w["conv"] = metrics(rows, "conv")
        w["busy"] = metrics(rows, "busy")
        w["counts"] = {
            k: [min(v), max(v)]
            for k in ("core_count", "new", "total", "module", "shared", "gemm_selected")
            for v in [[r[k] if k in r else r["parameters"][k] for r in rows]]
        }
        w["passed"] = w["conv"]["passed"] and all(
            w[k]["timing"]["passed"]
            and all(z["n"] >= 24 and z["passed"] for z in w[k]["by_q"].values())
            and all(z["passed"] for z in w[k]["directions"]["by_axis"].values())
            for k in ("core", "module")
        )
        report["scenarios"][f] = {
            target: prediction(f, 4, 16, 128, target=target)["latency_us"]
            for target in ("b200", "b300", "dv100p", "dv105")
        }
        controls = read_worker(root, f, 4, True)
        report["controls"][f] = dict(
            rows=controls, core=metrics(controls, "core"), module=metrics(controls, "module")
        )
    report["overall"] = {k: metrics(allrows, k) for k in ("core", "module", "busy")}
    report["passed"] = all(
        item["passed"]
        for group in ("worker", "native", "cache_directions")
        for item in report[group].values()
    )
    return report


def latency_passed(report):
    return all(w[k]["timing"]["passed"] and all(z["n"] >= 24 and z["passed"] for z in w[k]["by_q"].values())
               for w in report["worker"].values() for k in ("core", "module"))


if __name__ == "__main__":
    import argparse

    from harness.native import persist

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out")
    a = cli.parse_args()
    result = score()
    if a.out:
        persist(a.out, result)
    for f, w in result["worker"].items():
        for key in ("core", "module"):
            print(f, key, w[key]["timing"], w[key]["directions"]["by_axis"])
        print(f, w["counts"], "conv", w["conv"])
        print("controls", [(r["b"], r["accepted"]) for r in result["controls"][f]["rows"]])
    print("overall", result["overall"], "scenarios", result["scenarios"], "passed", result["passed"])
