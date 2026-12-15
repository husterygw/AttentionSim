"""Paired B200 validation. Calibration never consumes native or verification timings."""

import argparse
import json
from collections import defaultdict
from statistics import median

from attention_sim import Options, predict
from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.dense import paged
from attention_sim.paths.sm100 import runtime_profile
from harness.calibration import v41_replay as calibration
from harness.calibration.paged_pipeline import calibrate
from harness.validation import v41_replay as replay
from harness.validation import worker_paged_fp8 as pg
from harness.validation.dsa_resource import percentiles
from harness.validation.m7 import RAW, REPORTS, read
from harness.validation.worker_paged_decode import direction_summary

DATA = RAW / "compact"
OUTPUT = REPORTS / "audit/compact.json"
OPTIONS = Options(model="resource")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def latency(errors, primitive=False):
    q = percentiles(errors)
    passed = (
        q["p50"] <= 10 and q["p90"] <= 20
        if primitive
        else q["p50"] < 15 and q["p90"] < 30
    )
    return dict(n=len(errors), **q, passed=passed)


def group_metrics(groups, *, primitive=False):
    return {key: latency(rows, primitive) for key, rows in groups.items()}


def native(name):
    lock, observed, stages = [
        read(DATA / f"{name}{suffix}.json") for suffix in ("", "_native", "_stages")
    ]
    for data, mode in ((observed, "holdout"), (stages, "probe")):
        check(
            data["protocol"] == f"v41_{name}_{mode}"
            and data["device"] == "NVIDIA B200"
            and data["vllm"] == "0.32.0"
            and data["frozen_id"] == lock["id"],
            "worker evidence changed",
        )
    check(observed["config"] == stages["config"], "worker config changed")
    keys = ("lengths", "hit") if name == "replay" else ("past", "roles")
    for predicted, actual, probe in zip(
        lock["rows"], observed["rows"], stages["rows"], strict=True
    ):
        check(
            all(predicted[k] == actual[k] == probe[k] for k in keys),
            "holdout order changed",
        )
    return lock, observed, stages


def replay_report(hw):
    model = replay.model
    lock, native_rows, stages = native("replay")
    original = read(REPORTS / "v41_replay/frozen.json")
    probes = read(RAW / "v41_replay/probes.json")
    current = read_profile(model.PROFILE)
    check(
        current == calibration.build(probes), "rates differ from stage-only calibration"
    )
    seen = {
        (tuple(r["lengths"]), r["hit"])
        for doc in (original, probes)
        for r in doc["rows"]
    }
    errors = defaultdict(list)
    for row in stages["rows"]:
        check((tuple(row["lengths"]), row["hit"]) not in seen, "reused replay shape")
        req = model.requests(calibration.spec(row["lengths"], row["hit"]))
        step = row["steps"][-1]
        calibration.topology(req, model.layout(req, current["schedule"]), step)
        for path in ("native", "control"):
            if not step[path]:
                continue
            check(not step[path]["samples"], "stage probe contains whole-graph timings")
            services = model.estimate(req, current, hw, control=path == "control")[
                "service_us"
            ]
            for key, value in services.items():
                errors[key.split(".")[-1]].append(
                    100 * abs(value / median(step[path]["services"][key]) - 1)
                )
    result = dict(stages=group_metrics(errors, primitive=True))
    for name, frozen, data in (
        ("primary", original, read(RAW / "v41_replay/holdout.json")),
        ("fresh", lock, native_rows),
    ):
        check(data["frozen_id"] == frozen["id"], "wrong replay panel")
        rows = []
        for row in frozen["rows"]:
            case = calibration.spec(row["lengths"], row["hit"])
            forecast = model.estimate(model.requests(case), current, hw, trace=True)
            check(
                predict(case, options=OPTIONS)["latency_us"] == forecast["latency_us"],
                "public drift",
            )
            rows.append(dict(row, forecast=forecast))
        score = replay.score_rows(dict(frozen, rows=rows), data)
        after = dict(errors=score["errors"], directions=score["directions"])
        for key, values in after["errors"].items():
            for q, limit in (("p50", 15), ("p90", 30)):
                check(values[q] < limit, f"{name}/{key}/{q}")
        check(
            all(after["directions"][k]["passed"] for k in ("trim", "prefix")),
            "replay direction",
        )
        result[name] = after
    for k in ("prep", "gather", "scatter", "core", "output", "kv_only"):
        check(result["stages"][k]["passed"], k)
    return result


def pipeline_report():
    table = read_profile(paged.PIPELINE)
    raw = read(DATA / "pipeline.json")
    check(
        table == calibrate(runtime_profile()) and raw["profile_id"] == table["id"],
        "pipeline drift",
    )
    first = {r["ctas"]: r for r in raw["rows"] if r["tiles"] == 1}
    results = defaultdict(list)
    for row in raw["rows"]:
        c, t = row["ctas"], row["tiles"] - 1
        if not t:
            continue
        ref = (
            max(median(row[k]) - median(first[c][k]) for k in ("pipe", "stats"))
            * paged.Q_TILE
            / 128
        )
        estimate = paged.steady_us(t, table["anchors"][str(c)])
        results[str(c)].append(100 * abs(estimate / ref - 1))
    stats = {c: latency(errors, True) for c, errors in results.items()}
    check(
        stats.keys() == table["anchors"].keys()
        and all(x["passed"] for x in stats.values()),
        "pipeline gate",
    )
    return stats


def paged_report(hw):
    lock = read(DATA / "paged.json")
    primary = read(REPORTS / "worker_paged_fp8/frozen.json")
    previous = {
        (r["b"], r["p"])
        for doc in (
            primary,
            read(RAW / "closure/paged.json"),
        )
        for r in doc["rows"]
    }
    previous.update(map(tuple, read(DATA / "excluded_shapes.json")["shapes"]))
    check(
        not any((r["b"], r["p"]) in previous for r in lock["rows"]),
        "reused paged shape",
    )
    check(
        read_profile(paged.PIPELINE)["anchors"]["128"]
        == {k: v for k, v in lock["params"].items() if k != "delta"},
        "pipeline differs from frozen candidate",
    )
    result = {}
    for name, sources in (
        (
            "primary",
            [read(RAW / f"worker_paged_fp8/native_{k}.json") for k in pg.VARIANTS],
        ),
        ("closure", [read(RAW / f"closure/{k}.json") for k in pg.VARIANTS]),
        ("fresh", [read(DATA / f"{k}.json") for k in pg.VARIANTS]),
    ):
        groups, rows = defaultdict(list), {}
        for data in sources:
            kind = data["precision"]
            if name == "fresh":
                check(data["forecast_id"] == lock["id"], "unbound paged holdout")
            for item in data["rows"]:
                x = item["case"]
                uid, b, length = x["id"], x["b"], x["p"] + 1
                case = pg.case_spec(kind, b, length)
                new = predict(case, options=OPTIONS)
                check(
                    item["vllm"] == "0.32.0" and x["cache"] == kind,
                    "worker route changed",
                )
                if name == "fresh":
                    f = lock["predictions"][uid]
                    check(
                        f["pipe"] == new["latency_us"],
                        "paged prediction drift",
                    )
                times = []
                for pages, (step,) in zip(
                    item["decode_pages"], item["samples"], strict=True
                ):
                    pg.topology(step["core"]["timeline"], new)
                    explicit = predict(
                        pg.case_spec(kind, b, length, pages=pages["rows"]),
                        options=OPTIONS,
                    )
                    check(
                        step["graph_launches"] == 1
                        and pages["lengths"] == [length] * b
                        and new["traffic"] == explicit["traffic"],
                        "worker page layout changed",
                    )
                    times.append(step["core"]["busy_us"])
                check(len(times) == 3, "paged repeat count")
                groups[kind].append(100 * abs(new["latency_us"] / median(times) - 1))
                rows[uid] = dict(case=x, core_us=times, predicted_us=new["latency_us"])
        pairs = pg.native_pairs(rows)
        directions = {
            k: direction_summary([p for p in pairs if p["kind"] == k], "resource")
            for k in ("shape", "bf16_to_fp8")
        }
        result[name] = dict(errors=group_metrics(groups), directions=directions)
        check(
            len(rows) == 48
            and all(x["passed"] for x in result[name]["errors"].values())
            and all(v["passed"] for v in directions.values()),
            "paged worker gate",
        )
    controls = {}
    for b, k in [
        *primary["cache_cases"],
        *(point for edge in primary["page_edges"] for point in edge),
    ]:
        controls[f"b{b}-k{k}"] = {
            s: predict(pg.case_spec("fp8", b, k, state=s), options=OPTIONS)
            for s in paged.CACHE_STATES
        }
    _, pairs = pg.controlled_pairs(
        dict(primary, controls=controls), read(RAW / "worker_paged_fp8/controls.json")
    )
    result["controls"] = {
        k: direction_summary([p for p in pairs if p["kind"] == k], "resource")
        for k in ("cache", "page_edge")
    }
    check(result["controls"]["cache"]["passed"], "cache intervention regression")
    return result


def report():
    hw = load_resource()
    return dict(
        pipeline=pipeline_report(),
        paged=paged_report(hw),
        replay=replay_report(hw),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = json.dumps(report(), sort_keys=True, allow_nan=False, indent=2) + "\n"
    if args.check:
        check(OUTPUT.read_text() == content, "stale compact service report")
    else:
        OUTPUT.write_text(content)
    print(OUTPUT)
