"""Lock both split endpoints and test latency, delta magnitude and direction separately."""

from statistics import median
from collections import defaultdict
import numpy as np
from harness.validation.paired_split_eval import Models, ROOT, RAW, CAL, read
from harness.validation.grouped_cluster_eval import fmha, measure_splits, stats
from harness.frozen import check_forecast
from harness.native import sha, persist
from attention_sim.hardware.loader import digest
from attention_sim.microarch import page_pipeline
from attention_sim.microarch import paired_split
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.microarch import grouped_merge

SUITE = ROOT / "configs/experiments/page_pipeline.json"
PROFILE = ROOT / "data/profiles/b200/page_pipeline.json"
LOCK = ROOT / "reports/b200/vllm/page_pipeline_frozen.json"
DATA = RAW / "page_pipeline"


class Predictor(Models):
    def __init__(self, path):
        super().__init__(CAL)
        self.ring = read(path)
        if digest({k: v for k, v in self.ring.items() if k != "id"}) != self.ring["id"]:
            raise ValueError("invalid page profile")

    def predict(self, r, budget=None):
        sh, w = r["shape"], r["window"]
        base = grouped_merge.apply(
            vllm_b200.estimate(sh, w, self.base, self.waves, budget),
            sh,
            "bf16",
            self.waves,
            self.merge,
        )
        old = paired_split.estimate(base, sh, w, self.base, self.waves, self.paired)
        new = page_pipeline.estimate(old, sh, w, self.base, self.waves, self.ring)
        return dict(
            grid=old["grid"],
            merge=old["merge"],
            old=old["core_us"],
            new=new["core_us"],
            diagnostics=new.get("page_diagnostics"),
            old_combined=old["combined_us"],
            new_combined=new["combined_us"],
        )


def forecasts(suite, profile):
    model = Predictor(profile)
    suite_obj = read(suite)
    return dict(
        suite_sha256=sha(suite),
        profile_sha256=sha(profile),
        previous_sha256=sha(CAL),
        sources={
            m.__name__: sha(m.__file__)
            for m in [page_pipeline, paired_split, vllm_b200, grouped_merge]
        },
        hardware_id=model.base["id"],
        waves_id=model.waves["id"],
        merge_id=model.merge["id"],
        rows=[dict(r, point=model.predict(r)) for r in suite_obj["holdout"]],
        interventions=[
            dict(r, cohort=label, points=[model.predict(r, b) for b in r["budgets"]])
            for label in ("interventions", "controls")
            for r in suite_obj[label]
        ],
    )


def freeze(suite=SUITE, profile=PROFILE, lock=LOCK):
    persist(lock, forecasts(suite, profile))


def score(
    suite=SUITE,
    profile=PROFILE,
    lock=LOCK,
    holdout=DATA / "holdout.json",
    pairs=DATA / "pairs.json",
    out=ROOT / "outputs/page_pipeline_score.json",
):
    model = Predictor(profile)
    locked = read(lock)
    check_forecast(lock, forecasts(suite, profile), ("sources",))
    details = []
    groups = defaultdict(list)

    def record(label, actual, before, after):
        for key, pred in [("old", before), ("new", after)]:
            groups[label + "/" + key].append(dict(actual_us=actual, predicted_us=pred))

    for cohort, raw, prior in [
        ("blind", holdout, lock),
        (
            "paired",
            RAW / "paired_split/holdout.json",
            ROOT / "reports/b200/vllm/paired_split_frozen.json",
        ),
        ("grouped", RAW / "grouped_holdout.json", ROOT / "reports/b200/vllm/grouped_frozen.json"),
        (
            "decode_io",
            RAW / "decode_io_holdout.json",
            ROOT / "reports/b200/vllm/decode_io_frozen.json",
        ),
        ("general", RAW / "fp8_holdout.json", ROOT / "reports/b200/vllm/fp8_frozen.json"),
    ]:
        obs = read(raw)
        prev = read(prior)
        if obs["frozen_sha256"] != sha(prior) or [r["id"] for r in obs["rows"]] != [
            r["id"] for r in prev["rows"]
        ]:
            raise ValueError("capture mismatch")
        for r, p in zip(obs["rows"], prev["rows"]):
            if any(r[k] != p[k] for k in ["shape", "window", "phase"]):
                raise ValueError("geometry mismatch")
            point = p["point"] if cohort == "blind" else model.predict(r)
            m = r["measurements"]["bf16"]
            if not all(x["check"]["passed"] for x in r["measurements"].values()):
                raise ValueError("numerical mismatch")
            if cohort == "blind":
                route = fmha(m["core"]["launches"])
                if route["grid"] != point["grid"] or "CgaVar" not in route["symbol"]:
                    raise ValueError("route mismatch")
            if cohort == "blind" or cohort == "general":
                fp = model.point(r)["fp8"]
                for boundary in ("core", "combined"):
                    actual_fp = median(r["measurements"]["fp8"][boundary]["samples_us"])
                    record(
                        f"{cohort}/fp8/{boundary}",
                        actual_fp,
                        fp[boundary],
                        fp[boundary],
                    )
            tags = ["all", r["phase"], "MQA" if r["shape"][2] == 1 else "multi_kv"]
            if point["merge"] == "cluster":
                tags.append("split" + str(point["grid"][0]))
            for bound in ("core", "combined"):
                suffix = "" if bound == "core" else "_combined"
                for tag in tags:
                    record(
                        "/".join([cohort, tag, bound]),
                        median(m[bound]["samples_us"]),
                        point["old" + suffix],
                        point["new" + suffix],
                    )
            details.append(
                dict(
                    id=r["id"],
                    cohort=cohort,
                    shape=r["shape"],
                    point=point,
                    actual=m["core"]["us"],
                )
            )
    results = []

    def directions(cases, measure, source_lock):
        obs = read(measure)
        if obs["lock_sha256"] != sha(source_lock):
            raise ValueError("split capture mismatch")
        lookup = {r["id"]: r for r in cases}
        if sorted((r["id"], r["dtype"]) for r in obs["pairs"]) != sorted(
            (r, d) for r in lookup for d in ("fp8", "bf16")
        ):
            raise ValueError("missing endpoints")
        for row in obs["pairs"]:
            if row["dtype"] != "bf16":
                continue
            r = lookup[row["id"]]
            endpoints = r["points"]
            a, b = row["observations"]
            routes = [fmha(x["launches"]) for x in (a, b)]
            expected = [4, 8] if r["cohort"] == "controls" else [2, 4]
            valid = (
                routes[0]["symbol"] == routes[1]["symbol"]
                and "CgaVar" in routes[0]["symbol"]
                and all(
                    path["grid"] == p["grid"] and p["grid"][0] == s
                    for path, p, s in zip(routes, endpoints, expected)
                )
            )
            if [a["budget"], b["budget"]] != r["budgets"] or not all(
                o["check"]["passed"] for o in (a, b)
            ):
                raise ValueError("invalid pair")
            # The resource tuple must remain in the calibrated class on both endpoints.
            if valid and any(
                x.get("block") != routes[0].get("block")
                or x["smem"] != routes[0]["smem"]
                for x in routes
            ):
                valid = False
            tile = max(8, 1 << (r["shape"][1] // r["shape"][2] - 1).bit_length())
            valid = valid and all(
                path.get("block") == [512, 1, 1]
                and path.get("smem") == {8: 174872, 16: 183576, 32: 200984}[tile]
                for path in routes
            )
            act = [median(x["samples_us"]) for x in (a, b)]
            resolved = any(
                np.percentile(x["samples_us"], 90) < np.percentile(y["samples_us"], 10)
                for x, y in ((a, b), (b, a))
            )
            delta = act[1] - act[0]
            entry = dict(
                id=r["id"],
                shape=r["shape"],
                cohort=r["cohort"],
                valid=valid,
                resolved=bool(resolved),
                actual=delta,
                endpoints=act,
                applied=[bool(p["diagnostics"]) for p in endpoints],
            )
            for v in ("old", "new"):
                entry[v] = endpoints[1][v] - endpoints[0][v]
                entry[v + "_endpoints"] = [p[v] for p in endpoints]
            if valid:
                for i, s in enumerate(expected):
                    record(
                        f"{r['cohort']}/split{s}/core",
                        act[i],
                        endpoints[i]["old"],
                        endpoints[i]["new"],
                    )
            results.append(entry)

    if read(pairs)["device"] != read(holdout)["device"]:
        raise ValueError("blind device mismatch")
    directions(locked["interventions"], pairs, lock)
    previous = ROOT / "reports/b200/vllm/paired_split_frozen.json"
    historic = [
        dict(
            r,
            cohort="historical"
            if r["cohort"] == "interventions"
            else "historical_short",
            points=[model.predict(r, b) for b in r["budgets"]],
        )
        for r in read(previous)["interventions"]
    ]
    directions(historic, RAW / "paired_split/pairs.json", previous)
    table = {k: stats(v) for k, v in groups.items()}
    delta_scores = {}
    for label in sorted({r["cohort"] for r in results}):
        rows = [r for r in results if r["cohort"] == label and r["valid"]]
        if not rows:
            raise ValueError("no eligible pairs")
        delta_scores[label] = dict(
            n=len(rows),
            resolved=sum(r["resolved"] for r in rows),
            faster=sum(r["actual"] < 0 for r in rows),
        )
        for v in ("old", "new"):
            errors = [abs(r[v] - r["actual"]) for r in rows]
            delta_scores[label][v] = dict(
                correct=sum(r[v] * r["actual"] > 0 for r in rows),
                p50=float(np.percentile(errors, 50)),
                p90=float(np.percentile(errors, 90)),
            )
    timing = table["blind/all/core/new"]
    a = delta_scores["interventions"]
    b = delta_scores["controls"]
    eight = table["controls/split8/core/new"]
    pass24 = (
        timing["p50"] <= 15
        and timing["p90"] <= 30
        and a["n"] == 24
        and a["new"]["correct"] >= 21
        and a["new"]["p90"] <= 0.7 * a["old"]["p90"]
    )
    pass48 = (
        eight["p50"] <= 15
        and eight["p90"] <= 30
        and b["n"] == 24
        and b["new"]["correct"] >= 21
    )
    # Score the released composition as well: one endpoint of a 4→8 pair
    # can take the new path while the other endpoint remains on the prior model.
    # Deploy only resource classes exercised by the accepted blind cohorts.
    # A failed 4→8 cohort cannot authorize the 4-split end for those groups.
    releases = set()

    def coord(shape, grid):
        b, h, g, _, _ = shape
        return (b * g, max(8, 1 << (h // g - 1).bit_length()), grid[0])

    if pass24:
        releases.update(
            coord(r["shape"], r["point"]["grid"])
            for r in locked["rows"]
            if r["point"]["diagnostics"]
        )
    for r in locked["interventions"]:
        accepted = pass48 if r["cohort"] == "controls" else pass24
        if accepted:
            releases.update(
                coord(r["shape"], p["grid"]) for p in r["points"] if p["diagnostics"]
            )
    released_timings = defaultdict(list)
    for row in details:
        point = row["point"]
        use = (
            point["merge"] == "cluster"
            and coord(row["shape"], point["grid"]) in releases
        )
        val = point["new" if use else "old"]
        released_timings[row["cohort"]].append(
            dict(actual_us=row["actual"], predicted_us=val)
        )
    for row in results:
        splits = (4, 8) if row["cohort"] == "controls" else (2, 4)
        a, b = [
            row[
                "new_endpoints"
                if coord(row["shape"], [s]) in releases
                else "old_endpoints"
            ][i]
            for i, s in enumerate(splits)
        ]
        row["released_delta"] = b - a
    for label in delta_scores:
        rows = [r for r in results if r["cohort"] == label and r["valid"]]
        errors = [abs(r["released_delta"] - r["actual"]) for r in rows]
        delta_scores[label]["released"] = dict(
            correct=sum(r["released_delta"] * r["actual"] > 0 for r in rows),
            p50=float(np.percentile(errors, 50)),
            p90=float(np.percentile(errors, 90)),
        )
    persist(
        out,
        dict(
            lock_sha256=sha(lock),
            raw_sha256=sha(holdout),
            pairs_sha256=sha(pairs),
            released_cells=sorted(releases),
            released_core={k: stats(v) for k, v in released_timings.items()},
            pass_2to4=pass24,
            pass_4to8=pass48,
            groups=table,
            delta_scores=delta_scores,
            pairs=results,
            details=details,
        ),
    )


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "score": score, "pairs": measure_splits}[sys.argv[1]](
        *sys.argv[2:]
    )
