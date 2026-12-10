"""Lock all forecasts before collection and compare independent time/direction cohorts."""

from statistics import median
from collections import defaultdict
import numpy as np
from harness.frozen import check_forecast
from harness.native import persist, sha
from harness.validation.decode_io_eval import ROOT, RAW, Forecast, read, PROFILE
from harness.validation.grouped_cluster_eval import fmha, measure_splits, stats
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.microarch import grouped_merge
from attention_sim.microarch import paired_split
from attention_sim.microarch import decode_io
from attention_sim.paths.sm100 import fp8_kv
from attention_sim.hardware.loader import digest


SUITE = ROOT / "configs/experiments/paired_split.json"
CAL = ROOT / "data/profiles/b200/paired_split.json"
LOCK = ROOT / "reports/b200/vllm/paired_split_frozen.json"


class Models(Forecast):
    def __init__(self, profile):
        super().__init__()
        self.paired = read(profile)
        if (
            digest({k: v for k, v in self.paired.items() if k != "id"})
            != self.paired["id"]
        ):
            raise ValueError("invalid paired profile")
        self.fp8 = fp8_kv.load()

    def point(self, r, budget=None):
        sh, w = r["shape"], r["window"]
        raw = vllm_b200.estimate(sh, w, self.base, self.waves, budget)
        base = grouped_merge.apply(raw, sh, "bf16", self.waves, self.merge)
        previous = decode_io.estimate(base, sh, w, self.base, self.waves, self.profile)
        new = paired_split.estimate(base, sh, w, self.base, self.waves, self.paired)
        fp = fp8_kv.estimate(sh, w, self.base, self.waves, self.fp8, budget)
        fp = grouped_merge.apply(fp, sh, "fp8", self.waves, self.merge)
        return dict(
            grid=base["grid"],
            applied="io_diagnostics" in new,
            **{
                k: dict(
                    core=v["core_us"],
                    combined=v["combined_us"],
                    services=v["service_us"],
                )
                for k, v in [
                    ("baseline", base),
                    ("previous", previous),
                    ("candidate", new),
                    ("fp8", fp),
                ]
            },
        )


def forecast(suite=SUITE, profile=CAL):
    models = Models(profile)
    cases = read(suite)
    interventions = [
        dict(**r, cohort=cohort, points=[models.point(r, b) for b in r["budgets"]])
        for cohort in ("interventions", "controls")
        for r in cases[cohort]
    ]
    return dict(
        suite_sha256=sha(suite),
        profile_sha256=sha(profile),
        base_id=models.base["id"],
        grouped_id=models.merge["id"],
        waves_id=models.waves["id"],
        previous_sha256=sha(PROFILE),
        fp8_id=models.fp8["id"],
        source_sha256={
            m.__name__: sha(m.__file__)
            for m in (paired_split, decode_io, grouped_merge, vllm_b200, fp8_kv)
        },
        rows=[dict(**r, point=models.point(r)) for r in cases["holdout"]],
        interventions=interventions,
    )


def freeze(suite=SUITE, profile=CAL, lock=LOCK):
    persist(lock, forecast(suite, profile))


def score(
    suite=SUITE,
    profile=CAL,
    lock=LOCK,
    holdout=RAW / "paired_split/holdout.json",
    pairs=RAW / "paired_split/pairs.json",
    out=ROOT / "outputs/paired_split_score.json",
):
    locked = read(lock)
    check_forecast(lock, forecast(suite, profile), ("source_sha256",))
    models = Models(profile)
    grouped = defaultdict(list)
    details = []

    def timing(cohort, capture, rows):
        raw = read(capture)
        if [r["id"] for r in raw["rows"]] != [r["id"] for r in rows]:
            raise ValueError("capture case mismatch")
        for r, l in zip(raw["rows"], rows):
            if any(r[k] != l[k] for k in ("shape", "phase", "window")):
                raise ValueError("shape mismatch")
            p = l["point"] if "point" in l else models.point(r)
            for dtype in ("bf16", "fp8"):
                obs = r["measurements"][dtype]
                if not obs["check"]["passed"]:
                    raise ValueError("incorrect vLLM output")
                if cohort == "blind":
                    route = fmha(obs["core"]["launches"])
                    if route["grid"] != p["grid"] or "CgaVar" not in route["symbol"]:
                        raise ValueError("route mismatch")
                for bound in ("core", "combined"):
                    actual = median(obs[bound]["samples_us"])
                    for version in (
                        ("baseline", "previous", "candidate")
                        if dtype == "bf16"
                        else ("fp8",)
                    ):
                        row = dict(actual_us=actual, predicted_us=p[version][bound])
                        for label in [
                            "all",
                            r["phase"],
                            "MQA" if r["shape"][2] == 1 else "multi_kv",
                            "calibrated" if p["applied"] else "baseline_path",
                        ]:
                            grouped["/".join([cohort, label, version, bound])].append(
                                row
                            )
                    if dtype == "bf16" and bound == "core":
                        details.append(
                            dict(
                                id=r["id"],
                                cohort=cohort,
                                applied=p["applied"],
                                actual=actual,
                                **{
                                    v: p[v][bound]
                                    for v in ("baseline", "previous", "candidate")
                                },
                            )
                        )

    for cohort, capture, old_lock in [
        ("blind", holdout, lock),
        ("grouped", RAW / "grouped_holdout.json", ROOT / "reports/b200/vllm/grouped_frozen.json"),
        (
            "decode_io",
            RAW / "decode_io_holdout.json",
            ROOT / "reports/b200/vllm/decode_io_frozen.json",
        ),
        ("general", RAW / "fp8_holdout.json", ROOT / "reports/b200/vllm/fp8_frozen.json"),
    ]:
        if read(capture)["frozen_sha256"] != sha(old_lock):
            raise ValueError("wrong timing lock")
        timing(cohort, capture, read(old_lock)["rows"])

    per_pair = []

    def direction(cases, raw):
        by_id = {r["id"]: r for r in cases}
        if {(r["id"], r["dtype"]) for r in raw["pairs"]} != {
            (i, d) for i in by_id for d in ("fp8", "bf16")
        } or len(raw["pairs"]) != 2 * len(by_id):
            raise ValueError("incomplete pair capture")
        for item in raw["pairs"]:
            if item["dtype"] != "bf16":
                continue
            r = by_id[item["id"]]
            a, b = item["observations"]
            paths = [fmha(o["launches"]) for o in (a, b)]
            pred = r["points"]
            valid = (
                paths[0]["symbol"] == paths[1]["symbol"]
                and "CgaVar" in paths[0]["symbol"]
                and all(
                    paths[i]["grid"] == pred[i]["grid"] and pred[i]["grid"][0] == s
                    for i, s in enumerate([2, 4])
                )
            )
            if (
                not all(o["check"]["passed"] for o in (a, b))
                or [a["budget"], b["budget"]] != r["budgets"]
            ):
                raise ValueError("invalid split capture")
            actual = median(b["samples_us"]) - median(a["samples_us"])
            resolved = any(
                np.percentile(x["samples_us"], 90) < np.percentile(y["samples_us"], 10)
                for x, y in ((a, b), (b, a))
            )
            entry = dict(
                id=r["id"],
                cohort=r["cohort"],
                valid=valid,
                resolved=bool(resolved),
                actual=actual,
                applied=[p["applied"] for p in pred],
            )
            for v in ("baseline", "previous", "candidate"):
                entry[v] = pred[1][v]["core"] - pred[0][v]["core"]
            entry["delta_services"] = {
                k: pred[1]["candidate"]["services"][k]
                - pred[0]["candidate"]["services"][k]
                for k in pred[0]["candidate"]["services"]
            }
            entry["residual_us"] = actual - entry["candidate"]
            per_pair.append(entry)

    if (
        read(pairs)["lock_sha256"] != sha(lock)
        or read(pairs)["device"] != read(holdout)["device"]
    ):
        raise ValueError("wrong split lock/device")
    direction(locked["interventions"], read(pairs))
    old = read(ROOT / "configs/suites/cluster/grouped_suite.json")["interventions"]
    old_pairs = read(RAW / "grouped_split.json")
    if old_pairs["lock_sha256"] != sha(ROOT / "reports/b200/vllm/grouped_frozen.json"):
        raise ValueError("wrong historical split lock")
    direction(
        [
            dict(
                r,
                cohort="historical",
                points=[models.point(r, b) for b in r["budgets"]],
            )
            for r in old
        ],
        old_pairs,
    )
    persist(
        out,
        dict(
            lock_sha256=sha(lock),
            raw_sha256=sha(holdout),
            pairs_sha256=sha(pairs),
            groups={k: stats(v) for k, v in grouped.items()},
            details=details,
            pairs=per_pair,
        ),
    )


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "pairs": measure_splits, "score": score}[sys.argv[1]](
        *sys.argv[2:]
    )
