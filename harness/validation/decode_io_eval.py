"""Freeze, score and replay the BF16 data path candidate without fitting vLLM timings."""

import json
from pathlib import Path
from statistics import median
from collections import defaultdict
from math import ceil
from attention_sim.microarch import decode_io
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.microarch import grouped_merge
from attention_sim.paths.sm100 import fp8_kv
from attention_sim.hardware.loader import load, digest
from attention_sim.microarch.service_curve import curve
from harness.validation.grouped_cluster_eval import fmha, stats
from harness.frozen import check_forecast
from harness.native import sha, persist

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "data/profiles/b200/decode_io.json"
NEW = ROOT / "configs/suites/cluster/decode_io.json"
LOCK = ROOT / "reports/b200/vllm/decode_io_frozen.json"
RAW = ROOT / "data/raw/b200"


def read(path):
    return json.loads(Path(path).read_text())


class Forecast:
    def __init__(self, profile=PROFILE):
        self.base = load()
        self.waves = vllm_b200.runtime_profile()
        self.profile = read(profile)
        self.merge = grouped_merge.load()
        if self.profile["id"] != digest(
            {k: v for k, v in self.profile.items() if k != "id"}
        ):
            raise ValueError("invalid IO profile digest")

    def __call__(self, r, budget=None):
        sh = r["shape"]
        w = r["window"]
        old = grouped_merge.apply(
            vllm_b200.estimate(sh, w, self.base, self.waves, budget),
            sh,
            "bf16",
            self.waves,
            self.merge,
        )
        new = decode_io.estimate(old, sh, w, self.base, self.waves, self.profile)
        result = dict(
            grid=old["grid"],
            merge=old["merge"],
            old_core=old["core_us"],
            core=new["core_us"],
            old_combined=old["combined_us"],
            combined=new["combined_us"],
            diagnostics=new.get("io_diagnostics"),
        )
        if old["merge"] == "cluster":
            b, h, g, q, p = sh
            k = q + p
            span = min(k, w or k)
            padded = min(k, span + 255) if w else span
            splits = old["splits"]
            c = b * g * splits
            length = min(span, ceil(ceil(padded / 256) / splits) * 256)
            io = b * h * q * 512
            size = old["kv_unique_bytes"] + io
            tier = "l2_bw" if old["memory_tier"] == "l2" else "hbm"
            floor = size / max(self.base[tier].values())
            cap = max(
                size / curve(self.base[tier], c), size / curve(self.base["l2_bw"], c)
            )

            def probe(tokens):
                return vllm_b200.probe_time(
                    self.waves, "kv_read", dict(ctas=c, rows=1, tokens=tokens)
                )

            measured = max(0, probe(length) - probe(1)) + io / max(
                self.base[tier].values()
            )
            result.update(
                tiles=ceil(length / 256),
                prior_branch="floor"
                if floor >= min(cap, measured)
                else "bandwidth"
                if cap < measured
                else "page_probe",
            )
        return result


def forecasts(suite=NEW, profile=PROFILE):
    forecast = Forecast(profile)
    return dict(
        suite_sha256=sha(suite),
        profile_id=forecast.profile["id"],
        waves_id=forecast.waves["id"],
        base_id=forecast.base["id"],
        merge_id=forecast.merge["id"],
        source_sha256={
            m.__name__: sha(m.__file__) for m in (decode_io, vllm_b200, grouped_merge)
        },
        rows=[dict(**r, pred=forecast(r)) for r in read(suite)["holdout"]],
    )


def freeze(suite=NEW, profile=PROFILE, lock=LOCK):
    persist(lock, forecasts(suite, profile))


def score(
    suite=NEW,
    profile=PROFILE,
    lock=LOCK,
    new_raw=RAW / "decode_io_holdout.json",
    output=ROOT / "outputs/decode_io_score.json",
):
    check_forecast(lock, forecasts(suite, profile), ("source_sha256",))
    if read(new_raw)["frozen_sha256"] != sha(lock):
        raise ValueError("wrong holdout capture")
    forecast = Forecast(profile)
    fp_profile = fp8_kv.load()
    groups = defaultdict(list)
    detail = []
    for cohort, raw, locked in [
        ("blind", new_raw, read(lock)["rows"]),
        (
            "previous",
            RAW / "grouped_holdout.json",
            read(ROOT / "reports/b200/vllm/grouped_frozen.json")["rows"],
        ),
        (
            "general",
            RAW / "fp8_holdout.json",
            read(ROOT / "reports/b200/vllm/fp8_frozen.json")["rows"],
        ),
    ]:
        capture = read(raw)
        expected_lock = {
            "previous": ROOT / "reports/b200/vllm/grouped_frozen.json",
            "general": ROOT / "reports/b200/vllm/fp8_frozen.json",
            "blind": lock,
        }[cohort]
        if capture["frozen_sha256"] != sha(expected_lock):
            raise ValueError("mismatched capture provenance")
        observations = capture["rows"]
        if [r["id"] for r in observations] != [r["id"] for r in locked]:
            raise ValueError("capture cases mismatch")
        for r, old in zip(observations, locked, strict=True):
            if any(r[k] != old[k] for k in ("shape", "phase", "window")):
                raise ValueError("geometry mismatch")
            pred = old["pred"] if cohort == "blind" else forecast(r)
            for dtype, obs in r["measurements"].items():
                if not obs["check"]["passed"]:
                    raise ValueError("incorrect output")
                if dtype == "bf16" and cohort != "general":
                    launch = fmha(obs["core"]["launches"])
                    if (
                        launch["grid"] != pred["grid"]
                        or "CgaVar" not in launch["symbol"]
                    ):
                        raise ValueError("different cluster launch")
                if dtype == "fp8":
                    fp = fp8_kv.estimate(
                        r["shape"],
                        r["window"],
                        forecast.base,
                        forecast.waves,
                        fp_profile,
                    )
                    fp = grouped_merge.apply(
                        fp, r["shape"], dtype, forecast.waves, forecast.merge
                    )
                for bound in ("core", "combined"):
                    actual = median(obs[bound]["samples_us"])
                    if dtype == "bf16":
                        before, after = pred["old_" + bound], pred[bound]
                    else:
                        before = after = fp[bound + "_us"]
                    family = "MQA" if r["shape"][2] == 1 else "GQA"
                    labels = ["all", family]
                    if cohort == "general":
                        labels.append(r["phase"])
                    if dtype == "bf16" and "tiles" in pred:
                        labels.append(
                            "calibrated" if pred["diagnostics"] else "fallback"
                        )
                        labels.extend(
                            [str(pred["tiles"]) + "tiles", pred["prior_branch"]]
                        )
                    for label in labels:
                        for version, val in (("before", before), ("candidate", after)):
                            groups[
                                "/".join([cohort, dtype, bound, label, version])
                            ].append(dict(actual_us=actual, predicted_us=val))
                    if cohort != "general" and dtype == "bf16" and bound == "core":
                        d = pred["diagnostics"]
                        no_overlap = (
                            after
                            if d is None
                            else after
                            + max(d["compute_us"], d["memory_us"])
                            - max(d["compute_us"], d["memory_us"] - d["overlap_us"])
                        )
                        groups[f"{cohort}/bf16/core/all/without_overlap"].append(
                            dict(actual_us=actual, predicted_us=no_overlap)
                        )
                        detail.append(
                            dict(id=r["id"], cohort=cohort, actual=actual, **pred)
                        )
    suite = read(ROOT / "configs/suites/cluster/grouped_suite.json")
    by_id = {r["id"]: r for r in suite["interventions"]}
    pairs = []
    for pair in read(RAW / "grouped_split.json")["pairs"]:
        r = by_id[pair["id"]]
        if pair["dtype"] != "bf16":
            continue
        a, b = pair["observations"]
        paths = [fmha(o["launches"]) for o in (a, b)]
        pred = [forecast(r, o["budget"]) for o in (a, b)]
        if paths[0]["symbol"] != paths[1]["symbol"] or not all(
            o["check"]["passed"] and p["grid"] == f["grid"]
            for o, p, f in zip((a, b), paths, pred)
        ):
            raise ValueError("invalid intervention")
        actual = median(b["samples_us"]) - median(a["samples_us"])
        pairs.append(
            dict(
                id=r["id"],
                actual=actual,
                used_io=[p["diagnostics"] is not None for p in pred],
                old=pred[1]["old_core"] - pred[0]["old_core"],
                candidate=pred[1]["core"] - pred[0]["core"],
            )
        )
    persist(
        output,
        dict(
            lock_sha256=sha(lock),
            raw_sha256=sha(new_raw),
            historical_sha256={
                name: sha(RAW / name)
                for name in (
                    "fp8_holdout.json",
                    "grouped_holdout.json",
                    "grouped_split.json",
                )
            },
            groups={k: stats(v) for k, v in groups.items()},
            pairs=pairs,
            detail=detail,
        ),
    )


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "score": score}[sys.argv[1]](*sys.argv[2:])
