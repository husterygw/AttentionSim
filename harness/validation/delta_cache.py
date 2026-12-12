"""Independent B200 state locality interventions with a shared recurrence refill primitive."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.delta.cache import predict
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import ROOT, fit

RAW = ROOT / "data/raw/b200/delta"
LOCK = ROOT / "reports/b200/delta/cache_frozen.json"


def build():
    file = RAW / "cache_probes.json"
    bw = read_profile("dsa_portable.json")["targets"]["b200"]["dram_bytes_s"] / 1e6
    x = []
    y = []
    for r in json.loads(file.read_text())["rows"]:
        x.append([1, 2 * r["b"] * r["heads"] * 128**2 * 4 / (r["q"] * bw)])
        y.append(median(r["samples_us"]["rotating"]) - median(r["samples_us"]["hot"]))
    first, frac = fit(x, y)
    body = dict(source=sha(file), first_miss_us=first, exposed_fraction=frac)
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for f in ("kda", "gdn"):
        for b, h in ((3, 16), (5, 24), (7, 48), (14, 48), (19, 48)):
            for q in (1, 2, 4):
                shape = dict(
                    family=f,
                    boundary="core",
                    route="recurrent",
                    cache="rotating",
                    heads=h,
                    requests=[dict(id=str(i), query_tokens=q) for i in range(b)],
                )
                cases.append(
                    dict(family=f, b=b, q=q, heads=h, prediction=predict(shape))
                )
    return dict(
        cases=cases,
        model_sha256=sha(ROOT / "attention_sim/paths/delta/cache.py"),
        direction_rule="sign(delta), neutral if abs(delta)<=max(0.25us,3*MAD of paired differences)",
    )


def score():
    f = json.loads(LOCK.read_text())
    r = json.loads((RAW / "cache_holdout.json").read_text())
    if not matches_forecast(f, freeze()) or r["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    pairs = []
    for c, row in zip(f["cases"], r["rows"], strict=True):
        if any(c[k] != row[k] for k in ("family", "b", "q", "heads")):
            raise ValueError("shape mismatch")
        hot = row["samples_us"]["hot"]
        cold = row["samples_us"]["rotating"]
        differences = [b - a for a, b in zip(hot, cold, strict=True)]
        observed = median(differences)
        noise = max(0.25, 3 * median(abs(v - observed) for v in differences))
        pred = c["prediction"]
        delta = pred["service_us"]["exposed_refill"]

        def sign(v):
            return int(v > noise) - int(v < -noise)

        pairs.append(
            dict(
                family=c["family"],
                b=c["b"],
                q=c["q"],
                h=c["heads"],
                delta_us=observed,
                predicted_delta_us=delta,
                noise_us=noise,
                observed=sign(observed),
                predicted=sign(delta),
            )
        )
        groups.setdefault(c["family"], []).append(
            dict(predicted_us=pred["latency_us"], actual_us=median(cold))
        )
    return dict(
        by_family={k: summary(v) for k, v in groups.items()},
        direction_correct=sum(r["observed"] == r["predicted"] for r in pairs),
        informative=sum(r["observed"] != 0 for r in pairs),
        n_pairs=len(pairs),
        pairs=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "freeze", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
