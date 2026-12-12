"""B200 two-rank attention core confirmation on new token/head geometries."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.paths.parallel.cp_attention import features, predict
from attention_sim.hardware.loader import digest
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit, ROOT

RAW = ROOT / "data/raw/b200/cp"
LOCK = ROOT / "reports/b200/cp/attention_frozen.json"


def build():
    file = RAW / "attention_probes.json"
    points = {}
    for r in json.loads(file.read_text())["rows"]:
        for k, x in features(
            r["mode"], r["batch"], r["heads"], r["local_length"]
        ).items():
            points.setdefault(k, []).append((x, median(r["samples_us"][k])))
    body = dict(
        kind="cp_mha",
        stages={k: fit(*zip(*v)) for k, v in points.items()},
        source=sha(file),
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for mode in ("dcp", "pcp"):
        for b, h in ((1, 8), (2, 4), (2, 12), (4, 8)):
            for n in (32, 128, 512, 1024) if mode == "dcp" else (16, 32, 64, 128, 192):
                s = dict(mode=mode, batch=b, heads=h, local_length=n)
                cases.append(dict(s, prediction=predict(s)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/parallel/cp_attention.py")
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "attention_holdout.json").read_text())
    if not matches_forecast(f, freeze()) or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        if any(c[k] != r[k] for k in ("mode", "batch", "heads", "local_length")):
            raise ValueError("unpaired measurement")
        groups.setdefault(c["mode"], []).append(
            dict(
                b=c["batch"],
                h=c["heads"],
                n=c["local_length"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]["full"]),
            )
        )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
