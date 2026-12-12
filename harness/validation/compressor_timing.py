"""Independent timing boundary controls and holdout for the composed model."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.compressor_timing import predict
from harness.native import persist, sha
from harness.validation import v4_compressor as baseline

ROOT = baseline.ROOT
RAW = ROOT / "data/raw/b200/v4"
LOCK = ROOT / "reports/b200/v4/timing_frozen.json"


def build(raw=RAW):
    controls = json.loads((raw / "dispatch_scope.json").read_text())["samples_us"]

    def intercept(mode):
        observations = controls[mode]
        slope = (median(observations["32"]) - median(observations["8"])) / 24
        return median(observations["8"]) - 8 * slope

    overlap = json.loads((raw / "overlap.json").read_text())["samples"]
    original = baseline.build(raw / "compressor_probes.json")
    body = dict(
        kind="compressor_timing",
        graph_intercept_us=intercept("graph"),
        eager_intercept_us=intercept("eager"),
        overlap_extra_us=median(median(r["commit_us"]) for r in overlap)
        - original["ratios"]["4"]["active_us"],
        source={
            f: sha(raw / f)
            for f in ("compressor_probes.json", "dispatch_scope.json", "overlap.json")
        },
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for v, r in (("hca", 128), ("csa", 4)):
        for mode in ("full", "eager_device"):
            for b in (3, 6, 11, 25, 48, 97):
                for active in (0, (b + 1) // 2, b):
                    for block in (0, 2):
                        req = [
                            ((block + 1) * r - (1 if i < active else 2), 1)
                            for i in range(b)
                        ]
                        cases.append(baseline.spec(v, req, mode))
            for q in (2, 5, 9, 19, 34, 61, 97, 131, 191, 251):
                req = [(2 * r - 2, q), (r - 1, q // 2), (0, 1)]
                cases.append(baseline.spec(v, req, mode))
    return {
        "cases": [dict(spec=s, prediction=predict(s)) for s in cases],
        "model_sha256": sha(ROOT / "attention_sim/paths/deepseek_v4/compressor_timing.py"),
        "base_sha256": sha(ROOT / "attention_sim/paths/deepseek_v4/prepared_compressor.py"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    actions = {
        "build": build,
        "freeze": freeze,
        "measure": lambda: baseline.measure(LOCK, freeze),
        "score": lambda: baseline.score(LOCK, RAW / "timing_holdout.json", freeze),
    }
    persist(a.out, actions[a.action]())
