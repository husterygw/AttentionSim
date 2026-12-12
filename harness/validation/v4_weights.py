"""Validate one shared exposed-weight service against new full-layer shapes."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.module_weights import predict
from harness.native import persist, sha
from harness.validation import v4_module as baseline

ROOT = baseline.ROOT
LOCK = ROOT / "reports/b200/v4/weights_frozen.json"


def build():
    file = baseline.RAW / "weight_reuse.json"
    weights = {}
    penalty = {}
    for r in json.loads(file.read_text())["rows"]:
        name = r["variant"]
        stage = r["stage"]
        weights.setdefault(name, {})[stage] = r["stage_weight_bytes"]
        penalty.setdefault((name, r["b"], r["q"]), []).append(
            median(r["displaced_us"]) - median(r["hot_us"])
        )
    coeff = median(
        sum(v) / sum(weights[n].values()) for (n, b, q), v in penalty.items()
    )
    body = dict(
        kind="V4 module sibling weight reuse",
        exposed_us_per_weight_byte=coeff,
        stage_weight_bytes=weights,
        source=sha(file),
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for v in ("hca", "csa"):
        for b, q in (
            (3, 1),
            (6, 1),
            (11, 1),
            (25, 1),
            (1, 13),
            (1, 49),
            (3, 19),
            (3, 55),
            (5, 29),
            (6, 93),
        ):
            for p in (1, 47, 254, 1535) if q == 1 else (0, 113, 637):
                s = dict(
                    family="deepseek_v4",
                    variant=v,
                    boundary="module",
                    requests=[
                        dict(id=str(i), past_tokens=p, query_tokens=q) for i in range(b)
                    ],
                )
                cases.append(dict(spec=s, prediction=predict(s)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/module_weights.py")
    )


def score():
    return baseline.score(LOCK, baseline.RAW / "weights_holdout.json", freeze)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {
            "build": build,
            "freeze": freeze,
            "measure": lambda: baseline.measure(LOCK, freeze),
            "score": score,
        }[a.action](),
    )
