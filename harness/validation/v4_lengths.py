"""Fresh prefill and continuation holdout after accounting for length conversion."""

import argparse
from pathlib import Path
from attention_sim.paths.deepseek_v4.lengths import predict
from harness.native import persist, sha
from harness.validation import v4_core_timing as validation

ROOT = validation.ROOT
LOCK = ROOT / "reports/b200/v4/length_frozen.json"
RAW = validation.RAW / "length_holdout.json"


def freeze():
    cases = []
    for b in (1, 2, 5, 8):
        for p in (0, 253, 1103):
            for q in (6, 23, 59, 109):
                for v in ("csa", "hca"):
                    req = [
                        dict(id=str(i), past_tokens=p, query_tokens=max(2, q - i))
                        for i in range(b)
                    ]
                    s = dict(
                        family="deepseek_v4", variant=v, boundary="core", requests=req
                    )
                    cases.append(dict(spec=s, prediction=predict(s)))
    return dict(
        cases=cases,
        model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/lengths.py"),
        length_control_sha256=sha(validation.RAW / "length_probes.json"),
    )


def score():
    return validation.score(LOCK, RAW, freeze)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {
            "freeze": freeze,
            "measure": lambda: validation.measure(LOCK, freeze),
            "score": score,
        }[a.action](),
    )
