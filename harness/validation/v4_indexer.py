"""Freeze the isolated V4-Flash indexer prediction and score fresh native measurements."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.indexer import features, predict
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit, ROOT

RAW = ROOT / "data/raw/b200/v4"
LOCK = ROOT / "reports/b200/v4/indexer_frozen.json"


def build():
    file = RAW / "indexer_probes.json"
    points = {}
    for r in json.loads(file.read_text())["rows"]:
        for name, feat in features(r["b"], r["q"], r["past"]).items():
            key = (
                name if name == "prepare" else ("decode" if r["q"] == 1 else "prefill")
            )
            points.setdefault(key, []).append((feat, median(r["samples_us"][name])))
    body = dict(
        kind="v4_csa_indexer",
        source=sha(file),
        **{key: fit(*zip(*vals)) for key, vals in points.items()},
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for b, q in ((2, 1), (9, 1), (23, 1), (1, 13), (2, 45), (3, 57), (5, 67)):
        for past in (0, 83, 1635, 2131, 3341):
            spec = dict(
                family="deepseek_v4",
                variant="csa",
                boundary="indexer",
                requests=[
                    dict(id=str(i), query_tokens=q, past_tokens=past) for i in range(b)
                ],
            )
            cases.append(dict(b=b, q=q, past=past, prediction=predict(spec)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/indexer.py")
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "indexer_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast changed")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        if any(c[k] != r[k] for k in ("b", "q", "past")):
            raise ValueError("unpaired native observation")
        phase = "decode" if c["q"] == 1 else ("chunk" if c["past"] else "prefill")
        groups.setdefault(phase, []).append(
            dict(
                b=c["b"],
                q=c["q"],
                past=c["past"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]["indexer"]),
            )
        )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "freeze", "score"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
