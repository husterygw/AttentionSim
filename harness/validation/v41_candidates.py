"""Score the native Full candidate writer and Reindex consumer separately."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.paths.deepseek_v41.candidates import features, predict
from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit, ROOT

RAW = ROOT / "data/raw/b200/v4"
LOCK = ROOT / "reports/b200/v4/candidates_frozen.json"


def build():
    source = RAW / "candidate_probes.json"
    rows = json.loads(source.read_text())["rows"]
    stages = {
        mode: fit(
            [features(r["rows"], r["width"], mode) for r in rows],
            [median(r[mode]) for r in rows],
        )
        for mode in ("full", "reindex")
    }
    body = dict(kind="v41_candidate_blocks", source=sha(source), stages=stages)
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for r in (2, 11, 48, 96):
        for w, k in ((511, 8), (2047, 16), (8191, 32)):
            for packed in (False, True):
                pred = {
                    mode: predict(
                        dict(
                            family="deepseek_v41",
                            boundary="candidate_blocks",
                            mode=mode,
                            rows=r,
                            width=w,
                            candidate_blocks=k,
                        )
                    )
                    for mode in ("full", "reindex")
                }
                cases.append(
                    dict(rows=r, width=w, kept=k, packed=packed, predictions=pred)
                )
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v41/candidates.py")
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "candidate_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        if any(r[k] != c[k] for k in ("rows", "width", "kept", "packed")):
            raise ValueError("shape mismatch")
        for mode in ("full", "reindex"):
            groups.setdefault(
                mode + ("_packed" if r["packed"] else "_decode"), []
            ).append(
                dict(
                    predicted_us=c["predictions"][mode]["latency_us"],
                    actual_us=median(r[mode]),
                )
            )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "freeze", "score"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
