"""Freeze, measure and score accepted-prefix recurrence with distinct checkpoints."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.paths.delta.draft import predict
from attention_sim.hardware.loader import digest
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import ROOT

LOCK = ROOT / "reports/b200/delta/draft_frozen.json"
RAW = ROOT / "data/raw/b200/delta/draft_holdout.json"


def freeze():
    cases = []
    for f in ("kda", "gdn"):
        for b, h in ((1, 16), (3, 16), (4, 24), (8, 16), (16, 16), (24, 24)):
            for q in (2, 3, 4):
                s = dict(
                    family=f,
                    boundary="core",
                    route="speculative",
                    heads=h,
                    requests=[dict(id=str(i), query_tokens=q) for i in range(b)],
                )
                cases.append(dict(spec=s, prediction=predict(s)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/delta/draft.py")
    )


def measure():
    import torch, vllm
    from benchmarks.vllm.delta_draft import Case
    from harness.collect.graph_time import sample

    f = json.loads(LOCK.read_text())
    if (
        f != freeze()
        or torch.cuda.get_device_name() != "NVIDIA B200"
        or vllm.__version__ != "0.32.0"
    ):
        raise ValueError("platform or forecast differs")
    rows = []
    with torch.inference_mode():
        for c in f["cases"]:
            s = c["spec"]
            r = s["requests"]
            case = Case(s["family"], len(r), r[0]["query_tokens"], s["heads"])
            rows.append(
                dict(case=digest(s), max_abs=case.verify(), samples_us=sample(case.run))
            )
    return dict(
        lock_sha256=sha(LOCK),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        rows=rows,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads(RAW.read_text())
    if not matches_forecast(f, freeze()) or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        if digest(c["spec"]) != r["case"]:
            raise ValueError("case mismatch")
        groups.setdefault(c["spec"]["family"], []).append(
            dict(
                case=r["case"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]),
            )
        )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "measure", "score"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    persist(a.out, {"freeze": freeze, "measure": measure, "score": score}[a.action]())
