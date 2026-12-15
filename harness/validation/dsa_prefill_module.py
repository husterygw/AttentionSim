"""Freeze hidden-state-to-output predictions and score native B200 module holdouts."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.runtime import predict
from harness.calibration.dsa_prefill_module import build
from harness.native import persist
from harness.validation.dsa_prefill_core import freeze as core_cases, problem
from harness.validation.dsa_prefill_indexer import RAW, ROOT
from harness.validation.mla_eval import verified

PRIMITIVES = RAW / "prefill_module_primitives.json"
PROFILE = ROOT / "data/profiles/b200/dsa_prefill_module.json"


def freeze():
    suite = core_cases()
    probes = {tuple(r["shape"]) for r in verified(PRIMITIVES)["rows"]}
    rows = []
    for case in suite["rows"]:
        b, n = case["shape"]
        if (b, n) in probes:
            raise ValueError("module microbenchmark/holdout overlap")
        for mode in ("eager", "full"):
            pred = predict(dict(problem(b, n), boundary="module", graph_mode=mode))
            rows.append(
                dict(shape=[b, n], mode=mode, source=case["source"], prediction=pred)
            )
    doc = dict(
        shape_suite_id=suite["id"],
        sparse_profile=read_profile("dsa_prefill_stages.json")["id"],
        targets_pct=dict(p50=15, p90=30),
        rows=rows,
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "profile"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, freeze() if args.action == "freeze" else build(PRIMITIVES))
