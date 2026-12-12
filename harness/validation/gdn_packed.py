"""Packed-state probes and independent grouped-head decode holdout."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.delta.gdn_packed import predict
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit, ROOT, RAW

LOCK = ROOT / "reports/b200/delta/packed_frozen.json"


def build():
    file = RAW / "packed_probes.json"
    rows = json.loads(file.read_text())["rows"]
    stages = {
        k: fit(
            [
                [1, r["b"] * (r["h"] if k == "core" else (32 + r["h"]) * 128)]
                for r in rows
            ],
            [median(r[k]) for r in rows],
        )
        for k in ("conv", "core")
    }
    body = dict(kind="gdn_packed", stages=stages, source=sha(file))
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for b in (2, 4, 8, 16, 32, 64):
        for h in (16, 32, 48, 64):
            s = dict(
                family="gdn",
                route="packed_decode",
                heads=h,
                requests=[dict(id=str(i)) for i in range(b)],
            )
            cases.append(
                dict(
                    spec=s,
                    predictions={
                        k: predict(dict(s, boundary=k)) for k in ("core", "module")
                    },
                )
            )
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/delta/gdn_packed.py")
    )


def measure():
    import torch
    import vllm
    from benchmarks.vllm.gdn_packed import Case
    from harness.collect.graph_time import sample

    f = json.loads(LOCK.read_text())
    if (
        f != freeze()
        or torch.cuda.get_device_name() != "NVIDIA B200"
        or vllm.__version__ != "0.32.0"
    ):
        raise ValueError("forecast or platform mismatch")
    rows = []
    with torch.inference_mode():
        for c in f["cases"]:
            s = c["spec"]
            case = Case(len(s["requests"]), s["heads"], 1024)
            err = case.verify()
            x, z, g, beta = case.data
            rows.append(
                dict(
                    case=digest(s),
                    core=sample(lambda: case.core(case.flat, g, beta)),
                    module=sample(case.run),
                    max_abs=err,
                )
            )
    return dict(
        rows=rows,
        lock_sha256=sha(LOCK),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "packed_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("freeze mismatch")
    groups = {"core": [], "module": []}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        if digest(s) != r["case"]:
            raise ValueError("unpaired measurement")
        for k, g in groups.items():
            g.append(
                dict(
                    b=len(s["requests"]),
                    h=s["heads"],
                    predicted_us=c["predictions"][k]["latency_us"],
                    actual_us=median(r[k]),
                )
            )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {"build": build, "freeze": freeze, "measure": measure, "score": score}[
            a.action
        ](),
    )
