"""Validate fused K3 state update and its serial projection boundary separately."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.delta.kda_fused import predict
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit, RAW, ROOT

LOCK = ROOT / "reports/b200/delta/fused_frozen.json"


def build():
    raw = RAW / "fused_probes.json"
    rows = json.loads(raw.read_text())["rows"]
    a, b = fit(
        [[1, r["b"] * r["h"]] for r in rows], [median(r["samples_us"]) for r in rows]
    )
    body = dict(kind="kda_fused_native", startup_us=a, stream_us=b, source=sha(raw))
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for b in (2, 4, 8, 16, 32, 64):
        for h in (12, 24, 48, 96):
            req = [dict(id=str(i), past_tokens=127) for i in range(b)]
            s = dict(
                family="kda",
                route="native_fused",
                heads=h,
                hidden_size=7168,
                requests=req,
            )
            cases.append(
                dict(
                    spec=s,
                    predictions={
                        layer: predict(dict(s, boundary=layer))
                        for layer in ("core", "module")
                    },
                )
            )
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/delta/kda_fused.py")
    )


def measure():
    import torch
    import vllm
    from benchmarks.vllm.kda_fused import Case
    from harness.collect.v4_decode import sample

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
            case = Case(len(s["requests"]), s["heads"])
            err = case.verify()
            rows.append(
                dict(
                    case=digest(s),
                    core=sample(case.core),
                    module=sample(case.run),
                    max_abs=err,
                )
            )
            del case
    return dict(
        rows=rows,
        lock_sha256=sha(LOCK),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "fused_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {"core": [], "module": []}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        if digest(s) != r["case"]:
            raise ValueError("case mismatch")
        for k, g in groups.items():
            g.append(
                dict(
                    b=len(s["requests"]),
                    h=s["heads"],
                    actual_us=median(r[k]),
                    predicted_us=c["predictions"][k]["latency_us"],
                )
            )
    return {k: summary(g) for k, g in groups.items()}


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
