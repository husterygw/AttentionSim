"""Calibrate isolated native prefill stages, validate the whole core."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.prefill import geometry, predict
from harness.validation.delta import fit
from harness.validation.v4_decode import ROOT
from harness.native import persist, sha
from harness.scoring import summary

RAW = ROOT / "data/raw/b200/v4"
LOCK = ROOT / "reports/b200/v4/prefill_frozen.json"


def build():
    raw = RAW / "prefill_probes.json"
    points = {}
    for r in json.loads(raw.read_text())["rows"]:
        stages = [
            (k, x)
            for st, *_ in geometry(r["variant"], [(r["past"], r["q"])] * r["b"])
            for k, x in st
        ]
        for (k, x), o in zip(stages, r["stages"], strict=True):
            points.setdefault(k, []).append((x, median(o["samples_us"])))
    body = dict(
        kind="v4_prefill_stages",
        stages={k: fit(*zip(*rows)) for k, rows in points.items()},
        source=sha(raw),
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for v in ("swa", "hca", "csa"):
        for b in (1, 2, 4):
            for q in (4, 16, 32, 64, 128):
                for past in (0, 127, 1024):
                    s = dict(
                        family="deepseek_v4",
                        boundary="core",
                        variant=v,
                        requests=[
                            dict(
                                id=str(i),
                                query_tokens=q if i % 2 == 0 else q // 2,
                                past_tokens=past,
                            )
                            for i in range(b)
                        ],
                    )
                    cases.append(dict(spec=s, prediction=predict(s)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/prefill.py")
    )


def measure():
    import torch
    import vllm
    from benchmarks.vllm.v4_prefill import Case, init_workspace_manager
    from harness.collect.v4_decode import sample

    f = json.loads(LOCK.read_text())
    if (
        f != freeze()
        or torch.cuda.get_device_name() != "NVIDIA B200"
        or vllm.__version__ != "0.32.0"
    ):
        raise ValueError("forecast or platform mismatch")
    init_workspace_manager(torch.device("cuda", 0))
    rows = []
    with torch.inference_mode():
        for c in f["cases"]:
            s = c["spec"]
            case = Case(
                s["variant"],
                [(r["past_tokens"], r["query_tokens"]) for r in s["requests"]],
            )
            err = case.verify()
            samples = sample(case.run)
            rows.append(dict(case=digest(s), samples_us=samples, max_abs=err))
    return dict(
        lock_sha256=sha(LOCK),
        rows=rows,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "prefill_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        if digest(s) != r["case"]:
            raise ValueError("case mismatch")
        name = s["variant"] + (
            "_chunk" if s["requests"][0]["past_tokens"] else "_prefill"
        )
        groups.setdefault(name, []).append(
            dict(
                case=r["case"],
                actual_us=median(r["samples_us"]),
                predicted_us=c["prediction"]["latency_us"],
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
