"""Freeze V4.1 predictions before measuring numerically verified FlashMLA calls."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41.prepared_decode import predict
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.v4_decode import ROOT

LOCK = ROOT / "reports/b200/v4/v41_frozen.json"
RAW = ROOT / "data/raw/b200/v4/v41_holdout.json"


def freeze():
    cases = []
    for ratio in (0, 1, 2):
        for b in (1, 2, 8, 16):
            for n in (31, 128, 511, 2048, 4096):
                for width in (512, 2048) if ratio else (512,):
                    s = dict(
                        family="deepseek_v41",
                        boundary="core",
                        compress_ratio=ratio,
                        topk=width,
                        requests=[
                            dict(id=str(i), past_tokens=max(0, n - 1 - i * 7))
                            for i in range(b)
                        ],
                    )
                    cases.append(dict(spec=s, prediction=predict(s)))
    return dict(cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v41/prepared_decode.py"))


def measure():
    import torch
    import vllm
    from benchmarks.vllm.v41_decode import Case
    from harness.collect.v4_decode import sample

    f = json.loads(LOCK.read_text())
    if (
        f != freeze()
        or vllm.__version__ != "0.32.0"
        or torch.cuda.get_device_name() != "NVIDIA B200"
    ):
        raise ValueError("forecast or platform mismatch")
    rows = []
    with torch.inference_mode():
        for c in f["cases"]:
            s = c["spec"]
            case = Case(
                [r["past_tokens"] for r in s["requests"]],
                s["compress_ratio"],
                s["topk"],
            )
            err = case.verify()
            rows.append(dict(case=digest(s), samples_us=sample(case.run), max_abs=err))
    return dict(
        lock_sha256=sha(LOCK),
        rows=rows,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads(RAW.read_text())
    if not matches_forecast(f, freeze()) or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        if digest(s) != r["case"]:
            raise ValueError("case mismatch")
        groups.setdefault("ratio_" + str(s["compress_ratio"]), []).append(
            dict(
                case=r["case"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]),
            )
        )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"freeze": freeze, "measure": measure, "score": score}[a.action]())
