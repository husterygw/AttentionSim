"""Zero-new-coefficient prediction of native C4A decode with prepared local indices."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.prepared_csa import predict
from harness.validation.evidence import matches_forecast
from harness.validation.v4_decode import ROOT, SUITE, spec
from harness.native import persist, sha
from harness.scoring import summary

LOCK = ROOT / "reports/b200/v4/csa_frozen.json"
RAW = ROOT / "data/raw/b200/v4/csa_holdout.json"


def freeze():
    patterns = {(0, 3, 7, 31), (127, 511, 1023, 4095), (2047, 8191), (2048,) * 16}
    for a in json.loads(SUITE.read_text())["cases"]:
        if (
            a["source"] == "archive"
            and max(a["past"]) <= 16384
            and len(a["past"]) <= 32
        ):
            patterns.add(tuple(a["past"]))
    cases = []
    for past in sorted(patterns):
        for topk in (128, 512, 2048):
            s = dict(spec("csa", past), topk=topk)
            cases.append(dict(spec=s, prediction=predict(s)))
    return dict(cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/prepared_csa.py"))


def measure():
    import torch
    import vllm
    from tempfile import TemporaryDirectory
    from benchmarks.vllm.v4_csa import Case
    from harness.collect.v4_decode import sample
    from harness.collect.mla_gated import capture, trace

    f = json.loads(LOCK.read_text())
    if (
        f != freeze()
        or torch.cuda.get_device_name() != "NVIDIA B200"
        or vllm.__version__ != "0.32.0"
    ):
        raise ValueError("forecast or platform mismatch")
    rows = []
    with torch.inference_mode(), TemporaryDirectory() as tmp:
        for record in f["cases"]:
            s = record["spec"]
            c = Case([r["past_tokens"] for r in s["requests"]], s["topk"])
            err = c.verify()
            samples = sample(c.run)
            events = trace(capture(c.run), Path(tmp))
            rows.append(
                dict(
                    case=digest(s),
                    samples_us=samples,
                    max_abs=err,
                    kernels=[e["name"][:180] for e in events],
                )
            )
    return dict(
        lock_sha256=sha(LOCK),
        rows=rows,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads(RAW.read_text())
    if not matches_forecast(f, freeze()) or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("freeze mismatch")
    rows = []
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        if digest(c["spec"]) != r["case"]:
            raise ValueError("case mismatch")
        rows.append(
            dict(
                route=c["prediction"]["route"],
                actual_us=median(r["samples_us"]),
                predicted_us=c["prediction"]["latency_us"],
                case=r["case"],
            )
        )
    return {
        "all": summary(rows),
        **{
            route: summary([r for r in rows if r["route"] == route])
            for route in ("direct", "split")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"freeze": freeze, "measure": measure, "score": score}[a.action]())
