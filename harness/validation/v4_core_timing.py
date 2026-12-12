"""Independent confirmation of the composed CUDA graph boundaries."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.core_timing import predict
from harness.validation.evidence import matches_forecast
from harness.validation.v4_decode import ROOT
from harness.native import persist, sha
from harness.scoring import summary

LOCK = ROOT / "reports/b200/v4/core_timing_frozen.json"
RAW = ROOT / "data/raw/b200/v4"


def build():
    file = RAW / "map_probes.json"
    rows = json.loads(file.read_text())["rows"]
    first = median(median(r["samples_us"]) for r in rows if r["k"] <= 1024)
    second = median(median(r["samples_us"]) for r in rows if r["k"] == 2048) - first
    body = dict(
        kind="C4A local index mapping", first_us=first, next_us=second, source=sha(file)
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for b in (1, 3, 7):
        for p in (0, 96, 383, 1535):
            for q in (7, 25, 55, 117):
                for v in ("swa", "csa", "hca"):
                    s = dict(
                        family="deepseek_v4",
                        variant=v,
                        boundary="core",
                        requests=[
                            dict(
                                id=str(i), past_tokens=p, query_tokens=max(2, q - 3 * i)
                            )
                            for i in range(b)
                        ],
                    )
                    cases.append(s)
    for b in (3, 6, 15, 31):
        for p in (0, 2, 11, 126, 511, 2048, 8191):
            for k in (128, 512, 1024, 2048):
                cases.append(
                    dict(
                        family="deepseek_v4",
                        variant="csa",
                        topk=k,
                        boundary="core",
                        requests=[
                            dict(id=str(i), past_tokens=max(0, p - i)) for i in range(b)
                        ],
                    )
                )
    return dict(
        cases=[dict(spec=s, prediction=predict(s)) for s in cases],
        model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/core_timing.py"),
    )


def measure(lock=LOCK, freeze_fn=freeze):
    import torch
    import vllm
    from benchmarks.vllm.v4_prefill import Case as Prefill, init_workspace_manager
    from benchmarks.vllm.v4_csa import Case as Decode
    from harness.collect.v4_decode import sample

    f = json.loads(lock.read_text())
    if (
        f != freeze_fn()
        or vllm.__version__ != "0.32.0"
        or torch.cuda.get_device_name() != "NVIDIA B200"
    ):
        raise ValueError("forecast or platform mismatch")
    init_workspace_manager(torch.device("cuda", 0))
    rows = []
    with torch.inference_mode():
        for c in f["cases"]:
            s = c["spec"]
            req = [(r["past_tokens"], r.get("query_tokens", 1)) for r in s["requests"]]
            case = (
                Prefill(s["variant"], req)
                if req[0][1] > 1
                else Decode([p for p, q in req], s["topk"])
            )
            err = case.verify()
            rows.append(dict(case=digest(s), samples_us=sample(case.run), max_abs=err))
    return dict(
        rows=rows,
        lock_sha256=sha(lock),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )


def score(lock=LOCK, raw_path=RAW / "core_timing_holdout.json", freeze_fn=freeze):
    f = json.loads(lock.read_text())
    raw = json.loads(raw_path.read_text())
    if not matches_forecast(f, freeze_fn()) or raw["lock_sha256"] != sha(lock):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        req = s["requests"][0]
        if digest(s) != r["case"]:
            raise ValueError("case mismatch")
        label = (
            s["variant"]
            + "_"
            + (
                c["prediction"]["route"]
                if req.get("query_tokens", 1) == 1
                else "prefill"
                if req["past_tokens"] == 0
                else "chunk"
            )
        )
        groups.setdefault(label, []).append(
            dict(
                case=r["case"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]),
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
