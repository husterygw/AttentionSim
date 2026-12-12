"""Independent V4-Flash full-layer forecasts for the collector's native boundary."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.module import features, predict
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit
from harness.validation.v4_decode import ROOT

RAW = ROOT / "data/raw/b200/v4"
LOCK = ROOT / "reports/b200/v4/module_frozen.json"


def build():
    raw = RAW / "module_probes.json"
    points = {}
    for row in json.loads(raw.read_text())["rows"]:
        v = row["variant"]
        for stage, x in features(v, row["b"], row["q"], row["past"]).items():
            points.setdefault(v, {}).setdefault(stage, []).append(
                (x, median(row["stages_us"][stage]))
            )
    sets = {
        v: {k: fit(*zip(*cases)) for k, cases in pt.items()} for v, pt in points.items()
    }
    body = dict(kind="v4_module_stages", variants=sets, probe_sha256=sha(raw))
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for v in ("hca", "csa"):
        for b, q in (
            (1, 1),
            (2, 1),
            (8, 1),
            (16, 1),
            (32, 1),
            (1, 8),
            (1, 32),
            (2, 16),
            (2, 64),
            (4, 32),
            (8, 64),
        ):
            for p in (2, 63, 255, 1023) if q == 1 else (0, 126, 511):
                s = dict(
                    family="deepseek_v4",
                    variant=v,
                    boundary="module",
                    requests=[
                        dict(id=str(i), past_tokens=p, query_tokens=q) for i in range(b)
                    ],
                )
                cases.append(dict(spec=s, prediction=predict(s)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/deepseek_v4/module.py")
    )


def measure(lock=LOCK, freeze_fn=freeze):
    import torch
    import vllm
    from benchmarks.vllm.v4_module import collector, layer, invocation
    from harness.collect.graph_time import sample

    f = json.loads(lock.read_text())
    # Different NumPy versions on the collecting host can round derived floats.
    if (
        f != freeze_fn()
        or not vllm.__version__.startswith("0.24.0")
        or torch.cuda.get_device_name() != "NVIDIA B200"
    ):
        raise ValueError("forecast or platform mismatch")
    collector._init_cuda("cuda:0")
    rows = []
    try:
        for v in ("hca", "csa"):
            with layer(v) as (m, conf):
                for c in f["cases"]:
                    s = c["spec"]
                    if s["variant"] != v:
                        continue
                    req = s["requests"]
                    r = req[0]
                    with invocation(
                        m, conf, len(req), r["query_tokens"], r["past_tokens"]
                    ) as (fn, _, out):
                        again = fn()
                        torch.testing.assert_close(again, out)
                        rows.append(
                            dict(case=digest(s), samples_us=sample(fn), finite=True)
                        )
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return dict(
        rows=rows,
        lock_sha256=sha(lock),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        weights="collector dummy",
    )


def score(lock=LOCK, raw_path=RAW / "module_holdout.json", freeze_fn=freeze):
    f = json.loads(lock.read_text())
    raw = json.loads(raw_path.read_text())
    if not matches_forecast(f, freeze_fn()) or raw["lock_sha256"] != sha(lock):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        req = s["requests"][0]
        if digest(s) != r["case"] or not r["finite"]:
            raise ValueError("invalid observation")
        mode = (
            "decode"
            if req["query_tokens"] == 1
            else ("chunk" if req["past_tokens"] else "prefill")
        )
        groups.setdefault(s["variant"] + "_" + mode, []).append(
            dict(
                case=r["case"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]),
            )
        )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "measure", "freeze", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {"build": build, "measure": measure, "freeze": freeze, "score": score}[
            a.action
        ](),
    )
