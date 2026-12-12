"""Calibrate detached native stages; freeze and validate entire prompt modules."""

import json
from pathlib import Path
from statistics import median
from argparse import ArgumentParser
from attention_sim.paths.delta.prompt import demands, predict
from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import ROOT, RAW, fit


def build(f):
    file = RAW / (f + "_prompt_probes.json")
    rows = json.loads(file.read_text())["rows"]
    stages = {
        k: fit(
            [demands(r["b"], r["q"], r["h"])[k] for r in rows],
            [median(r["stages_us"][k]) for r in rows],
        )
        for k in ("conv", "core", "gate")
    }
    body = dict(kind=f + "_native_prompt", stages=stages, probe_sha256=sha(file))
    return dict(body, id=digest(body))


def freeze(f):
    cases = []
    for b in (1, 2, 4):
        for q in (8, 32, 64, 128):
            for past in (0, 127):
                for h in (12, 24) if f == "kda" else (16,):
                    s = dict(
                        family=f,
                        route="native_prefill",
                        heads=h,
                        requests=[
                            dict(id=str(i), past_tokens=past, query_tokens=q)
                            for i in range(b)
                        ],
                    )
                    cases.append(
                        dict(
                            spec=s,
                            predictions={
                                k: predict(dict(s, boundary=k))
                                for k in ("core", "module")
                            },
                        )
                    )
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/delta/prompt.py")
    )


def lock_path(f):
    return ROOT / ("reports/b200/delta/" + f + "_prompt_frozen.json")


def measure(f):
    import torch
    import vllm
    from benchmarks.vllm.delta_prefill_module import Case
    from harness.collect.graph_time import sample

    lock = lock_path(f)
    frozen = json.loads(lock.read_text())
    if (
        frozen != freeze(f)
        or vllm.__version__ != "0.32.0"
        or torch.cuda.get_device_name() != "NVIDIA B200"
    ):
        raise ValueError("forecast or platform mismatch")
    rows = []
    with torch.inference_mode():
        for c in frozen["cases"]:
            s = c["spec"]
            req = s["requests"]
            r = req[0]
            case = Case(
                f,
                len(req),
                r["query_tokens"],
                s["heads"],
                7168 if f == "kda" else 1024,
                r["past_tokens"],
            )
            err = case.verify()
            _, _, g, beta = case.parts
            rows.append(
                dict(
                    case=digest(s),
                    core=sample(lambda case=case: case.core(case.mixed, g, beta)),
                    module=sample(case.run),
                    max_abs=err,
                )
            )
            del case
    return dict(
        rows=rows,
        lock_sha256=sha(lock),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )


def score(f):
    lock = lock_path(f)
    frozen = json.loads(lock.read_text())
    obs = json.loads((RAW / (f + "_prompt_holdout.json")).read_text())
    if frozen != freeze(f) or obs["lock_sha256"] != sha(lock):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(frozen["cases"], obs["rows"], strict=True):
        s = c["spec"]
        req = s["requests"][0]
        if digest(s) != r["case"]:
            raise ValueError("case mismatch")
        for k in ("core", "module"):
            groups.setdefault(
                k + ("_continuation" if req["past_tokens"] else "_prefill"), []
            ).append(
                dict(
                    b=len(s["requests"]),
                    q=req["query_tokens"],
                    h=s["heads"],
                    predicted_us=c["predictions"][k]["latency_us"],
                    actual_us=median(r[k]),
                )
            )
    return {k: summary(v) for k, v in groups.items()}


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "measure", "score"))
    p.add_argument("family", choices=("kda", "gdn"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {"build": build, "freeze": freeze, "measure": measure, "score": score}[
            a.action
        ](a.family),
    )
