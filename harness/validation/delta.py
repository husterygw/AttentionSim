"""Stage-only calibration and a separate, paired native FLA holdout."""

import argparse
import json
from copy import copy
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np
from attention_sim.paths.delta.prepared import features, predict
from attention_sim.hardware.loader import digest, read_profile
from harness.native import persist, sha
from harness.scoring import summary

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/delta"


def fit(x, y):
    # Enumerate tiny nonnegative active sets; prefer fewer parameters if
    # within one percentage point of the full model's primitive RMS error.
    candidates = []
    x = np.array(x)
    y = np.array(y)
    for n in range(1, x.shape[1] + 1):
        for idx in combinations(range(x.shape[1]), n):
            mat = x[:, idx] / y[:, None]
            w, _, rank, _ = np.linalg.lstsq(mat, np.ones(len(y)), rcond=None)
            if rank != n or min(w) <= 0:
                continue
            coeff = np.zeros(x.shape[1])
            coeff[list(idx)] = w
            candidates.append(
                (float(np.sqrt(np.mean((mat @ w - 1) ** 2))), n, coeff.tolist())
            )
    best = min(c[0] for c in candidates)
    return min((n, e, c) for e, n, c in candidates if e <= best + 0.01)[2]


def build(family):
    raw = RAW / (family + "_probes.json")
    data = json.loads(raw.read_text())
    src = read_profile("dsa_portable.json")["targets"]["b200"]
    points = {}
    for r in data["rows"]:
        for k, x in features(r["route"], r["streams"], r["q"], src, src).items():
            points.setdefault(k, []).append((x, median(r["stages_us"][k])))
    stages = {k: fit(*zip(*v)) for k, v in points.items()}
    body = dict(
        kind="fla_delta_stages", family=family, stages=stages, probe_sha256=sha(raw)
    )
    return dict(body, id=digest(body))


def freeze(family):
    cases = []
    heads = (12, 24, 48) if family == "kda" else (16,)
    for route in ("chunk", "recurrent"):
        batches = (1, 2, 4) if route == "chunk" else (1, 2, 4, 8, 16, 32)
        lengths = (4, 16, 32, 63, 65, 128, 256) if route == "chunk" else (1, 2, 4)
        for b in batches:
            for h in heads:
                for q in lengths:
                    s = dict(
                        family=family,
                        boundary="core",
                        route=route,
                        heads=h,
                        requests=[dict(id=str(i), query_tokens=q) for i in range(b)],
                    )
                    cases.append(dict(spec=s, prediction=predict(s)))
    return dict(cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/delta/prepared.py"))


def measure(family, lock):
    import torch
    import vllm
    from benchmarks.vllm.delta_core import DeltaCase
    from harness.collect.mla_gated import capture, trace
    from tempfile import TemporaryDirectory

    f = json.loads(lock.read_text())
    if (
        f != freeze(family)
        or torch.cuda.get_device_name() != "NVIDIA B200"
        or vllm.__version__ != "0.32.0"
    ):
        raise ValueError("incompatible delta forecast or platform")
    result = []
    signatures = {}
    with torch.inference_mode(), TemporaryDirectory() as tmp:
        for row in f["cases"]:
            s = row["spec"]
            route = s["route"]
            q = s["requests"][0]["query_tokens"]
            case = DeltaCase(family, len(s["requests"]), q, s["heads"], route)
            err = case.verify()
            if route not in signatures:
                signatures[route] = [
                    x["name"] for x in trace(capture(case.run), Path(tmp))
                ]
            # KDA chunk aliases V for output. Restore every slot before replay
            # outside the timed events; no iteration reads a previous output as V.
            slots = []
            for _ in range(8):
                c = copy(case)
                c.state = case.saved.clone()
                c.v = case.input_v.clone()
                slots.append(c)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for c in slots:
                    c.run()
            samples = []
            for _ in range(8):
                for c in slots:
                    c.state.copy_(case.saved)
                    c.v.copy_(case.input_v)
                torch.cuda._sleep(2000000)
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                samples.append(a.elapsed_time(b) * 1000 / 8)
            result.append(dict(case=digest(s), samples_us=samples[1:], max_abs=err))
            del graph, slots
    return dict(
        lock_sha256=sha(lock),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        signatures=signatures,
        rows=result,
    )


def score(family):
    lock = ROOT / ("reports/b200/delta/" + family + "_frozen.json")
    f = json.loads(lock.read_text())
    raw = json.loads((RAW / (family + "_holdout.json")).read_text())
    if f != freeze(family) or raw["lock_sha256"] != sha(lock):
        raise ValueError("forecast mismatch")
    groups = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        s = c["spec"]
        if digest(s) != r["case"]:
            raise ValueError("holdout identity mismatch")
        q = s["requests"][0]["query_tokens"]
        key = (
            s["route"]
            if s["route"] == "chunk"
            else ("decode" if q == 1 else "multi_token_recurrent")
        )
        groups.setdefault(key, []).append(
            dict(
                b=len(s["requests"]),
                h=s["heads"],
                q=q,
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]),
            )
        )
    return {k: summary(rows) for k, rows in groups.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "measure", "score"))
    p.add_argument("family", choices=("kda", "gdn"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    lock = ROOT / ("reports/b200/delta/" + a.family + "_frozen.json")
    fn = {
        "build": build,
        "freeze": freeze,
        "score": score,
        "measure": lambda f: measure(f, lock),
    }[a.action]
    persist(a.out, fn(a.family))
