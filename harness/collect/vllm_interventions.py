"""Same BF16 operands, page table and cubin family, changing the launcher's SM budget."""

import argparse
import json
import tempfile
from pathlib import Path
from itertools import chain
from statistics import median
from harness.native import persist, sha
from attention_sim.hardware.loader import load
from attention_sim.paths.sm100 import runtime_profile, estimate


def freeze(out, profile_path=None, expanded=False):
    profile = runtime_profile(profile_path)
    base = load()
    rows = []
    from harness.suites.vllm_wave_suite import split_cases
    from attention_sim.paths import sm100 as vllm_b200

    repeat = [[1, 16, 1, 1, k - 1] for k in (24576, 49152)]
    shapes = (
        chain(split_cases(), repeat)
        if expanded
        else (
            [b, h, g, 1, p]
            for b, h, g in [(1, 16, 1), (1, 32, 4), (2, 32, 4), (4, 32, 8)]
            for p in (6143, 24575, 49151)
        )
    )
    for b, h, g, q, past in shapes:
        case = dict(shape=[b, h, g, 1, past], phase="generation", window=0)
        for budget in (32, 148):
            pred = estimate(case["shape"], 0, base, profile, sm_budget=budget)
            rows.append(
                dict(
                    case,
                    purpose="regression"
                    if expanded and case["shape"] in repeat
                    else "evaluation",
                    merge=pred["merge"],
                    budget=budget,
                    predicted_us=pred["core_us"],
                    split=pred["splits"],
                )
            )
    persist(
        out,
        dict(
            profile_id=profile["id"], solver_sha256=sha(vllm_b200.__file__), rows=rows
        ),
    )


def measure(frozen, out, profile_path=None):
    from unittest.mock import patch
    from benchmarks.flashinfer.vllm_local import operator
    from harness.collect.vllm_measure import check, launches
    from attention_sim.paths import sm100 as vllm_b200
    import torch
    import flashinfer.decode
    import numpy as np

    obj = json.loads(frozen.read_text())
    if obj["profile_id"] != runtime_profile(profile_path)["id"]:
        raise ValueError("profile mismatch")
    if obj.get("solver_sha256", sha(vllm_b200.__file__)) != sha(vllm_b200.__file__):
        raise ValueError("solver mismatch")
    rows = []
    pairs = []
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        for i in range(0, len(obj["rows"]), 2):
            configs = obj["rows"][i : i + 2]
            torch.manual_seed(930 + i)
            with operator(configs[0], folder) as op:
                values = []
                graphs = []
                for pred in configs:
                    # The installed TRT-LLM launch ABI accepts sm_count. Restrict only the
                    # scheduler budget in its Python caller; physical resources stay fixed.
                    with patch.object(
                        flashinfer.decode,
                        "get_device_sm_count",
                        return_value=pred["budget"],
                    ):
                        op["core"]()
                        verified = check(op, pred, {})["outputs"]["vllm"]["passed"]
                        values.append(op["output"].clone())
                        obs = launches(op["core"], folder)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for _ in range(30):
                                op["core"]()
                        graphs.append(graph)
                        samples = []
                    matrices = [e for e in obs if e["symbol"].startswith("fmha")]
                    rows.append(
                        dict(
                            pred,
                            samples_us=samples,
                            launches=obs,
                            verified=verified,
                            observed_split=matrices[0]["grid"][0]
                            if len(matrices) == 1
                            else None,
                        )
                    )
                a, b = rows[-2:]
                for _ in range(5):
                    for graph in graphs:
                        graph.replay()
                for rep in range(7):
                    for idx in (0, 1) if (rep + i // 2) % 2 == 0 else (1, 0):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        graphs[idx].replay()
                        end.record()
                        end.synchronize()
                        rows[-2 + idx]["samples_us"].append(
                            start.elapsed_time(end) * 1000 / 30
                        )
                for row in (a, b):
                    row["us"] = median(row["samples_us"])
                symbols = [
                    next(
                        (
                            e["symbol"]
                            for e in r["launches"]
                            if e["symbol"].startswith("fmha")
                        ),
                        None,
                    )
                    for r in (a, b)
                ]
                delta = b["us"] - a["us"]
                forecast = b["predicted_us"] - a["predicted_us"]
                eligible = (
                    a["verified"]
                    and b["verified"]
                    and a["observed_split"] != b["observed_split"]
                    and None not in (a["observed_split"], b["observed_split"])
                )
                resolved = any(
                    np.percentile(x["samples_us"], 90)
                    < np.percentile(y["samples_us"], 10)
                    for x, y in [(a, b), (b, a)]
                )
                pairs.append(
                    dict(
                        shape=a["shape"],
                        splits=[a["observed_split"], b["observed_split"]],
                        eligible=eligible,
                        same_kernel=symbols[0] == symbols[1],
                        purpose=a.get("purpose", "evaluation"),
                        resolved=bool(resolved),
                        predicted_delta_us=forecast,
                        delta_us=delta,
                        correct=bool(delta * forecast > 0),
                        max_output_delta=float(
                            (values[0].float() - values[1].float()).abs().max()
                        ),
                    )
                )
    persist(
        out,
        dict(
            frozen_sha256=sha(frozen),
            device=str(torch.cuda.get_device_properties(0)),
            rows=rows,
            pairs=pairs,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=("freeze", "measure"))
    a.add_argument("frozen", type=Path)
    a.add_argument("out", type=Path, nargs="?")
    a.add_argument("--profile", type=Path)
    a.add_argument("--expanded", action="store_true")
    v = a.parse_args()
    if v.action == "freeze":
        freeze(v.frozen, v.profile, v.expanded)
    else:
        measure(v.frozen, v.out, v.profile)
