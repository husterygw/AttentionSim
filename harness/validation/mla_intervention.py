"""Change the launcher's SM budget while preserving physical GPU and input tensors."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch
from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import decode as mla
from harness.native import persist, sha
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import verified

LOCK = ROOT / "reports/b200/mla/intervention_frozen.json"
RAW = ROOT / "data/raw/b200/mla/intervention.json"


def freeze(path):
    rows = []
    for b, h in ((4, 8), (8, 16)):
        for k in (6144, 24576, 49152):
            shape = [b, h, k]
            budgets = {}
            for n in (32, 148):
                pred = mla.predict(mla.shape_spec(*shape), launch_sm_budget=n)
                budgets[str(n)] = dict(
                    core_us=pred["core_us"], splits=pred["schedule"]["splits"]
                )
            rows.append(dict(shape=shape, budgets=budgets))
    doc = dict(
        rows=rows, solver_sha256=sha(mla.__file__), profile_id=pred["profile_id"]
    )
    from attention_sim.microarch import mla_worker
    from attention_sim.schedules import mla as scheduler

    doc["source_sha256"] = dict(
        worker=sha(mla_worker.__file__), scheduler=sha(scheduler.__file__)
    )
    doc["id"] = digest(doc)
    persist(path, doc)


def measure(lock_path, out):
    import torch
    from flashinfer.mla import _core
    from benchmarks.flashinfer.mla import operator
    from harness.collect.mla_measure import launches

    cfg = verified(lock_path)
    if torch.cuda.get_device_properties(0).multi_processor_count != 148:
        raise ValueError("requires B200 with 148 SMs")
    rows = []
    for i, case in enumerate(cfg["rows"]):
        torch.manual_seed(8020 + i)
        run, verify, _ = operator(*case["shape"])
        graphs, obs = {}, {}
        for n in (148, 32):
            with (
                patch.object(_core, "get_device_sm_count", return_value=n)
                if n == 32
                else nullcontext()
            ):
                verify(run())
                kernels = launches(run)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(8):
                        run()
                graphs[n] = g
                g.replay()
                obs[n] = dict(kernels=kernels, samples_us=[])
        for rep in range(8):
            for n in (32, 148) if rep % 2 else (148, 32):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graphs[n].replay()
                end.record()
                end.synchronize()
                obs[n]["samples_us"].append(start.elapsed_time(end) * 1000 / 8)
        a, z = [obs[n]["kernels"] for n in (32, 148)]
        pure = (
            len(a) == len(z) == 1
            and a[0]["name"] == z[0]["name"]
            and "MultiCtasKv" in a[0]["name"]
            and a[0]["block"] == z[0]["block"]
            and a[0]["grid"][1:] == z[0]["grid"][1:]
            and a[0]["grid"][0] != z[0]["grid"][0]
        )
        delta = median(obs[32]["samples_us"]) - median(obs[148]["samples_us"])
        expected = case["budgets"]["32"]["core_us"] - case["budgets"]["148"]["core_us"]
        rows.append(
            dict(
                shape=case["shape"],
                budgets=obs,
                same_kernel_changed_kv_grid=pure,
                predicted_delta_us=expected,
                measured_delta_us=delta,
                matched_direction=bool(expected * delta > 0) if pure else None,
            )
        )
    persist(
        out, dict(forecast_id=cfg["id"], device=torch.cuda.get_device_name(), rows=rows)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "measure"])
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.out or a.lock)
    else:
        measure(a.lock, a.out or RAW)
