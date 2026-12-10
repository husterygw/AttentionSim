"""Lock and compare grouped DSM predictions with a same-device paired workload."""

import json
from pathlib import Path
from collections import defaultdict
from statistics import median
import numpy as np
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.paths.sm100 import fp8_kv
from attention_sim.microarch import grouped_merge
from attention_sim.hardware.loader import load, digest
from harness.frozen import check_forecast
from harness.native import sha, persist
from harness.scoring import summary


def forecasts(suite, merge_file=None):
    cases = json.loads(Path(suite).read_text())
    base = load()
    waves = vllm_b200.runtime_profile()
    fp = fp8_kv.load()
    profile = (
        grouped_merge.load()
        if merge_file is None
        else json.loads(Path(merge_file).read_text())
    )
    if profile["id"] != digest({k: v for k, v in profile.items() if k != "id"}):
        raise ValueError("invalid grouped profile digest")

    def point(case, budget):
        args = case["shape"], case["window"], base, waves
        result = {}
        for dtype in ("bf16", "fp8"):
            old = (
                vllm_b200.estimate(*args, budget)
                if dtype == "bf16"
                else fp8_kv.estimate(*args, fp, budget)
            )
            new = grouped_merge.apply(old, case["shape"], dtype, waves, profile)
            result[dtype] = dict(
                old_core=old["core_us"],
                core=new["core_us"],
                old_combined=old["combined_us"],
                combined=new["combined_us"],
                old_merge=old["service_us"]["reduction"],
                new_merge=new["service_us"]["reduction"],
                grid=new["grid"],
                merge=new["merge"],
                config=new.get("merge_config"),
            )
        return result

    return dict(
        suite_sha256=sha(suite),
        profile_id=profile["id"],
        fp8_id=fp["id"],
        base_id=base["id"],
        waves_id=waves["id"],
        solvers={
            m.__name__: sha(m.__file__) for m in (grouped_merge, fp8_kv, vllm_b200)
        },
        rows=[dict(**r, **point(r, None)) for r in cases["holdout"]],
        diagnostic=[dict(**r, **point(r, None)) for r in cases["diagnostic"]],
        interventions=[
            dict(**r, points=[point(r, budget) for budget in r["budgets"]])
            for r in cases["interventions"]
        ],
    )


def freeze(suite, out, merge_file=None):
    persist(out, forecasts(suite, merge_file))


def measure_splits(lock, out):
    import torch, flashinfer.decode, tempfile
    from unittest.mock import patch
    from benchmarks.flashinfer.vllm_local import operator
    from harness.collect.fp8_measure import verify, capture
    from harness.collect.vllm_measure import launches

    locked = json.loads(Path(lock).read_text())
    pairs = []
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        for idx, case in enumerate(locked["interventions"]):
            for dtype in ("bf16", "fp8"):
                torch.manual_seed(997 + idx)
                with operator(
                    dict(case, cache_dtype="auto" if dtype == "bf16" else "fp8"), tmp
                ) as op:
                    obs = []
                    graphs = []
                    for budget in case["budgets"]:
                        with patch.object(
                            flashinfer.decode,
                            "get_device_sm_count",
                            return_value=budget,
                        ):
                            op["core"]()
                            ck = verify(op, case, dtype == "fp8")
                            obs.append(
                                dict(
                                    budget=budget,
                                    check=ck,
                                    launches=launches(op["core"], tmp),
                                    samples_us=[],
                                )
                            )
                            graphs.append(capture(op["core"]))
                    for _ in range(5):
                        for graph in graphs:
                            graph.replay()
                    for rep in range(7):
                        for j in (0, 1) if (idx + rep) % 2 == 0 else (1, 0):
                            a, b = (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                            a.record()
                            graphs[j].replay()
                            b.record()
                            b.synchronize()
                            obs[j]["samples_us"].append(a.elapsed_time(b) * 1000 / 30)
                    pairs.append(dict(id=case["id"], dtype=dtype, observations=obs))
    persist(
        out,
        dict(
            lock_sha256=sha(lock),
            device=str(torch.cuda.get_device_properties(0)),
            pairs=pairs,
        ),
    )


def family(row):
    return "MQA" if row["shape"][2] == 1 else "GQA"


def stats(rows):
    return {k: v for k, v in summary(rows).items() if k != "worst"}


def fmha(obs):
    items = [e for e in obs if e["symbol"].startswith("fmha")]
    return items[0] if len(items) == 1 else dict(symbol="", grid=None)


def compare(suite, lock, holdout, diag, splits, out, merge_file=None):
    locked = json.loads(Path(lock).read_text())
    check_forecast(lock, forecasts(suite, merge_file), ("solvers",))
    raw = json.loads(Path(holdout).read_text())
    retest = json.loads(Path(diag).read_text())
    interventions = json.loads(Path(splits).read_text())
    if (
        raw["frozen_sha256"] != sha(lock)
        or interventions["lock_sha256"] != sha(lock)
        or any(x["suite_sha256"] != sha(suite) for x in (raw, retest))
    ):
        raise ValueError("measurement provenance mismatch")
    if not raw["device"] == retest["device"] == interventions["device"]:
        raise ValueError("different evaluation devices")
    groups = defaultdict(list)
    route_misses = []
    original = {}
    for key, measured in (("rows", raw), ("diagnostic", retest)):
        observations = {x["id"]: x for x in measured["rows"]}
        if set(observations) != {x["id"] for x in locked[key]} or len(
            observations
        ) != len(measured["rows"]):
            raise ValueError("incomplete capture")
        for pred in locked[key]:
            obs = observations[pred["id"]]
            if any(obs[k] != pred[k] for k in ("shape", "window", "phase")):
                raise ValueError("shape mismatch")
            for dtype, item in obs["measurements"].items():
                if not item["check"]["passed"]:
                    raise ValueError("numerical verification failed")
                path = fmha(item["core"]["launches"])
                model = pred[dtype]
                if "CgaVar" not in path["symbol"] or path["grid"] != model["grid"]:
                    route_misses.append([pred["id"], dtype, path])
                for bound in ("core", "combined"):
                    actual = median(item[bound]["samples_us"])
                    if key == "diagnostic":
                        original.setdefault(dtype, {})[bound] = dict(
                            actual=actual, old=model["old_" + bound], new=model[bound]
                        )
                        continue
                    for version, label in (("old", "old_" + bound), ("new", bound)):
                        row = dict(
                            id=pred["id"], predicted_us=model[label], actual_us=actual
                        )
                        for label2 in ("all", family(pred)):
                            groups[dtype, bound, version, label2].append(row)
    by_id = {r["id"]: r for r in locked["interventions"]}
    details = []
    if sorted((x["id"], x["dtype"]) for x in interventions["pairs"]) != sorted(
        (i, d) for i in by_id for d in ("bf16", "fp8")
    ):
        raise ValueError("incomplete split data")
    for pair in interventions["pairs"]:
        a, b = pair["observations"]
        dtype = pair["dtype"]
        case = by_id[pair["id"]]
        if [a["budget"], b["budget"]] != case["budgets"]:
            raise ValueError("incorrect budgets")
        x, y = (fmha(o["launches"]) for o in (a, b))
        eligible = (
            all(o["check"]["passed"] for o in (a, b))
            and x["symbol"] == y["symbol"]
            and "CgaVar" in x["symbol"]
            and x["grid"][0] != y["grid"][0]
        )
        measured = median(b["samples_us"]) - median(a["samples_us"])
        resolved = any(
            np.percentile(o["samples_us"], 90) < np.percentile(v["samples_us"], 10)
            for o, v in ((a, b), (b, a))
        )
        entry = dict(
            id=pair["id"],
            dtype=dtype,
            eligible=eligible,
            resolved=bool(resolved),
            measured=measured,
        )
        for v, key in (("old", "old_core"), ("new", "core")):
            delta = case["points"][1][dtype][key] - case["points"][0][dtype][key]
            entry[v] = dict(delta=delta, correct=delta * measured > 0)
        details.append(entry)
    persist(
        out,
        dict(
            lock_sha256=sha(lock),
            raw_sha256={Path(f).name: sha(f) for f in (holdout, diag, splits)},
            original=original,
            route_misses=route_misses,
            groups={"/".join(k): stats(v) for k, v in groups.items()},
            pairs=details,
        ),
    )


if __name__ == "__main__":
    import sys

    {"freeze": freeze, "split": measure_splits, "score": compare}[sys.argv[1]](
        *sys.argv[2:]
    )
