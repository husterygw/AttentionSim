"""Pre-register fixed, random and sequential six-probe fits on a new B200 recurrence grid."""

import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.paths.delta.prepared import features
from attention_sim.hardware.loader import read_profile
from harness.calibration.adaptive import relative_design
from harness.native import persist, sha
from harness.validation.delta import ROOT, RAW, fit

LOCK = ROOT / "reports/b200/delta/adaptive_frozen.json"


def freeze():
    target = read_profile("dsa_portable.json")["targets"]["b200"]

    def design(streams, q):
        return features("recurrent", streams, q, target, target)["recurrence"]

    result = {}
    for family in ("kda", "gdn"):
        probes = RAW / (family + "_probes.json")
        data = [
            r
            for r in json.loads(probes.read_text())["rows"]
            if r["route"] == "recurrent"
        ]
        x = np.array([design(r["streams"], r["q"]) for r in data])
        y = np.array([median(r["stages_us"]["recurrence"]) for r in data])
        picks = {
            "adaptive": relative_design(x, y.__getitem__, 6),
            "fixed": list(range(6)),
            "all": list(range(len(data))),
        }
        for seed in range(24):
            picks[f"random{seed}"] = (
                np.random.default_rng(seed).choice(len(x), 6, replace=False).tolist()
            )
        weights = {name: fit(x[ids], y[ids]) for name, ids in picks.items()}
        cases = []
        for streams in (5, 35, 117, 397, 863, 1873):
            for q in (1, 2, 4):
                fx = np.array(design(streams, q))
                cases.append(
                    dict(
                        streams=streams,
                        q=q,
                        us={name: float(fx @ w) for name, w in weights.items()},
                    )
                )
        result[family] = dict(picks=picks, cases=cases, probe_sha256=sha(probes))
    return result


def measure():
    import torch, vllm
    from benchmarks.vllm.delta_core import DeltaCase
    from harness.collect.graph_time import sample

    f = json.loads(LOCK.read_text())
    if (
        f != freeze()
        or vllm.__version__ != "0.32.0"
        or torch.cuda.get_device_name() != "NVIDIA B200"
    ):
        raise ValueError("forecast or platform differs")
    rows = []
    with torch.inference_mode():
        for family, v in f.items():
            for c in v["cases"]:
                case = DeltaCase(family, 1, c["q"], c["streams"], "recurrent")
                case.run()
                rows.append(
                    dict(
                        family=family,
                        q=c["q"],
                        streams=c["streams"],
                        samples_us=sample(case.run),
                    )
                )
    return dict(
        lock_sha256=sha(LOCK),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        rows=rows,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "adaptive_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    results = {}
    for family, v in f.items():
        errors = {}
        for c, r in zip(
            v["cases"], [r for r in raw["rows"] if r["family"] == family], strict=True
        ):
            if (c["q"], c["streams"]) != (r["q"], r["streams"]):
                raise ValueError("shape mismatch")
            obs = median(r["samples_us"])
            for name, t in c["us"].items():
                errors.setdefault(name, []).append(100 * abs(t / obs - 1))
        quantiles = {k: np.percentile(err, [50, 90]) for k, err in errors.items()}
        metrics = {k: quantiles[k] for k in ("adaptive", "all", "fixed")}
        metrics["random_median_run"] = np.median(
            [v for k, v in quantiles.items() if k.startswith("random")], axis=0
        )
        results[family] = dict(
            n=len(v["cases"]),
            n_train_full=12,
            n_train_reduced=6,
            ape_pct={
                k: dict(p50=float(a), p90=float(b)) for k, (a, b) in metrics.items()
            },
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"freeze": freeze, "measure": measure, "score": score}[a.action]())
