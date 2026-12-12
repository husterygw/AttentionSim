"""Retrospective equal-count experiment on B200 recurrence primitives."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.paths.delta.prepared import features
from attention_sim.hardware.loader import read_profile
from harness.calibration.adaptive import order
from harness.validation.delta import fit, RAW
from harness.native import persist, sha


def audit():
    target = read_profile("dsa_portable.json")["targets"]["b200"]
    result = {}
    for family in ("kda", "gdn"):
        probes = RAW / (family + "_probes.json")
        data = [
            r
            for r in json.loads(probes.read_text())["rows"]
            if r["route"] == "recurrent"
        ]
        x = np.array(
            [
                features("recurrent", r["streams"], r["q"], target, target)[
                    "recurrence"
                ]
                for r in data
            ]
        )
        y = np.array([median(r["stages_us"]["recurrence"]) for r in data])
        errors = {k: [] for k in ("adaptive", "fixed", "random")}
        for held in range(len(data)):
            train = np.delete(np.arange(len(data)), held)
            seqs = {"adaptive": order(x[train], 6), "fixed": list(range(6))}
            for name, seq in seqs.items():
                chosen = train[seq]
                w = fit(x[chosen], y[chosen])
                errors[name].append(100 * abs(x[held] @ w / y[held] - 1))
            # Median over reproducible random orders for this held-out point.
            draws = []
            for seed in range(12):
                chosen = np.random.default_rng(seed).choice(train, 6, replace=False)
                draws.append(
                    100 * abs(x[held] @ fit(x[chosen], y[chosen]) / y[held] - 1)
                )
            errors["random"].append(median(draws))
        result[family] = dict(
            budget=6,
            candidates=len(data) - 1,
            held_out=len(data),
            probe_sha256=sha(probes),
            results={
                k: dict(p50=float(np.median(v)), p90=float(np.percentile(v, 90)))
                for k, v in errors.items()
            },
        )
    return result


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    persist(p.parse_args().out, audit())
