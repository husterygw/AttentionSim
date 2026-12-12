"""Freeze module forecasts and join exclusively by complete split and geometry keys."""

import argparse
import json
from pathlib import Path

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla.module import geometry
from harness.native import persist, sha
from harness.suites.mla_module import SUITE
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified

LOCK = ROOT / "reports/b200/mla/module_frozen.json"


def combine(folder, primitive):
    suite = verified(SUITE)
    rows = []
    for i, c in enumerate(suite["rows"]):
        if (c["split"] == "primitive") != primitive:
            continue
        r = json.loads((folder / f"{i}.json").read_text())
        if r["case"] != c or r["suite_id"] != suite["id"]:
            raise ValueError("case mismatch")
        rows.append(r)
    obj = dict(rows=rows, suite_id=suite["id"])
    return dict(obj, id=digest(obj))


def pred(c, sku):
    return geometry(
        c["b"],
        c["h"],
        c["q"],
        c["p"],
        c["compute"],
        c["cache"],
        c["gemm"],
        c["phase"],
        sku,
    )


def freeze():
    from attention_sim.paths.mla import module as mla_module

    suite = verified(SUITE)
    rows = [
        dict(case=c, forecast=pred(c, "b200"))
        for c in suite["rows"]
        if c["split"] != "primitive"
    ]
    obj = dict(rows=rows, suite_id=suite["id"], model_sha=sha(mla_module.__file__))
    persist(LOCK, dict(obj, id=digest(obj)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("primitive", "freeze", "combine"))
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
    elif a.action == "primitive":
        from harness.calibration.mla_module import build

        path = RAW / "module_primitives.json"
        persist(path, combine(a.work, True))
        persist(ROOT / "data/profiles/b200/mla_module.json", build(path))
    else:
        persist(RAW / "module_confirmation.json", combine(a.work, False))
