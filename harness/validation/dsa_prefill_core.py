"""Freeze CPU forecasts before timing native DSA first-prompt core kernels."""

import argparse
import csv
import gzip
from pathlib import Path
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.paths.dsa.prefill_core import sparse_stages
from attention_sim.paths.dsa.prefill_core import predict
from harness.calibration.dsa_prefill_core import compact
from harness.native import persist
from harness.validation.dsa_prefill_indexer import RAW, ROOT
from harness.validation.mla_eval import verified

PRIMITIVES = RAW / "prefill_core_primitives.json"


def problem(b, n):
    return dict(
        family="dsa",
        boundary="core",
        q_heads=128,
        requests=[dict(id=str(i), query_tokens=n, past_tokens=0) for i in range(b)],
    )


def trace_services(b, n, row):
    hw = target_specs()["b200"]
    # Older captures stored locality only. Each prompt can touch at most b*n distinct rows.
    return sparse_stages(
        b,
        n,
        row["near_slot_fraction"],
        row.get("distinct_rows", b * n),
        read_profile("dsa_prefill_stages.json"),
        hw,
        hw,
    )


def freeze():
    shapes = {}
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as src:
        for r in csv.DictReader(src):
            if (r["B200"], r["phase"], r["past"], r["window"]) == (
                "1",
                "context",
                "0",
                "0",
            ):
                b, n = int(r["batch"]), int(r["query"])
                if b <= 128 and 1 < n and b * n <= 8192:
                    shapes.setdefault((b, n), r["id"])
    assert len(shapes) >= 36
    for n in (1023, 1025, 2047, 2049, 4095, 4097):
        shapes.setdefault((1, n), "threshold")
    for shape in ((3, 2432), (5, 1400), (96, 48)):
        shapes.setdefault(shape, "supplemental")
    trained = {(r["batch"], r["length"]) for r in verified(PRIMITIVES)["rows"]}
    if trained & shapes.keys():
        raise ValueError(("probe/holdout overlap", trained & shapes.keys()))
    rows = [
        dict(
            shape=[b, n],
            source=src,
            seed=72973 + b * 31 + n,
            prediction=predict(problem(b, n)),
        )
        for (b, n), src in sorted(shapes.items())
    ]
    doc = dict(
        rows=rows,
        sparse_profile=read_profile("dsa_prefill_stages.json")["id"],
        targets_pct={"p50": 15, "p90": 30},
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "profile"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, freeze() if args.action == "freeze" else compact(PRIMITIVES))
