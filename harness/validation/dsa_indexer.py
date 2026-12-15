"""Lock DSA predictions from prepared-input microbenchmarks and score local holdouts."""

import argparse
import csv
import gzip
from pathlib import Path

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.indexer import predict
from harness.calibration.dsa_indexer import compact as build
from harness.native import persist
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import verified

RAW = ROOT / "data/raw/b200/dsa"
REPORT = ROOT / "reports/b200/dsa"
PROFILE = ROOT / "data/profiles/b200/dsa_scan.json"


def spec(b, n):
    return dict(
        family="dsa",
        boundary="indexer",
        requests=[dict(id=str(i), past_tokens=n - 1, query_tokens=1) for i in range(b)],
    )


def freeze(profile_path=None):
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        catalog = {}
        for r in csv.DictReader(f):
            if (
                r["phase"] == "generation"
                and r["B200"] == "1"
                and r["query"] == "1"
                and r["window"] == "0"
            ):
                catalog.setdefault((int(r["batch"]), int(r["past"]) + 1), r["id"])
    shapes = [
        (b, n)
        for b in (1, 4, 16, 64, 128)
        for n in (64, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
    ]
    supplemental = [
        (3, 2046),
        (6, 2050),
        (12, 3072),
        (24, 10240),
        (40, 24576),
        (63, 8192),
        (65, 8192),
        (80, 49152),
        (112, 2048),
    ]
    trained = {
        (r["batch"], r["length"]) for r in verified(RAW / "primitives.json")["rows"]
    }
    rows = []
    for b, n in shapes + supplemental:
        if (b, n) in trained:
            raise ValueError("shared calibration and validation geometry")
        rows.append(
            dict(
                shape=[b, n],
                source=catalog[b, n] if (b, n) in shapes else "supplemental",
                prediction=predict(spec(b, n), profile_path=profile_path),
            )
        )
    doc = dict(
        rows=rows,
        protocol="B200, warm standard CUDA Graph, prepared V3.2 index operands, model capacity 65536",
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "profile"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(
        args.out,
        freeze() if args.action == "freeze" else build(RAW / "primitives.json"),
    )
