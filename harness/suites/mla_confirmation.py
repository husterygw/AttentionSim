"""Independent stratified confirmation geometries, selected without any timings."""

import csv
import gzip
import hashlib

from attention_sim.hardware.loader import digest
from harness.native import persist
from harness.suites.mla_suite import ROOT, SUITE, CATALOG
from harness.validation.mla_eval import verified


def select():
    source = verified(SUITE / "suite.json")
    prior = {tuple(x) for x in source["holdout"]}
    prior.update(
        tuple(r["shape"])
        for r in verified(ROOT / "reports/b200/mla/intervention_frozen.json")["rows"]
    )
    with gzip.open(SUITE / CATALOG, "rt") as stream:
        rows = [tuple(map(int, r.values())) for r in csv.DictReader(stream)]
    chosen = []
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        for lo, hi in ((1, 64), (65, 4096), (4097, 131072)):
            candidates = sorted(
                (
                    s
                    for s in rows
                    if s not in prior
                    and s[1] == h
                    and lo <= s[2] <= hi
                    and s[0] * max(s[2], 64) <= 2**20
                ),
                key=lambda s: hashlib.sha256(f"mla-confirm-2026/{s}".encode()).digest(),
            )
            first = candidates[0]
            chosen.extend((first, next(s for s in candidates if s[0] != first[0])))
    doc = dict(catalog_id=source["id"], holdout=[list(s) for s in chosen])
    doc["id"] = digest(doc)
    return doc


if __name__ == "__main__":
    persist(SUITE / "confirmation.json", select())
