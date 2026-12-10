"""Fresh worker decode shapes derived from the ops_simu TP1 catalog."""

import csv
import gzip
from math import log2

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.suites.mla_local import PRIMITIVES, SUITE, expand, geometry
from harness.suites.mla_worker_module import CATALOG, PANEL
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK

DECODE_PANEL = PANEL.with_stem("worker_decode")
PRIMITIVE_BATCHES = (1, 2, 3, 4, 5, 7, 8, 15, 16, 24, 31, 32)
PRIMITIVE_LENGTHS = (11, 31, 32, 33, 95, 191, 383, 767, 1025, 1535, 3073, 6145)


def build():
    used = {
        (b, q + p)
        for path in (
            PRIMITIVES,
            SUITE,
            LOCK,
            PANEL,
            PANEL.with_stem("worker_module_initial"),
        )
        for case in verified(path)["rows"]
        for phase, b, h, q, p in (geometry(case),)
        if phase == "generation" and h == 128
    }
    used.update((b, k) for b in PRIMITIVE_BATCHES for k in PRIMITIVE_LENGTHS)
    used.add((2, 512))
    catalog = set()
    with gzip.open(CATALOG, "rt") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "generation" and int(r["num_heads"]) == 128:
                b, k = int(r["batch_size"]), int(r["step"])
                if b * k <= 8192 and 2 <= k < 8192:
                    catalog.add((b, k))
    rows, selections = [], []
    for b in (1, 2, 4, 8, 16, 32):
        for hint in (24, 112, 464, 2400):
            target = min(hint, 8192 // b)
            candidates = {
                (base + delta, base)
                for batch, base in catalog
                if b == batch
                for delta in (0, -3, 3, -7, 7, -15, 15)
                if 2 <= base + delta < 8192
                and b * (base + delta) <= 8192
                and (b, base + delta) not in used
            }
            k, base = min(
                candidates,
                key=lambda pair: (
                    abs(log2(pair[0] / target)) + 0.08 * (pair[0] != pair[1]),
                    pair[0],
                    pair[1],
                ),
            )
            used.add((b, k))
            selections.append({"b": b, "length": k, "catalog_length": base})
            rows.extend(
                dict(c, capture_max_length=8192)
                for c in expand(
                    ("generation", b, 128, 1, k - 1), "worker_decode_holdout"
                )
            )
    return {
        "rows": rows,
        "selections": selections,
        "catalog_sha256": sha(CATALOG),
        "runtime": "vLLM 0.32.0",
        "tp": 1,
    }


if __name__ == "__main__":
    payload = build()
    persist(DECODE_PANEL, dict(payload, id=digest(payload)))
