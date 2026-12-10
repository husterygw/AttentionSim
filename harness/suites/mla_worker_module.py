"""Choose an independent TP1 worker panel from the ops_simu shape catalog."""

import csv
import gzip
from math import log2

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.suites.mla_local import PRIMITIVES, SUITE, expand, geometry
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK, ROOT

PANEL = ROOT / "configs/suites/mla/worker_module.json"
CATALOG = ROOT / "reports/migration/b200_to_b300/mla/module_archive_rows.csv.gz"


def build():
    inspected = {(1, 127), (2, 512), (1, 128)}
    used = {geometry(c) for f in (PRIMITIVES, SUITE, LOCK) for c in verified(f)["rows"]}
    available = set()
    with gzip.open(CATALOG, "rt") as f:
        for record in csv.DictReader(f):
            phase = record["phase"]
            b, h, q, k = (
                int(record[k]) for k in ("batch_size", "num_heads", "isl", "step")
            )
            if phase == "context" and (q < 16 or k):
                continue
            visible = q if phase == "context" else k
            if (
                h == 128
                and b <= 32
                and (16 if phase == "context" else 2) <= visible < 8192
                and b * visible <= 8192
                and (b, visible) not in inspected
            ):
                available.add((phase, b, h, q, k - 1 if phase == "generation" else 0))
    used.update(
        geometry(c) for c in verified(PANEL.with_stem("worker_module_initial"))["rows"]
    )
    catalog_count = 0
    rows = []
    for phase in ("context", "generation"):
        selected = []
        for length in (
            (32, 128, 512, 2048) if phase == "context" else (16, 64, 256, 2048)
        ):
            for b in (1, 2, 4, 8, 16, 32):
                pool = [g for g in available - used if g[:2] == (phase, b)]
                if pool:
                    key = min(
                        pool, key=lambda g: (abs(log2((g[3] + g[4]) / length)), g)
                    )
                    selected.append(key)
                    used.add(key)
        while len(selected) < 24:
            pool = [g for g in available - used if g[0] == phase]
            if not pool:
                # The disjoint catalogue is exhausted. Keep the nearest schedule
                # boundaries with fresh per-request lengths derived from real shapes.
                for _, b, h, q, p in sorted(g for g in available if g[0] == phase):
                    for delta in (2, 3, 5):
                        new_q, new_p = (
                            (q + delta, p) if phase == "context" else (q, p + delta)
                        )
                        g = phase, b, h, new_q, new_p
                        if b * (new_q + new_p) <= 8192 and g not in used:
                            pool.append(g)
            key = min(pool, key=lambda g: (sum(x[1] == g[1] for x in selected), g))
            selected.append(key)
            used.add(key)
        for key in selected:
            catalog_count += key in available
            rows.extend(
                dict(c, capture_max_length=8192) for c in expand(key, "worker_holdout")
            )
    return {
        "rows": rows,
        "catalog_sha256": sha(CATALOG),
        "runtime": "vLLM 0.32.0",
        "tp": 1,
        "catalog_exact_geometries": catalog_count,
    }


if __name__ == "__main__":
    panel = build()
    persist(PANEL, dict(panel, id=digest(panel)))
