"""Lock fresh B200 MLA geometries using only shape columns of the ops_simu catalog."""

import csv
import gzip
from math import log2

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.validation.mla_confirmation import ROOT
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK

SUITE = ROOT / "configs/suites/mla/local_module.json"
PRIMITIVES = ROOT / "configs/suites/mla/local_module_primitives.json"


def geometry(c):
    return tuple(c[k] for k in ("phase", "b", "h", "q", "p"))


def expand(g, split):
    phase, b, h, q, p = g
    return [
        {
            "split": split,
            "phase": phase,
            "b": b,
            "h": h,
            "q": q,
            "p": p,
            "compute": compute,
            "cache": cache,
            "gemm": gemm,
        }
        for compute, cache in (("bf16", "bf16"), ("bf16", "fp8"), ("fp8", "fp8"))
        if phase == "context" or compute == "bf16"
        for gemm in ("bf16", "fp8_block", "nvfp4")
    ]


def build():
    prior = verified(LOCK)["rows"]
    used = {geometry(c) for c in prior}
    for file in ("module.json", "projection_confirmation.json"):
        used.update(geometry(c) for c in verified(SUITE.parent / file)["rows"])
    primitive = []
    for j, m in enumerate((1, 3, 11, 27, 47, 127, 317, 797, 1601, 3073, 6145, 8193)):
        for h in (1, 8, 32, 128):
            row = expand(
                ("generation", m, h, 1, 37) if m < 32 else ("context", 1, h, m, 0),
                "local_primitive",
            )[0]
            primitive.append(row)
            used.add(geometry(row))
    obj = {
        "rows": primitive,
        "purpose": "independent native RMSNorm and RoPE, layout-preserving",
    }
    primitive_id = digest(obj)
    persist(PRIMITIVES, dict(obj, id=primitive_id))
    catalog = ROOT / "reports/migration/b200_to_b300/mla/module_archive_rows.csv.gz"
    available = set()
    with gzip.open(catalog, "rt") as f:
        for row in csv.DictReader(f):
            phase = row["phase"]
            b, h, q, step = (
                int(row[k]) for k in ("batch_size", "num_heads", "isl", "step")
            )
            p = step if phase == "context" else step - 1
            if (
                b <= 32
                and b * q <= 8192
                and 0 <= p <= 8191
                and (phase == "generation" or 1 < q <= 2048)
            ):
                available.add((phase, b, h, q, p))
    rows = []
    for phase in ("context", "generation"):
        for j, h in enumerate((1, 2, 4, 8, 16, 32, 64, 128)):
            for k in range(3):
                target_b = (1, 2, 4, 8, 16, 32)[(j + 2 * k) % 6]
                length = ((32, 256, 1536) if phase == "context" else (16, 512, 8192))[k]
                pool = [g for g in available - used if g[0] == phase and g[2] == h]
                chosen = min(
                    pool,
                    key=lambda g: (
                        abs(log2((g[3] + g[4]) / length)) * 2
                        + abs(log2(g[1] / target_b)),
                        g,
                    ),
                )
                rows.extend(expand(chosen, "local_holdout"))
                used.add(chosen)
    obj = {
        "rows": rows,
        "catalog_sha256": sha(catalog),
        "source": "ops_simu B200 MLA TP1 catalog via module_archive_rows; geometry only",
        "primitive_id": primitive_id,
    }
    persist(SUITE, dict(obj, id=digest(obj)))


if __name__ == "__main__":
    build()
