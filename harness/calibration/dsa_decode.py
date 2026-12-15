"""Freeze SM100 services from isolated primitive counters and CUDA Graph timings."""

from collections import defaultdict
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.paths.dsa.decode_services import backend, work
from harness.calibration.worker_mla_expanded import fit
from harness.validation.mla_eval import verified
from harness.suites.mla_suite import ROOT

RAW = ROOT / "data/raw/b200/dsa"


def build():
    src = target_specs()["b200"]
    groups = defaultdict(list)
    mapping = []
    sources = {}
    for name in ("sparse", "sparse_capacity"):
        doc = verified(RAW / f"{name}_primitives.json")
        sources[name] = doc["id"]
        for row in doc["rows"]:
            b, h, k = row["b"], row["h"], row["k"]
            if backend(h) != row["backend"]:
                raise ValueError("different kernel in sparse calibration")
            fused, gather, _ = work(b, h, k, row["features"], src, src)
            samples = row["samples_us"]
            groups[backend(h)].append((fused, median(samples["fused"])))
            if "gather" in samples:
                groups["gather"].append((gather, median(samples["gather"])))
                mapping.append(median(samples["mapping"]))
    body = dict(sources=sources, mapping=median(mapping))
    for key, rows in groups.items():
        fields = rows[0][0]
        coefficients = fit([(list(q.values()), t) for q, t in rows])
        body[key] = dict(zip(fields, coefficients, strict=True))
    return dict(body, id=digest(body))
