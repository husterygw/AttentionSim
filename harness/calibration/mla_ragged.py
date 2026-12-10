"""Identify ragged worker services from rectangles and preparation from isolated operators."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, load
from attention_sim.microarch.mla_ragged import work, group
from harness.calibration.mla_nonsplit import fit
from harness.native import persist, sha


def build(raw, out, base_path=None):
    data = json.loads(raw.read_text())
    base = load(base_path)
    if data["device"] != "NVIDIA B200" or data["sm"] != base["sm"]:
        raise ValueError("wrong GPU")
    coeff = {}
    for g in ("one_q_tile", "multiple_q_tiles"):
        features, times = [], []
        for row in data["rectangles"]:
            b, h, q, k = row["shape"]
            if k <= q or row["max_abs"] > 0.15:
                raise ValueError("invalid rectangular probe")
            if group(q) == g:
                features.append(work(b, h, q, k, base["sm"])[1])
                times.append(median(row["samples_us"]))
        coeff[g] = fit(features, times)
    stage = {}
    for row in data["stages"]:
        stage.setdefault(row["kind"], {})[str(row["size"])] = median(row["samples_us"])
    doc = dict(
        kind="mla_ragged_prefill_precision",
        base_id=base["id"],
        raw_sha256=sha(raw),
        coefficients=coeff,
        stage_us=stage,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    build(a.raw, a.out)
