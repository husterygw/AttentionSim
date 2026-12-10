"""Identify positive service coefficients using independent rectangular FA4 kernels."""

import json
from itertools import combinations
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest, load
from attention_sim.microarch.mla_nonsplit import static_features, varlen_features
from harness.native import persist, sha


def fit(features, times):
    fields = list(features[0])
    x = np.array([[r[f] for f in fields] for r in features]) / np.array(times)[:, None]
    best_loss = float("inf")
    result = None
    for size in range(1, len(fields) + 1):
        for columns in combinations(range(len(fields)), size):
            a = x[:, columns]
            weights, _, rank, _ = np.linalg.lstsq(a, np.ones(len(x)), rcond=None)
            if rank != size or np.any(weights < 0):
                continue
            loss = np.mean((a @ weights - 1) ** 2)
            if loss < best_loss:
                best_loss = loss
                result = {
                    fields[col]: round(float(value), 10)
                    for col, value in zip(columns, weights)
                }
    if not result:
        raise ValueError("unidentifiable worker service")
    return result


def group(q):
    return "static_1" if q <= 128 else "static_2" if q <= 256 else "varlen"


def reserved(b, h, q, k):
    return q == 72 or b * h in (147, 297, 593) if q <= 256 else k == 5 * q // 4 + 32


def build(raw, out, base_path=None):
    data = json.loads(raw.read_text())
    base = load(base_path)
    if "B200" not in data["device"] or data["sm"] != base["sm"]:
        raise ValueError("incompatible FA4 calibration")
    coef = {}
    for mode in ("static_1", "static_2", "varlen"):
        features, times = [], []
        for row in data["rows"]:
            b, h, q, k = row["shape"]
            if q == k or not row["verified"] or len(row["samples_us"]) != 7:
                raise ValueError("invalid rectangular calibration")
            if group(q) != mode or row["shared"] or reserved(b, h, q, k):
                continue
            f = (static_features if q <= 256 else varlen_features)(
                b, h, q, k, base["sm"]
            )
            # Static one-stage probes vary token bytes independently of the number of waves.
            if mode != "static_1":
                del f["operand_mb"]
            features.append(f)
            times.append(median(row["samples_us"]))
        coef[mode] = fit(features, times)
    p = dict(
        kind="mla_fa4_nonsplit",
        base_id=base["id"],
        raw_sha256=sha(raw),
        coefficients=coef,
    )
    p["id"] = digest(p)
    persist(out, p)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.raw, a.out)
