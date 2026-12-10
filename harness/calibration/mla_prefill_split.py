"""Fit only measured stage service to independent rectangular FA4 probes."""

import json
from statistics import median

import numpy as np
from attention_sim.hardware.loader import digest, read_profile, load
from attention_sim.microarch.mla_prefill_split import work
from harness.native import persist, sha


def build(raw, out, parent_path=None, base_path=None):
    data = json.loads(raw.read_text())
    parent = read_profile("mla_prefill.json", parent_path)
    base = load(base_path)
    if (
        data["sm"] != base["sm"]
        or parent["base_id"] != base["id"]
        or "B200" not in data["device"]
    ):
        raise ValueError("incompatible split calibration")
    f, c, forward, combine, prepare = [], [], [], [], []
    for row in data["rows"]:
        b, h, q, k = row["shape"]
        w = work(b, h, q, k, row["reserved"], base["sm"])
        if (
            q == k
            or not row["verified"]
            or row["active"] != [w["active_splits"]] * b
            or list(row["stages"]) != ["prepare", "forward", "combine"]
            or list(row["control"]) != ["forward"]
        ):
            raise ValueError("invalid rectangular split measurement")
        f.append([1, w["service_depth"], w["partial_write_bytes"] / 1e6])
        c.append([1, w["output_bytes"] / 1e6, w["partial_read_bytes"] / 1e6])
        forward.append(median(row["stages"]["forward"]["samples_us"]))
        combine.append(median(row["combine_us"]))
        prepare.append(median(row["prepare_us"]))

    def fit(x, y, fields):
        if np.linalg.matrix_rank(x) != 3:
            raise ValueError("unidentifiable stage service")
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        if not np.all(np.isfinite(coef) & (coef >= 0)):
            raise ValueError("invalid stage coefficients")
        return dict(zip(fields, (round(float(v), 9) for v in coef)))

    p = dict(
        kind="mla_expanded_fa4_split",
        base_id=base["id"],
        prefill_id=parent["id"],
        raw_sha256=sha(raw),
        prepare_us=median(prepare),
        forward=fit(
            f, forward, ["startup_us", "kv_tile_us", "partial_write_us_per_mb"]
        ),
        combine=fit(
            c, combine, ["startup_us", "output_us_per_mb", "partial_read_us_per_mb"]
        ),
    )
    p["id"] = digest(p)
    persist(out, p)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.raw, args.out)
