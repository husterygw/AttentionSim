"""Freeze B200 FA4 worker service from rectangular probes, independent of prompts."""

import json
from statistics import median

from attention_sim.hardware.loader import digest, load, read_profile
from harness.native import persist, sha


def build(raw, out, base_path=None, launch_path=None):
    data = json.loads(raw.read_text())
    base = load(base_path)
    launch = read_profile("mla.json", launch_path)
    if data["sm"] != base["sm"] or launch["base_id"] != base["id"]:
        raise ValueError("incompatible B200 calibration")
    series, merge, short = {}, {}, {}
    for row in data["rows"]:
        t = median(row["samples_us"])
        if row["kind"] == "combine":
            merge.setdefault(str(row["splits"]), {})[str(row["rows"])] = t
        elif row["q"] < 127:
            short.setdefault(str(row["workers"]), {})[str(row["q"])] = t
        else:
            key = (row["q"], row["tile_n"], row["workers"])
            series.setdefault(key, {})[(row["shared"], row["k"] // row["tile_n"])] = t
    curves = {}
    for (q, kn, workers), points in series.items():
        # Depth 7 is reserved as an independent interpolation check.
        init = points[True, 1] - launch["launch_us"]
        slope = (points[True, 32] - points[True, 4]) / 28
        private_delta = max(0.0, (points[False, 16] - points[True, 16]) / 16)
        curves.setdefault(f"{1 if q == 127 else 2}/{kn}", {})[str(workers)] = dict(
            first=init, step=slope, private_step_delta=private_delta
        )
        if q == 127:
            short[str(workers)]["127"] = points[True, 1]
    profile = dict(
        kind="mla_expanded_fa4",
        device="b200",
        base_id=base["id"],
        raw_sha256=sha(raw),
        launch_us=launch["launch_us"],
        worker_us=curves,
        short_us=short,
        combine_us=merge,
    )
    profile["id"] = digest(profile)
    persist(out, profile)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.raw, args.out)
