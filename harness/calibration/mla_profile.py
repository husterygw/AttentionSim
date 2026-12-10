"""Build the frozen MLA primitive profile using detached kernels only."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.native import persist, sha


def build(raw, out, base_path=None):
    data = json.loads(Path(raw).read_text())
    base = load(base_path)
    if data["device"] != "NVIDIA B200" or data["sm"] != base["sm"]:
        raise ValueError("B200 platform mismatch")
    times = {
        (r["primitive"], r["size"], r["count"]): median(r["samples_us"])
        for r in data["rows"]
    }
    launch = times["launch", 1, 1]
    sm = data["sm"]

    def cost(name, size, count):
        return max(0.0, times[name, size, count] - launch)

    profile = dict(
        kind="mla_absorbed_bf16",
        device="b200",
        base_id=base["id"],
        raw_sha256=sha(raw),
        launch_us=launch,
        page_bytes_per_us={
            name: n * 64 * 1152 / cost("page", 64, n)
            for name, n in [("l2", 256), ("hbm", 8192)]
        },
        tile_us={
            str(h): {
                "isolated": cost("tile", h, 1),
                "per_tile_saturated": cost("tile", h, 8 * sm) / (8 * sm),
            }
            for h in (16, 32, 64)
        },
        merge_us={
            str(s): {
                "isolated": cost("merge", s, 1),
                "per_head_saturated": cost("merge", s, 4 * sm) / (4 * sm),
            }
            for s in (2, 8, 32)
        },
    )
    profile["id"] = digest(profile)
    persist(out, profile)
    return profile


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw")
    p.add_argument("out")
    args = p.parse_args()
    build(args.raw, args.out)
