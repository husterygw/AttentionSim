"""Independent 4-row CUTLASS subpipeline checks for the two active CTA counts."""

import os
import re
import subprocess
import sys
from pathlib import Path

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.dense.paged import KV_TILE, PIPELINE
from harness.native import arguments, parse, persist, sha


def collect(build, out):
    table = read_profile(PIPELINE)
    points = [(int(c), t) for c in table["anchors"] for t in (1, 2, 3, 4, 5, 7, 8, 10, 13, 16, 21, 27, 32)]
    shapes = [[1, 4 * c, c, 1, t * KV_TILE - 1] for c, t in points]
    rows = [dict(ctas=c, tiles=t) for c, t in points]
    binaries = {}
    for kind in ("pipe", "stats"):
        binary = build / ("decode_wide_" + kind)
        binaries[kind] = sha(binary)
        result = subprocess.run(
            [str(binary), "--batch"],
            check=True,
            text=True,
            capture_output=True,
            input="".join(" ".join(arguments(binary, s, False)) + "\n" for s in shapes),
        )
        chunks = re.findall(r"BEGIN_CASE(.*?)END_CASE", result.stdout, re.S)
        for row, chunk, shape in zip(rows, chunks, shapes, strict=True):
            row[kind] = parse(chunk, shape, False)["samples_us"]
    body = dict(
        profile_id=table["id"], device=os.environ["CUDA_VISIBLE_DEVICES"], binaries=binaries, rows=rows
    )
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
