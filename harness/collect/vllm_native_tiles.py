"""Minimal prefill waves and 256-token SM100 decode subpipelines."""

from pathlib import Path
import subprocess
import re
import os
from harness.native import arguments, parse, persist, sha


def collect(build, out):
    import torch

    rows = []
    binaries = {}
    for name in (
        "prefill_common",
        "decode_wide_pipe",
        "decode_wide_stats",
        "decode_wide_common",
    ):
        binary = Path(build) / name
        binaries[name] = sha(binary)
        prefill = name.startswith("prefill")
        if prefill:
            cells = [
                (c, 1, 1, "train")
                for c in (
                    1,
                    32,
                    147,
                    148,
                    149,
                    192,
                    295,
                    296,
                    297,
                    443,
                    444,
                    445,
                    592,
                    1184,
                    2048,
                )
            ]
            cells += [(c, 1, 1, "test") for c in (64, 144, 224, 300, 512, 800)]
        else:
            cells = [
                (c, k, r, "train")
                for c in (1, 8, 32, 147, 148, 149, 295, 296, 297, 592)
                for k in (1, 256, 512, 1024, 2048, 4096)
                for r in (1, 16)
            ]
            cells += [
                (c, k, r, "test")
                for c in (16, 96, 192, 320)
                for k in (255, 257, 511, 513, 1536)
                for r in (4,)
            ]
        shapes = [[1, c * r, c, 1, k - 1] for c, k, r, part in cells]
        batch = subprocess.run(
            [str(binary), "--batch"],
            input="\n".join(" ".join(arguments(binary, s, False)) for s in shapes)
            + "\n",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )
        chunks = re.findall(r"BEGIN_CASE(.*?)END_CASE", batch.stdout, re.S)
        if len(chunks) != len(shapes):
            raise ValueError(batch.stdout[-600:])
        for (c, k, r, part), s, txt in zip(cells, shapes, chunks):
            rows.append(
                dict(
                    probe=name,
                    ctas=c,
                    tokens=k,
                    rows=r,
                    partition=part,
                    samples_us=parse(txt, s, False)["samples_us"],
                )
            )
    persist(
        out,
        dict(
            device=str(torch.cuda.get_device_properties(0)),
            cuda_device=os.environ["CUDA_VISIBLE_DEVICES"],
            binary_sha256=binaries,
            samples=rows,
        ),
    )


if __name__ == "__main__":
    import sys

    collect(*sys.argv[1:])
