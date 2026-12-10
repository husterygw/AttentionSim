"""Matched local QK/PV or QK/statistics partial pipelines with BF16 output."""

from pathlib import Path
import re
import subprocess
import sys
from harness.native import arguments, parse, persist, sha


def collect(build, out):
    import torch

    rows = []
    binaries = {}
    for phase, kt in (("prefill", 128), ("decode", 256)):
        for kind in ("pipe", "stats"):
            for dtype in ("bf16", "fp8"):
                middle = (
                    "fp8_" if dtype == "fp8" else ("wide_" if phase == "decode" else "")
                )
                binary = Path(build) / (phase + "_" + middle + kind)
                binaries[binary.name] = sha(binary)
                cells = [
                    (c, n) for c in (1, 32, 148, 149, 296, 592) for n in (2, 4, 8, 16)
                ]
                q = 256 if phase == "prefill" else 1
                shapes = [[1, c, c, q, n * kt - q] for c, n in cells]
                result = subprocess.run(
                    [str(binary), "--batch"],
                    input="\n".join(
                        " ".join(arguments(binary, s, False)) for s in shapes
                    )
                    + "\n",
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
                chunks = re.findall(r"BEGIN_CASE(.*?)END_CASE", result.stdout, re.S)
                if len(chunks) != len(shapes):
                    raise ValueError(result.stdout[-1000:])
                for (c, n), s, t in zip(cells, shapes, chunks):
                    rows.append(
                        dict(
                            phase=phase,
                            kind=kind,
                            dtype=dtype,
                            ctas=c,
                            steps=n,
                            samples_us=parse(t, s, False)["samples_us"],
                        )
                    )
    persist(
        out,
        dict(
            device=str(torch.cuda.get_device_properties(0)),
            binaries=binaries,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    collect(*sys.argv[1:])
