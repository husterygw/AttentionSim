"""Identify actual SM100 kernels and import auditable device specifications."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
from .native import persist, sha


def inventory(build, raw, source, gemm, cuda="/usr/local/cuda", extra=False):
    device = Path(gemm) / "data/profiles/b200/v1/device.json"
    inputs = {
        "device": dict(
            source="gemm-sim/data/profiles/b200/v1/device.json",
            sha256=sha(device),
            inventory=json.loads(device.read_text()),
        ),
        "toolkit": subprocess.check_output(
            [cuda + "/bin/nvcc", "--version"], text=True
        ).strip(),
        "cutlass_commit": subprocess.check_output(
            ["git", "-C", source, "rev-parse", "HEAD"], text=True
        ).strip(),
        "cutlass_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "-C", source, "diff", "HEAD"])
        ).hexdigest(),
        "kernels": {},
    }
    names = (
        ("prefill_stats", "prefill_common", "decode_stats", "decode_common")
        if extra
        else ("prefill", "decode", "prefill_pipe", "decode_pipe")
    )
    for name in names:
        binary = Path(build) / name

        def dump(option):
            return subprocess.check_output(
                [cuda + "/bin/cuobjdump", option, str(binary)], text=True
            )

        sass = dump("-sass")
        sections = re.split(r"(?m)^\s*Function : ", sass)
        sections = [s for s in sections if "UTC" in s and "Fmha" in s.splitlines()[0]]
        if len(sections) != 1:
            raise ValueError((name, [s[:80] for s in sections]))
        body = sections[0]
        symbol = body.splitlines()[0].strip()
        usage = dump("-res-usage").split("Function " + symbol + ":")[1].splitlines()[1]
        inputs["kernels"][name] = dict(
            binary_sha256=sha(binary),
            symbol=symbol,
            sass_sha256=hashlib.sha256(body.encode()).hexdigest(),
            registers=int(re.search(r"REG:(\d+)", usage)[1]),
            instructions={
                k: len(re.findall(p, body))
                for k, p in {
                    "matrix": r"UTCHMMA",
                    "async_copy": r"LDGSTS",
                    "tensor_copy": r"UTMA",
                    "exp2": r"MUFU\.EX2",
                }.items()
            },
        )
    persist(
        Path(raw) / ("inventory_controls.json" if extra else "inventory.json"), inputs
    )


if __name__ == "__main__":
    import sys

    inventory(*sys.argv[1:])
