"""Collect warm core traffic for diagnostic shapes with Nsight Compute, outside calibration."""

import argparse
import csv
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
from harness.native import persist

CASES = ((1, 32, 131072), (8, 128, 131072), (32, 128, 8192))


def capture(shape):
    import torch
    from benchmarks.flashinfer.mla import operator

    run, check, _ = operator(*shape)
    check(run())
    for _ in range(8):
        run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def collect(out, ncu):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            dest = Path(tmp) / "metrics.csv"
            dest.unlink(missing_ok=True)
            metrics = ["dram__bytes_read.sum", "lts__t_sectors_op_read.sum"]
            subprocess.run(
                [
                    ncu,
                    "--profile-from-start",
                    "off",
                    "--cache-control",
                    "none",
                    "--clock-control",
                    "none",
                    "--page",
                    "raw",
                    "--csv",
                    "--print-units",
                    "base",
                    "--log-file",
                    str(dest),
                    "--metrics",
                    ",".join(metrics),
                    sys.executable,
                    "-m",
                    __spec__.name,
                    "--capture",
                    *map(str, case),
                ],
                check=True,
            )
            text = dest.read_text()
            lines = [l for l in text.splitlines() if l.startswith('"')]
            launches = []
            for r in csv.DictReader(StringIO("\n".join(lines))):
                if not r["ID"].isdigit():
                    continue
                values = {m: int(r[m].replace(",", "")) for m in metrics}
                launches.append(
                    dict(
                        kernel=r["Kernel Name"],
                        dram_read_bytes=values[metrics[0]],
                        l2_read_sectors=values[metrics[1]],
                    )
                )
            if not launches:
                raise RuntimeError(text[-1200:])
            rows.append(dict(shape=case, launches=launches))
    persist(
        out,
        dict(
            collect="warm eager core after 8 identical warmups; 32 bytes/L2 sector",
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=int, nargs=3)
    p.add_argument("--ncu", default="/usr/local/cuda/bin/ncu")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.capture:
        capture(a.capture)
    elif a.out:
        collect(a.out, a.ncu)
    else:
        p.error("expected --out")
