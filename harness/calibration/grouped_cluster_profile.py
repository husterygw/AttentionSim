"""Calibrate grouped DSM merge on resource classes observed in local vLLM launches."""

from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import subprocess
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.sm100 import runtime_profile
from harness.native import sha, persist


def resource_map(path):
    routes = {}
    raw = json.loads(Path(path).read_text())
    for row in raw["rows"]:
        for dtype, obs in row["measurements"].items():
            fmha = [e for e in obs["core"]["launches"] if "CgaVarSeqQ" in e["symbol"]]
            if not obs["check"]["passed"] or len(fmha) != 1:
                raise ValueError("invalid resource identification")
            k = fmha[0]
            qt = re.search(r"CgaVarSeqQ(\d+)Kv", k["symbol"])[1]
            key = f"{k['block'][0]}x{k['smem']}"
            if routes.setdefault(dtype, {}).setdefault(qt, key) != key:
                raise ValueError("inconsistent resource class")
    return routes


def collect(binary, reference, out):
    import torch

    raw = json.loads(Path(reference).read_text())
    device = str(torch.cuda.get_device_properties(0))
    if device != raw["device"]:
        raise ValueError("calibration device differs")
    routes = resource_map(reference)
    cap = runtime_profile()["cluster_capacity"]
    cells = set()
    for by_q in routes.values():
        for qt, resource in by_q.items():
            threads, smem = map(int, resource.split("x"))
            heads = {"8": (1, 2, 4, 8), "16": (9, 12, 16), "32": (17, 24, 32)}[qt]
            for s in range(2, 17):
                limit = cap[str(s)]
                groups = {1, limit, max(1, limit // 2)} | {
                    x for x in (4, 8, 16, 32, 64) if x <= limit
                }
                for r in heads:
                    for g in groups:
                        cells.add((g, r, s, smem, threads))
    # Record the original G=32, S=4 sweep first.
    ordered = sorted(cells, key=lambda x: (not (x[0] == 32 and x[2] == 4), x))
    result = subprocess.run(
        [str(binary)],
        input="".join(" ".join(map(str, c)) + "\n" for c in ordered),
        capture_output=True,
        text=True,
        check=True,
    )
    if len(result.stdout.splitlines()) != 1 + 7 * len(cells):
        raise ValueError("missing paired probe samples")
    out = Path(out)
    with out.open("xb") as f:
        f.write(gzip.compress(result.stdout.encode(), mtime=0))
    persist(
        out.with_suffix(".meta.json"),
        dict(
            device=device,
            resources=routes,
            resource_sha256=sha(reference),
            binary_sha256=sha(binary),
            source_sha256=sha(
                Path(__file__).resolve().parents[2] / "microbench/cuda/merge_epilogue/grouped_cluster.cu"
            ),
            samples_sha256=sha(out),
            cells=len(cells),
        ),
    )


def build(raw, out, *, waves_path=None):
    raw = Path(raw)
    meta = json.loads(raw.with_suffix(".meta.json").read_text())
    if sha(raw) != meta["samples_sha256"]:
        raise ValueError("invalid calibration samples")
    data = defaultdict(list)
    with gzip.open(raw, "rt") as f:
        for row in csv.DictReader(f):
            key = (
                f"{row['threads']}x{row['smem']}",
                row["splits"],
                row["heads"],
                row["groups"],
            )
            data[key].append(float(row["merge_us"]) - float(row["control_us"]))
    table = {}
    for (resource, s, r, g), values in data.items():
        if len(values) != 7:
            raise ValueError("incomplete probe cell")
        table.setdefault(resource, {}).setdefault(s, {}).setdefault(r, {})[g] = max(
            0.0, median(values)
        )
    p = dict(
        resources=meta["resources"],
        delta_us=table,
        raw_sha256=sha(raw),
        meta_sha256=sha(raw.with_suffix(".meta.json")),
        bf16_profile_id=runtime_profile(waves_path)["id"],
    )
    p["id"] = digest(p)
    persist(out, p)


if __name__ == "__main__":
    import sys

    {"collect": collect, "build": build}[sys.argv[1]](*sys.argv[2:])
