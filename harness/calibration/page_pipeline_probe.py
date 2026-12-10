"""Measure a page-sized asynchronous ring and freeze independently validated stage curves."""

import csv
import gzip
import os
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.sm100 import runtime_profile
from harness.native import sha, persist
from harness.calibration.paired_split_probe import acquire
from harness.validation.decode_io_eval import ROOT, RAW, read

TRAIN = (2048, 4096, 8192, 12288, 16384, 24576, 32768)
HELD = (3584, 6656, 10240, 14336, 20480, 28672)


def coordinates():
    rows = []
    for g in (4, 8, 16, 32, 64):
        for s in (2, 4, 8):
            if g > runtime_profile()["cluster_capacity"][str(s)]:
                continue
            for qt in (8, 16, 32):
                for n in TRAIN:
                    rows.append((g, 1, qt, s, n, 0, 141))
                for n in HELD:
                    rows.append((g, 2, qt, s, n, 0, 593))
                # Identical geometry, disjoint bank rotation, including the cache crossover.
                for n in (2048, 8192, 32768):
                    rows.append((g, 1, qt, s, n, 1, 141))
    random.Random(541).shuffle(rows)
    return rows


def evidence(out):
    inventory = read(RAW / "vllm_environment.json")["objects_matching_profiled_symbols"]
    found = {}
    for qt in (8, 16, 32):
        sym = next(
            k
            for k in inventory
            if "Bfloat16OBfloat16H128PagedKvCausal" in k and f"CgaVarSeqQ{qt}Kv" in k
        )
        obj = inventory[sym][0]
        path = Path.home() / ".cache/flashinfer/cubins" / obj["locator"]
        if sha(path) != obj["sha256"]:
            raise ValueError("cubin mismatch")
        dis = subprocess.check_output(
            ["/usr/local/cuda/bin/cuobjdump", "-sass", str(path)], text=True
        )
        # Count tensor loads between barriers or control-flow instructions. This
        # supports a depth hypothesis; it does not identify the runtime ring occupancy.
        count = 0
        best = []
        block = []
        for line in dis.splitlines():
            if re.search(
                r"\b(?:BRA|BRX|RET|EXIT|NANOSLEEP|SYNCS|WARPSYNC|BAR)\b", line
            ):
                block = []
            if "UTMALDG.4D " in line:
                count += 1
                block.append(line.split("*/")[0].strip()[2:])
                if len(block) > len(best):
                    best = list(block)
        if len(best) < 4:
            raise ValueError("four-issue hypothesis lacks static evidence")
        found[str(qt)] = dict(
            symbol=sym,
            cubin_sha256=sha(path),
            tensor_load_sites=count,
            longest_issue_group=best,
        )
    persist(out, found)


def collect(binary, out):
    rows = coordinates()
    meta = acquire(binary, rows, out, ROOT / "microbench/cuda/kv/page_pipeline.cu")
    persist(
        str(out) + ".json",
        dict(**meta, coordinates=len(rows), device=os.environ["CUDA_VISIBLE_DEVICES"]),
    )


def build(raw, evidence_file, out, *, waves_path=None):
    meta = read(str(raw) + ".json")
    if meta["raw_sha256"] != sha(raw):
        raise ValueError("probe provenance mismatch")
    evidence = read(evidence_file)
    if any(len(evidence[str(q)]["longest_issue_group"]) < 4 for q in (8, 16, 32)):
        raise ValueError("missing issue evidence")
    rows = defaultdict(dict)
    with gzip.open(raw, "rt") as fp:
        for r in csv.DictReader(fp):
            key = tuple(
                int(r[k])
                for k in (
                    "groups",
                    "kvheads",
                    "qt",
                    "splits",
                    "length",
                    "rotate",
                    "seed",
                    "depth",
                )
            )
            rep = int(r["rep"])
            if rep in rows[key]:
                raise ValueError("duplicate sample")
            rows[key][rep] = [
                float(r[k])
                for k in ("us", "first_cycles", "steady_cycles", "drain_cycles")
            ]
    expected = {tuple(c) + (d,) for c in coordinates() for d in (0, 1, 2, 4)}
    if set(rows) != expected or any(set(v) != set(range(7)) for v in rows.values()):
        raise ValueError("missing samples")
    cells = {}
    # Use the four-page hypothesis chosen from the profiled production binaries.
    for g, _, qt, s, _, _, _ in coordinates():
        code = f"{g}/{qt}/{s}"
        if code in cells:
            continue
        stages = [{}, {}, {}]

        def time(kv, n, rot, seed):
            key = (g, kv, qt, s, n, rot, seed)
            return median(
                rows[key + (4,)][i][0] - rows[key + (0,)][i][0] for i in range(7)
            )

        for n in TRAIN:
            exposed = max(0, time(1, n, 0, 141))
            samples = rows[g, 1, qt, s, n, 0, 141, 4].values()
            fractions = np.array([r[1:] / np.sum(r[1:]) for r in samples]).mean(axis=0)
            blocks = (n + 256 * s - 1) // (256 * s)
            for j in range(3):
                stages[j][str(n)] = float(
                    exposed * fractions[j] / (blocks if j == 1 else 1)
                )
        errors = []
        for n in HELD:
            observed = time(2, n, 0, 593)
            if observed <= 0:
                raise ValueError("unresolved read increment")
            blocks = (n + 256 * s - 1) // (256 * s)
            pred = sum(
                curve(t, n) * (blocks if j == 1 else 1) for j, t in enumerate(stages)
            )
            errors.append(abs(pred / observed - 1) * 100)
        p50, p90 = map(float, np.percentile(errors, [50, 90]))
        cells[code] = dict(
            first=stages[0],
            steady_per_tile=stages[1],
            drain=stages[2],
            eligible=p50 <= 15 and p90 <= 30,
            p50=p50,
            p90=p90,
        )
    profile = dict(
        kind="page_pipeline",
        depth=4,
        waves_id=runtime_profile(waves_path)["id"],
        cells=cells,
        raw_sha256=sha(raw),
        evidence_sha256=sha(evidence_file),
    )
    persist(out, dict(**profile, id=digest(profile)))


if __name__ == "__main__":
    import sys

    {"collect": collect, "build": build, "evidence": evidence}[sys.argv[1]](
        *sys.argv[2:]
    )
