"""Acquire same-page split contrasts and independent DSM controls, then freeze services."""

import csv
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path
import random
import subprocess
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest, load
from attention_sim.microarch.service_curve import curve
from attention_sim.microarch import grouped_merge
from harness.native import sha, persist

GROUPS = (1, 2, 4, 8, 16, 32, 64)
HEADS = (8, 16, 32)
TRAIN = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)
TEST = (1023, 1537, 2560, 5120, 10240, 20480, 28672)
SMEM = {8: 174872, 16: 183576, 32: 200984}


def schedules():
    rows = []
    l2 = load()["l2"]
    for g in GROUPS:
        for h in HEADS:
            limit = min(32768, 2_000_000 // g)
            kc = round(l2 / (512 * g))
            lengths = {k for k in TRAIN if k <= limit}
            lengths.update(
                kc + d for d in (-512, -256, 0, 256, 512) if 512 <= kc + d <= limit
            )
            targets = (g, h) in ((64, 16), (32, 32))
            if targets:
                lengths.update(s * n for s in (2, 4) for n in (255, 256, 257))
            rows.extend((g, 1, h, k, 117, SMEM[h]) for k in lengths)
            validation = {k for k in TEST if k <= limit}
            if targets:
                validation.update(kc + d for d in (-128, 128) if 512 <= kc + d <= limit)
                # Separate page-stride and permutation effects at identical lengths.
                for kv, seed in [(1, 593), (4, 117)]:
                    rows.extend(
                        (g, kv, h, k, seed, SMEM[h])
                        for k in (1020, 1024, 1028, 2048, kc)
                        if k <= limit
                    )
            rows.extend((g, min(4, g), h, k, 607, SMEM[h]) for k in validation)
    random.Random(941).shuffle(rows)
    return rows


def acquire(binary, rows, out, source):
    text = "".join(" ".join(map(str, r)) + "\n" for r in rows)
    run = subprocess.run([binary], input=text, text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError(f"{binary} exited {run.returncode}: {run.stderr[-1000:]}")
    with gzip.open(out, "xt") as fp:
        fp.write(run.stdout)
    return dict(
        raw_sha256=sha(out), binary_sha256=sha(binary), source_sha256=sha(source)
    )


def collect(binary, merge_bin, out):
    out = Path(out)
    source = Path(__file__).resolve().parents[2] / "microbench"
    rows = schedules()
    page = acquire(binary, rows, out, source / "cuda/kv/paired_split.cu")
    merge_rows = []
    # Counterbalance schedule order, reusing the same deterministic partial-state allocation.
    for g in GROUPS:
        for r in (1, 3, 6, 8, 12, 16, 20, 24, 32):
            h = max(8, 1 << (r - 1).bit_length())
            for s in (2, 4, 4, 2):
                merge_rows.append((g, r, s, SMEM[h], 512))
    # Original DSM driver supports at most 160 CTAs. Runtime cannot dispatch a resident
    # 64-group, four-way cluster, either.
    merge_rows = [r for r in merge_rows if r[0] * r[2] <= 160]
    merge = acquire(
        merge_bin, merge_rows, str(out) + ".merge.gz", source / "cuda/merge_epilogue/grouped_cluster.cu"
    )
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    persist(
        str(out) + ".json",
        dict(
            page=page,
            merge=merge,
            cells=len(rows),
            device=device,
            hardware=subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    device,
                    "--query-gpu=uuid,name,driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
        ),
    )


def data(path):
    with gzip.open(path, "rt") as fp:
        return list(csv.DictReader(fp))


def samples(raw):
    samples = defaultdict(dict)
    for r in data(raw):
        k = tuple(
            int(r[j])
            for j in ("groups", "kvheads", "heads", "length", "seed", "splits")
        )
        rep = int(r["rep"])
        if rep in samples[k]:
            raise ValueError("duplicate probe repeat")
        samples[k][rep] = {j: float(r[j]) for j in ("empty", "setup", "read", "joint")}
    expected = {
        (g, kv, h, k, seed, s) for g, kv, h, k, seed, _ in schedules() for s in (2, 4)
    }
    if set(samples) != expected or any(
        set(v) != set(range(7)) for v in samples.values()
    ):
        raise ValueError("incomplete paired probe")
    return samples


def build(raw, out, *, merge_path=None):
    meta = json.loads(Path(str(raw) + ".json").read_text())
    if meta["page"]["raw_sha256"] != sha(raw) or meta["merge"]["raw_sha256"] != sha(
        str(raw) + ".merge.gz"
    ):
        raise ValueError("probe hash mismatch")
    measurements = samples(raw)
    cells = {}
    for g in GROUPS:
        for h in HEADS:
            for s in (2, 4):
                service = {}
                setup_deltas = []
                tests = []
                for (gg, kv, hh, k, seed, ss), reps in measurements.items():
                    if (g, h, s) != (gg, hh, ss):
                        continue
                    x = [reps[i] for i in range(7)]
                    observed = median(t["joint"] - t["setup"] for t in x)
                    if seed == 117 and kv == 1:
                        service[str(k)] = max(0, observed)
                        ref = measurements[g, kv, h, k, seed, 2]
                        setup_deltas.append(
                            median(
                                t["setup"] - ref[i]["setup"] for i, t in enumerate(x)
                            )
                        )
                    elif seed == 607 and k >= (s - 1) * 512 + 1:
                        tests.append((k, observed))
                errors = [
                    abs(curve(service, k) / obs - 1) * 100
                    for k, obs in tests
                    if obs > 0
                ]
                if len(errors) != len(tests) or not errors:
                    raise ValueError("unresolved holdout service")
                p50, p90 = map(float, np.percentile(errors, [50, 90]))
                cells[f"{g}/{h}/{s}"] = dict(
                    exposed_page_us=service,
                    setup_delta_us=median(setup_deltas),
                    eligible=p50 <= 15 and p90 <= 30,
                    test_p50=p50,
                    test_p90=p90,
                    tests=len(errors),
                )
    merge = defaultdict(list)
    for r in data(str(raw) + ".merge.gz"):
        merge[
            r["groups"], r["splits"], r["rows"] if "rows" in r else r["heads"]
        ].append(float(r["merge_us"]) - float(r["control_us"]))
    dsm = defaultdict(dict)
    for (g, s, h), v in merge.items():
        if len(v) != 14:
            raise ValueError("missing DSM repeats")
        tile = max(8, 1 << (int(h) - 1).bit_length())
        dsm[f"{g}/{tile}/{s}"][h] = max(0, median(v))
    profile = dict(
        kind="paired_split",
        waves_id=grouped_merge.load(merge_path)["bf16_profile_id"],
        meta_sha256=sha(str(raw) + ".json"),
        cells=cells,
        merge_us=dict(dsm),
    )
    persist(out, dict(**profile, id=digest(profile)))


if __name__ == "__main__":
    import sys

    {"collect": collect, "build": build}[sys.argv[1]](*sys.argv[2:])
