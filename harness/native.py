"""Collect a deterministic table from fixed kernels or detached AB07 pipelines."""

import hashlib
import json
import os
import re
from pathlib import Path
from statistics import median
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def persist(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def arguments(binary, shape, verify, iterations=30):
    b, h, g, q, past = shape
    args = [
        str(binary),
        f"--b={b}",
        f"--h={h}",
        f"--h_k={g}",
        "--d=128",
        f"--k={past + q}",
        f"--iterations={iterations}",
        "--verbose",
    ]
    if binary.name.startswith("decode"):
        args.append("--cache-only")
    else:
        args.extend([f"--q={q}", "--mask=causal", "--causal-type=qend"])
    if verify:
        args.append("--verify")
    return args[1:]


def parse(out, shape, verify):
    timing = re.search(r"^samples_us ([\d.eE+ -]+)$", out, re.M)
    if not timing or "[FAIL]" in out or (verify and "[OK]" not in out):
        raise RuntimeError(out[-1800:])
    samples = list(map(float, timing[1].split()))
    if len(samples) != 7 or min(samples) <= 0:
        raise ValueError(out)
    return dict(
        samples_us=samples,
        us=median(samples),
        shape=shape,
        smem_bytes=int(re.search(r"smem=(\d+)b", out)[1]),
        verified=verify,
    )


def collect(suite_path, build, outdir, mode, *, record_rejections=False):
    suite = json.loads(Path(suite_path).read_text())
    data = []
    metadata = dict(
        mode=mode,
        suite_sha256=sha(suite_path),
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        hardware=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,clocks.sm,temperature.gpu,pstate",
                "--format=csv,noheader",
            ],
            text=True,
        ).splitlines(),
        binaries={},
    )
    for route in ("prefill", "decode"):
        binary = Path(build) / (
            route
            + (
                {
                    "primitive": "_pipe",
                    "stats": "_stats",
                    "common": "_common",
                    "fixed": "",
                }[mode]
            )
        )
        metadata["binaries"][route] = sha(binary)
        if mode != "fixed":
            # One synthetic wave, fixed head group, changing the length of the
            # detached load/MMA/handoff loop. No normalized attention is computed.
            grid = []
            for split in ("train", "holdout"):
                for ctas in suite[f"primitive_{split}_blocks"]:
                    for length in [2, 8, 32] if split == "train" else [4, 16]:
                        q, width = (1, 64) if route == "decode" else (256, 128)
                        grid.append((split, [1, ctas, ctas, q, length * width - q]))
        else:
            grid = [
                ("fixed_holdout", s)
                for s in suite["fixed_holdout"]
                if (s[3] == 1) == (route == "decode")
            ]
        inputs = [
            " ".join(arguments(binary, shape, mode == "fixed", suite["iterations"]))
            for _, shape in grid
        ]
        batch = subprocess.run(
            [str(binary), "--batch"],
            input="\n".join(inputs) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if record_rejections else subprocess.PIPE,
            text=True,
            timeout=1800,
        )
        outputs = re.findall(r"BEGIN_CASE(.*?)END_CASE", batch.stdout, re.S)
        if batch.returncode or len(outputs) != len(grid):
            raise RuntimeError((batch.stderr or "")[-2000:] + batch.stdout[-1000:])
        for (split, shape), output in zip(grid, outputs):
            if mode == "fixed" and record_rejections and "[FAIL]" in output:
                data.append(
                    dict(
                        shape=shape,
                        route=route,
                        split=split,
                        verified=False,
                        diagnostic=output.strip(),
                    )
                )
                continue
            row = parse(output, shape, mode == "fixed")
            data.append(dict(row, route=route, split=split))
    persist(Path(outdir) / (mode + ".json"), dict(metadata, rows=data))


def pack_sweep(suite, build, outdir):
    """Isolate valid query-head pack at constant physical decode tile geometry."""
    cfg = json.loads(Path(suite).read_text())
    results = []
    sources = {}
    for mode, suffix in (
        ("primitive", "pipe"),
        ("stats", "stats"),
        ("common", "common"),
    ):
        binary = Path(build) / ("decode_" + suffix)
        sources[mode] = sha(binary)
        coords = [
            (n, c, k, [1, c * n, c, 1, k * 64 - 1])
            for n in (4, 32)
            for c in (1, 8, 32)
            for k in (2, 8, 32)
        ]
        inputs = [
            " ".join(arguments(binary, s, False, cfg["iterations"]))
            for _, _, _, s in coords
        ]
        proc = subprocess.run(
            [str(binary), "--batch"],
            input="\n".join(inputs) + "\n",
            text=True,
            capture_output=True,
            timeout=1200,
        )
        cases = re.findall(r"BEGIN_CASE(.*?)END_CASE", proc.stdout, re.S)
        if proc.returncode or len(cases) != len(coords):
            raise ValueError(proc.stderr[-1600:])
        for (pack, c, k, s), case in zip(coords, cases):
            results.append(
                dict(parse(case, s, False), pack=pack, blocks=c, tiles=k, mode=mode)
            )
    persist(
        Path(outdir) / "head_pack.json",
        dict(
            suite_sha256=sha(suite),
            binaries=sources,
            device=os.environ.get("CUDA_VISIBLE_DEVICES"),
            rows=results,
        ),
    )


def query_sweep(suite, build, outdir):
    """Vary valid query rows and CTA count, holding the physical CTA tile fixed."""
    cfg = json.loads(Path(suite).read_text())
    results = []
    for mode, suffix in (
        ("primitive", "pipe"),
        ("stats", "stats"),
        ("common", "common"),
    ):
        binary = Path(build) / ("prefill_" + suffix)
        coords = [
            (q, c, k, [1, c, c, q, k * 128 - q])
            for q in (8, 128, 256)
            for c in (32, 64, 96, 128, 148)
            for k in (2, 8, 32)
        ]
        inputs = [
            " ".join(arguments(binary, s, False, cfg["iterations"]))
            for _, _, _, s in coords
        ]
        proc = subprocess.run(
            [str(binary), "--batch"],
            input="\n".join(inputs) + "\n",
            text=True,
            capture_output=True,
            timeout=1800,
        )
        cases = re.findall(r"BEGIN_CASE(.*?)END_CASE", proc.stdout, re.S)
        if proc.returncode or len(cases) != len(coords):
            raise ValueError(proc.stderr[-1600:])
        for (q, c, k, s), case in zip(coords, cases):
            results.append(
                dict(parse(case, s, False), rows=q, blocks=c, tiles=k, mode=mode)
            )
    persist(
        Path(outdir) / "query_rows.json",
        dict(
            suite_sha256=sha(suite),
            device=os.environ.get("CUDA_VISIBLE_DEVICES"),
            rows=results,
        ),
    )
