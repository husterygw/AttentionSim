"""Import only context shapes, then time the native B200 graphs."""

import argparse
import json
from pathlib import Path
from harness.native import sha, persist


def archive(root, f):
    import pyarrow.parquet as pq

    (source,) = (root / "data" / f / "calibration/b200_sxm/vllm").glob("*/*.parquet")
    rows = pq.read_table(
        source,
        columns=["phase", "batch_size", "seq_len", "num_v_heads", "num_k_heads", "head_v_dim", "head_k_dim"],
    ).to_pylist()
    shapes = set()
    for row in rows:
        if row["phase"] != "context":
            continue
        h = row["num_v_heads"]
        if (
            row["num_k_heads"] != (h if f == "kda" else 16)
            or row["head_k_dim"] != 128
            or row["head_v_dim"] != 128
        ):
            raise ValueError(row)
        shapes.add((h, row["batch_size"], row["seq_len"]))
    return dict(source=str(source.relative_to(root)), sha256=sha(source), shapes=sorted(shapes))


def measure(f, h, lengths):
    import torch
    from benchmarks.vllm.chunk_resource import Case, stage
    from harness.collect.mla_worker_decode import kernel_timings

    c = Case(f, lengths, h, history=False)
    kernels = kernel_timings(c.run, launch_details=True)
    rows = []
    for k in kernels:
        key = stage(k["kernel"])
        if key:
            rows.append(
                dict(
                    stage=key,
                    grid=k["launch"]["grid"],
                    block=k["launch"]["block"],
                    registers=k["launch"]["registers per thread"],
                    shared=k["launch"]["shared memory"],
                    samples=k["samples_us"],
                )
            )
    if not rows or not torch.isfinite(c.final).all() or not torch.isfinite(c.out[::128]).all():
        raise ValueError("bad native output or dispatch")
    return dict(stages=rows, workspace=c.scratch.numel() if c.kda else None)


def run(args):
    import torch
    import vllm

    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 vLLM 0.32.0")
    f = args.family
    torch.manual_seed(844)
    catalog = archive(args.archive, f)
    h = 96 if f == "kda" else 32
    extra = [(h, [15, 16, 17]), (h, [63, 64, 65]), (h, [127, 128, 129])]
    extra.append((h, [1, 2, 5]))
    if f == "gdn":
        extra.extend((16, [n, n]) for n in (31000, 32000, 32767))
    panel = [(h, [q] * b) for h, b, q in catalog["shapes"]] + extra
    rows = []
    if args.output.exists():
        rows = json.loads(args.output.read_text())["rows"]
        if [(r["heads"], r["lengths"]) for r in rows] != panel[: len(rows)]:
            raise ValueError("resume panel mismatch")
    for h, lens in panel[len(rows) :]:
        print(f, h, len(lens), lens[0], flush=True)
        try:
            with torch.inference_mode():
                result = measure(f, h, lens)
        except (ValueError, RuntimeError) as err:
            result = dict(error=str(err)[:360])
        rows.append(dict(heads=h, lengths=lens, **result))
        temp = args.output.with_suffix(".tmp")
        persist(temp, dict(family=f, device="b200", vllm=vllm.__version__, catalog=catalog, rows=rows))
        temp.replace(args.output)
        if "error" in result:
            raise RuntimeError(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=["kda", "gdn"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--archive", type=Path, default=Path("../ops_simu"))
    run(cli.parse_args())
