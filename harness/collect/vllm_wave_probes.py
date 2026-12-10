"""Collect training and untouched interpolation cells of partial pipeline probes."""

import os
from pathlib import Path
import re
import subprocess
from harness.native import arguments, parse, persist, sha


def run(build, out):
    import torch
    from microbench.vllm_probes import sample, merge
    from microbench.vllm_wave_probes import paged_inputs, publish

    torch.manual_seed(681)
    data = []
    files = []
    for mode in ("pipe", "stats", "common"):
        binary = Path(build) / ("prefill_" + mode)
        files.append(binary)
        cells = [
            (c, n, "train")
            for c in (1, 32, 147, 148, 149, 295, 296, 297, 592)
            for n in (2, 4, 8)
        ]
        cells += [(c, n, "test") for c in (64, 144, 192, 320) for n in (3, 6)]
        shapes = [[1, c, c, 256, n * 128 - 256] for c, n, _ in cells]
        result = subprocess.run(
            [str(binary), "--batch"],
            input="\n".join(" ".join(arguments(binary, s, False)) for s in shapes)
            + "\n",
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )
        obs = re.findall(r"BEGIN_CASE(.*?)END_CASE", result.stdout, re.S)
        if len(obs) != len(cells):
            raise ValueError(result.stdout[-600:])
        for (c, n, part), s, txt in zip(cells, shapes, obs):
            data.append(
                dict(
                    probe=mode,
                    ctas=c,
                    steps=n,
                    partition=part,
                    samples_us=parse(txt, s, False)["samples_us"],
                )
            )
    for part, cs, ls, rs in (
        (
            "train",
            (1, 8, 32, 148, 149, 296, 592),
            (1, 256, 512, 1024, 2048, 4096),
            (1, 16, 64),
        ),
        ("test", (16, 96, 192, 320), (255, 257, 511, 513, 1536), (4, 32)),
    ):
        for c in cs:
            for length in ls:
                for r in rs:
                    call = paged_inputs(c, length, r)
                    for i, probe in enumerate(("qk_stats", "pv", "compound")):
                        data.append(
                            dict(
                                probe=probe,
                                ctas=c,
                                tokens=length,
                                rows=r,
                                partition=part,
                                samples_us=sample(lambda: call(i)),
                            )
                        )
    for part, rs, ss in (
        ("train", (1, 16, 64, 256), (1, 2, 8, 16, 32, 48, 64, 96, 148)),
        ("test", (8, 32, 128), (4, 12, 24, 80)),
    ):
        for rows in rs:
            for splits in ss:
                x = torch.rand(rows * splits, 130, device="cuda")
                scratch = torch.empty_like(x)
                count = torch.zeros(rows, device="cuda", dtype=torch.int32)
                out_tensor = torch.empty(rows, 128, device="cuda")
                write = lambda: publish[(rows * splits,)](
                    x, scratch, count, splits, 256
                )
                reduce = lambda: merge[(rows,)](scratch, out_tensor, splits)
                write()
                if not torch.equal(x, scratch) or not torch.all(count == splits):
                    raise ValueError("invalid split publication")
                for name, fn in (("publish", write), ("reduce", reduce)):
                    data.append(
                        dict(
                            probe=name,
                            rows=rows,
                            splits=splits,
                            partition=part,
                            samples_us=sample(fn),
                        )
                    )
    files.extend(
        [
            Path(__file__),
            Path("microbench/vllm_wave_probes.py"),
            Path("microbench/vllm_probes.py"),
        ]
    )
    persist(
        out,
        dict(
            device=str(torch.cuda.get_device_properties(0)),
            cuda_device=os.environ["CUDA_VISIBLE_DEVICES"],
            binaries_and_code={
                f.name if f.suffix != ".py" else str(f): sha(f) for f in files
            },
            samples=data,
        ),
    )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
