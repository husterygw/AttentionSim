"""Measure a counter clear and the resident CTA intercept on incomplete CUTLASS pipelines."""

from pathlib import Path
import subprocess
import os
import re
from harness.native import sha, persist, arguments, parse


def run(build, out):
    import torch
    from microbench.vllm_probes import sample

    clear = []
    for n in (256, 1024, 4096, 16384, 65536, 262144):
        buffer = torch.empty(n, device="cuda", dtype=torch.uint8)
        clear.append(dict(bytes=n, samples_us=sample(buffer.zero_)))
    data = []
    bs = {}
    for route, q, bk in (("decode", 1, 64), ("prefill", 256, 128)):
        binary = Path(build) / (route + "_common")
        bs[route] = sha(binary)
        for c in (1, 32, 148, 296, 592, 1184):
            coords = [[1, c, c, q, n * bk - q] for n in (4, 8)]
            batch = subprocess.run(
                [str(binary), "--batch"],
                input="\n".join(" ".join(arguments(binary, s, False)) for s in coords)
                + "\n",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=True,
            )
            obs = re.findall(r"BEGIN_CASE(.*?)END_CASE", batch.stdout, re.S)
            if len(obs) != 2:
                raise ValueError(batch.stdout[-600:])
            for s, txt in zip(coords, obs):
                data.append(
                    dict(
                        route=route,
                        ctas=c,
                        steps=(s[3] + s[4]) // bk,
                        samples_us=parse(txt, s, False)["samples_us"],
                    )
                )
    persist(
        out,
        dict(
            cuda_device=os.environ["CUDA_VISIBLE_DEVICES"],
            device=str(torch.cuda.get_device_properties(0)),
            binary_sha256=bs,
            clear=clear,
            common=data,
        ),
    )


def admission(binary, diag, out):
    import json

    observations = json.loads(Path(diag).read_text())["rows"]
    lines = ["route,threads,smem_bytes,ctas,repeat,us"]
    for phase, variant in (
        ("prefill", "TRTLLMPrefill"),
        ("decode", "FlashInferTrtllmAPIDecode.trtllm-gen"),
    ):
        launch = next(
            e
            for r in observations
            if r.get("variant") == variant
            for e in r["core"]["launches"]
            if e["symbol"].startswith("fmha")
        )
        result = subprocess.check_output(
            [str(binary), str(launch["block"][0]), str(launch["smem"])], text=True
        )
        lines.extend(f"{phase},{line}" for line in result.splitlines())
    with Path(out).open("x") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    {"launch": run, "admission": admission}[sys.argv[1]](*sys.argv[2:])
