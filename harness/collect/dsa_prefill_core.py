"""Detach and time the real BF16 core, then trace its native dispatch separately."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import torch
import vllm

from attention_sim.hardware.loader import digest
from attention_sim.runtime import predict
from benchmarks.vllm.dsa_prefill_core import Core, sample
from benchmarks.vllm.dsa_prefill_indexer import Case as Prompt, Runner, module
from harness.collect.mla_gated import capture, trace
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.mla_eval import verified


def evidence(c, folder):
    events = trace(capture(c.run), folder)
    names = [e["name"].lower() for e in events]
    sparse = any("sparse_attn_fwd" in name for name in names)
    dense = any("flash_fwd" in name for name in names)
    mask = any(
        "scatter_topk" in name or "topk" in name and "mask" in name for name in names
    )
    mapping = any(
        "index_remap" in name or "index_to" in name or "logical_to_physical" in name
        for name in names
    )
    if (
        (sparse, mapping) != (c.route == "sparse_mqa",) * 2
        or dense != (c.route != "sparse_mqa")
        or mask != (c.route == "masked_mha")
        or any(
            "mqa_logits" in name or "gemm" in name or "top_k_per_row" in name
            for name in names
        )
    ):
        raise ValueError(("unexpected core kernels", c.route, names))
    return [dict(name=e["name"], stream=e["stream"]) for e in events]


def collect(lock, out, work):
    frozen = verified(lock)
    rows = []
    meta = dict(
        forecast_id=frozen["id"],
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        collector=sha(__file__),
        fixture=sha(__import__(Core.__module__, fromlist=[""]).__file__),
    )
    with module.runtime() as cfg, TemporaryDirectory() as tmp:
        runner = Runner(cfg)
        for f in frozen["rows"]:
            b, n = f["shape"]
            dest = work / digest(meta) / f"{b}-{n}.json"
            if dest.exists():
                rows.append(verified(dest))
                continue
            p = Prompt(runner, b, n, f["seed"])
            with p.context("eager"):
                c = Core(p, archived=(b, n) == (1, 3072))
                ver = c.verify()
                near = explicit = ids_sha = page_sha = None
                if c.route != "dense_mha":
                    spec = problem(b, n)
                    mat = c.ids.cpu().numpy().reshape(b, n, 2048)
                    table = p.table.cpu().numpy()
                    for r, ids, t in zip(spec["requests"], mat, table, strict=True):
                        r.update(selected_ids=ids, page_table=t)
                    prediction = predict(spec)
                    near = prediction["geometry"]["near_slot_fraction"]
                    explicit = prediction["latency_us"]
                    ids_sha = hashlib.sha256(mat.tobytes()).hexdigest()
                    page_sha = hashlib.sha256(table.tobytes()).hexdigest()
                observed = sample(c.run)
                stages = {s: sample(fn) for s, fn in c.stages().items()}
                kernels = evidence(c, Path(tmp))
            row = dict(
                shape=[b, n],
                route=c.route,
                samples_us=observed,
                stages_us=stages,
                verification=ver,
                near_slot_fraction=near,
                explicit_us=explicit,
                ids_sha256=ids_sha,
                page_table_sha256=page_sha,
                kernels=kernels,
            )
            row["id"] = digest(row)
            persist(dest, row)
            rows.append(row)
            print(b, n, c.route, round(median(observed), 2), flush=True)
    doc = dict(meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("lock", "out", "work"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    collect(a.lock, a.out, a.work)
