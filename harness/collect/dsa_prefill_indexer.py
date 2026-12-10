"""Time prepared native indexer calls; inspect the real layer timeline in a separate pass."""

import argparse
import hashlib
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import vllm

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, eager_samples, ix, module
from harness.collect.mla_gated import capture, trace
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def measure(c, r, ids_dir):
    mode = r["mode"]
    c.prepared()
    calls = c.stages()
    check = c.verify(calls)
    route = {
        "main": c.main_route,
        "indexer": "gather_logits_topk" if calls else "skipped",
        "graph_mode": mode,
    }
    chunks = [len(ch.block_table) for ch in c.index.prefill.chunks] if calls else []
    timings = (samples if mode == "full" else eager_samples)(c.run) if calls else []
    stages = defaultdict(list)
    for stage, fn in calls:
        stages[stage].append(fn)

    def run_stage(work):
        for fn in work:
            fn()

    stages_us = {
        s: samples(lambda work=work: run_stage(work)) for s, work in stages.items()
    }
    ids_hash = None
    if calls:
        c.run()
        ids = c.out.cpu().numpy()
        ids_hash = hashlib.sha256(ids.tobytes()).hexdigest()
        if ids_dir is not None:
            ids_dir.mkdir(parents=True, exist_ok=True)
            path = ids_dir / f"{c.b}-{c.n}-{mode}-{r['budget']}.npz"
            np.savez_compressed(
                path, ids=ids.astype(np.int16), page_table=c.table.cpu().numpy()
            )
    return {
        "shape": r["shape"],
        "mode": mode,
        "budget": r["budget"],
        "route": route,
        "executed_chunks": chunks,
        "samples_us": timings,
        "stages_us": stages_us,
        "verification": check,
        "ids_sha256": ids_hash,
    }


def collect(lock, out, work, ids_dir=None):
    lock = verified(lock)
    rows = []
    meta = {
        "forecast_id": lock["id"],
        "device": torch.cuda.get_device_name(),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "fixture": sha(__import__(Case.__module__, fromlist=[""]).__file__),
        "collector": sha(__file__),
        "native_indexer": sha(ix.__file__),
        "native_module": sha(module.native.__file__),
    }
    with module.runtime() as cfg, TemporaryDirectory() as tmp:
        runner = Runner(cfg)
        for timing in (True, False):
            for i, r in enumerate(lock["rows"]):
                with patch.dict(
                    os.environ, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=str(r["budget"])
                ):
                    dest = work / digest(meta) / f"{i}.json"
                    if timing and dest.exists() and ids_dir is None:
                        rows.append(verified(dest))
                        continue
                    b, n = r["shape"]
                    c = Case(runner, b, n, r["seed"])
                    with c.context(r["mode"]):
                        if timing:
                            row = measure(c, r, ids_dir)
                            row["id"] = digest(row)
                            if not dest.exists():
                                persist(dest, row)
                            rows.append(row)
                        else:
                            row = rows[i]
                            graph = (
                                capture(c.forward)
                                if r["mode"] == "full"
                                else SimpleNamespace(replay=c.forward)
                            )
                            events = trace(graph, Path(tmp))
                            names = [e["name"].lower() for e in events]
                            scans = sum("mqa_logits" in name for name in names)
                            selects = sum(
                                "top_k_per_row" in name
                                or "topk" in name
                                and "prefill" in name
                                for name in names
                            )
                            gathers = sum(
                                "cp_gather_indexer_k_quant_cache" in name
                                for name in names
                            )
                            if gathers != len(row["executed_chunks"]):
                                raise ValueError(
                                    ("gather mismatch", b, n, r["mode"], gathers)
                                )
                            if scans != len(row["executed_chunks"]) or selects < len(
                                row["executed_chunks"]
                            ):
                                raise ValueError(
                                    (
                                        "index kernel mismatch",
                                        b,
                                        n,
                                        r["mode"],
                                        scans,
                                        selects,
                                        names,
                                    )
                                )
                            sparse = any("sparse_attn_fwd" in name for name in names)
                            mask = any(
                                "scatter_topk" in name
                                or ("topk" in name and "mask" in name)
                                for name in names
                            )
                            dense = any("flash_fwd" in name for name in names)
                            if dense != (row["route"]["main"] != "sparse_mqa"):
                                raise ValueError(
                                    (
                                        "missing/unexpected dense attention kernel",
                                        b,
                                        n,
                                        names,
                                    )
                                )
                            if sparse != (
                                row["route"]["main"] == "sparse_mqa"
                            ) or mask != (row["route"]["main"] == "masked_mha"):
                                raise ValueError(
                                    ("main kernel mismatch", b, n, r["mode"], names)
                                )
                            row.pop("id")
                            row["kernels"] = [
                                {"name": e["name"], "stream": e["stream"]}
                                for e in events
                            ]
                    if i % 10 == 0:
                        print("timed" if timing else "traced", i, b, n, flush=True)
    doc = dict(**meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("lock", "out", "work"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--ids-dir", type=Path)
    a = ap.parse_args()
    collect(a.lock, a.out, a.work, a.ids_dir)
