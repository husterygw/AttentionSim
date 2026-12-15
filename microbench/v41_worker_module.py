"""Collect the native B200 V4.1 module topology and independent stage probes."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine
from harness.native import persist
from harness.validation.mla_eval import verified
from microbench.v4_worker_module import observe_trace, prompts

ROLES = ("swa", "c2_full", "c2_reuse", "c1_full", "c1_reindex", "c1_reuse")
EXTENSION = "benchmarks.vllm.v41_worker_module.ModuleAudit"
WITNESS = ((126,), (127, 129, 136), (144,)*8, (79,)*17, (65,)*32)
PUBLICATION_PAIRS = ((1, 384), (2, 640), (4, 1024), (8, 256), (16, 640), (24, 128), (32, 254))


def case(past):
    return dict(kind="v41", ratio=0, phase="decode", b=len(past), p=max(past), q=1, past=past,
                v41_index_sharing=True, v41_flash_dimensions=True, capture_max_length=24576)


def probes():
    shapes = [((length,)*b, ROLES) for b in (1, 2, 4, 8, 16, 24, 32) for length in (201, 272, 693)]
    shapes += [((p,)*b, ROLES) for b, p in ((1, 5957), (3, 3715), (5, 2190), (8, 1521), (17, 471))]
    shapes += [((p+odd,)*b, ("c2_full",)) for b, p in PUBLICATION_PAIRS for odd in (0, 1)]
    return shapes


def collect(mode, out, folder, frozen=None):
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "holdout" or (mode == "probe" and frozen is not None):
        wanted = [(x["past"], x["roles"]) for x in frozen["rows"]]
    elif mode == "probe":
        wanted = probes()
    else:
        wanted = [(p, ROLES) for p in WITNESS[:1] if mode == "smoke"] or [(p, ROLES) for p in WITNESS]
    rows = []
    configured = [case(p) for p, _ in wanted]
    with engine(configured[0], [case((2,)*32), *configured], folder, True,
                worker_extension_cls=EXTENSION, kv_cache_bytes=12 << 30) as llm:
        batches, = llm.collective_rpc("attention_sim_v41_decode_setup")
        cfg, = llm.collective_rpc("attention_sim_v41_module_config")
        llm.collective_rpc("attention_sim_v41_test_weights")
        print("dimensions", cfg, batches, flush=True)
        for i, (past, roles) in enumerate(wanted):
            worker_trace = None
            if mode in ("audit", "smoke"):
                worker_trace = observe_trace(llm, folder, past, f"v41-module-{i}")
                if worker_trace["graphs"] != 1:
                    raise ValueError("expected a single worker FULL graph")
            else:
                batch(llm, prompts(past), 2)
            native, = llm.collective_rpc("attention_sim_v41_module", args=(roles,), kwargs={
                "probe": mode in ("probe", "smoke"), "trace": mode in ("audit", "smoke")})
            if any(sorted(row["past"]) != sorted(past) for row in native.values()):
                raise ValueError("worker scheduled a different batch")
            print(mode, i, len(past), max(past), [r["graph_batch"] for r in native.values()], flush=True)
            rows.append(dict(past=past, roles=roles, native=native, worker_trace=worker_trace))
    body = dict(protocol=f"v41_module_{mode}", device="NVIDIA B200", vllm="0.32.0", config=cfg,
                graph_batches=batches, rows=rows, frozen_id=frozen["id"] if frozen is not None else None)
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "audit", "probe", "holdout"))
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    collect(a.mode, a.out, a.work, verified(a.frozen) if a.frozen else None)
