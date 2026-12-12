"""Build a B200 compressor profile from native per-kernel microbenchmarks."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import compressor as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.native import persist
from harness.validation.mla_eval import verified

MAIN = "kernel_cutlass_device_kernel_tensorptrf32gmemalign16o2048"
INDEX = "_fused_kv_compress_norm_rope_insert_indexer_attn"
POOL = "kernel_cutlass_device_kernel_tensorptrf32gmemalign16o1024"
STORE = "kernel_cutlass_device_kernel_tensorptrf32gmemo512"
LAUNCH = {
    "csa_main": (("Kernel", 1, 128, 0, 26), (MAIN, 1, 64, 44, 56)),
    "csa_index": (("Kernel", 1, 128, 0, 20), (INDEX, 1, 32, 512, 70)),
    "hca_main": (("Kernel", 1, 128, 0, 20), (POOL, 8, 256, 6312, 80), (STORE, 1, 256, 32, 22)),
}


def check_launch(route, batch, stages):
    for event, (prefix, tiles, threads, shared, regs) in zip(stages.values(), LAUNCH[route], strict=True):
        want = {"grid": [batch * tiles, 1, 1], "block": [threads, 1, 1],
                "shared memory": shared, "registers per thread": regs}
        if not event["kernel"].startswith(prefix) or event["launch"] != want:
            raise ValueError(f"unexpected {route} native kernel: {event}")


def worker_observations(worker):
    for route, cfg in model.ROUTES.items():
        state, cache = (worker["layout"][route][k] for k in ("state", "cache"))
        if (state["dtype"], state["shape"], state["page_tokens"]) != (
                "torch.float32", [cfg.state_page_tokens, cfg.state_row_bytes // 4], cfg.state_page_tokens):
            raise ValueError(f"unexpected worker state layout for {route}")
        if (cache["dtype"], cache["shape"], cache["page_tokens"]) != (
                "torch.uint8", [256 // cfg.ratio, cfg.record_bytes], 256):
            raise ValueError(f"unexpected worker cache layout for {route}")
    observed = []
    for row in worker["rows"]:
        b, past, events = row["batch"], row["past"], row["launches"]

        def matching(prefix):
            return [e for e in events if e["kernel"].startswith(prefix)]

        main, index = (matching(k) for k in (MAIN, INDEX))
        if not row["graphs"] or len(main) != 1 or len(index) != 1 or main[0]["stream"] == index[0]["stream"]:
            raise ValueError("worker did not execute the separate CSA native branches")
        observed.append(dict(batch=b, past=past, cuda_graphs=row["graphs"],
                             csa_main_stream=main[0]["stream"], csa_index_stream=index[0]["stream"],
                             hca_expected_commit=(past + 1) % 128 == 0,
                             hca_pool_launches=len(matching(POOL)), hca_store_launches=len(matching(STORE))))
    return observed


def build(worker, probes):
    hw = load_resource()
    measured = worker_observations(worker)
    if probes["worker_id"] != worker["id"] or probes["protocol"] != "native_compressor_stage_timings":
        raise ValueError("compressor probes do not match the worker layout")
    routes, graph_residuals = {}, []
    for route, cfg in model.ROUTES.items():
        rows = [row for row in probes["rows"] if row["route"] == route]
        designs = []
        for row in rows:
            check_launch(route, len(row["past"]), row["stages"])
            designs.append(model.terms(route, model.geometry(route, row["past"]), hw))
        coeff = {}
        for stage in cfg.stages:
            tap = "save" if stage == "state_update" else stage
            keys = tuple(k for k in designs[0][stage] if k != "l2_us")
            x = np.array([[terms[stage][k] for k in keys] for terms in designs])
            y = np.array([row["stages"][tap]["us"] - terms[stage].get("l2_us", 0.)
                          for row, terms in zip(rows, designs, strict=True)])
            values = nonnegative_fit(x, y)
            coeff[stage] = dict((k, v) for k, v in zip(keys, values, strict=True) if v > 0.)
        routes[route] = coeff
        for row, design in zip(rows, designs, strict=True):
            total = sum(model.stage_service(terms, coeff[stage]) for stage, terms in design.items())
            graph_residuals.append(median(row["graph_us"]) - total)
    body = dict(kind="b200_v4_compressor", base_id=hw["id"], routes=routes, graph_gap_us=max(0., median(graph_residuals)),
                layout=worker["layout"], worker_observations=measured,
                provenance=dict(probe_id=probes["id"], worker_id=worker["id"], vllm=worker["vllm"]))
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("probes", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, build(verified(a.worker), verified(a.probes)))
