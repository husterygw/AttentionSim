"""Freeze the new V4.1 module stages from disjoint native fragments."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import worker_module as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.native import persist
from harness.validation.mla_eval import verified
from microbench.v41_worker_module import PUBLICATION_PAIRS

ROLE = dict(swa=(0, "swa"), c1_full=(1, "full"), c1_reindex=(1, "reindex"), c1_reuse=(1, "reuse"),
            c2_full=(2, "full"), c2_reuse=(2, "reuse"))


def spec(role, past):
    ratio, mode = ROLE[role]
    return dict(family="deepseek_v41", phase="decode", execution="vllm_worker", boundary="module",
                compress_ratio=ratio, mode=mode,
                requests=[dict(id=str(i), past_tokens=n) for i, n in enumerate(past)])


def build(probes, audit):
    if (probes["protocol"], audit["protocol"], probes["config"], audit["config"]) != (
            "v41_module_probe", "v41_module_audit", model.DIMENSIONS, model.DIMENSIONS
    ) or probes["graph_batches"] != audit["graph_batches"]:
        raise ValueError("probe and worker dispatch differ from official V4.1 dimensions")
    batches = audit["graph_batches"]
    hw = load_resource()
    parts = model.profiles(hw)
    local = {key: ([], []) for key in model.LOCAL}
    projection = {str(r): ([], []) for r in (1, 2)}
    kernels, observed = {}, []
    residencies = {"hot": [], "cold": []}
    index_context, index_gap = [], []
    for row in probes["rows"]:
        for name, raw in row["native"].items():
            p, mode, ix = model.parse(spec(name, raw["past"]), batches)
            m = raw["graph_batch"]
            if p.graph_batch != m:
                raise ValueError("measured graph batch changed")
            for key in local:
                origin = "index_weight" if key == "input_index_weight" else key
                if origin in raw["leaves"]:
                    add_sample(local[key], m, raw["leaves"][origin])
                    kernels.setdefault(key, set()).add(tuple(e["kernel"] for e in raw["leaves"][origin]["events"]))
            if mode == "full":
                add_sample(projection[str(p.ratio)], m, raw["leaves"]["compressor_projection"])
                kernels.setdefault("compressor_projection", set()).add(tuple(
                    e["kernel"] for e in raw["leaves"]["compressor_projection"]["events"]))
            hot = model.core.estimate(p, hw, parts["core"])["latency_us"]
            cold = model.core.estimate(replace(p, cache="cold"), hw, parts["core"])["latency_us"]
            actual = raw["consumer"]
            for cache, estimate in (("hot", hot), ("cold", cold)):
                residencies[cache].append(abs(actual["core"]-estimate))
            if ix is not None:
                index_context.append(actual["indexer"]-model.indexer.estimate(ix, hw, parts["indexer"])["latency_us"])
                index_gap.append(actual["index_to_core"])
            observed.append((p, mode, ix, raw))
    body = dict(kind="b200_v41_worker_module", base_id=hw["id"], probe_id=probes["id"], audit_id=audit["id"],
                graph_batches=batches, components={k: v["id"] for k, v in parts.items()},
                local={key: fit(x, y) for key, (x, y) in local.items()},
                compressor_projection={key: fit(x, y) for key, (x, y) in projection.items()},
                core_cache=min(residencies, key=lambda key: median(residencies[key])),
                core_cache_probe_mae={key: median(v) for key, v in residencies.items()},
                index_context_us=max(0., median(index_context)),
                kernels={key: sorted(v) for key, v in kernels.items()}, verified_routes=[])
    gaps = {k: [] for k in ("input_join", "query_join", "publication_join", "output_join")}
    for d, mode, ix, raw in observed:
        t, _ = model.times(d, mode, ix, hw, body, parts)
        inputs = [t["input_qkv"]]
        if mode in ("full", "reindex"):
            inputs.append(t["input_index_weight"])
        if mode == "full":
            inputs.append(t["compressor_projection"])
            pair_a, pair_b = raw["pairs"]
            gaps["query_join"].append(median(pair_a["parallel"])-max(t["query"]+t["swa"], t["save"]))
            gaps["publication_join"].append(median(pair_b["parallel"])-max(
                t["main_store"], t["wk"]+t["index_store"]+t["index_q"]))
        if len(inputs) > 1:
            gaps["input_join"].append(median(raw["leaves"]["input"]["graph_us"])-max(inputs))
        gaps["output_join"].append(median(raw["leaves"]["output"]["graph_us"])-t["output_grouped"]-t["output_b"])
    body["gaps"] = {k: max(0., median(v)) for k, v in gaps.items()} | {"index_to_core": max(0., median(index_gap))}
    body["context"], body["publication_pairs"] = fit_context(observed, hw, body, parts)
    return dict(body, id=digest(body))


def fit_context(rows, hw, profile, parts):
    deltas = {k: [] for k in ("input_context", "prepare_context", "output_context")}
    c2 = {}
    for d, mode, ix, raw in rows:
        t, _ = model.times(d, mode, ix, hw, profile, parts)
        _, solved = model.schedule(t, mode, profile["gaps"])
        stages = solved.intervals
        actual = raw["consumer"]
        input_end = stages["norm"].start_us
        prepare_end = stages["indexer"].start_us if ix is not None else stages["core"].start_us
        output_start = stages["output_grouped"].start_us
        residual = actual["prepare"]-(prepare_end-stages["norm"].end_us)
        deltas["input_context"].append(actual["input"]-input_end)
        deltas["prepare_context"].append(residual)
        deltas["output_context"].append(actual["output"]-(solved.makespan_us-output_start))
        if d.ratio == 2 and mode == "full":
            c2[d.past] = (residual, actual["prepare"], actual["core"]-t["core"], actual["indexer"]-t["indexer"])
    result = {k: max(0., median(v)) for k, v in deltas.items()}
    pairs = []
    for batch, even in PUBLICATION_PAIRS:
        a, z = c2[(even,)*batch], c2[(even+1,)*batch]
        ds = [v-u for u, v in zip(a, z, strict=True)]
        pairs.append(dict(batch=batch, past_before=even, prep_residual_delta_us=ds[0],
                          prep_delta_us=ds[1], core_residual_delta_us=ds[2], indexer_residual_delta_us=ds[3]))
    result["c2_publication"] = max(0., median(p["prep_residual_delta_us"] for p in pairs))
    return result, pairs


def add_sample(pair, m, raw):
    pair[0].append(model.features(m))
    pair[1].append(median(raw["graph_us"]))


def fit(x, y):
    return nonnegative_fit(np.asarray(x), np.asarray(y))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probes", "audit", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    persist(a.out, build(verified(a.probes), verified(a.audit)))
