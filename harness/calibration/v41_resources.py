"""Freeze V4.1 resource rates from primitive and detached stage evidence only."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.deepseek_v41 import resources as model
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.calibration.v41_worker_module import spec
from harness.native import persist
from harness.validation.mla_eval import verified
from microbench.v41_decode_resource import layouts as worker_layouts

RAW = Path(__file__).resolve().parents[2] / "data/raw/b200/resource"
DATA = RAW / "v41_resources"


def primitives(raw, hw):
    sm = hw["inventory"]["sm_count"]
    if raw["device"] != "NVIDIA B200" or raw["sm"] != sm or raw["vllm"] != "0.32.0":
        raise ValueError("unexpected benchmark device")
    t = raw["samples_us"]
    if any(len(x) != 21 or min(x) <= 0 for x in t.values()):
        raise ValueError("invalid primitive timings")
    rates = {}
    for kind in ("hbm", "l2"):
        row = hw["memory"][kind]["32768"]
        rates[kind + "_one"] = row["1"]
        rates[kind + "_peak"] = row[str(sm)]
    rates.update({k: raw["work"][k] / median(t[k]) for k in ("bf16", "mxfp8", "scalar")})
    launch = median(t["launch"])
    return rates, {"launch": launch, "join": max(0.0, median(t["fork_join"]) - launch)}


def build(path=DATA / "hardware.json"):
    hw = load_resource()
    inv = hw["inventory"]
    sm = inv["sm_count"]
    docs = {"hardware": verified(path)}
    for name, filename, protocol in (
        ("module", "v41_module/probes", "v41_module_probe"),
        ("padding", "v41_padding/stages", "v41_module_probe"),
        ("index", "v41_indexer/probes", "v41_dense_indexer_probes"),
        ("compressor", "v41_compressor/probes", "v41_compressor_stage_probes"),
    ):
        v = verified(RAW / (filename + ".json"))
        if v["protocol"] != protocol or v["vllm"] != "0.32.0" or v["device"] != "NVIDIA B200":
            raise ValueError("incompatible stage probe")
        docs[name] = v
    rates, graph = primitives(docs["hardware"], hw)
    p = {k: dict.fromkeys(fields.split(), 0.0) for k, fields in model.FIELDS.items()}
    p.update(rates=rates, graph=graph)
    docs["worker"] = verified(RAW / "v41_decode/worker.json")
    docs["decode"] = verified(RAW / "v41_decode/probe.json")
    if (
        docs["decode"]["worker_id"] != docs["worker"]["id"]
        or docs["decode"]["protocol"] != "v41_mega_stage_probe"
    ):
        raise ValueError("unbound core stages")
    layouts = {"core": worker_layouts(docs["worker"]), "index": docs["index"]["layouts"]}
    batches = docs["module"]["graph_batches"]
    body = {
        "base_id": hw["id"],
        "revision": model.decode.FLASHMLA_REVISION,
        "graph_batches": batches,
        "sources": {k: v["id"] for k, v in docs.items()},
        "layouts": layouts,
        "parameters": p,
    }
    launch = graph["launch"]
    vector = []
    for row in docs["compressor"]["rows"]:
        for key in ("save", "main_store", "index_store"):
            vector.append(median(row["isolated"]["stages"][key]["samples_us"]))
    select, publish = [], []
    for row in docs["index"]["rows"]:
        case = model.indexer.shape(row["spec"])
        g = model.index_work(case, sm, layouts["index"][str(case.ratio)], rates)
        service = model.index_services(g, case.mode, p, sm)
        times = {k: median(v) for k, v in row["partitions"].items()}
        if max(case.lengths) > model.indexer.TOPK:
            select.append(times["topk"] - launch)
        if "publish_candidates" in times:
            publish.append(times["publish_candidates"] - service["publish_candidates"])
    p["index"].update(select=max(0.0, median(select)), publish=max(0.0, median(publish)))
    rows = []
    for doc in (docs["module"], docs["padding"]):
        if doc["graph_batches"] != batches or doc["config"] != model.layer.DIMENSIONS:
            raise ValueError("layer dispatch changed")
        for row in doc["rows"]:
            for role, x in row["native"].items():
                parsed = model.layer.parse(spec(role, x["past"]), batches)
                if "samples_us" in x or x["graph_batch"] != parsed[0].graph_batch:
                    raise ValueError("expected detached phases only")
                rows.append((parsed, model.geometry(parsed, body, inv), x))
                vector.extend(median(x["leaves"][k]["graph_us"]) for k in ("norm", "swa"))
    p["aux"]["vector"] = max(0.0, median(vector) - launch)
    # Estimate steady tile cost on hot data. Cold-only timing cannot
    # distinguish per-tile work from a proportional increase in KV bytes.
    hot = []
    paired = {}
    for row in docs["decode"]["rows"]:
        w = row["work"]
        terms, _ = model.core_terms(w, rates, sm)
        us = row["stages"]["fused"]["us"]
        key = tuple(row[k] for k in ("ratio", "batch", "past", "indices"))
        paired.setdefault(key, {})[row["cache"]] = (terms, us)
        if row["cache"] == "hot" and row["indices"] != "clustered":
            hot.append(([1.0, terms[2], terms[1]], us))
    tile = nonnegative_fit(np.array([x for x, _ in hot]), np.array([y for _, y in hot]))[-1]
    # Paired hot/cold subtraction removes compute. Charge each HBM byte at
    # most once, independently of the page and startup delays.
    design, measured = [], []
    for key, pair in paired.items():
        (_, a), (f, b) = pair["hot"], pair["cold"]
        if b > a:
            design.append((1.0, f[2], 1 / key[1], f[3], f[4]))
            measured.append(b - a)
    exposure = min(1.0, nonnegative_fit(np.array(design), np.array(measured))[-1])
    matrix, observed, split, scan_cost = [], [], [], []
    for parsed, work, x in rows:
        t = model.services(parsed, work, p, inv)
        obs = x["consumer"]
        (waves, depth, extra, pages, refill), l2 = model.core_terms(work[0], rates, sm)
        matrix.append((waves, extra, pages))
        observed.append(obs["fused"] - launch - max(depth * tile, l2) - exposure * refill)
        for k, leaf in (
            ("input_index_weight", "index_weight"),
            ("compressor_projection", "compressor_projection"),
        ):
            if k in t:
                split.append(median(x["leaves"][leaf]["graph_us"]) - t[k])
        if work[1]:
            scan_cost.append((obs["scan"] - launch) / work[1]["scan_waves"])
    first, extra, page = nonnegative_fit(np.array(matrix), np.array(observed))
    p["projection"]["split_k"] = max(0.0, median(split))
    p["index"]["scan"] = max(0.0, median(scan_cost))
    p["core"] = {"first": first, "tile": tile, "extra": extra, "page": page, "exposure": exposure}
    return dict(body, id=digest(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hardware", type=Path, default=DATA / "hardware.json")
    a = parser.parse_args()
    persist(a.out, build(a.hardware))
