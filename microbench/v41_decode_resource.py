"""Independent MegaAttention kernel and memory-intervention probes on B200."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import decode as model
from harness.native import persist
from harness.validation.mla_eval import verified

CORE = "fused_norm_rope_attn_rope_cast_fwd::core_attn::fwd_kernel"
MAP = "_compute_global_topk_indices_and_lens_kernel"
BATCHES = (1, 4, 8, 16, 24, 32)


def spec(ratio, past, cache="hot", execution="prepared"):
    return dict(family="deepseek_v41", compress_ratio=ratio, boundary="core", cache=cache, execution=execution,
                requests=[dict(id=str(i), past_tokens=p) for i, p in enumerate(past)])


def layouts(worker):
    if (worker["device"], worker["vllm"], worker["protocol"]) != (
            "NVIDIA B200", "0.32.0", "v41_mega_worker_decode"):
        raise ValueError("expected local B200 vLLM 0.32 traces")
    names = {}
    for row in worker["rows"]:
        if row["mode"] != "FULL" or row["graphs"] != 1:
            raise ValueError("MegaAttention worker needs a single FULL graph")
        routes = list(row["layers"].values())
        core = [e for e in row["launches"] if CORE in e["kernel"]]
        mapping = [e for e in row["launches"] if MAP in e["kernel"]]
        if [r["ratio"] for r in routes] != [0, 2, 1] or len(core) != 3 or len(mapping) != 2:
            raise ValueError("unexpected V4.1 mixed-layer launch order")
        for layer, event in zip(routes, core, strict=True):
            r = layer["ratio"]
            b = layer["graph_rows"]
            if (layer["backend"] != model.BACKEND or b != row["graph"]["tokens"]
                    or layer["raw_lens"] != [min(128, p+1) for p in row["past"]]
                    or layer["swa"]["shape"] != [32, 528]
                    or (r and (layer["topk"], layer["compressed"]["shape"], layer["compressed"]["logical_page"]) != (
                        512, [128//r, 288], 128))):
                raise ValueError("worker layout or active-window geometry differs")
            check_core(r, b, event)
            info = {key: layer[key] for key in ("swa", "compressed") if key in layer}
            if names.setdefault(str(r), info) != info:
                raise ValueError("worker changed a cache binding")
        for before, event, after in zip(core, mapping, core[1:]):
            check_map(row["graph"]["tokens"], event)
            if not before["start_us"] < event["start_us"] < after["start_us"]:
                raise ValueError("C1/C2 remapping must precede its consumer")
    return names


def check_core(ratio, m, event):
    want = {"grid": [m, 1, 1], "block": [512, 1, 1], "registers per thread": 128,
            "shared memory": 230400 if ratio else 228352}
    if CORE not in event["kernel"] or event["launch"] != want:
        raise ValueError(f"unexpected V4.1 fused kernel launch {event}")


def check_map(m, event):
    want = {"grid": [m, 1, 1], "block": [128, 1, 1], "registers per thread": 31, "shared memory": 16}
    if MAP not in event["kernel"] or event["launch"] != want:
        raise ValueError(f"unexpected V4.1 map launch {event}")


def launches(fixture, cache, evict):
    from harness.collect.mla_worker_decode import kernel_timings

    events = kernel_timings(fixture.run, evict if cache == "cold" else None, launch_details=True, timeline=True)
    if cache == "cold":
        events = events[next(i for i, e in enumerate(events) if CORE in e["kernel"] or MAP in e["kernel"]):]
    r, m = fixture.case.ratio, fixture.case.graph_batch
    names = ("map", "fused") if r else ("fused",)
    taps = {k: dict(e, kernel=e["kernel"].split("<", 1)[0]) for k, e in zip(names, events, strict=True)}
    check_core(r, m, taps["fused"])
    if r:
        check_map(m, taps["map"])
    return taps


def span(taps):
    tail = taps["fused"]
    first = taps.get("map", tail)
    return [b + t - a for a, b, t in zip(first["starts_us"], tail["starts_us"], tail["samples_us"], strict=True)]


def merge_launches(a, b):
    merged = {}
    for name, event in a.items():
        other = b[name]
        if (event["kernel"], event["launch"]) != (other["kernel"], other["launch"]):
            raise ValueError("launch geometry changed within the repeated controls")
        samples = event["samples_us"] + other["samples_us"]
        merged[name] = dict(event, samples_us=samples, us=median(samples),
                            starts_us=event["starts_us"]+other["starts_us"])
    return merged


def cluster(case):
    return replace(case, selected=tuple(tuple(range(len(row))) for row in case.selected), index_source="explicit")


def probes(worker):
    import torch
    from benchmarks.vllm.v41_decode_resource import Case
    from microbench.v4_csa_indexer_resource import eviction

    modes, cases = layouts(worker), []
    evict = eviction().sum
    for ratio in range(3):
        points = (7, 27, 60, 64, 70, 96, 124, 192) if not ratio else tuple(
            ratio*n-1 for n in (8, 62, 67, 123, 195, 330, 512, 2445, 3763))
        for batch in BATCHES:
            for point in points:
                base = model.shape(spec(ratio, [point]*batch), worker["graph_batches"])
                paired = ratio and point in points[-2:]
                alternative = cluster(base) if paired else None
                fixture = Case(base, modes[str(ratio)], alternate=alternative)
                for cache in ("hot", "cold"):
                    order = ("random", "clustered", "clustered", "random") if paired else ("random",)
                    latest = {}
                    for mode in order:
                        fixture.select(alternative if mode == "clustered" else base)
                        observed = launches(fixture, cache, evict)
                        latest[mode] = merge_launches(latest[mode], observed) if mode in latest else observed
                    for mode, taps in latest.items():
                        case = alternative if mode == "clustered" else base
                        cases.append(dict(ratio=ratio, batch=batch, past=point, indices=mode, cache=cache,
                                          work=model.geometry(case, modes[str(ratio)]), stages=taps))
                    print(ratio, batch, point, cache, {k: round(v["fused"]["us"], 3) for k, v in latest.items()}, flush=True)
    body = dict(protocol="v41_mega_stage_probe", worker_id=worker["id"], device=torch.cuda.get_device_name(),
                rows=cases)
    return dict(body, id=digest(body))


def counters(worker):
    import torch
    from benchmarks.vllm.v41_decode_resource import Case
    from microbench.v4_csa_indexer_resource import eviction

    modes = layouts(worker)
    evict = eviction()
    torch.cuda.cudart().cudaProfilerStart()
    for ratio in range(3):
        points = ((1, 63), (8, 129), (32, 513)) if not ratio else (
            (1, ratio*65-1), (8, ratio*511-1), (32, ratio*1600-1))
        for batch, past in points:
            case = model.shape(spec(ratio, [past]*batch), worker["graph_batches"])
            fixture = Case(case, modes[str(ratio)])
            for state in ("hot", "cold"):
                for _ in range(6):
                    fixture.run()
                if state == "cold":
                    evict.sum()
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range("v41_mega_counter"):
                    fixture.run()
                torch.cuda.synchronize()
                work = model.geometry(case, modes[str(ratio)])
                print(f"counter {ratio} {batch} {past} {state} {work['issued_bf16_flops']} "
                      f"{work['kv_unique_sector_bytes']}", flush=True)
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    with torch.inference_mode():
        if a.counters:
            counters(verified(a.worker))
        elif a.out:
            persist(a.out, probes(verified(a.worker)))
        else:
            p.error("provide a timing output or --counters")
