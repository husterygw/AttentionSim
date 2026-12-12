"""Collect native V4.1 indexer services on independent B200 probe shapes."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import indexer as model
from harness.native import persist

LAYOUTS = {
    "1": dict(shape=[128, 132], strides=[80896, 132, 1]),
    "2": dict(shape=[64, 132], strides=[80896, 132, 1]),
}
ROUTES = ((2, "full"), (1, "full"), (1, "reindex"))


def spec(ratio, mode, visible):
    requests = []
    for i, v in enumerate(visible):
        row = dict(id=str(i), past_tokens=v-1)
        if mode == "reindex":
            newest = (v-1)//model.BLOCK
            first = max(0, newest+1-model.KEEP)
            row["candidate_blocks"] = list(range(first, newest+1))
        requests.append(row)
    return dict(family="deepseek_v41", boundary="indexer", compress_ratio=ratio, mode=mode, requests=requests)


def elapsed(start, tail):
    return [b + d - a for a, b, d in zip(start["starts_us"], tail["starts_us"], tail["samples_us"], strict=True)]


def taps(operation, case, *, core=False):
    from harness.collect.mla_worker_decode import kernel_timings
    from microbench.v41_decode_resource import CORE, MAP

    events = kernel_timings(operation, launch_details=True, timeline=True)
    scan, = [i for i, e in enumerate(events) if "::sm100_paged_mqa_logits" in e["kernel"]]
    topk, = [i for i, e in enumerate(events) if "cooperative_topk" in e["kernel"]]
    ends = {"clear": (0, scan-1), "scan": (scan, scan), "topk": (topk, topk)}
    if case.ratio == 1:
        dest = "publish_candidates" if case.spec["mode"] == "full" else "mask_candidates"
        key = "_store_candidates_kernel" if dest == "publish_candidates" else "_mask_candidates_kernel"
        if scan+1 == topk or not any(key in e["kernel"] for e in events[scan+1:topk]):
            raise ValueError(f"unexpected candidate launches: {[e['kernel'] for e in events]}")
        ends[dest] = scan+1, topk-1
    if (scan != 1 or (case.ratio == 2 and topk != scan+1) or "FillFunctor<int>" not in events[0]["kernel"]):
        raise ValueError(f"unexpected indexer kernel sequence: {[e['kernel'] for e in events]}")
    tail = len(events)-1
    if (core and (tail != topk+2 or MAP not in events[-2]["kernel"] or CORE not in events[-1]["kernel"])
            or not core and tail != topk):
        raise ValueError("unexpected tail in native graph")
    stages = {name: elapsed(events[lo], events[hi]) for name, (lo, hi) in ends.items()}
    starts = sorted((lo, name) for name, (lo, _) in ends.items())
    stage_including_gap = {}
    for (lo, name), (next_lo, _) in zip(starts, starts[1:]+[(topk+1, "")], strict=True):
        stage_including_gap[name] = (stages[name] if next_lo > topk else
            [b-a for a, b in zip(events[lo]["starts_us"], events[next_lo]["starts_us"], strict=True)])
    return dict(index_us=elapsed(events[0], events[topk]), whole_us=elapsed(events[0], events[tail]),
                stages=stages, partitions=stage_including_gap, kernels=[
                    dict(kernel=e["kernel"].split("<", 1)[0], launch=e["launch"]) for e in events])


def probe_points():
    for ratio, mode in ROUTES:
        for b in (1, 3, 6, 12, 24, 32):
            for n in (25, 405, 741, 2214, 4093, 7933, 11893, 17777, 22933):
                if n*ratio <= model.CAPACITY and (b <= 12 or n < 12000):
                    yield spec(ratio, mode, (n*ratio,)*b)
        for b in (4, 8, 16):
            yield spec(ratio, mode, (675, 1789, 2166, 6341)*(b//4))


def collect(out, smoke):
    from benchmarks.vllm.v41_indexer import Case
    from benchmarks.vllm.v4_csa_indexer import environment
    from harness.collect.graph_time import sample
    from harness.validation.dsa_resource import require_b200

    env = require_b200()
    if smoke:
        cases = (spec(2, "full", (2, 511, 1537)), spec(1, "full", (827,)),
                 spec(1, "reindex", (16393,)))
    else:
        cases = probe_points()
    rows = []
    with environment() as cfg:
        for i, s in enumerate(cases):
            fixture = Case(cfg, s, LAYOUTS[str(s["compress_ratio"])], 78251+i)
            with fixture.context():
                reference = fixture.verify() if smoke else None
                row = taps(fixture.run, fixture)
                if smoke:
                    print("numeric", reference["counts"], reference["max_score_abs_error"], flush=True)
                    print("kernels", row["kernels"], "graph", median(sample(fixture.run)), flush=True)
            print(model.route(model.shape(s)), fixture.batch, max(fixture.lengths),
                  {k: round(median(x), 2) for k, x in row["partitions"].items()}, flush=True)
            rows.append(dict(spec=s, **row))
    body = dict(protocol="v41_dense_indexer_probes", layouts=LAYOUTS, rows=rows, **env)
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    collect(a.out, a.smoke)
