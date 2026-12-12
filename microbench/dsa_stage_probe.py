"""Compare native, clean and phase-marked FlashMLA on identical physical KV."""

import argparse
from ctypes import CDLL, c_int, c_void_p
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
import torch

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.gather_layout import ORDERINGS
from harness.native import persist, sha
from harness.validation.dsa_resource import control_ids, require_b200
from microbench.build_dsa_stage_probe import PARAM_DIGEST, SOURCE_DIGEST
from microbench.dsa_gather_layout import paired_graph_samples
from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

FIELDS = ("k_first", "score_slot", "k_second", "softmax", "v_first", "v_second")
HEADER = ("row_start", "drain", "row_end", "empty_marker")
TRACE_SLOTS = len(HEADER) + 16*len(FIELDS)
DIAGNOSIS = ((74, 75, 151), (1376, 2000))
PROBES = ((48, 74, 148), (768, 1536, 2048))
PRIVATE_PROBES = ((76, 149, 152), (1664, 1888, 2048))


class Variant:
    def __init__(self, path):
        self.library = CDLL(str(path.resolve()))
        self.launch = self.library.launch_dsa_stage_probe
        self.launch.argtypes = [c_int]*5 + [c_void_p]*9
        self.launch.restype = None


class Fixture:
    def __init__(self, rows, k, private):
        self.rows, self.k = rows, k
        options = dict(device="cuda", dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(772)
        self.q = torch.randn(rows, 128, 576, generator=gen, **options)
        payload = torch.randn(k, 576, generator=gen, **options)
        self.cache = (payload.repeat(rows, 1) if private else payload).view(-1, 1, 576)
        self.counts = torch.full((rows,), k, dtype=torch.int32, device="cuda")
        self.ids = {}
        for order in ORDERINGS:
            ids = np.full((rows, 1, 2048), -1, dtype=np.int32)
            case = dict(lengths=[k]*rows, private=private, shuffled=False, order=order)
            ids[:, 0, :k] = np.stack(control_ids(case))
            self.ids[order] = torch.as_tensor(ids, device="cuda")

    def native(self, order):
        return flash_mla_sparse_fwd(self.q, self.cache, self.ids[order], 576**-0.5, topk_length=self.counts)

    def clone(self, variant, order, *, markers=False, selected=()):
        out = torch.empty((self.rows, 128, 512), dtype=torch.bfloat16, device="cuda")
        logits = torch.empty((self.rows, 128), dtype=torch.float32, device="cuda")
        lse = torch.empty_like(logits)
        trace = torch.zeros((2*self.rows, TRACE_SLOTS, 2), dtype=torch.int64, device="cuda") if markers else None
        pointers = [t.data_ptr() for t in (self.q, self.cache, self.ids[order], self.counts, out, logits, lse)]
        indices = tuple(selected) + (-1,)*(3-len(selected))

        def run():
            variant.launch(self.rows, self.cache.shape[0], *indices, *pointers,
                           trace.data_ptr() if markers else 0, torch.cuda.current_stream().cuda_stream)
            return out, logits, lse

        return run, trace


def snapshots(run, trace, count):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(4):
            run()
    out = []
    for _ in range(count):
        graph.replay()
        out.append(trace.cpu().numpy().copy())
    return out


def trace_rows(records, rows, tiles, sample_rows):
    begin = records[:, 0, 0].reshape(rows, 2).min(axis=1)
    end = records[:, 2, 0].reshape(rows, 2).max(axis=1)
    if np.any(begin == 0) or np.any(end <= begin):
        raise ValueError("incomplete row timestamp records")
    origin = begin.min()
    marked = []
    for row in sample_rows:
        record = records[2*row]
        elapsed = record[:, 1] - record[:, 0]
        timed = elapsed[len(HEADER):len(HEADER)+tiles*len(FIELDS)].reshape(tiles, -1)
        if np.any(record[len(HEADER):len(HEADER)+tiles*len(FIELDS), 0][np.arange(tiles*len(FIELDS)) != 1] == 0):
            raise ValueError((row, "incomplete MMA timestamp records"))
        marked.append(dict(row=row, empty_ns=int(elapsed[3]), drain_ns=int(elapsed[1]), waits_ns=timed.tolist()))
    return dict(critical_row=int(end.argmax()), begin_ns=(begin-origin).tolist(), end_ns=(end-origin).tolist(), sampled=marked)


def measure(fixture, clean, traced):
    native = {order: lambda o=order: fixture.native(o) for order in ORDERINGS}
    unmarked = {order: fixture.clone(clean, order)[0] for order in ORDERINGS}
    row_only = {order: fixture.clone(traced, order, markers=True) for order in ORDERINGS}
    critical = []
    tiles = (fixture.k+127)//128
    for order in ORDERINGS:
        ref = native[order]()
        local = unmarked[order]()
        marked = row_only[order][0]()
        torch.testing.assert_close(local[0], ref[0], rtol=0.04, atol=0.01)
        torch.testing.assert_close(marked[0], local[0], rtol=0., atol=0.)
        for i in (1, 2):
            torch.testing.assert_close(marked[i], local[i], rtol=0., atol=0.)
        initial = [trace_rows(t, fixture.rows, tiles, ()) for t in snapshots(*row_only[order], 5)]
        modes = [item["critical_row"] for item in initial]
        critical.append(max(set(modes), key=lambda row: (modes.count(row), row)))
    selected = tuple(dict.fromkeys(critical + [0, min(73, fixture.rows-1)]))[:3]
    sampled = {order: fixture.clone(traced, order, markers=True, selected=selected) for order in ORDERINGS}
    for order in ORDERINGS:
        torch.testing.assert_close(sampled[order][0]()[0], unmarked[order]()[0], rtol=0., atol=0.)
    stages = {order: [trace_rows(t, fixture.rows, tiles, selected) for t in snapshots(*sampled[order], 7)]
              for order in ORDERINGS}
    samples = dict(native=paired_graph_samples(native), clean=paired_graph_samples(unmarked),
                   rows=paired_graph_samples({key: work[0] for key, work in row_only.items()}),
                   marked=paired_graph_samples({key: work[0] for key, work in sampled.items()}))
    return dict(samples_us=samples, selected_rows=list(selected), phase_records=stages)


def collect(build, *, calibration=False, private_calibration=False, counters=False):
    meta = require_b200()
    clean, traced = (Variant(build/f"{name}.so") for name in ("clean", "trace"))
    records = []
    rows, lengths = PRIVATE_PROBES if private_calibration else PROBES if calibration else DIAGNOSIS
    reuse = (True,) if private_calibration else (False, True)
    for n, k, private in product(rows, lengths, reuse):
        if counters and (n, k) not in ((74, 2000), (151, 2000)):
            continue
        fixture = Fixture(n, k, private)
        if counters:
            for order in ("ordered", "grouped"):
                for name, run in (
                    ("native", lambda: fixture.native(order)), ("clean", fixture.clone(clean, order)[0]),
                    ("marked", fixture.clone(traced, order, markers=True, selected=(0, min(73, n-1), n-1))[0]),
                ):
                    for _ in range(5):
                        run()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    run()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                    print(f"counter {n} {k} {int(private)} {order} {name} {meta['uuid']}", flush=True)
        else:
            result = measure(fixture, clean, traced)
            print(n, k, private, result["selected_rows"],
                  {v: [round(median(t), 2) for t in rows.values()] for v, rows in result["samples_us"].items()}, flush=True)
            records.append(dict(rows=n, length=k, private=private, **result))
    doc = dict(meta, rows=records, fields=FIELDS, binaries={n: sha(build/f"{n}.so") for n in ("clean", "trace")},
               flashmla_phase1_sha256=SOURCE_DIGEST, flashmla_params_sha256=PARAM_DIGEST)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("build", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--calibration", action="store_true")
    p.add_argument("--private-calibration", action="store_true")
    p.add_argument("--counters", action="store_true")
    args = p.parse_args()
    doc = collect(args.build, calibration=args.calibration, private_calibration=args.private_calibration,
                  counters=args.counters)
    if not args.counters:
        persist(args.out, doc)
