"""Freeze, measure, and score prepared sparse FlashMLA on the local B200."""

import argparse
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim import Options
from attention_sim.paths.dsa import geometry as dsa, execute as dsa_execute
from attention_sim.solvers import events
from attention_sim.paths.dsa import gather_layout
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_portable_memory import layout
from harness.validation.mla_eval import verified

NATIVE_LENGTHS = (46, 62, 89, 118, 135, 179, 257, 385, 509, 769, 1009, 2053, 2433, 2819, 3075, 3555)
REFINEMENT_LENGTHS = (47, 63, 91, 119, 137, 181, 259, 389, 521, 773, 1013, 2061, 2447, 2831, 3083, 3571)
CONFIRMATION_LENGTHS = (49, 65, 93, 121, 139, 183, 263, 393, 523, 777, 1017, 2069, 2459, 2843, 3097, 3583)
GATHER4_LENGTHS = (51, 67, 95, 123, 141, 185, 265, 395, 527, 781, 1021, 2077, 2467, 2851, 3103, 3593)
STAGE_LENGTHS = (52, 68, 96, 124, 142, 186, 266, 396, 528, 784, 1022, 2081, 2471, 2861, 3111, 3601)
SUITES = dict(initial=NATIVE_LENGTHS, refinement=REFINEMENT_LENGTHS,
              confirmation=CONFIRMATION_LENGTHS, gather4=GATHER4_LENGTHS, stage=STAGE_LENGTHS)
COUNTER_CASES = ("k-127", "k-129", "layout-74-2048-shared-ordered", "layout-74-2048-private-ordered",
                 "layout-74-2048-private-shuffled", "ragged-interleaved", "cold-74-2048")


def counters_for(frozen):
    if frozen.get("suite") in ("gather4", "stage"):
        layout = "151-2000" if frozen["suite"] == "gather4" else "150-1968"
        return ("k-128", "k-129", "ragged-interleaved") + tuple(
            f"layout-{layout}-{reuse}-{order}"
            for reuse, order in product(("shared", "private"), gather_layout.ORDERINGS)
        )
    return tuple(case.replace("74-2048", {"initial": "74-2048", "refinement": "72-1984",
                                             "confirmation": "74-2016"}[frozen.get("suite", "initial")])
                 for case in COUNTER_CASES)


def source_hash(suite=None):
    modules = (dsa, dsa_execute, events)
    if suite in ("gather4", "stage"):
        modules += (gather_layout,)
    return digest({m.__name__: sha(m.__file__) for m in modules})


def hashed(a):
    return sha256(a.tobytes()).hexdigest()


def native_shapes(suite):
    for b, n in product((1, 2), SUITES[suite]):
        yield b, n, 94739 + b * 10000 + n


def require_b200():
    import torch
    import vllm

    device = torch.cuda.get_device_properties(0)
    if (vllm.__version__, device.name, device.multi_processor_count) != ("0.32.0", "NVIDIA B200", 148):
        raise ValueError("this campaign requires vLLM 0.32.0 and B200")
    return dict(device=device.name, uuid=str(device.uuid), vllm=vllm.__version__, torch=torch.__version__)


def capture_fixtures(directory, suite):
    from benchmarks.vllm.dsa_prefill_core import Core
    from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module

    require_b200()
    directory.mkdir(parents=True, exist_ok=True)
    with module.runtime() as cfg:
        runner = Runner(cfg)
        for b, n, seed in native_shapes(suite):
            path = directory / f"{b}-{n}.npz"
            if path.exists():
                continue
            p = Case(runner, b, n, seed)
            with p.context("eager"):
                core = Core(p)
                if core.route != "sparse_mqa":
                    raise ValueError("the fixture did not choose sparse FlashMLA")
                np.savez_compressed(path, ids=core.ids.cpu().numpy().reshape(b, n, 2048), table=p.table.cpu().numpy())


def controls(suite):
    cases, pairs = {}, []
    boundary_rows, cluster_k, locality_rows, locality_k, mix = {
        "initial": (74, 128, (40, 74, 148), (512, 1024, 2048), [128, 2048]*37 + [129]),
        "refinement": (73, 129, (41, 72, 149), (640, 1152, 1984), [255, 1921]*37 + [320, 640]),
        "confirmation": (72, 255, (43, 74, 150), (768, 1408, 2016), [383, 1889]*37 + [385, 896, 127]),
        "gather4": (75, 256, (73, 74, 75, 151), (1376, 2000), [511, 1761]*37 + [513, 1152, 128]),
        "stage": (74, 384, (73, 74, 75, 150), (1456, 1968), [639, 1665]*37 + [641, 1280, 256]),
    }[suite]

    def add(name, lengths, private=False, shuffled=False, cold=False, order=None):
        cases[name] = dict(lengths=list(lengths), private=private, shuffled=shuffled, cold=cold)
        if order is not None:
            cases[name]["order"] = order
        return name

    for k in (127, 128, 129, 2047, 2048):
        add(f"k-{k}", [k] * boundary_rows)
    for a, b in ((127, 128), (128, 129), (2047, 2048)):
        pairs.append(("k_tile", f"k-{a}", f"k-{b}"))
    for rows in (73, 74, 75):
        add(f"cluster-{rows}", [cluster_k] * rows)
    for a, b in ((73, 74), (74, 75)):
        pairs.append(("cluster", f"cluster-{a}", f"cluster-{b}"))
    for rows, k in product(locality_rows, locality_k):
        names = {}
        grouped = suite in ("gather4", "stage")
        orders = gather_layout.ORDERINGS if grouped else ("ordered", "shuffled")
        for private, order in product((False, True), orders):
            name = f"layout-{rows}-{k}-{'private' if private else 'shared'}-{order}"
            names[private, order] = add(name, [k] * rows, private, order == "shuffled",
                                        order=order if grouped else None)
        for order in orders:
            pairs.append(("reuse", names[False, order], names[True, order]))
        for private in (False, True):
            pairs.append(("order", names[private, "ordered"], names[private, "shuffled"]))
            if grouped:
                pairs.append(("order_grouped", names[private, "ordered"], names[private, "grouped"]))
                pairs.append(("order_within", names[private, "grouped"], names[private, "shuffled"]))
    add("ragged-interleaved", mix)
    add("ragged-sorted", sorted(mix))
    add("ragged-descending", sorted(mix, reverse=True))
    pairs.extend(("ragged", "ragged-interleaved", c) for c in ("ragged-sorted", "ragged-descending"))
    for k in locality_k[::2]:
        n = locality_rows[1]
        name = add(f"cold-{n}-{k}", [k]*n, cold=True)
        pairs.append(("cache", f"layout-{n}-{k}-shared-ordered", name))
    return cases, pairs


def control_ids(case):
    lengths = case["lengths"]
    order = case.get("order")
    slots = layout(len(lengths), max(lengths), case["private"], case["shuffled"] and order is None)
    if order is not None:
        slots = gather_layout.reorder(slots, order, np.random.default_rng(913))
    return tuple(row[:k] for row, k in zip(slots, lengths, strict=True))


def compact(result):
    return dict(total_us=result["latency_us"], attention_us=result["service_us"]["attention"],
                mapping_us=result["service_us"]["mapping"])


def freeze(fixtures, suite, candidate_path=None, baseline_path=None):
    hardware = load_resource()
    profile = dsa_execute.load_sparse_profile(hardware, baseline_path)
    candidate = dsa_execute.load_sparse_profile(hardware, candidate_path) if candidate_path is not None else None
    candidate_name = "stage_candidate" if suite == "stage" else "gather4_candidate"
    native = []
    for b, n, seed in native_shapes(suite):
        with np.load(fixtures / f"{b}-{n}.npz", allow_pickle=False) as f:
            ids, table = f["ids"], f["table"]
        spec = problem(b, n)
        for request, selected, pages in zip(spec["requests"], ids, table, strict=True):
            request.update(selected_ids=selected, page_table=pages)
        explicit = dsa_execute.predict_sparse(spec, None, Options(model="resource"), profile_path=baseline_path)
        models = {"explicit": compact(explicit)}
        if candidate is not None:
            models[candidate_name] = compact(dsa_execute.predict_sparse(
                spec, None, Options(model="resource"), profile_path=candidate_path))
        native.append(dict(shape=[b, n], seed=seed, ids_sha256=hashed(ids), page_table_sha256=hashed(table), predictions=models))
        print("frozen native", b, n, flush=True)
    hardware = dict(hardware, warp_locality=True)
    cases, pairs = controls(suite)
    for case in cases.values():
        rows = control_ids(case)
        detailed = dsa_execute.execute_sparse(rows, hardware, profile, warm=not case["cold"])
        case["predictions"] = {"explicit": detailed["attention_us"]}
        case["resources"] = detailed
        if candidate is not None:
            proposed = dsa_execute.execute_sparse(rows, hardware, candidate, warm=not case["cold"])
            case["predictions"][candidate_name] = proposed["attention_us"]
            case["candidate_resources"] = proposed
    doc = dict(suite=suite, native=native, controls=cases, pairs=pairs, model_sha256=source_hash(suite),
               hardware_id=hardware["id"], sparse_profile_id=profile["id"])
    if candidate is not None:
        doc["candidate_sparse_profile"] = candidate
        doc["candidate_model"] = candidate_name
    return dict(doc, id=digest(doc))


def check_lock(lock):
    frozen = verified(lock)
    if frozen["model_sha256"] != source_hash(frozen.get("suite")):
        raise ValueError("model sources changed since the freeze")
    hardware = load_resource()
    permitted = {frozen["sparse_profile_id"]}
    if "candidate_sparse_profile" in frozen:
        permitted.add(frozen["candidate_sparse_profile"]["id"])
    if frozen["hardware_id"] != hardware["id"] or dsa_execute.load_sparse_profile(hardware)["id"] not in permitted:
        raise ValueError("calibration changed since the freeze")
    return frozen


def native_measurement(lock, folder, fixtures):
    import torch
    from benchmarks.vllm.dsa_prefill_core import Core, sample
    from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module
    from harness.collect.dsa_prefill_core import evidence

    frozen = check_lock(lock)
    meta = require_b200()
    out = []
    with module.runtime() as cfg, TemporaryDirectory() as prof:
        runner = Runner(cfg)
        for f in frozen["native"]:
            b, n = f["shape"]
            path = folder / frozen["id"] / f"{b}-{n}.json"
            if path.exists():
                saved = verified(path)
                if saved["device_uuid"] != meta["uuid"]:
                    raise ValueError("checkpoint belongs to a different GPU")
                out.append(saved)
                continue
            p = Case(runner, b, n, f["seed"])
            with p.context("eager"):
                c = Core(p)
                ids = hashed(c.ids.cpu().numpy().reshape(b, n, 2048))
                table = hashed(p.table.cpu().numpy())
                if c.route != "sparse_mqa" or table != f["page_table_sha256"]:
                    raise ValueError((b, n, "native execution differs from frozen geometry"))
                replay = ids != f["ids_sha256"]
                if replay:
                    # This boundary consumes the original vLLM-produced IDs,
                    # including their order within each selected row.
                    with np.load(fixtures / f"{b}-{n}.npz", allow_pickle=False) as data:
                        captured = data["ids"]
                    if hashed(captured) != f["ids_sha256"]:
                        raise ValueError((b, n, "invalid captured selection"))
                    c.ids.copy_(torch.as_tensor(captured.reshape(c.ids.shape), device="cuda"))
                    ids = f["ids_sha256"]
                verification = c.verify()
                total = sample(c.run)
                stages = {name: sample(fn) for name, fn in c.stages().items()}
                kernels = evidence(c, Path(prof))
            row = dict(shape=f["shape"], ids_sha256=ids, page_table_sha256=table, device_uuid=meta["uuid"],
                       captured_ids_replayed=replay,
                       verification=verification, samples_us=total, stages_us=stages, kernels=kernels)
            row["id"] = digest(row)
            persist(path, row)
            out.append(row)
            print("native", b, n, round(median(total), 2), flush=True)
    doc = dict(meta, forecast_id=frozen["id"], rows=out)
    return dict(doc, id=digest(doc))


def control_runs(cases):
    import torch
    from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

    first = next(iter(cases.values()))
    lengths = first["lengths"]
    if any(c["lengths"] != lengths or c["private"] != first["private"] for c in cases.values()):
        raise ValueError("paired kernels must share tensor geometry and placement")
    n, k = len(lengths), max(lengths)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(772)
    q = torch.randn(n, 128, 576, generator=gen, **opts)
    payload = torch.randn(k, 576, generator=gen, **opts)
    cache = payload.repeat(n, 1) if first["private"] else payload
    counts = torch.as_tensor(lengths, dtype=torch.int32, device="cuda")
    cache = cache.view(-1, 1, 576)

    def worker(case):
        ids = np.full((n, 1, 2048), -1, dtype=np.int32)
        physical = control_ids(case)
        for row, selected in enumerate(physical):
            ids[row, 0, :len(selected)] = selected
        slot = torch.as_tensor(ids, device="cuda")

        def run():
            return flash_mla_sparse_fwd(q, cache, slot, 576**-0.5, topk_length=counts)[0]

        actual = run()
        for row in (0, n//2, n-1):
            latent = payload[torch.as_tensor(physical[row] % k, device="cuda")].float()
            reference = ((q[row, 0].float() @ latent.T) * 576**-0.5).softmax(-1) @ latent[:, :512]
            torch.testing.assert_close(actual[row, 0].float(), reference, rtol=0.05, atol=0.012)
        return run

    return {name: worker(case) for name, case in cases.items()}


def control_run(case):
    return control_runs({"one": case})["one"]


def control_measurement(lock, *, counters=False):
    import torch
    from benchmarks.vllm.dsa_prefill_core import sample

    frozen = verified(lock) if counters else check_lock(lock)
    meta = require_b200()
    eviction = torch.zeros(96 * 1024**2, device="cuda")
    out = {}
    counter_cases = counters_for(frozen)
    names = counter_cases if counters else frozen["controls"]
    for name in names:
        case = frozen["controls"][name]
        if not counters and "order" in case:
            if name in out:
                continue
            from microbench.dsa_gather_layout import paired_graph_samples

            prefix = name.rsplit("-", 1)[0]
            cases = {f"{prefix}-{o}": frozen["controls"][f"{prefix}-{o}"] for o in gather_layout.ORDERINGS}
            out.update(paired_graph_samples(control_runs(cases)))
            print("control triplet", prefix, [round(median(out[k]), 2) for k in cases], flush=True)
            continue
        run = control_run(case)
        if counters:
            if case["cold"]:
                eviction.sum()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            with torch.cuda.nvtx.range(name):
                run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print(name, meta["uuid"], flush=True)
        elif case["cold"]:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            times = []
            for _ in range(11):
                eviction.sum()
                start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graph.replay()
                stop.record()
                stop.synchronize()
                times.append(start.elapsed_time(stop) * 1000)
            out[name] = times
        else:
            out[name] = sample(run)
        if not counters:
            print("control", name, round(median(out[name]), 2), flush=True)
    doc = dict(meta, forecast_id=frozen["id"], samples_us=out)
    return dict(doc, id=digest(doc))


def cache_pair_measurement(lock):
    import torch

    frozen = check_lock(lock)
    meta = require_b200()
    eviction = torch.randn(96 * 1024**2, device="cuda")
    out = {}
    for kind, warm, cold in frozen["pairs"]:
        if kind != "cache":
            continue
        run = control_run(frozen["controls"][warm])
        # Capture the timing events inside one graph so host submission latency
        # cannot contaminate single-kernel duration. Alternate order by replay.
        def paired(order):
            graph = torch.cuda.CUDAGraph()
            stops = {}
            with torch.cuda.graph(graph):
                for label in order:
                    if label == cold:
                        eviction.sum()
                    else:
                        run()
                    start, stop = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
                    start.record()
                    run()
                    stop.record()
                    stops[label] = (start, stop)
            graph.replay()
            torch.cuda.synchronize()
            return graph, stops

        graphs = (paired((warm, cold)), paired((cold, warm)))
        out[warm], out[cold] = [], []
        for index in range(14):
            graph, events = graphs[index % 2]
            graph.replay()
            torch.cuda.synchronize()
            for label, (start, stop) in events.items():
                out[label].append(start.elapsed_time(stop)*1000)
    doc = dict(meta, forecast_id=frozen["id"], timing="paired device events inside CUDA graph", samples_us=out)
    return dict(doc, id=digest(doc))


def counter_report(lock, exported, collection_log):
    frozen = verified(lock)
    names = counters_for(frozen)
    seen = [line.split() for line in collection_log.read_text().splitlines() if line.split() and line.split()[0] in names]
    if tuple(line[0] for line in seen) != names or len({line[1] for line in seen}) != 1:
        raise ValueError("profiler run did not cover the frozen counter cases")
    with exported.open() as src:
        rows = [row for row in csv.DictReader(line for line in src if line.startswith('"')) if row["ID"]]
    result = {}
    for name, row in zip(names, rows, strict=True):
        case = frozen["controls"][name]
        model = case["resources"]
        kernel = row["Kernel Name"]
        blocks = int(row["Grid Size"].split(",")[0].strip(" (").replace(" ", ""))
        flops = int(row["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
        if "sparse_attn_fwd_kernel" not in kernel or blocks != len(case["lengths"])*2 or flops != model["tensor_flops"]:
            raise ValueError((name, "dispatch or tensor work mismatch"))
        result[name] = dict(
            grid_ctas=blocks, tensor_flops=flops,
            measured_l2_read_bytes=int(row["lts__t_sectors_op_read.sum"])*32,
            measured_dram_read_bytes=int(row["dram__bytes_read.sum"]),
            modeled_l2_payload_read_bytes=model["l2_requested_bytes"],
            modeled_hbm_latent_read_bytes=model["hbm_kv_read_bytes"],
        )
    doc = dict(forecast_id=frozen["id"], gpu_uuid=seen[0][1], profiler_csv_sha256=sha(exported), rows=result)
    return dict(doc, id=digest(doc))


def ape(estimates, samples):
    return [100*abs(e/median(s)-1) for e, s in zip(estimates, samples, strict=True)]


def percentiles(values):
    return dict(zip(("p50", "p90", "max"), map(float, np.percentile(values, (50, 90, 100))), strict=True))


def direction(a, b, predictions):
    centers = median(a), median(b)
    slack = max(0.03 * min(centers), 3 * max(median(abs(t-c) for t in s) for c, s in zip(centers, (a,b), strict=True)))
    actual = centers[1] - centers[0]

    def sign(delta):
        return int(delta > slack) - int(delta < -slack)

    return dict(measured_delta_us=actual, noise_us=slack, measured_direction=sign(actual),
                predicted_delta_us=predictions, predicted_direction={m: sign(p) for m, p in predictions.items()})


def score(lock, native, controlled, cache_pairs):
    frozen, native, controlled = map(verified, (lock, native, controlled))
    if any(r["forecast_id"] != frozen["id"] for r in (native, controlled)):
        raise ValueError("measurement/forecast mismatch")
    samples = []
    for f, a in zip(frozen["native"], native["rows"], strict=True):
        if any(f[k] != a[k] for k in ("shape", "ids_sha256", "page_table_sha256")):
            raise ValueError("native fixture/forecast mismatch")
        samples.append({"total_us": a["samples_us"], **{name + "_us": v for name, v in a["stages_us"].items()}})
    actual = controlled["samples_us"]
    cases = frozen["controls"]
    if actual.keys() != cases.keys():
        raise ValueError("missing controlled measurements")
    cache_pairs = verified(cache_pairs)
    if cache_pairs["forecast_id"] != frozen["id"]:
        raise ValueError("cache group belongs to a different freeze")
    pairs = []
    models = tuple(frozen["native"][0]["predictions"])
    if "explicit" not in models:
        raise ValueError("missing sparse resource forecast")
    for kind, a, b in frozen["pairs"]:
        observations = cache_pairs["samples_us"] if kind == "cache" else actual
        pairs.append(dict(kind=kind, before=a, after=b, **direction(
            observations[a], observations[b], {m: cases[b]["predictions"][m] - cases[a]["predictions"][m] for m in models})))
    decisive = [p for p in pairs if p["measured_direction"]]
    stats = {}
    for model in models:
        error = {}
        for stage in ("total_us", "mapping_us", "attention_us"):
            values = ape([r["predictions"][model][stage] for r in frozen["native"]], [s[stage] for s in samples])
            error[stage] = percentiles(values)
        combined = error["total_us"]
        correct = sum(p["predicted_direction"][model] == p["measured_direction"] for p in decisive)
        stats[model] = dict(native_ape_pct=error, native_latency_pass=combined["p50"] <= 15 and combined["p90"] <= 30,
                            controls_ape_pct=percentiles(ape([c["predictions"][model] for c in cases.values()],
                                                            [actual[k] for k in cases])),
                            direction_correct=correct, direction_decisive=len(decisive), direction_pass=bool(decisive) and correct/len(decisive) >= .85)
    doc = dict(forecast_id=frozen["id"], native_id=native["id"], controlled_id=controlled["id"], cache_pair_id=cache_pairs["id"],
               native_count=len(samples), controlled_count=len(cases), stats=stats, pairs=pairs)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    a = p.add_subparsers(dest="action", required=True)
    for name, fields in dict(fixtures=("work",), freeze=("work", "out"), native=("lock", "out", "work", "fixtures"),
                             controls=("lock", "out"), counters=("lock",), cache_pairs=("lock", "out"),
                             counter_report=("lock", "csv", "log", "out"),
                             score=("lock", "native", "controls", "cache_pairs", "out")).items():
        sub = a.add_parser(name)
        for field in fields:
            sub.add_argument(field, type=Path)
        if name in ("fixtures", "freeze"):
            sub.add_argument("--suite", choices=tuple(SUITES), default="confirmation")
        if name == "freeze":
            sub.add_argument("--candidate", type=Path)
            sub.add_argument("--baseline", type=Path)
    args = p.parse_args()
    if args.action == "fixtures":
        capture_fixtures(args.work, args.suite)
    elif args.action == "counters":
        control_measurement(args.lock, counters=True)
    elif args.action == "freeze":
        persist(args.out, freeze(args.work, args.suite, args.candidate, args.baseline))
    elif args.action == "native":
        persist(args.out, native_measurement(args.lock, args.work, args.fixtures))
    elif args.action == "controls":
        persist(args.out, control_measurement(args.lock))
    elif args.action == "cache_pairs":
        persist(args.out, cache_pair_measurement(args.lock))
    elif args.action == "counter_report":
        persist(args.out, counter_report(args.lock, args.csv, args.log))
    else:
        persist(args.out, score(args.lock, args.native, args.controls, args.cache_pairs))
