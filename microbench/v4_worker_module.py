"""Collect worker layout and standalone native V4.0 decode timing evidence."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha

EXTENSION = "benchmarks.vllm.v4_worker_module.ModuleWorker"
RATIOS = {"swa": 0, "csa": 4, "hca": 128}
PROBE_BATCHES = (1, 4, 16, 40, 80, 128)


def shape(variant, past, *, mixed=True):
    return dict(kind="v4", ratio=RATIOS[variant], phase="decode", q=1, b=len(past), p=max(past),
                past=list(past), variant=variant, mixed=mixed)


def prompts(past):
    return [dict(prompt_token_ids=[2 + (i * 37 + j) % 1000 for j in range(p)]) for i, p in enumerate(past)]


def observe_trace(llm, path, past, label):
    llm.start_profile(profile_prefix=label)
    try:
        batch(llm, prompts(past), 2)
    finally:
        llm.stop_profile()
    trace, = path.glob(f"{label}*.pt.trace.json.gz")
    _, _, parts = gpu_events(trace)
    gpu, graphs = parts[-1]
    origin = gpu[0]["ts"]
    return dict(graphs=graphs, sha256=sha(trace), launches=[
        dict(kernel=x["name"].split("<", 1)[0], launch=launch_geometry(x), stream=x["args"].get("stream"),
             start_us=x["ts"] - origin, us=x["dur"]) for x in gpu if x.get("cat") == "kernel"
    ])


def audit(path):
    output = []
    for mixed in (False, True):
        folder = path / ("mixed" if mixed else "hca")
        folder.mkdir(parents=True, exist_ok=True)
        rows = [shape("hca", [p] * b, mixed=mixed) for b,p in ((1,126), (1,127), (4,254), (4,255))]
        with ExitStack() as stack:
            try:
                llm = stack.enter_context(engine(rows[0], rows, folder, True, worker_extension_cls=EXTENSION))
            except RuntimeError as exc:
                if mixed or "Engine core initialization failed" not in str(exc):
                    raise
                output.append(dict(mixed=mixed, startup_error=str(exc)))
                continue
            setup, = llm.collective_rpc("attention_sim_module_setup", args=(True,))
            for i, row in enumerate(rows):
                trace = observe_trace(llm, folder, row["past"], f"v4-hca-audit-{i}")
                result, = llm.collective_rpc("attention_sim_hca_slot")
                output.append(dict(mixed=mixed, setup=setup, **result, trace=trace))
                print(mixed, row["p"], result["changed_bytes"], result["native_changed_bytes"], flush=True)
    return evidence(output, "v4_hca_publication_worker_audit")


def evidence(rows, protocol, **meta):
    import vllm
    import torch
    body = dict(protocol=protocol, rows=rows, vllm=vllm.__version__, torch=torch.__version__,
                device=torch.cuda.get_device_name(0), sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
                **meta)
    return dict(body, id=digest(body))


def collect(rows, path, *, probes=False, pilot=False, forecast_id=None):
    path.mkdir(parents=True, exist_ok=True)
    output = []
    # Keep the full graph bucket policy fixed across primitive and holdout runs.
    reserved = shape("csa", [2] * 128)
    with engine(rows[0], [reserved, *rows], path, True, worker_extension_cls=EXTENSION,
                kv_cache_bytes=16 << 30) as llm:
        setup, = llm.collective_rpc("attention_sim_module_setup")
        for i, row in enumerate(rows):
            past, variant = row["past"], row["variant"]
            if i and rows[i-1]["past"] == past:
                trace = output[-1].get("worker_trace")
            else:
                batch(llm, prompts(past), 2)
                trace = observe_trace(llm, path, past, f"v4-module-{i}") if pilot or row.get("worker_trace") else None
            result, = llm.collective_rpc("attention_sim_native_module", args=(variant,),
                                         kwargs=dict(probe=probes, trace=bool(trace)))
            if sorted(past) != sorted(result["past"]):
                raise ValueError(f"worker changed the decode batch: {past} {result['past']}")
            output.append(dict(case=row.get("id"), variant=variant, **result, worker_trace=trace))
            print(variant, i, len(past), max(past), result["graph_batch"], result.get("samples_us", "probe"), flush=True)
    return evidence(output, "v4_worker_decode_module_probe" if probes else "v4_worker_decode_module_holdout",
                    setup=setup, forecast_id=forecast_id)


def prepared_stages(path):
    path.mkdir(parents=True, exist_ok=True)
    rows = [shape(v, [p] * b) for b in (1, 4, 8, 16, 24, 32, 40, 64, 72, 96, 128)
            for v, p in (("swa", 150), ("csa", 150), ("csa", 151))]
    output = []
    with engine(rows[0], rows, path, True, worker_extension_cls=EXTENSION, kv_cache_bytes=16 << 30) as llm:
        setup, = llm.collective_rpc("attention_sim_module_setup")
        for i, row in enumerate(rows):
            if not i or rows[i-1]["past"] != row["past"]:
                batch(llm, prompts(row["past"]), 2)
            result, = llm.collective_rpc("attention_sim_module_stage_probe", args=(row["variant"],))
            if sorted(row["past"]) != sorted(result["past"]) or result["mode"] != "FULL":
                raise ValueError("wrong stage probe batch or graph mode")
            output.append(dict(variant=row["variant"], **result))
            print(row["variant"], row["b"], row["p"], result["stages_us"], flush=True)
    return evidence(output, "v4_worker_decode_module_stage_probe", setup=setup)


def additional_panel():
    return [
        dict(shape(v, [p] * b), id=f"{v}-{b}-{p}")
        for b in (1, 3, 7, 13, 21, 34, 51, 64, 72, 91, 111, 128)
        for p in (137, 255)
        for v in ("swa", "csa")
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("audit", "pilot", "probe", "stage-probe", "holdout", "additional"))
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    if a.command == "audit":
        data = audit(a.work)
    elif a.command == "additional":
        data = collect(additional_panel(), a.work)
    elif a.command == "pilot":
        data = collect([shape(v, [n]*b) for b, n in ((1,127), (4,4095), (33,2047), (65,1023))
                        for v in ("swa", "csa")], a.work, probes=True, pilot=True)
    elif a.command == "probe":
        data = collect([shape("csa", [n]*b) for b in PROBE_BATCHES for n in (101, 103)],
                       a.work, probes=True)
    elif a.command == "stage-probe":
        data = prepared_stages(a.work)
    else:
        from harness.validation.mla_eval import verified
        frozen = verified(a.frozen)
        data = collect(frozen["cases"], a.work, forecast_id=frozen["id"])
    persist(a.out, data)
