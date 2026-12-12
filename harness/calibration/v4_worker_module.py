"""Fit worker-only epilogues and fan-out interference using subgraph probes."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import worker_module as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.native import persist
from harness.validation.mla_eval import verified


def classify(kernel):
    if "sm100_fp8_fp4_gemm_1d1d_impl" in kernel:
        return "deepgemm"
    if "per_token_group_quant_8bit_packed" in kernel:
        return "packed_quant"
    if "nvjet_" in kernel or "splitKreduce_kernel" in kernel or kernel.endswith("cutlass::Kernel2"):
        return "cublas"
    return None


def inspect_leaves(row):
    wanted = {name for name in (*model.LINEAR, *model.LOCAL)}
    if row["variant"] == "swa":
        wanted -= {"main_gate", "index_gate", "index_weight", "index_query", "index_rope"}
    if set(row["leaves"]) != wanted:
        raise ValueError("missing V4.0 module primitives")
    for name, nodes in row["leaves"].items():
        calls = [classify(x["kernel"]) for x in nodes]
        if name == "grouped_projection" and calls != ["deepgemm"]:
            raise ValueError("expected a single grouped DeepGEMM projection")
        if name in model.LINEAR:
            dtype = model.LINEAR[name][0]
            if dtype == "fp8_block" and calls != ["packed_quant", "deepgemm"]:
                raise ValueError(f"expected one fused packed quantizer and DeepGEMM for {name}")
            if dtype == "bf16" and (not calls or any(x != "cublas" for x in calls)):
                raise ValueError(f"expected cuBLAS for {name}: {nodes}")


def linear_factor(rows, names):
    return median(sum(e["us"] for e in row["leaves"][name]) / model.linear_core(name, row["graph_batch"])
                  for row in rows for name in names)


def stage_context(rows, hw, p, models):
    refill, inputs, input_y, zero, publication, scan, handoff = [], [], [], [], [], [], []
    prepare_pairs = {}
    for r in rows:
        variant, m, measured = r["variant"], r["graph_batch"], r["stages_us"]
        past = tuple(r["past"])
        work = model.isolated(m, p, variant)
        output = sum(work[k] for k in ("inverse_rope", "grouped_projection", "output_projection"))
        refill.append((measured["output"] - output) / model.read_weights_us("output", variant, hw))
        if variant == "swa":
            query = work["query_projection"] + work["window_update"]
            refill.append((measured["prepare"] - query) / model.read_weights_us("prepare", variant, hw))
            handoff.append(measured["input"] - work["input_qkv"])
        else:
            _, front, branches = model.parallel_parts(past, m, hw, p, models)
            inputs.append(model.input_overlap_features(front, m))
            input_y.append(measured["input"] - max(front))
            active = bool(past[0] % 4 == 3)
            prepare_pairs.setdefault(m, {})[active] = (past, measured["prepare"], branches)
            case = model.v4_decode.Decode("swa", past)
            indexer = model.v4_csa_indexer.estimate(case, hw, models["scan"], models["indexer"])
            scan.append(measured["scan"] - indexer["latency_us"])
    fraction = max(0., min(1., median(refill)))
    refill_us = fraction * model.read_weights_us("prepare", "csa", hw)
    for pair in prepare_pairs.values():
        _, base, branches = pair[False]
        zero.append((base - max(branches) - refill_us) / model.parallel_work(branches))
    rho = max(0., min(1., median(zero)))
    for m, pair in prepare_pairs.items():
        _, base, branches = pair[False]
        past, active, committed = pair[True]
        solo = max(committed) - max(branches) + rho * (model.parallel_work(committed) - model.parallel_work(branches))
        publication.append((active - base - solo) / model.publication_us(past, m, hw, models))
    return dict(projection_refill_fraction=fraction, prepare_contention=rho,
                publication_contention=max(0., median(publication)),
                input_contention=nonnegative_fit(np.asarray(inputs), np.asarray(input_y)),
                indexer_handoff_us=max(0., median(scan)), single_input_handoff_us=max(0., median(handoff)))


def build(probe, stage_probe, audit):
    hw = load_resource()
    models = model.resources(hw)
    if probe["device"] != "NVIDIA B200" or probe["vllm"] != "0.32.0":
        raise ValueError("wrong native worker for B200 module")
    observations = [r for r in audit["rows"] if r["mixed"] and (r["past"][0] + 1) % 128 == 0]
    if len(observations) != 2 or any(any(r["changed_bytes"]) or not all(r["native_changed_bytes"])
                                     or r["replay"]["mode"] != "FULL" for r in observations):
        raise ValueError("re-audit the HCA module dispatch before building this profile")
    rows = probe["rows"]
    stages = stage_probe["rows"]
    if (stage_probe["protocol"] != "v4_worker_decode_module_stage_probe"
            or stage_probe["setup"] != probe["setup"] or stage_probe["vllm"] != probe["vllm"]):
        raise ValueError("projection and pipeline timings use different worker recipes")
    measured = {name: ([], []) for name in (*model.LOCAL, "fp8_quant")}
    for r in rows:
        inspect_leaves(r)
        m = r["graph_batch"]
        for name, nodes in r["leaves"].items():
            if name in model.LOCAL:
                x, y = measured[name]
                x.append(model.features(name, m))
                y.append(sum(e["us"] for e in nodes))
            elif model.LINEAR[name][0] == "fp8_block":
                x, y = measured["fp8_quant"]
                x.append(model.features("fp8_quant", m, model.LINEAR[name][-1]))
                y.append(nodes[0]["us"])
    local = {name: nonnegative_fit(np.asarray(x), np.asarray(y)) for name, (x, y) in measured.items()}
    local["rmsnorm"] = [median(r["stages_us"]["normal"] for r in stages)]
    p = dict(kind="b200_v4_worker_module", base_id=hw["id"], dependencies=model.dependency_ids(models),
             capture_sizes=probe["setup"]["capture_sizes"], local=local,
             cublas_protocol=dict(fp32_output=linear_factor(rows, ("main_gate", "index_gate")),
                                  bf16_output=linear_factor(rows, ("index_weight",))),
             verified_variants=[], probe_id=probe["id"], stage_probe_id=stage_probe["id"], hca_audit_id=audit["id"])
    p.update(stage_context(stages, hw, p, models))
    return dict(p, id=digest(p))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("stage_probe", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, build(verified(args.probe), verified(args.stage_probe), verified(args.audit)))
