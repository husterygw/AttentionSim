"""Matched V4.0 SWA/HCA FlashMLA stage and cache probes on B200."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.decode import WORKER_STRIDES
from benchmarks.vllm.v4_decode import Case
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200


UNIFORM = {
    "swa": {1: (0, 49, 64, 125, 192), 4: (27, 91, 392), 16: (31, 108, 771),
            48: (51, 193), 96: (83, 517), 128: (61, 1221)},
    "hca": {1: (125, 128, 671, 8322, 16051, 32755, 64227, 66307, 140117, 280301, 526591, 1048439),
            4: (129, 8527, 33511, 64479, 70303, 167333, 385771),
            16: (321, 16657, 35043, 60113, 70107, 159929, 262015),
            48: (535, 16421, 45007, 70069, 128107), 96: (509, 8377, 34191, 68513),
            128: (132, 8011, 67707)},
}
COUNTERS = (("swa", 1, 49), ("swa", 16, 771), ("swa", 96, 517), ("hca", 1, 125), ("hca", 1, 8322),
            ("hca", 4, 33511), ("hca", 48, 45007), ("hca", 1, 66307), ("hca", 1, 280301),
            ("hca", 1, 1048439), ("hca", 16, 70107), ("hca", 16, 262015), ("hca", 96, 68513))
COLD = {("swa", 1, 49), ("swa", 16, 771), ("swa", 96, 517), ("hca", 1, 8322), ("hca", 4, 33511),
        ("hca", 48, 45007), ("hca", 1, 280301), ("hca", 16, 70107), ("hca", 16, 262015)}


def kernel_stage(name):
    if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in name and "head64" in name:
        return "main"
    if "flash_fwd_mla_combine_kernel" in name:
        return "combine"
    return None


def fixture(variant, past, seed, probe_width=None):
    raw = [min(n + 1, 128) for n in past]
    comp = [(n + 1) // 128 for n in past] if variant == "hca" else None
    return Case(raw, comp, [(n + 1 - r) % 64 for n, r in zip(past, raw, strict=True)], past=past, seed=seed,
                page_strides=WORKER_STRIDES[variant], probe_width=probe_width)


def split_counts(case):
    counts = case.sched.num_splits
    return counts.diff().tolist() if counts is not None else [1] * len(case.q)


def timed(case, eviction=None):
    stages = kernel_timings(case.run, None if eviction is None else eviction.sum, launch_details=True, timeline=True)
    measured = {kernel_stage(s["kernel"]): s for s in stages if kernel_stage(s["kernel"])}
    if "main" not in measured:
        raise ValueError("missing native head64 FlashMLA decode launch")
    return measured


def edges(meta, out):
    from vllm.models.deepseek_v4.sparse_mla import DeepseekV4SparseMLAMetadataBuilder

    rows = []
    for past in (65662, 65663):
        case = fixture("hca", [past], 57001)
        length = case.meta.c128a_decode_topk_lens
        # A worker limited to 66,560 tokens aligns its compressed buffer to 640.
        allocation = torch.empty((1, 640), device="cuda", dtype=torch.int32)
        builder = SimpleNamespace(reorder_batch_threshold=1, compress_ratio=128, c128a_max_compressed=640,
                                  kv_cache_spec=case.meta, c128a_global_decode_buffer=allocation,
                                  c128a_prefill_buffer=torch.empty_like(allocation),
                                  c128a_decode_lens_buffer=torch.empty_like(length))
        common = SimpleNamespace(max_query_len=1, num_reqs=1, num_actual_tokens=1,
                                 query_start_loc_cpu=torch.tensor([0, 1]), max_seq_len=past + 1,
                                 positions=torch.tensor([past], device="cuda"), slot_mapping=torch.zeros(1, device="cuda", dtype=torch.int64),
                                 block_table_tensor=case.compressed_table)
        fields = DeepseekV4SparseMLAMetadataBuilder._build_c128a_metadata(builder, common, torch.zeros_like(length))
        indices, certified_lens = fields["c128a_global_decode_topk_indices"], fields["c128a_decode_topk_lens"]
        torch.testing.assert_close(certified_lens, length)
        torch.testing.assert_close(indices, case.meta.c128a_global_decode_topk_indices[..., :indices.shape[-1]])
        vars(case.meta).update(fields)
        numeric = case.verify()
        stages = timed(case)
        rows.append(dict(past=past, width=indices.shape[-1], index_stride=indices.stride(0), entries=length.item(),
                         splits=split_counts(case), max_abs=numeric, stages={
                             k: dict(kernel=v["kernel"].split("<", 1)[0], launch=v["launch"]) for k, v in stages.items()}))
    doc = dict(meta, protocol="native_metadata_and_prepared_core", rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def collect(meta, out):
    rows = []
    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    for kind, groups in UNIFORM.items():
        for b, lengths in groups.items():
            for n in lengths:
                case = fixture(kind, [n] * b, 64891 + b + n)
                stages = {"hot": timed(case)}
                if (kind, b, n) in COLD:
                    stages["cold"] = timed(case, eviction)
                rows.append(dict(variant=kind, past=[n] * b, splits=split_counts(case), states=stages))
                print(kind, b, n, {k: round(v["us"], 3) for k, v in stages["hot"].items()}, flush=True)
    doc = dict(meta, protocol="native_head64_primitives", collector=sha(__file__), rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def counters(meta):
    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    for kind, b, n in COUNTERS:
        case = fixture(kind, [n] * b, 64891 + b + n)
        for cache in (("hot", "cold") if (kind, b, n) in COLD else ("hot",)):
            for _ in range(4):
                case.run()
            if cache == "cold":
                eviction.sum()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            case.run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print(f"counter {kind} {b} {n} {cache} {meta['uuid']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--counters", action="store_true")
    mode.add_argument("--edges", action="store_true")
    a = p.parse_args()
    if not a.counters and a.out is None:
        p.error("provide a timing output")
    metadata = require_b200()
    with torch.inference_mode():
        if a.counters:
            counters(metadata)
        elif a.edges:
            edges(metadata, a.out)
        else:
            collect(metadata, a.out)
