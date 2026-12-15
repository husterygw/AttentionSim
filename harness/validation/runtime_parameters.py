"""Trace the separate runtime module protocols with the same perturbation as predict()."""

from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.projections import worker_profile
from attention_sim.paths.mla import module
from attention_sim.runtime import predict
from harness.validation.audit_parameters import Inputs, measure

FIELDS = {
    "dsa_transfers": "strided_bytes_us overlap_fraction",
    "dsa_scan": "rates",
    "dsa_prefill_stages": "mapping attention",
    "dsa_uniform": "decode",
    "profile": "hbm l2_bw tensor kv_service",
    "mla_worker_module": "projection glue decode",
    "mla_worker_decode": "core reduction output",
    "mla_projected": "projection_us",
    "mla_prefill_split": "prepare_us forward combine",
    "mla_prefill": "launch_us worker_us short_us combine_us",
    "mla_nonsplit": "coefficients",
    "mla_chunk": "coefficients copy_launch_us gemm_grid",
    "mla_chunk_precision": "coefficients",
    "mla_ragged": "coefficients stage_us",
    "mla_worker": "launch_us worker page_bytes_per_us partial_us private_page_increment",
    "mla_fp8_worker": "launch_us worker page_bytes_per_us partial_us private_page_increment preparation_us",
    "mla_module_local": "services",
    "mla_deepgemm": "coefficients",
    "dsa_indexer_resource": "scan selection",
    "dsa_portable": "parameters",
    "dsa_decode_services": "mapping gather FLASHINFER_MLA_SPARSE FLASHMLA_SPARSE",
    "dsa_index_stages": "services dispatch_us",
    "dsa_indexer": "scan_page_us topk_us",
    "dsa_sparse_core": "map_us gather_us attention_us",
    "dsa_sparse_capacity": "map_us gather_us attention_us",
    "dsa_masked": "workers",
    "dsa_prefill_indexer": "operators linked_us",
    "dsa_prefill_module": "operators overlap_fraction",
    "dsa_module": "operators",
    "dsa_prefill_resource": "rates",
    "dsa_pipeline": "timing soft_scores_per_us map_one_us map_rows_per_us",
    "dsa_cluster_pipeline": "timing soft_scores_per_us map_one_us map_rows_per_us single_wave_fill_us",
}


def audit(spec):
    baseline = predict(spec)
    inputs = Inputs()
    model = inputs.copy("gemm_projection", worker_profile())
    tables = {}

    def tracked(name, path=None, **kw):
        key = Path(name).stem
        if key not in tables:
            tables[key] = inputs.copy(key, read_profile(name, path, **kw), fields=FIELDS[key])
        return tables[key]

    def run():
        module._attention.cache_clear()
        return predict(spec)

    with ExitStack() as stack:
        if spec.get("family") == "dsa":
            from attention_sim.hardware import resource

            hw = inputs.copy("hardware", resource.load_resource(), fields="memory.hbm memory.l2")
            stack.enter_context(patch.object(resource, "load_resource", return_value=hw))
        for fn in (module._attention, module._profile):
            fn.cache_clear()
            stack.callback(fn.cache_clear)
        for k, mod in list(sys.modules.items()):
            if k.startswith("attention_sim."):
                if getattr(mod, "read_profile", None) is read_profile:
                    stack.enter_context(patch.object(mod, "read_profile", tracked))
                for attr in ("worker_profile", "gemm_profile"):
                    if getattr(mod, attr, None) is worker_profile:
                        stack.enter_context(patch.object(mod, attr, lambda *args: model))
        result = measure(inputs, run, baseline["latency_us"])
        if spec.get("boundary") == "module" and not result["by_source"].get("gemm_projection"):
            raise ValueError("untracked projection")
        return {k: v for k, v in result.items() if k != "read_fields"}


def ranges():
    from harness.validation.projection_release import FullPanel, mla, dsa, additional_dsa
    from statistics import median

    rows = FullPanel()
    mla(rows)
    dsa(rows)
    additional_dsa(rows)
    out = {}
    for key, group in sorted(rows.items()):

        def stats(field):
            values = [x[field] for x in group]
            return [min(values), median(values), max(values)]

        peak = max(group, key=lambda v: v["service"])
        out[key] = dict(
            n=len(group),
            service=stats("service"),
            critical=stats("critical"),
            read=stats("read"),
            distinct_fields=len({name for row in group for name in row["service_fields"]}),
            maximum_case=peak["shape"],
            sources=peak["by_source"],
        )
    return out


if __name__ == "__main__":
    import argparse
    import json
    from harness.validation.m7 import REPORTS

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    out = REPORTS / "audit/runtime_parameters.json"
    args = cli.parse_args()
    text = json.dumps(ranges(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if out.read_text() != text:
            raise ValueError("runtime parameter drift")
    else:
        out.write_text(text)
    print(out)
