"""Rebuild the released B200 profiles or replay published holdouts without a GPU."""

import argparse
import json
from pathlib import Path

from attention_sim.hardware.loader import read_profile
from harness import profile_builder
from harness.calibration import (
    mla_profile,
    mla_prefill as prefill_profile,
    mla_nonsplit as nonsplit_profile,
    mla_prefill_split as split_profile,
    mla_workers,
    mla_ragged,
    decode_io_probe,
    grouped_cluster_profile,
    page_pipeline_probe,
    paired_split_probe,
    vllm_profile,
    vllm_wave_profile,
)
from harness.native import persist
from harness.validation import (
    fp8_validation,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/b200"
SUITES = ROOT / "configs/suites"
REPORT_ROOT = ROOT / "reports"
REPORTS = REPORT_ROOT / "b200"
MIGRATION = REPORT_ROOT / "migration"


def worker_attention_result():
    from harness.validation.worker_attention import build_and_score

    return build_and_score(
        SUITES / "worker_attention.json",
        RAW / "worker_attention/primitive.json.gz",
        RAW / "worker_attention/holdout.json.gz",
    )


def rebuild(out):
    from harness.validation.worker_attention_followup import released as worker_native

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base, launch, waves, merge = (
        out / f
        for f in ("profile.json", "vllm.json", "vllm_waves.json", "grouped_merge.json")
    )
    profile_builder.build(RAW, SUITES / "b200.json", base)
    vllm_profile.build(RAW, launch, base_profile=base)
    persist(waves, vllm_wave_profile.from_training(RAW, launch_profile=launch))
    fp8_validation.build(RAW, out / "fp8_kv.json", waves_path=waves)
    grouped_cluster_profile.build(RAW / "grouped_merge.csv.gz", merge, waves_path=waves)
    decode_io_probe.build(
        RAW / "decode_io.csv.gz", out / "decode_io.json", waves_path=waves
    )
    paired_split_probe.build(
        RAW / "paired_pages.csv.gz", out / "paired_split.json", merge_path=merge
    )
    page_pipeline_probe.build(
        RAW / "page_pipeline/ring.csv.gz",
        RAW / "page_pipeline/issue.json",
        out / "page_pipeline.json",
        waves_path=waves,
    )
    mla_profile.build(RAW / "mla/primitives.json", out / "mla.json", base)
    mla_workers.build(
        RAW / "mla/workers.json",
        RAW / "mla/worker_io.json",
        out / "mla.json",
        out / "mla_worker.json",
        base,
    )
    mla_workers.build(
        RAW / "mla/fp8_workers.json",
        RAW / "mla/fp8_io.json",
        out / "mla.json",
        out / "mla_fp8_worker.json",
        base,
        prepare=RAW / "mla/fp8_prepare.json",
    )
    prefill_profile.build(
        RAW / "mla/prefill_primitives.json",
        out / "mla_prefill.json",
        base,
        out / "mla.json",
    )
    split_profile.build(
        RAW / "mla/prefill_split_primitives.json",
        out / "mla_prefill_split.json",
        out / "mla_prefill.json",
        base,
    )
    nonsplit_profile.build(
        RAW / "mla/nonsplit_primitives.json", out / "mla_nonsplit.json", base
    )
    mla_ragged.build(RAW / "mla/ragged_primitives.json", out / "mla_ragged.json", base)
    from harness.calibration.mla_chunk import build as build_chunk

    chunk, _ = build_chunk(
        RAW / "mla/chunk_primitives.json", RAW / "mla/chunk_gemm.json"
    )
    persist(out / "mla_chunk.json", chunk)
    from harness.calibration.mla_chunk_precision import build as build_chunk_precision

    precision, _ = build_chunk_precision(RAW / "mla/chunk_precision_primitives.json")
    persist(out / "mla_chunk_precision.json", precision)
    from harness.calibration.mla_projected import build as build_projected

    projections, _ = build_projected(RAW / "mla/projected_primitives.json")
    persist(out / "mla_projected.json", projections)
    from harness.calibration.mla_gated import build as build_gated

    persist(out / "mla_gated.json", build_gated(RAW / "mla/gated_primitives.json"))
    from harness.calibration import (
        dsa_decode,
        dsa_indexer,
        dsa_prefill_core,
        dsa_prefill_indexer,
        dsa_transfers,
    )

    persist(out / "dsa_decode_services.json", dsa_decode.build())
    persist(out / "dsa_scan.json", dsa_indexer.compact(RAW / "dsa/primitives.json"))
    persist(out / "dsa_uniform.json", dsa_transfers.uniform())
    persist(out / "dsa_transfers.json", dsa_transfers.build())
    persist(
        out / "dsa_prefill_stages.json",
        dsa_prefill_core.compact(RAW / "dsa/prefill_core_primitives.json"),
    )
    persist(
        out / "dsa_index_stages.json",
        dsa_prefill_indexer.compact(RAW / "dsa/prefill_index_primitives.json"),
    )
    persist(
        out / "dsa_masked.json",
        dsa_prefill_core.masked(RAW / "dsa/prefill_core_primitives.json"),
    )
    from harness.calibration.dsa_prefill_resource import build as build_prefill_resource

    persist(
        out / "dsa_prefill_resource.json",
        build_prefill_resource(RAW, base, out / "mla.json"),
    )
    from harness.calibration.dsa_pipeline import build_cluster

    persist(
        out / "dsa_cluster_pipeline.json",
        build_cluster(
            RAW / "dsa/pipeline_primitives.json", out / "dsa_prefill_resource.json"
        ),
    )
    from harness.calibration.dsa_portable import build as build_portable

    persist(out / "dsa_portable.json", build_portable())
    from harness.calibration.dsa_prefill_module import build as build_prefill_module

    persist(
        out / "dsa_prefill_module.json",
        build_prefill_module(RAW / "dsa/prefill_module_primitives.json"),
    )
    from harness.validation.v4_decode import profile as build_v4_decode

    persist(out / "v4_decode.json", build_v4_decode(RAW / "v4/decode_primitives.json"))
    from harness.validation import (
        compressor_timing,
        cp_merge,
        delta,
        v4_compressor,
        v4_prefill,
    )

    persist(
        out / "v4_compressor.json",
        v4_compressor.build(RAW / "v4/compressor_probes.json"),
    )
    persist(out / "compressor_timing.json", compressor_timing.build())
    from harness.validation import v4_core_timing

    persist(out / "csa_map.json", v4_core_timing.build())
    persist(out / "cp_merge.json", cp_merge.build())
    persist(out / "v4_prefill.json", v4_prefill.build())
    for family in ("kda", "gdn"):
        persist(out / (family + "_delta.json"), delta.build(family))
    from harness.validation import (
        cp_attention,
        dcp,
        dcp_exchange,
        delta_prompt,
        gdn_packed,
        kda_fused,
        v4_module,
        v4_weights,
    )
    from harness.validation import (
        v4_residual,
        v41_swa,
        v41_candidates,
        delta_cache,
        dsa_reuse,
        v4_indexer,
    )

    for name, builder in (
        ("v4_indexer", v4_indexer.build),
        ("dsa_reuse", dsa_reuse.build),
        ("v41_candidates", v41_candidates.build),
        ("delta_cache", delta_cache.build),
        ("v4_module_residual", v4_residual.build),
        ("v41_swa", v41_swa.build),
        ("cp_attention", cp_attention.build),
        ("dcp", dcp.build),
        ("dcp_exchange", dcp_exchange.build),
        ("gdn_packed", gdn_packed.build),
        ("kda_fused", kda_fused.build),
        ("v4_module", v4_module.build),
        ("v4_weights", v4_weights.build),
    ):
        persist(out / f"{name}.json", builder())
    for family in ("kda", "gdn"):
        persist(out / f"{family}_prompt.json", delta_prompt.build(family))
    from harness.calibration import mla_module, mla_worker_decode, mla_worker_module
    from harness.validation import (
        mla_compact,
        mla_projection,
        mla_deepgemm,
        mla_gated_fork,
    )

    for name, profile in (
        (
            "mla_worker_decode",
            mla_worker_decode.build(RAW / "mla/worker_decode_primitives.json"),
        ),
        (
            "mla_worker_module",
            mla_worker_module.build(RAW / "mla/worker_module_primitives.json"),
        ),
        (
            "mla_module_local",
            mla_module.build(RAW / "mla/local_module_primitives.json", local=True),
        ),
        ("mla_module", mla_module.build(RAW / "mla/module_primitives.json")),
        ("mla_compact", mla_compact.build()),
        ("mla_resident", mla_projection.build(RAW / "mla/projection_primitives.json")),
        ("mla_deepgemm", mla_deepgemm.build()),
        ("mla_gated_fork", mla_gated_fork.build()),
    ):
        persist(out / f"{name}.json", profile)
    persist(out / "worker_attention.json", worker_attention_result()[0])
    persist(out / "worker_attention_services.json", worker_native()[0])
    from harness.resource_profile import build as build_resource

    raw = RAW / "resource"
    persist(
        out / "resource_profile.json",
        build_resource(
            raw / "probes.json",
            raw / "inventory.json",
            raw / "kv_bandwidth.csv",
            raw / "kv_ready.csv",
        ),
    )
    from harness.calibration.v41_resources import build as build_layer

    persist(out / "v41_resources.json", build_layer())
    # These profiles have independent release procedures. Do not silently
    # substitute a release file when an expected rebuild is missing.
    frozen = {
        "dense_prefill",
        "mla_projection",
        "v4_projection",
        "paged_pipeline",
        "chunk_resource",
        "delta_module_resource",
        "dense_steady",
        "dsa_indexer_resource",
        "dsa_prefill_indexer_resource",
        "dsa_resource",
        "recurrent_cache",
        "recurrent_resource",
        "recurrent_warp",
        "speculative_resource",
        "v41_compressor_resource",
        "v41_decode_resource",
        "v41_indexer_resource",
        "v41_replay_resource",
        "v4_compressor_resource",
        "v4_csa_indexer_resource",
        "v4_csa_resource",
        "v4_decode_resource",
        "v4_worker_module",
        "worker_mla_decode",
        "worker_mla_expanded",
        "worker_paged_decode",
        "worker_paged_decode_fp8",
    }
    releases = ROOT / "data/profiles/b200"
    for name in sorted(frozen):
        release = releases / f"{name}.json"
        profile = read_profile(release.name, release)
        with (out / release.name).open("xb") as dest:
            dest.write(release.read_bytes())
        print("frozen", release.name, profile["id"])
    for release in sorted(releases.glob("*.json")):
        if release.stem in frozen:
            continue
        if release.read_bytes() != (out / release.name).read_bytes():
            raise ValueError(f"rebuilt profile differs from release: {release.name}")
        print("rebuilt", release.name, json.loads(release.read_text())["id"])


def scores(out):
    """Recompute published measurements with the installed prediction code."""
    from harness.validation import (
        closure,
        compact_services,
        dsa_release,
        m7,
        projection_release,
        runtime_parameters,
        resource_audit,
        simplification,
        v41_resources,
    )
    from attention_sim.hardware.resource import load_resource

    out.mkdir(parents=True, exist_ok=True)

    def verify(path, value):
        # Compare structured results. JSON converts integer keys and tuples.
        payload = (
            json.dumps(
                value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
            )
            + "\n"
        )
        if json.loads(payload) != json.loads(path.read_text()):
            raise ValueError(f"release drift: {path.relative_to(ROOT)}")
        dest = out / path.relative_to(REPORT_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(payload)
        print(path.relative_to(ROOT), "OK", flush=True)

    from harness.validation.worker_attention_followup import released

    verify(REPORTS / "worker_attention/score.json", worker_attention_result()[1])
    verify(REPORTS / "worker_attention/followup_score.json", released()[1])
    base = REPORTS / "resource"
    verify(closure.OUTPUT, closure.build_report())
    verify(compact_services.OUTPUT, compact_services.report())
    verify(
        v41_resources.OUTPUT,
        v41_resources.report(v41_resources.model.load(load_resource())),
    )
    verify(base / "m7/score.json", m7.evaluate())
    verify(projection_release.OUT, projection_release.report())
    verify(dsa_release.OUT, dsa_release.report())
    verify(base / "audit/runtime_parameters.json", runtime_parameters.ranges())
    parameters = resource_audit.release_parameters()
    verify(base / "audit/current_parameters.json", parameters)
    if resource_audit.parameter_table(parameters) != (ROOT / "docs/resource_parameters.md").read_text():
        raise ValueError("stale resource parameter table")
    if simplification.render() != simplification.OUT.read_text():
        raise ValueError("stale B200 release table")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profiles", "scores"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("choose an empty output directory")
    {"profiles": rebuild, "scores": scores}[args.action](args.out)
