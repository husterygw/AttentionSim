"""Rebuild the released B200 profiles or replay published holdouts without a GPU."""

import argparse
import json
from pathlib import Path

from attention_sim.hardware.loader import load, read_profile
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
from harness.scoring import validate
from harness.validation import (
    mla_eval,
    mla_fp8,
    mla_prefill_precision,
    mla_prefill as prefill_eval,
    mla_workers as mla_worker_validation,
    fp8_validation,
    grouped_cluster_eval,
    page_pipeline_eval,
    paired_split_eval,
    vllm_score,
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
    chunk, _ = build_chunk(RAW / "mla/chunk_primitives.json", RAW / "mla/chunk_gemm.json")
    persist(out / "mla_chunk.json", chunk)
    from harness.calibration.mla_chunk_precision import build as build_chunk_precision
    precision, _ = build_chunk_precision(RAW / "mla/chunk_precision_primitives.json")
    persist(out / "mla_chunk_precision.json", precision)
    from harness.calibration.mla_projected import build as build_projected
    projections, _ = build_projected(RAW / "mla/projected_primitives.json")
    persist(out / "mla_projected.json", projections)
    from harness.calibration.mla_gated import build as build_gated
    persist(out / "mla_gated.json", build_gated(RAW / "mla/gated_primitives.json"))
    from harness.calibration.dsa_indexer import build as build_dsa
    persist(out / "dsa_indexer.json", build_dsa(RAW / "dsa/primitives.json"))
    from harness.calibration.dsa_sparse_core import build as build_sparse_core
    persist(out / "dsa_sparse_core.json", build_sparse_core(RAW / "dsa/sparse_primitives.json"))
    persist(out / "dsa_sparse_capacity.json", build_sparse_core(RAW / "dsa/sparse_capacity_primitives.json"))
    from harness.calibration.dsa_module import build as build_dsa_module
    persist(out / "dsa_module.json", build_dsa_module(RAW / "dsa/module_primitives.json"))
    from harness.calibration.dsa_prefill_indexer import build as build_prefill_indexer
    persist(out / "dsa_prefill_indexer.json", build_prefill_indexer(RAW / "dsa/prefill_index_primitives.json"))
    from harness.calibration.dsa_prefill_core import build as build_prefill_core
    persist(out / "dsa_prefill_core.json", build_prefill_core(RAW / "dsa/prefill_core_primitives.json"))
    from harness.calibration.dsa_prefill_resource import build as build_prefill_resource
    persist(out / "dsa_prefill_resource.json", build_prefill_resource(RAW, base, out / "mla.json"))
    from harness.calibration.dsa_pipeline import build as build_dsa_pipeline, build_cluster
    persist(out / "dsa_pipeline.json",
            build_dsa_pipeline(RAW / "dsa/pipeline_primitives.json", out / "dsa_prefill_resource.json"))
    persist(out / "dsa_cluster_pipeline.json",
            build_cluster(RAW / "dsa/pipeline_primitives.json", out / "dsa_prefill_resource.json"))
    from harness.calibration.dsa_portable import build as build_portable
    persist(out / "dsa_portable.json", build_portable())
    from harness.calibration.dsa_prefill_module import build as build_prefill_module
    persist(out / "dsa_prefill_module.json", build_prefill_module(RAW / "dsa/prefill_module_primitives.json"))
    from harness.validation.v4_decode import profile as build_v4_decode
    persist(out / "v4_decode.json", build_v4_decode(RAW / "v4/decode_primitives.json"))
    from harness.validation import compressor_timing, cp_merge, delta, v4_compressor, v4_prefill
    persist(out / "v4_compressor.json", v4_compressor.build(RAW / "v4/compressor_probes.json"))
    persist(out / "compressor_timing.json", compressor_timing.build())
    from harness.validation import v4_core_timing
    persist(out / "csa_map.json", v4_core_timing.build())
    persist(out / "cp_merge.json", cp_merge.build())
    persist(out / "v4_prefill.json", v4_prefill.build())
    for family in ("kda", "gdn"):
        persist(out / (family + "_delta.json"), delta.build(family))
    from harness.validation import (
        cp_attention, dcp, dcp_exchange, delta_prompt, gdn_packed, kda_fused,
        v4_module, v4_weights,
    )
    from harness.validation import v4_residual, v41_swa, v41_candidates, delta_cache, dsa_reuse, v4_indexer
    for name, builder in (
        ("v4_indexer",v4_indexer.build), ("dsa_reuse", dsa_reuse.build), ("v41_candidates", v41_candidates.build), ("delta_cache", delta_cache.build),
        ("v4_module_residual", v4_residual.build), ("v41_swa", v41_swa.build),
        ("cp_attention", cp_attention.build), ("dcp", dcp.build),
        ("dcp_exchange", dcp_exchange.build), ("gdn_packed", gdn_packed.build),
        ("kda_fused", kda_fused.build), ("v4_module", v4_module.build),
        ("v4_weights", v4_weights.build),
    ):
        persist(out / f"{name}.json", builder())
    for family in ("kda", "gdn"):
        persist(out / f"{family}_prompt.json", delta_prompt.build(family))
    from harness.calibration import mla_module, mla_worker_decode, mla_worker_module
    from harness.validation import mla_compact, mla_projection, mla_deepgemm, mla_gated_fork
    for name, profile in (
        ("mla_worker_decode", mla_worker_decode.build(RAW / "mla/worker_decode_primitives.json")),
        ("mla_worker_module", mla_worker_module.build(RAW / "mla/worker_module_primitives.json")),
        ("mla_module_local", mla_module.build(RAW / "mla/local_module_primitives.json", local=True)),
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
    persist(out / "resource_profile.json", build_resource(
        raw / "probes.json", raw / "inventory.json", raw / "kv_bandwidth.csv", raw / "kv_ready.csv"
    ))
    # These profiles have independent release procedures. Do not silently
    # substitute a release file when an expected rebuild is missing.
    frozen = {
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
        "v41_module_resource",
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


def replay(out):
    from harness.validation.worker_attention_followup import released as worker_native

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fixed, vllm = REPORTS / "fixed", REPORTS / "vllm"
    persist(
        out / "final.json",
        validate(
            load(),
            RAW,
            SUITES / "final.json",
            "final.json",
            fixed / "final_predictions.json",
        ),
    )
    persist(
        out / "vllm_waves_frozen_score.json",
        vllm_score.score(
            SUITES / "vllm_waves.json",
            vllm / "vllm_waves_frozen.json",
            RAW / "wave_holdout.json",
        ),
    )
    fp8_validation.score(
        SUITES / "precision/b200_fp8.json",
        vllm / "fp8_frozen.json",
        RAW / "fp8_holdout.json",
        out / "fp8_score.json",
    )
    grouped_cluster_eval.compare(
        SUITES / "cluster/grouped_suite.json",
        vllm / "grouped_frozen.json",
        RAW / "grouped_holdout.json",
        RAW / "grouped_original.json",
        RAW / "grouped_split.json",
        out / "grouped_score.json",
    )
    paired_split_eval.score(out=out / "paired_split_score.json")
    page_pipeline_eval.score(out=out / "page_pipeline_score.json")
    mla_fp8.score(
        REPORTS / "mla/fp8_decode_frozen.json",
        RAW / "mla/fp8_decode.json",
        out / "mla_fp8_decode_score.json",
    )
    if (out / "mla_fp8_decode_score.json").read_bytes() != (
        REPORTS / "mla/fp8_decode_score.json"
    ).read_bytes():
        raise ValueError("FP8 MLA score differs from published report")
    output = out / "mla_prefill_precision_score.json"
    mla_prefill_precision.score(
        REPORTS / "mla/prefill_precision_frozen.json",
        RAW / "mla/prefill_precision_holdout.json",
        output,
    )
    if (
        output.read_bytes()
        != (REPORTS / "mla/prefill_precision_score.json").read_bytes()
    ):
        raise ValueError("prefill precision score differs from published report")
    mla_release = REPORTS / "mla/score.json"
    mla_score = mla_eval.score(mla_eval.LOCK, mla_eval.RAW)
    persist(out / "mla_score.json", mla_score)
    if mla_score != json.loads(mla_release.read_text()):
        raise ValueError("score differs from published MLA evidence")
    print(mla_release.name, "MLA OK")
    for name, recompute in (
        ("worker_diagnostics", mla_worker_validation.diagnostics),
        ("confirmation_score", mla_worker_validation.confirmation),
        ("worker_intervention_score", mla_worker_validation.intervention),
    ):
        actual = recompute()
        if actual != json.loads((REPORTS / "mla" / f"{name}.json").read_text()):
            raise ValueError(f"MLA report mismatch: {name}")
        persist(out / f"mla_{name}.json", actual)
        print(name, "MLA OK")
    report = prefill_eval.score(
        REPORTS / "mla/prefill_frozen.json", RAW / "mla/prefill_holdout.json"
    )
    if report != json.loads((REPORTS / "mla/prefill_score.json").read_text()):
        raise ValueError("expanded MLA score differs from published report")
    persist(out / "mla_prefill_score.json", report)
    from harness.validation.mla_prefill_diagnostics import diagnostics

    report = diagnostics()
    if report != json.loads((REPORTS / "mla/prefill_diagnostics.json").read_text()):
        raise ValueError("expanded MLA dispatch diagnostics differ")
    persist(out / "mla_prefill_diagnostics.json", report)
    from harness.validation import mla_prefill_split

    split_score = mla_prefill_split.score()
    if split_score != json.loads(mla_prefill_split.SCORE.read_text()):
        raise ValueError("split-KV score mismatch")
    persist(out / "mla_prefill_split_score.json", split_score)
    from harness.validation import mla_nonsplit

    report = mla_nonsplit.score()
    if report != json.loads(mla_nonsplit.SCORE.read_text()):
        raise ValueError("non-split confirmation differs")
    persist(out / "mla_nonsplit_score.json", report)
    from harness.validation.mla_chunk import score as chunk_score
    report = chunk_score(REPORTS / "mla/chunk_frozen.json", RAW / "mla/chunk_holdout.json")
    if report != json.loads((REPORTS / "mla/chunk_score.json").read_text()):
        raise ValueError("chunked prefill score differs from release")
    persist(out / "mla_chunk_score.json", report)
    from harness.validation.mla_chunk_precision import score as chunk_precision_score
    report = chunk_precision_score(REPORTS / "mla/chunk_precision_frozen.json", RAW / "mla/chunk_precision_holdout.json")
    if report != json.loads((REPORTS / "mla/chunk_precision_score.json").read_text()):
        raise ValueError("chunked precision score differs from release")
    persist(out / "mla_chunk_precision_score.json",report)
    from harness.validation.mla_projected import score as projected_score
    report = projected_score(REPORTS / "mla/projected_frozen.json", RAW / "mla/projected_holdout.json")
    if report != json.loads((REPORTS / "mla/projected_score.json").read_text()):
        raise ValueError("projected decode score differs from release")
    persist(out / "mla_projected_score.json", report)
    from harness.validation.mla_gated import score as gated_score, PROFILE as gated_profile
    report = gated_score(REPORTS / "mla/gated_frozen.json", RAW / "mla/gated_holdout.json",
                         RAW / "mla/gated_primitives.json", gated_profile)
    if report != json.loads((REPORTS / "mla/gated_score.json").read_text()):
        raise ValueError("gated module score differs from release")
    persist(out / "mla_gated_score.json", report)
    from harness.validation.dsa_indexer import score as dsa_score
    report = dsa_score(REPORTS / "dsa/frozen.json", RAW / "dsa/holdout.json")
    if report != json.loads((REPORTS / "dsa/score.json").read_text()):
        raise ValueError("DSA indexer score differs from release")
    persist(out / "dsa_indexer_score.json", report)
    from harness.validation.dsa_sparse_core import score as sparse_core_score
    report = sparse_core_score(REPORTS / "dsa/sparse_frozen.json", RAW / "dsa/sparse_holdout.json")
    if report != json.loads((REPORTS / "dsa/sparse_score.json").read_text()):
        raise ValueError("sparse core score differs from release")
    persist(out / "dsa_sparse_core_score.json", report)
    report = sparse_core_score(REPORTS / "dsa/sparse_capacity_frozen.json", RAW / "dsa/sparse_capacity_holdout.json")
    if report != json.loads((REPORTS / "dsa/sparse_capacity_score.json").read_text()):
        raise ValueError("sparse capacity score differs from release")
    persist(out / "dsa_sparse_capacity_score.json", report)
    from harness.validation.dsa_module import score as module_score
    report = module_score(REPORTS / "dsa/module_frozen.json", RAW / "dsa/module_holdout.json")
    if report != json.loads((REPORTS / "dsa/module_score.json").read_text()):
        raise ValueError("DSA module score differs from release")
    persist(out / "dsa_module_score.json", report)
    from harness.validation.dsa_prefill_indexer import score as score_prefill_indexer
    report = score_prefill_indexer(REPORTS / "dsa/prefill_index_frozen.json", RAW / "dsa/prefill_index_holdout.json")
    if report != json.loads((REPORTS / "dsa/prefill_index_score.json").read_text()):
        raise ValueError("DSA prefill indexer score differs from release")
    persist(out / "dsa_prefill_indexer_score.json", report)
    from harness.validation.dsa_prefill_core import score as score_prefill_core
    report = score_prefill_core(REPORTS / "dsa/prefill_core_frozen.json", RAW / "dsa/prefill_core_holdout.json", replay=True)
    if report != json.loads((REPORTS / "dsa/prefill_core_score.json").read_text()):
        raise ValueError("DSA prefill core score differs from release")
    persist(out / "dsa_prefill_core_score.json", report)
    from harness.validation.dsa_prefill_resource import score as score_resource
    report = score_resource(REPORTS / "dsa/prefill_resource_frozen.json",
                            RAW / "dsa/prefill_resource_holdout.json", RAW / "dsa/prefill_resource_cases.json")
    if report != json.loads((REPORTS / "dsa/prefill_resource_score.json").read_text()):
        raise ValueError("DSA sparse resource score differs from release")
    persist(out / "dsa_prefill_resource_score.json", report)
    from harness.validation.dsa_pipeline import score as score_dsa_pipeline
    report = score_dsa_pipeline(REPORTS / "dsa/pipeline_frozen.json", RAW / "dsa/pipeline_holdout.json",
                                RAW / "dsa/pipeline_cases.json")
    if report != json.loads((REPORTS / "dsa/pipeline_score.json").read_text()):
        raise ValueError("DSA pipeline score differs from release")
    persist(out / "dsa_pipeline_score.json", report)
    from harness.validation.dsa_cluster_fill import score as score_cluster
    report = score_cluster(REPORTS / "dsa/cluster_frozen.json", RAW / "dsa/cluster_holdout.json",
                           RAW / "dsa/cluster_cases.json")
    if report != json.loads((REPORTS / "dsa/cluster_score.json").read_text()):
        raise ValueError("DSA cluster confirmation differs from release")
    persist(out / "dsa_cluster_score.json", report)
    from harness.validation.dsa_prefill_module import score as score_prefill_module
    report = score_prefill_module(REPORTS / "dsa/prefill_module_frozen.json", RAW / "dsa/prefill_module_holdout.json", replay=True)
    if report != json.loads((REPORTS / "dsa/prefill_module_score.json").read_text()):
        raise ValueError("DSA prefill module score differs from release")
    persist(out / "dsa_prefill_module_score.json", report)
    from harness.validation.dsa_portable import score as score_portable
    report = score_portable(REPORTS / "dsa/portable_frozen.json", RAW / "dsa/portable_holdout.json",
                            RAW / "dsa/portable_cases.json")
    if report != json.loads((REPORTS / "dsa/portable_score.json").read_text()):
        raise ValueError("portable DSA score differs from release")
    persist(out / "dsa_portable_score.json", report)
    from harness.validation.dsa_portable_memory import score as score_memory
    report = score_memory(REPORTS / "dsa/portable_memory_frozen.json", RAW / "dsa/portable_memory.json")
    if report != json.loads((REPORTS / "dsa/portable_memory_score.json").read_text()):
        raise ValueError("portable DSA memory interventions differ from release")
    persist(out / "dsa_portable_memory_score.json", report)
    from harness.validation.v4_decode import score as score_v4_decode
    report = score_v4_decode(REPORTS / "v4/decode_frozen.json", RAW / "v4/decode_holdout.json")
    if report != json.loads((REPORTS / "v4/decode_score.json").read_text()):
        raise ValueError("V4 decode score differs from release")
    persist(out / "v4_decode_score.json", report)
    from harness.validation import compressor_timing, cp_merge, delta, v4_compressor, v4_csa, v4_prefill, v41_decode
    from harness.validation import v4_core_timing
    from harness.validation import (
        cp_attention, dcp, dcp_exchange, delta_prompt, gdn_packed, kda_fused,
        v4_lengths, v4_module, v4_weights,
    )
    from harness.validation import delta_draft, v41_prompt, v41_swa, v41_candidates, delta_cache, adaptive_confirm, dsa_reuse, v4_indexer
    from harness.validation import mla_worker_decode, mla_worker_module
    from harness.validation import mla_local_module, mla_local, mla_acceptance, mla_compact, mla_projection, mla_deepgemm, mla_gated_fork, mla_transfer, mla_release
    for folder, name, score_fn in (
        ("mla", "native_acceptance", mla_acceptance.score),
        ("mla", "compact", mla_compact.score),
        ("mla", "projection", mla_projection.score),
        ("mla", "deepgemm", mla_deepgemm.score),
        ("mla", "gated_fork", mla_gated_fork.score),
        ("worker_attention", "", lambda: worker_attention_result()[1]),
        ("worker_attention", "followup", lambda: worker_native()[1]),
        ("mla", "transfer", mla_transfer.score),
        ("mla", "release_reference024", mla_release.score),
        ("mla", "release_baseline032", mla_local.score),
        ("mla", "release", mla_local_module.score),
        ("mla", "worker_module", mla_worker_module.score),
        ("mla", "worker_decode", mla_worker_decode.holdout_score),
        ("mla", "worker_decode_regression", mla_worker_decode.regression_score),
        ("mla", "worker_module_initial", lambda: mla_worker_module.score(
            REPORTS / "mla/worker_module_initial_frozen.json",
            RAW / "mla/worker_module_initial_holdout.json.gz",
        )),
        ("mla", "local_module_regression", mla_local_module.regression),
        ("mla", "local_module_attribution", mla_local_module.attribution),
        ("mla", "local_module_tail", lambda: mla_local_module.attribution(mla_local_module.TAIL)),
        ("v4", "indexer", v4_indexer.score), ("dsa", "reuse", dsa_reuse.score), ("v4", "candidates", v41_candidates.score), ("delta","cache",delta_cache.score),
        ("delta","adaptive",adaptive_confirm.score), ("v4", "v41_prompt", v41_prompt.score), ("v4", "v41_swa", v41_swa.score),
        ("delta", "draft", delta_draft.score),
        ("v4", "length", v4_lengths.score),
        ("v4", "module", v4_module.score),
        ("v4", "weights", v4_weights.score),
        ("cp", "dcp", dcp.score),
        ("cp", "exchange", dcp_exchange.score),
        ("cp", "attention", cp_attention.score),
        ("delta", "fused", kda_fused.score),
        ("delta", "packed", gdn_packed.score),
        ("delta", "kda_prompt", lambda: delta_prompt.score("kda")),
        ("delta", "gdn_prompt", lambda: delta_prompt.score("gdn")),
        ("v4", "core_timing", v4_core_timing.score),
        ("v4", "compressor", lambda: v4_compressor.score(REPORTS/"v4/compressor_frozen.json",RAW/"v4/compressor_holdout.json")),
        ("v4", "timing", lambda: v4_compressor.score(compressor_timing.LOCK,RAW/"v4/timing_holdout.json",compressor_timing.freeze)),
        ("v4", "csa", v4_csa.score),
        ("v4", "prefill", v4_prefill.score),
        ("v4", "v41", v41_decode.score),
        ("delta", "kda", lambda: delta.score("kda")),
        ("delta", "gdn", lambda: delta.score("gdn")),
        ("cp", "", cp_merge.score),
    ):
        filename = (name + "_" if name else "") + "score.json"
        report = score_fn()
        published = (
            MIGRATION / "b200_to_b300/mla" / filename
            if (folder, name) == ("mla", "transfer")
            else REPORTS / folder / filename
        )
        if report != json.loads(published.read_text()):
            raise ValueError(f"score mismatch: {folder}/{filename}")
        persist(out / (folder + "_" + filename), report)
    from harness.validation.design_acceptance import report as acceptance
    from harness.validation.design_scenarios import scenarios
    for published, builder in (
        (REPORT_ROOT / "design_acceptance.json", acceptance),
        (MIGRATION / "transfer_bounds.json", scenarios),
    ):
        result = builder()
        if result != json.loads(published.read_text()):
            raise ValueError(f"release mismatch: {published.name}")
        persist(out / published.name, result)
    from harness.validation.worker_resources import audit as audit_worker_resources

    resource_report = audit_worker_resources(
        RAW / "worker_attention/resources.json.gz",
        MIGRATION / "b200_to_b300/dense/paired.csv.gz",
    )
    if resource_report != json.loads((REPORTS / "worker_attention/resource_score.json").read_text()):
        raise ValueError("worker resource audit differs from the published report")
    persist(out / "worker_resource_score.json", resource_report)
    for release in [fixed / "final.json", *sorted(vllm.glob("*_score.json"))]:
        if json.loads(release.read_text()) != json.loads(
            (out / release.name).read_text()
        ):
            raise ValueError(f"score differs from published evidence: {release.name}")
        print(release.name, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("profiles", "scores"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("choose an empty output directory for the replay")
    {"profiles": rebuild, "scores": replay}[args.action](args.out)
