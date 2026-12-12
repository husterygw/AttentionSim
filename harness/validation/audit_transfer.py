"""Same-recipe projections and the evidence boundary of external archives."""

from functools import partial
from unittest.mock import patch

from attention_sim.hardware.migration.worker import target_specs
from attention_sim import predict
from attention_sim.hardware import resource as profile
from harness.native import sha
from harness.validation import chunk_score, delta_module, recurrent, speculative
from harness.validation import dsa_resource_transfer as sparse
from harness.validation.audit_replay import DELTA, load, m7, snapshot, verify

MIGRATION = m7.ROOT / "reports/migration/b200_to_b300"
RELEVANT = {"attention", "mla", "msa", "mla_module", "kda", "gdn", "dsv4_attention", "dsa"}


def archives(data):
    """A version match alone never qualifies an archive for a resource gate."""
    found = []
    for path in sorted(data.glob("*/calibration/b300_sxm/vllm/*/*.parquet")):
        relative = path.relative_to(data)
        if relative.parts[0] not in RELEVANT:
            continue
        version = path.parent.name
        found.append(
            dict(
                file=relative.as_posix(),
                sha256=sha(path),
                vllm=version,
                exclusion="version" if version != "0.32.0" else "dispatch_dtype_graph_boundary_unverified",
            )
        )
    dense = load(MIGRATION / "dense/summary.json")
    mla = load(MIGRATION / "mla/module_archive_score.json")
    gdn = load(MIGRATION / "delta/b300_archive.json")
    hashes = {r["sha256"] for r in found}
    references = {}
    if set(dense["archive_sha256"][1].values()) <= hashes:
        references["legacy_dense"] = dense["groups"]["all"]
    if {mla["source_sha256"]["b300/" + k] for k in ("context", "generation")} <= hashes:
        references["legacy_mla_module"] = {k: v for k, v in mla["cohorts"].items() if "/b300/" in k}
    if gdn["hashes"]["b300"] in hashes:
        references["legacy_gdn"] = dict(target=gdn["b300"], speedup=gdn["paired_speedup"])
    return dict(source_available=data.is_dir(), files=found, matched_resource_rows=0, references=references)


def scenario(times, stress):
    return {
        sku: dict(latency_us=times[sku], speedup=times["b200"] / times[sku], **stress[sku])
        for sku in sparse.TARGETS
    }


def delta_cases(scores):
    for f, h in (("kda", 96), ("gdn", 32)):
        yield (
            "recurrent/" + f,
            [32, 96, 1],
            scores["recurrent"]["scenario_us"][f],
            lambda t, f=f, h=h: predict(
                dict(recurrent.spec(f, h, 32, "worker"), target_spec=t), options=recurrent.OPTIONS
            ),
        )
        yield (
            "rm20/" + f,
            [1, 0, 1024],
            scores["rm20"]["conditional_us"][f],
            partial(chunk_score.prediction, f, "prefill", h, 0, [1024], True),
        )
        yield (
            "speculative/" + f,
            [16, 128, 4],
            scores["speculative"]["scenarios"][f],
            lambda t, f=f: speculative.prediction(f, 4, 16, 128, target=t),
        )
    for key, r in scores["rm21"]["scenarios"].items():
        f, phase = key.split("_")
        shape = [r[k] for k in ("b", "p", "q")]
        yield "rm21/" + key, shape, r["latency_us"], partial(delta_module.prediction, f, phase, *shape)


def delta_scenarios(scores):
    hw = profile.load_resource()
    for rates in hw["memory"]["hbm"].values():
        for k in rates:
            rates[k] *= 0.9
    out = {}
    for name, shape, times, run in delta_cases(scores):
        stress = {}
        for target in sparse.TARGETS:
            base = run(target)
            if base["target_spec"] != target or base["latency_us"] != times[target]:
                raise ValueError(f"target drift {name}/{target}")
            with patch.object(profile, "load_resource", return_value=hw):
                slower = run(target)["latency_us"]
            stress[target] = dict(api_status=base["status"], attention_dram_rate_90pct_us=slower)
        out[name] = dict(b_p_q=shape, b200_us=times["b200"], targets=scenario(times, stress))
    return out


def transfer(scores, panels, fixtures=None):
    specs = target_specs()
    config = m7.ROOT / "configs/migration/dsa_sm100_targets.json"
    frozen = m7.read(MIGRATION / "dsa/resource_core_scenarios.json")
    if fixtures is not None:
        from attention_sim.hardware.loader import profile_path

        replayed = sparse.report(
            snapshot("dsa").with_name("frozen.json"),
            snapshot("dsa"),
            profile_path("dsa_resource.json"),
            fixtures,
            m7.REPORTS / "dsa/gather4/b300_archive_scope.json",
            4,
        )
        verify("DSA transfer", replayed, frozen)
    verify("target specs", specs, load(config)["targets"])
    hw = profile.load_resource()
    p = sparse.load_sparse_profile(hw)
    if (sha(config), scores["dsa"]["id"], p["id"]) != (
        frozen["specs_sha256"],
        frozen["source_validation_id"],
        frozen["source_profile_id"],
    ):
        raise ValueError("DSA transfer provenance changed")
    plans = {
        t: {
            policy: sparse.target_services(hw, p, specs["b200"], specs[t], policy)
            for policy in sparse.POLICIES
        }
        for t in sparse.TARGETS
    }
    lock = load(snapshot("dsa").with_name("frozen.json"))
    examples = delta_scenarios(scores)
    for r in frozen["rows"]:
        if r["boundary"] == "fused_only":
            record = (r["case"], lock["controls"][r["case"]])
            verify("DSA control", sparse.project_case(("fused_only", record, None, hw, p, plans)), r)
    for index in (0, -1):
        r = [row for row in frozen["rows"] if row["boundary"] == "prepared_core"][index]
        times = {"b200": r["b200"]["total_us"]}
        stress = {}
        for t, v in r["target_scenarios"].items():
            times[t] = v["preserve_efficiency"]["total_us"]
            stress[t] = dict(cap_sustained_rate_us=v["cap_sustained_rate"]["total_us"])
        examples["dsa/" + str(index)] = dict(
            b_q=r["shape"], b200_us=times["b200"], targets=scenario(times, stress)
        )
    matrix = {
        k: (
            "conditional_scenario"
            if k in DELTA
            else "offline_scenario"
            if k == "dsa"
            else "no_resource_transfer"
        )
        for k in panels
    }
    return dict(
        targets=specs,
        validation="no independent target holdout",
        by_panel=matrix,
        dsa=dict(
            method=frozen["method"],
            ratio_to_b200=frozen["prepared_core_ratio_to_b200"],
            source=frozen["id"],
            controls_replayed=sum(r["boundary"] == "fused_only" for r in frozen["rows"]),
        ),
        scenarios=examples,
        archive=archives(m7.ROOT.parent / "ops_simu/data"),
    )
