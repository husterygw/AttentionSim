import json
from math import isclose
from pathlib import Path
import pytest
from attention_sim.hardware.loader import load
from attention_sim.problem import from_shape, Problem
from attention_sim.runtime import predict
from attention_sim.semantics.partition import local_intervals, global_topk
from attention_sim.solvers import fast, event_sim
from attention_sim.state.transaction import StateStore
from attention_sim.state.window_replay import needed_positions

ROOT = Path(__file__).resolve().parents[1]


def test_fast_solver_preserves_fixed_holdout():
    profile = load()
    for s in json.loads((ROOT / "configs/suites/final.json").read_text())[
        "fixed_holdout"
    ]:
        p = Problem.parse(from_shape(s))
        a = event_sim.predict(p, profile)
        b = event_sim.predict(p, profile, solver="fast")
        assert a["accounting"] == b["accounting"]
        assert isclose(a["latency_us"], b["latency_us"], rel_tol=1e-12)
    for n in (0, 1, 2, 3, 4096):
        for pipe, online, exposed in (
            (0, 1, 0),
            (1, 0, 1),
            (0, 0, 0),
            (3, 7, 1),
            (3, 1, 7),
        ):
            assert isclose(
                fast.flow(1, pipe, online, n, False, exposed)[0],
                event_sim.flow(1, pipe, online, n, False, exposed)[0],
            )


def test_speculative_layers_share_state_and_can_branch_indices():
    store = StateStore()
    tx = store.begin("r", "g")
    stale = store.begin("r", "g")
    parent = tx.full(8, [6, 7, 2])
    v = tx.reindex(parent, [2, 6])
    assert (
        tx.reuse(parent) == parent
        and v.epoch == parent.epoch
        and v.index_epoch != parent.index_epoch
    )
    rejected = tx.full(9, [8])
    assert tx.commit(1) == (v,)
    with pytest.raises(ValueError):
        stale.commit(0)
    tx = store.begin("r", "g")
    assert tx.reuse(v) == v
    with pytest.raises(ValueError):
        tx.reuse(rejected)
    with pytest.raises(ValueError):
        store.begin("other", "g").reuse(v)
    fresh = tx.full(9, [8])
    assert fresh.epoch != rejected.epoch and fresh.token == rejected.token
    tx.rollback()
    assert needed_positions({0: 7, 1: 8, 2: 9}, 2, 2, {0: 7, 1: 4, 2: 9}) == (1,)


def test_ownership_and_sparse_ties():
    for i, per_rank in enumerate(local_intervals(15, 6, 7, 3, 2)):
        assert per_rank == [
            sum((p // 2) % 3 == r for p in range(15 + i - 6, 16 + i)) for r in range(3)
        ]
    assert global_topk([[(1, 1.0), (3, 2.0)], [(4, 2.0), (5, -4.0)]], 2) == [3, 4]


def test_compressor_commits_are_request_local():
    req = [
        dict(id="a", past_tokens=3, query_tokens=1),
        dict(id="b", past_tokens=7, query_tokens=5),
    ]
    r = predict(
        dict(family="deepseek_v4", boundary="compressor", variant="csa", requests=req)
    )
    assert r["new_commits"] == 3 and r["visible_compressed_after"] == [1, 3]
    assert r["logical_state_read_bytes"] == (4 + 8 + 8) * 4096
    assert r["latency_us"] == sum(r["service_us"].values())


def test_delta_state_and_target_floor():
    base = dict(
        family="kda",
        boundary="core",
        route="recurrent",
        heads=48,
        requests=[
            dict(id=str(i), query_tokens=2, past_tokens=10**6) for i in range(32)
        ],
    )
    b = predict(base)
    dv = predict(dict(base, target_spec="dv105"))
    assert b["state_bytes"] == 32 * 48 * 128 * 128 * 4
    assert b["logical_state_io_bytes"] == b["state_bytes"] * 3
    assert (
        dv["dram_floor_us"] > b["dram_floor_us"]
        and dv["latency_us"] >= dv["dram_floor_us"]
    )
    assert (
        predict(
            dict(base, requests=base["requests"] + [dict(id="other", query_tokens=1)])
        )["status"]
        == "unsupported"
    )


def test_prepared_format_and_boundaries():
    r = predict(
        dict(
            family="deepseek_v41",
            boundary="core",
            compress_ratio=2,
            requests=[dict(id="r", past_tokens=255)],
        )
    )
    assert r["packed_read_bytes"] == 128 * (528 + 288)
    r = predict(
        dict(
            family="context_parallel", boundary="partial_merge", rows=32, value_dim=128
        )
    )
    assert r["per_rank_payload_bytes"] == 32 * 129 * 4
    for variant in ("swa", "hca", "csa"):
        r = predict(
            dict(
                family="deepseek_v4",
                boundary="core",
                variant=variant,
                requests=[dict(id="r", past_tokens=127, query_tokens=5)],
            )
        )
        assert r["sink_terms"] == 5 * 64 and r["qk_pv_flops"] >= 5 * 64 * 128 * 4 * 512


def test_bounded_replay_rebuilds_evicted_prefix_after_partial_accept():
    from attention_sim.state.replay import replay

    trace = json.loads((ROOT / "configs/cases/v41_state.json").read_text())
    result = replay(trace)["steps"]
    assert result[0]["committed_tokens"] == 1
    assert result[1]["committed_tokens"] == 2
    assert result[1]["events"][-1]["swa_replay_positions"] == [0, 1]


def test_public_module_and_dual_rank_boundaries():
    from attention_sim.diagnostics.services import diagnose

    for file in ("v4_hca_module", "cp_prefill"):
        spec = json.loads((ROOT / "configs/cases" / (file + ".json")).read_text())
        r = predict(spec)
        assert diagnose(r)["estimated_us"] == r["latency_us"] > 0
    r = predict(dict(spec, mode="dcp", heads=3))
    assert r["status"] == "unsupported"
    s = json.loads((ROOT / "configs/cases/v4_hca_module.json").read_text())
    dv = predict(dict(s, target_spec="dv105"))
    lo, hi = dv["latency_scenario_us"]
    a, b = dv["source_adjusted_scenario_us"]
    assert 0 < a <= lo < hi <= b and dv["status"] == "scenario"
    assert (
        predict(
            dict(
                s,
                boundary="compressor",
                requests=[dict(id="a", past_tokens=0, query_tokens=1000000)],
            )
        )["status"]
        == "unsupported"
    )


def test_native_checkpoint_traffic_and_candidate_sharing():
    s = dict(
        family="gdn",
        boundary="core",
        heads=16,
        route="speculative",
        requests=[dict(id="a", query_tokens=3)],
    )
    r = predict(s)
    assert r["checkpoint_capacity_bytes"] == 3 * r["state_bytes"]
    assert r["logical_state_io_bytes"] == 4 * r["state_bytes"]
    s = dict(
        family="deepseek_v41",
        boundary="candidate_blocks",
        rows=8,
        width=4095,
        candidate_blocks=16,
    )
    for mode in ("full", "reindex"):
        assert predict(dict(s, mode=mode))["latency_us"] > 0
    assert predict(dict(s, mode="reuse"))["latency_us"] == 0


def test_multiarch_probe_separates_blackwell_families():
    from microbench.platform import classify

    assert classify("NVIDIA RTX PRO 6000 Blackwell", (12, 0)) == "sm120"
    assert classify("NVIDIA H200", (9, 0)) == "sm90"
    with pytest.raises(ValueError):
        classify("NVIDIA RTX PRO 6000 Blackwell", (10, 0))


def test_prediction_session_returns_isolated_results_and_uses_full_key():
    from attention_sim.session import PredictionSession

    session = PredictionSession(1)
    s = json.loads((ROOT / "configs/cases/cp_prefill.json").read_text())
    first = session.predict(s)
    first["rank_critical_us"].clear()
    assert len(session.predict(s)["rank_critical_us"]) == 2
    session.predict(dict(s, mode="dcp"))
    assert session.cache_info().hits == 1 and session.cache_info().currsize == 1
    session.clear()
    assert session.cache_info().currsize == 0


def test_dsa_reuse_preserves_issued_work_and_changes_exposed_memory_cost():
    spec = dict(
        family="dsa", boundary="physical_sparse_core", rows=112, valid_keys=1344
    )
    shared = predict(dict(spec, distinct_kv_rows=1344))
    private = predict(dict(spec, distinct_kv_rows=112 * 1344))
    assert (
        shared["service_us"]["shared_attention"]
        == private["service_us"]["shared_attention"]
    )
    assert (
        private["latency_us"] > shared["latency_us"]
        and shared["service_us"]["exposed_kv_refill"] == 0
    )
    with pytest.raises(ValueError):
        predict(dict(spec, distinct_kv_rows=1343))


def test_v4_indexer_distinguishes_exhaustive_prefix_and_search():
    prefix = dict(family="deepseek_v4", variant="csa", boundary="indexer")
    short = predict(
        dict(prefix, requests=[dict(id="r", past_tokens=2047, query_tokens=1)])
    )
    long = predict(
        dict(prefix, requests=[dict(id="r", past_tokens=2063, query_tokens=1)])
    )
    assert (
        not short["search"]
        and long["search"]
        and long["latency_us"] > short["latency_us"]
    )


def test_v41_enforces_split_storage_contract():
    s = dict(
        family="deepseek_v41",
        boundary="core",
        compress_ratio=2,
        requests=[dict(id="r", past_tokens=15)],
    )
    assert predict(
        dict(s, swa_cache_dtype="mxfp8", compressed_cache_dtype="nvfp4")
    ) == predict(s)
    with pytest.raises(ValueError):
        predict(dict(s, compressed_cache_dtype="bf16"))
