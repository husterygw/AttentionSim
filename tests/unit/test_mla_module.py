import pytest

from attention_sim.runtime import predict
from attention_sim.paths.mla.decode import shape_spec
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK, spec
from harness.validation.mla_gated_fork import LOCK as GATED
from harness.validation.mla_residency import LOCK as COMPACT

pytest.importorskip("gemm_sim")




def test_experimental_paths_match_frozen_shapes():
    for c in verified(COMPACT)["rows"]:
        for dtype, budgets in c["forecast"].items():
            for budget, v in budgets.items():
                r = predict(
                    dict(
                        shape_spec(*c["shape"]), kv_dtype=dtype, service_model="compact"
                    ),
                    sm_budget=int(budget),
                )
                assert r["core_us"] == pytest.approx(v["core"])
    for c in verified(GATED)["rows"]:
        r = predict(
            dict(shape_spec(*c["shape"]), boundary="gated_module", fork_model="shared")
        )
        assert r["latency_us"] == pytest.approx(c["fork_us"])


def test_target_scenarios_and_single_query_dispatch():
    s = dict(shape_spec(4, 64, 8192), boundary="module")
    for target in ("dv100p", "dv105"):
        r = predict(dict(s, target_spec=target))
        lo, hi = r["scenario_us"]
        assert 0 < lo <= hi and "latency_us" not in r
        assert all(
            r["stage_scenario_us"][k][0] >= v for k, v in r["resource_floor_us"].items()
        )
    c = dict(
        shape_spec(1, 32, 1),
        boundary="module",
        kv_dtype="fp8",
        phase="context",
        prefill_compute_dtype="fp8",
    )
    r = predict(c)
    assert (
        r["latency_us"]
        == predict(dict(c, phase="generation", prefill_compute_dtype="bf16"))[
            "latency_us"
        ]
    )
    assert (
        predict(dict(c, requests=[dict(id="x", query_tokens=1, past_tokens=32)]))[
            "status"
        ]
        == "unsupported"
    )
    with pytest.raises(ValueError):
        predict(dict(s, target_spec="unpublished"))
    with pytest.raises(ValueError):
        predict(s, sm_budget=32)
    with pytest.raises(ValueError):
        predict(dict(s, requests=s["requests"] * 2))


def test_primary_module_evidence_requires_local_runtime():
    from harness.validation import mla_local

    lock = verified(LOCK)
    raw = verified(mla_local.LOCAL_RAW)
    assert mla_local.score_data(lock, raw)["cohorts"] == 15
    # An old-runtime row must fail even if it uses the same geometry and timing schema.
    raw["rows"][0] = dict(raw["rows"][0], vllm="0.24.0")
    with pytest.raises(ValueError, match="0.32"):
        mla_local.score_data(lock, raw)


def test_default_local_module_forecast_and_disjoint_geometry():
    from harness.suites.mla_local import PRIMITIVES, SUITE, geometry
    from harness.validation.mla_local_module import FORECAST

    old, prim, panel, frozen = map(verified, (LOCK, PRIMITIVES, SUITE, FORECAST))
    fresh = set(map(geometry, panel["rows"]))
    assert len(fresh) == 48 and fresh.isdisjoint(
        map(geometry, old["rows"] + prim["rows"])
    )
    assert panel["id"] == frozen["suite_id"] and panel["rows"] == frozen["rows"]
    for c in panel["rows"]:
        request = spec(c, "b200")
        del request["projection_protocol"]
        result = predict(request)
        assert result["profile_id"] == frozen["module_profile_id"]
        assert result["runtime_profile"] == "vllm_032"
        assert result["gemm_profile_id"]
        assert sum(result["service_us"].values()) == pytest.approx(result["latency_us"])


def test_worker_module_keeps_execution_and_page_layout_explicit():
    from harness.suites.mla_worker_module import PANEL, geometry
    from harness.validation.mla_local_module import FORECAST as ISOLATED_FORECAST
    from harness.validation.mla_worker_module import (
        FORECAST,
        case_spec,
    )

    panel = verified(PANEL)
    isolated = verified(ISOLATED_FORECAST)
    locked = verified(FORECAST)
    assert panel["id"] == locked["suite_id"]
    assert len({geometry(c) for c in panel["rows"]}) == 48
    assert set(map(geometry, panel["rows"])).isdisjoint(map(geometry, isolated["rows"]))
    for c in panel["rows"]:
        request = case_spec(c)
        r = predict(request)
        assert r["page_size"] == 32
        assert r["latency_us"] > 0
        assert sum(r["service_us"].values()) == pytest.approx(r["latency_us"])
    with pytest.raises(ValueError, match="32-token"):
        predict(dict(request, page_size=64))
    scenario = predict(dict(request, target_spec="dv105"))
    assert scenario["status"] == "scenario"
    assert 0 < scenario["scenario_us"][0] <= scenario["scenario_us"][1]


def test_worker_decode_uses_independent_measurement_cases():
    from harness.suites.mla_worker_decode import DECODE_PANEL
    from harness.suites.mla_worker_module import PANEL, geometry
    from harness.validation.mla_worker_decode import DECODE_LOCK
    from harness.validation.mla_worker_module import case_spec

    cases = verified(DECODE_PANEL)
    lock = verified(DECODE_LOCK)
    assert lock["suite_id"] == cases["id"]
    assert set(map(geometry, cases["rows"])).isdisjoint(
        map(geometry, verified(PANEL)["rows"])
    )
    for case in lock["rows"]:
        r = predict(case_spec(case))
        assert r["decode_profile_id"] == lock["decode_profile_id"]
        assert sum(r["service_us"].values()) == pytest.approx(r["latency_us"])
        assert ("core_reduction" in r["service_us"]) == (case["b"] >= 3)
        assert ("output_quant" in r["service_us"]) == (case["gemm"] != "bf16")
        assert r["service_us"]["output_proj"] > 0
