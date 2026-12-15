"""Re-score deployed worker projections independently of the historical forecasts."""

import json

import pytest

pytest.importorskip("gemm_sim")

from harness.validation.projection_release import OUT, report
from attention_sim.microarch.projections import worker_profile


def test_current_resource_and_runtime_reports():
    current = report()
    assert json.loads(json.dumps(current)) == json.loads(OUT.read_text())
    assert current["latency_passed"]
    assert current["delta"]["overall"]["n"] == 856
    assert sum(panel["n"] for panel in current["delta"]["fresh"].values()) == 48
    assert sum(panel["n"] for panel in current["v4"].values()) == 96
    assert len(current["runtime_examples"]) == 55
    for row in current["runtime_examples"].values():
        assert 0 < row["critical"] <= row["service"] <= 17
        assert row["by_source"]["gemm_projection"] > 0


def test_current_parameter_budget():
    panels = json.loads(OUT.with_name("current_parameters.json").read_text())
    assert {"rm21", "speculative", "worker_mla_expanded", "v41_replay", "v4_worker_module"} <= panels.keys()
    for panel in panels.values():
        for row in panel["examples"].values():
            assert row["critical"] <= row["service"] <= 17
        for row in panel.get("all_cases", {}).values():
            assert row["maximum"] <= 21


@pytest.mark.parametrize("sku", ["dv100p", "dv105", "b300"])
def test_projection_scenario_keeps_source(sku):
    p = worker_profile(sku)
    assert p["sku"] == sku
    assert p["source_id"] == worker_profile()["id"]


@pytest.mark.parametrize("family,phase,past,q", [("gdn", "chunk", 256, 385), ("kda", "decode", 80, 1)])
def test_same_worker_through_public_surfaces(tmp_path, family, phase, past, q):
    from attention_sim import predict
    from attention_sim.cli import main
    from attention_sim.runtime import predict as runtime
    from attention_sim.session import PredictionSession

    spec = dict(family=family, phase=phase, boundary="module", execution="vllm_worker",
                requests=[dict(id="r", past_tokens=past, query_tokens=q)])
    path, output = tmp_path / "request.json", tmp_path / "result.json"
    path.write_text(json.dumps(spec))
    expected = predict(spec)["latency_us"]
    assert runtime(spec)["latency_us"] == expected
    session = PredictionSession()
    assert session.predict(spec)["latency_us"] == session.predict(spec)["latency_us"] == expected
    assert session.cache_info().hits == 1
    for backend in ("vllm", "resource"):
        main(["predict", "--problem", str(path), "--backend", backend, "--out", str(output)])
        assert json.loads(output.read_text())["latency_us"] == expected


def test_runtime_full_panel_and_dsa_holdout():
    from harness.validation.m7 import RAW, read

    ranges = json.loads(OUT.with_name("runtime_parameters.json").read_text())
    assert len(ranges) == 57
    assert sum(r["n"] for r in ranges.values()) == 1361
    for row in ranges.values():
        assert 0 < row["critical"][0] <= row["service"][0]
        assert row["critical"][-1] <= row["service"][-1] <= 18
        assert row["service"][-1] <= row["distinct_fields"]
    assert ranges["dsa/decode"]["service"][-1] == 15
    old = read(RAW.parent / "dsa/prefill_module_holdout.json")
    prior = {tuple(x["shape"]) for x in old["rows"] if x["mode"] == "full"}
    measured = read(RAW / "dsa_full/measured.json")
    shapes = {tuple(x["shape"]) for x in measured["rows"]}
    assert len(shapes) == 26 and shapes & prior == {(1, 4096), (2, 4096)}


def test_fa4_shares_rates_and_replays_identity():
    from math import isclose
    from attention_sim import Options, predict
    from attention_sim.hardware.migration.resource import adapt, run
    from attention_sim.hardware.migration.worker import target_specs
    from attention_sim.hardware.resource import dense_profile
    from attention_sim.paths.mla import worker_expanded
    from harness.validation.worker_mla_expanded import spec

    source = dense_profile()
    rates = worker_expanded.release_profile(source)["services"]
    assert {"fa4_128", "fa4_256"} <= rates.keys()
    assert not any(k.startswith(("current_", "history_")) for k in rates)
    src = target_specs()["b200"]
    opts = Options(model="resource")
    for kv in ("bf16", "fp8_e4m3"):
        request = dict(spec(2, 383, 2272, boundary="core"), kv_dtype=kv)
        base = predict(request, options=opts)
        for policy in ("preserve_efficiency", "cap_sustained_rate"):
            hw, ratios = adapt(source, src, src, policy)
            target = run(request, hw, ratios, base, opts)
            assert isclose(target["latency_us"], base["latency_us"], rel_tol=1e-12)


def test_auxiliary_roofline():
    from attention_sim.microarch.auxiliary import vector

    hw = dict(parameters=dict(launch=1, vector=2, hbm_peak=100, scalar=200))
    assert vector(1, profile=hw) == 3
    assert vector(400, profile=hw) == 5
    assert vector(400, 1000, profile=hw) == 6


def test_published_metrics_are_current():
    from harness.validation.simplification import OUT as document, render

    assert render() == document.read_text()
