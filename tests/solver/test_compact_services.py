from copy import deepcopy
from math import isclose

import pytest

from attention_sim import Options, predict
from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.deepseek_v41 import replay
from attention_sim.paths.dense import paged
from attention_sim.paths.sm100 import runtime_profile
from harness.calibration import paged_pipeline, v41_replay
from harness.validation import compact_services as audit
from harness.validation.m7 import RAW, read
from harness.validation.worker_paged_fp8 import case_spec


def test_pipeline_is_derived_and_shared_with_worker(monkeypatch):
    waves = runtime_profile()
    table = paged_pipeline.calibrate(waves)
    assert table == read_profile(paged.PIPELINE)
    assert audit.pipeline_report()["128"]["passed"]
    assert not hasattr(paged, "runtime_profile")
    monkeypatch.setattr("attention_sim.paths.sm100.runtime_profile", lambda: pytest.fail("worker read full wave table"))
    for precision in ("bf16", "fp8"):
        for b, tiles in ((1, 16), (4, 4), (8, 2), (16, 1)):

            def run(length):
                return predict(case_spec(precision, b, length), options=Options(model="resource"))

            assert run(tiles * 256)["service_us"]["tensor_online_steady"] == 0
            row = run(tiles * 256 + 1)
            assert row["modeled_active_ctas"] == 128
            assert row["service_us"]["tensor_online_steady"] == pytest.approx(
                table["anchors"]["128"]["online"]
            )


def test_pipeline_transfer_preserves_overlap_and_rejects_stale_anchors():
    rates = dict(online=2.0, pipe=3.0, credit=2.0)
    assert paged.steady_us(0, rates) == 0
    assert paged.steady_us(1, rates) == 2
    assert paged.steady_us(5, rates) == 13
    assert paged.steady_us(5, rates, dict(online=2.0, tile=0.5)) == 20
    with pytest.raises(ValueError, match="incompatible"):
        paged.compact_profile(dict(waves_id="changed"))


def test_paged_scenarios_replay_identity_and_do_not_mutate_source():
    from attention_sim.hardware.migration.resource import adapt
    from attention_sim.hardware.migration.resource import paged as project
    from attention_sim.hardware.migration.worker import target_specs

    hw = load_resource()
    old = deepcopy(hw)
    src = target_specs()["b200"]
    target, r = adapt(hw, src, src, "preserve_efficiency")
    for kind in ("bf16", "fp8"):
        spec = case_spec(kind, 16, 4097)
        base = predict(spec, options=Options(model="resource"))
        same = project(spec, target, r, True)
        assert isclose(same["latency_us"], base["latency_us"], rel_tol=1e-12)
        for device, active in (("b300", 128), ("dv100p", 80), ("dv105", 80)):
            v = predict(dict(spec, target_spec=device), options=Options(model="resource", trace=True))
            assert v["status"] == "scenario"
            assert v["modeled_active_ctas"] == active and v["trace"]
    assert hw == old


def test_shared_replay_rates_are_derived_from_stages_only():
    probes = read(RAW / "v41_replay/probes.json")
    profile = read_profile(replay.PROFILE)
    assert v41_replay.build(probes) == profile
    assert profile["nonzero"] == 16
    assert replay.shared_features("prep", [1, 2, 1, 2, 1, 2]) == ("prep", [1, 2, 2, 4])
    assert replay.shared_features("gather", [1, 2]) == ("transfer", [7, 2])
    assert replay.shared_features("scatter", [1, 8, 2]) == ("transfer", [6, 12])
    probes["rows"][0]["steps"][-1]["native"]["samples"] = [1.0]
    with pytest.raises(ValueError, match="whole-graph"):
        v41_replay.build(probes)


def test_compact_gates_reject_regression_and_unresolved_directions():
    assert audit.latency([10, 10], primitive=True)["passed"]
    assert not audit.latency([15, 15])["passed"]
    assert not audit.direction_summary([], "model")["passed"]
