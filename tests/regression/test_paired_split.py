import json
from harness.frozen import check_forecast
from tempfile import TemporaryDirectory
from pathlib import Path

from attention_sim.runtime import predict
from attention_sim.problem import from_shape
from harness.validation.paired_split_eval import forecast, LOCK, SUITE, CAL, RAW
from harness.calibration.paired_split_probe import build
from harness.suites.paired_split_suite import generate
from harness.validation.paired_split_diagnostic import diagnostic


def read(path):
    return json.loads(Path(path).read_text())


def test_independent_calibration_and_suite():
    suite = read(SUITE)
    assert generate() == suite
    shapes = [
        tuple(r["shape"]) for name in ("holdout", "interventions") for r in suite[name]
    ]
    assert len(shapes) == len(set(shapes)) == 72
    assert [
        sum(r["shape"][2] == 1 for r in suite[k]) for k in ("holdout", "interventions")
    ] == [24, 2]
    with TemporaryDirectory() as temp:
        out = Path(temp) / "rebuilt.json"
        build(RAW / "paired_pages.csv.gz", out)
        assert out.read_bytes() == CAL.read_bytes()
        diag = Path(temp) / "diag.json"
        diagnostic(RAW / "paired_pages.csv.gz", out, diag)
        result = read(diag)
        assert result["id"] == read(CAL)["id"]
        assert [(t["groups"], t["q_tile"], t["splits"]) for t in result["targets"]] == [
            (64, 16, 2),
            (32, 32, 4),
        ]
        assert all(t["eligible"] for t in result["targets"])
    check_forecast(LOCK, forecast(), ("source_sha256",))


def test_explicit_candidate_matches_frozen_latency_and_direction():
    for case in read(LOCK)["interventions"]:
        spec = from_shape(case["shape"])
        if case["window"]:
            spec["window"] = case["window"]
        for budget, point in zip(case["budgets"], case["points"]):
            pred = predict(spec, sm_budget=budget, decode_io_profile=CAL)
            assert pred["schedule_comparison"]["core_us"] == point["candidate"]["core"]
            assert pred["combined_us"] == pred["core_us"] + pred["update_us"]
        fp8 = dict(spec, kv_dtype="fp8")
        assert predict(fp8, decode_io_profile=CAL) == predict(fp8)


def test_paired_profile_matches_frozen_core_and_preserves_baseline():
    for case in read(LOCK)["rows"]:
        spec = from_shape(case["shape"])
        if case["window"]:
            spec["window"] = case["window"]
        plan = predict(spec, decode_io_profile=CAL)
        assert plan["core_us"] == case["point"]["candidate"]["core"]
        assert plan["io_profile_id"] == read(CAL)["id"]
        assert (
            predict(spec, decode_io_profile="baseline")["core_us"]
            == case["point"]["baseline"]["core"]
        )
    eight = from_shape([8, 32, 1, 1, 4095])
    assert predict(eight) == predict(eight, decode_io_profile="baseline")
