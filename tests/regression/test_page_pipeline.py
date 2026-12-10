import json
from harness.frozen import check_forecast
from pathlib import Path
from tempfile import TemporaryDirectory
from attention_sim.problem import from_shape
from attention_sim.runtime import predict
from harness.validation.page_pipeline_eval import DATA, PROFILE, SUITE, LOCK, forecasts
from harness.calibration.page_pipeline_probe import build
from harness.suites.page_pipeline_suite import generate


def read(path):
    return json.loads(Path(path).read_text())


def test_selection_probe_rebuild_and_prediction_lock():
    suite = read(SUITE)
    assert generate() == suite
    sh = [
        tuple(r["shape"])
        for k in ("holdout", "interventions", "controls")
        for r in suite[k]
    ]
    assert len(sh) == len(set(sh)) == 96
    assert sum(r["shape"][2] == 1 for r in suite["holdout"]) == 4
    with TemporaryDirectory() as d:
        dest = Path(d) / "profile.json"
        build(DATA / "ring.csv.gz", DATA / "issue.json", dest)
        assert dest.read_bytes() == PROFILE.read_bytes()
    check_forecast(LOCK, forecasts(SUITE, PROFILE), ("sources",))


def test_frozen_time_and_both_budget_endpoints():
    frozen = read(LOCK)
    for r in frozen["rows"] + frozen["interventions"]:
        spec = from_shape(r["shape"])
        if r["window"]:
            spec["window"] = r["window"]
        if "point" in r:
            pred = predict(spec, decode_io_profile=PROFILE)
            assert pred["core_us"] == r["point"]["new"]
            assert pred["combined_us"] == r["point"]["new_combined"]
        else:
            for p, b in zip(r["points"], r["budgets"]):
                pred = predict(spec, sm_budget=b, decode_io_profile=PROFILE)
                assert pred["schedule_comparison"]["core_us"] == p["new"]
    fp = dict(from_shape([16, 16, 2, 1, 32767]), kv_dtype="fp8")
    assert predict(fp, decode_io_profile=PROFILE) == predict(fp)


def test_promotion_is_scoped_to_two_and_four_splits():
    frozen = read(LOCK)
    for r in frozen["rows"] + frozen["interventions"]:
        spec = from_shape(r["shape"])
        if r["window"]:
            spec["window"] = r["window"]
        if "point" in r:
            assert predict(spec)["core_us"] == r["point"]["new"]
        else:
            for p, b in zip(r["points"], r["budgets"]):
                result = predict(spec, sm_budget=b)["schedule_comparison"]
                key = "new" if r["cohort"] == "interventions" else "old"
                assert result["core_us"] == p[key]
                if p["diagnostics"] and key == "new":
                    assert result["page_diagnostics"]["split_tiles"] > 0
