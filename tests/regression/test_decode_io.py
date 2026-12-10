import json
from harness.frozen import check_forecast
from pathlib import Path
from tempfile import TemporaryDirectory

from attention_sim.problem import from_shape
from attention_sim.runtime import predict
from harness.validation.decode_io_eval import Forecast, forecasts, PROFILE, LOCK, NEW, ROOT
from harness.calibration.decode_io_probe import build
from harness.suites.decode_io_suite import generate


def test_probe_rebuild_and_prediction_lock():
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "profile.json"
        build(ROOT / "data/raw/b200/decode_io.csv.gz", output)
        assert output.read_bytes() == PROFILE.read_bytes()
    assert generate(ROOT) == json.loads(NEW.read_text())
    check_forecast(LOCK, forecasts(), ("source_sha256",))


def test_runtime_and_budget_use_same_frozen_services():
    forecast = Forecast()
    for row in json.loads(LOCK.read_text())["rows"]:
        spec = from_shape(row["shape"])
        if row["window"]:
            spec["window"] = row["window"]
        budget = row["shape"][0] * row["shape"][2] * 2
        actual = predict(spec, sm_budget=budget, decode_io_profile=PROFILE)
        assert actual["core_us"] == row["pred"]["core"]
        assert actual["latency_us"] == actual["core_us"]
        assert actual["combined_us"] == actual["core_us"] + actual["update_us"]
        assert actual["schedule_comparison"]["core_us"] == forecast(row, budget)["core"]
        fp8 = dict(spec, kv_dtype="fp8")
        assert predict(fp8, decode_io_profile=PROFILE) == predict(fp8)
