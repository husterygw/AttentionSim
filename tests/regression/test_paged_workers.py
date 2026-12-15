"""Confirm each supported paged decode uses the packaged services."""
import json
import pytest

from attention_sim import predict
from harness.validation.worker_paged_fp8 import case_spec
from harness.validation.worker_mla import spec


@pytest.mark.parametrize("dtype",["bf16","fp8"])
@pytest.mark.parametrize("b",[1,4,8,16])
def test_native_paged_decode(dtype,b):
    result=predict(case_spec(dtype,b,4097))
    assert result["status"]=="estimated"
    assert result["latency_us"]>0
    assert result["traffic"]["kv_requested_bytes"]>0


def test_native_mla_decode():
    assert predict(spec(4,500))["status"]=="estimated"


def test_replay_rejects_unregistered_source_or_changed_prediction():
    from harness.validation import v4_weights
    from harness.validation.evidence import matches_forecast

    frozen = json.loads(v4_weights.LOCK.read_text())
    current = v4_weights.freeze()
    assert matches_forecast(frozen, current)
    assert not matches_forecast(frozen, dict(current, model_sha256="unknown"))
    assert not matches_forecast(frozen, dict(current, cases=current["cases"][:-1]))


def test_new_forecast_hashes_the_public_engine_and_preserves_the_prediction():
    from attention_sim.hardware.loader import digest
    from harness.validation.evidence import forecast_digest

    rows = [(1, {"engine": "resource", "latency_us": 4.0})]
    expected = digest(rows)
    assert forecast_digest(rows) == expected
    assert forecast_digest(rows, "unknown") == expected
    assert digest(rows) == expected
