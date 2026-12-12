"""Verify every archived worker forecast affected by the removal of comparison fields."""

import json

import pytest

from attention_sim.hardware.resource import load_resource
from harness.validation import m7, worker_mla, worker_mla_expanded, worker_mla_fp8
from harness.validation import worker_paged_decode, worker_paged_fp8
from harness.validation.evidence import REPLAYS, matches_source


def forecasts(name, lock, row):
    b, length = row["b"], row["p"] + 1
    frozen = lock["predictions"][row["id"]]
    if name == "worker_paged":
        yield worker_paged_decode.worker_paged, worker_paged_decode.spec(b, length), lock["profile"], frozen
    elif name == "worker_mla_expanded":
        spec = worker_mla_expanded.spec(b, row["q"], row["p"])
        yield worker_mla_expanded.mla, spec, lock["profile"], frozen["resource"]
    elif name == "worker_mla":
        for key in ("core", "kv_update"):
            yield worker_mla.mla, worker_mla.spec(b, length, boundary=key), lock["profile"], frozen[key]
    else:
        kind = row["cache"]
        mla = name == "worker_mla_fp8"
        panel = worker_mla_fp8 if mla else worker_paged_fp8
        model = panel.fp8 if kind == "fp8" else panel.bf16
        build = panel.spec if mla else panel.case_spec
        for key in ("core", "kv_update"):
            expected = frozen["writer" if mla and key == "kv_update" else key]
            if mla and kind == "bf16":
                # The capture tool added the standalone Q conversion to the BF16 control.
                expected = {k: v for k, v in expected.items() if k not in {"q_core_us", "query_prepare_us"}}
            yield model, build(kind, b, length, boundary=key), lock["profiles"][kind], expected


@pytest.mark.parametrize(
    "name",
    [
        "worker_paged",
        "worker_paged_fp8",
        "worker_mla",
        "worker_mla_expanded",
        "worker_mla_fp8",
        "closure",
    ],
)
def test_frozen_worker_values_without_legacy_predictions(name):
    if name == "closure":
        path = m7.RAW / "closure/paged.json"
    else:
        path = m7.REPORTS / name / ("confirmation_frozen.json" if name == "worker_paged" else "frozen.json")
    lock = m7.read(path)
    assert lock["id"] in json.loads(REPLAYS.read_text())
    assert not matches_source(lock, "unknown")
    hw = load_resource()
    for row in lock["rows"]:
        for model, spec, profile, expected in forecasts(name, lock, row):
            predicted = model.predict(spec, hw, profile)
            assert json.loads(json.dumps(predicted)) == {
                k: v for k, v in expected.items() if k not in {"legacy", "legacy_worker_us"}
            }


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
