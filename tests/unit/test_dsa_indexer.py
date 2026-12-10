import pytest
from attention_sim.runtime import predict
from harness.calibration.dsa_indexer import build
from harness.validation.dsa_indexer import PROFILE, RAW, REPORT, spec, freeze
from harness.validation.mla_eval import verified


@pytest.mark.parametrize(
    "batch,length,route",
    [
        (1, 127, "cooperative"),
        (64, 2048, "cooperative"),
        (65, 2049, "persistent"),
        (128, 65536, "persistent"),
    ],
)
def test_visibility_and_route(batch, length, route):
    r = predict(spec(batch, length))
    assert r["geometry"]["selected_per_request"] == min(length, 2048)
    assert r["geometry"]["index_key_bytes"] == batch * length * 132
    assert r["route"]["topk"] == route
    assert r["latency_us"] == sum(r["service_us"].values())
    assert r["service_us"]["scan"] > 0


def test_indexer_scope():
    assert predict(spec(1, 65537))["status"] == "unsupported"
    assert predict(spec(129, 1))["status"] == "unsupported"
    with pytest.raises(ValueError, match="top_k"):
        predict(dict(spec(1, 128), top_k=1024))
    ragged = spec(2, 128)
    ragged["requests"][1]["past_tokens"] += 1
    with pytest.raises(ValueError, match="equal candidate"):
        predict(ragged)


def test_frozen_services_and_predictions():
    assert build(RAW / "primitives.json") == verified(PROFILE)
    assert freeze() == verified(REPORT / "frozen.json")
