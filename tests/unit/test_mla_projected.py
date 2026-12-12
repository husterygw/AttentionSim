import pytest
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from harness.suites.mla_suite import ROOT, SUITE
from harness.validation.mla_eval import verified
from harness.validation.mla_projected import freeze


def test_projected_decode_partitions_time():
    spec = shape_spec(2, 32, 64)
    bf, low = [
        predict(dict(spec, boundary="projected_decode", kv_dtype=d))
        for d in ("bf16", "fp8")
    ]
    for out, d in ((bf, "bf16"), (low, "fp8")):
        times = out["boundary_us"]
        assert times["core"] == predict(dict(spec, kv_dtype=d))["core_us"]
        assert out["latency_us"] == sum(out["service_us"].values())
        assert out["latency_us"] == pytest.approx(
            times["total"] + times["q_absorb"] + times["v_up"]
        )
        assert out["geometry"]["projected_output_shape"] == [2, 32, 128]
    assert bf["service_us"]["q_absorb"] == low["service_us"]["q_absorb"]
    assert bf["service_us"]["v_up"] == low["service_us"]["v_up"]
    assert (
        predict(dict(spec, q_heads=3, boundary="projected_decode"))["status"]
        == "unsupported"
    )
    spec["requests"][0]["query_tokens"] = 2
    with pytest.raises(ValueError):
        predict(dict(spec, boundary="projected_decode"))


def test_projected_release_lock():
    assert freeze(SUITE / "fp8_decode.json") == verified(
        ROOT / "reports/b200/mla/projected_frozen.json"
    )
