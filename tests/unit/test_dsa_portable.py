import pytest

from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.dsa_portable import simulate
from attention_sim.runtime import predict
from harness.validation.dsa_prefill_core import problem


def forecast(n, sku="b200"):
    return predict(dict(problem(1, n), model="portable", target_spec=sku))


def test_pair_capacity_and_target_round_trip():
    b200 = forecast(40)
    dv = forecast(40, "DV100P")
    assert b200["b200_latency_ratio"] == 1
    assert b200["attention_resources"]["clusters"] == 74
    assert dv["attention_resources"]["clusters"] == 40
    assert forecast(41, "dv100p")["latency_us"] > 1.2 * dv["latency_us"]
    assert dv["latency_us"] == sum(dv["service_us"].values())
    assert forecast(40, "dv105")["target_spec"]["memory"] == "LPDDR5X"


def test_physical_bandwidth_reaches_runtime():
    p = read_profile("dsa_portable.json")
    source = p["targets"]["b200"]
    # Distinct private KV alone exceeds even B200 L2.
    lengths = [2048] * 148

    def run(target):
        return simulate(lengths, sum(lengths), 0.0, source, target, p["parameters"])

    slow = dict(source, dram_bytes_s=source["dram_bytes_s"] / 16)
    small = dict(source, l2_bytes=8 * 1024**2)
    assert run(slow)["latency_us"] > 2 * run(source)["latency_us"]
    assert run(small)["fused_dram_bytes"] > run(source)["fused_dram_bytes"]


def test_registered_target_overrides_and_scope():
    result = forecast(3067, {"sku": "dv105", "dense_bf16_flops_s": 600e12})
    assert result["latency_us"] < forecast(3067, "dv105")["latency_us"]
    assert forecast(1536, "dv105")["status"] == "unsupported"
    with pytest.raises(ValueError):
        predict(dict(problem(1, 128), target_spec="dv105"))
    for spec in (
        "other",
        {"sku": "dv105", "sm": 0},
        {"sku": "dv105", "dram_bytes_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            forecast(20, spec)


def test_explicit_locality_and_issued_tiles():
    spec = dict(problem(1, 3), model="portable", target_spec="dv105")
    spec["requests"][0].update(page_table=[5], selected_ids=[[0], [1, 0], [2, 1, 0]])
    result = predict(spec)
    assert result["selection"] == "explicit"
    assert result["geometry"]["near_slot_fraction"] == 1
    assert result["attention_resources"]["issued_flops"] == 3 * 128 * 2 * 128 * (
        576 + 512
    )
