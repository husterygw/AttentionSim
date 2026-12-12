import pytest
from attention_sim.runtime import predict
from attention_sim.paths.mla.prefill import shape_spec
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import RAW, REPORT, SUITE, catalog
from harness.validation.mla_prefill_precision import freeze, score


def test_precisions_and_boundaries():
    spec = shape_spec(2, 8, 257)
    bf = predict(spec)
    cache = predict(dict(spec, kv_dtype="fp8"))
    low = predict(
        dict(spec, kv_dtype="fp8_e4m3", prefill_compute_dtype="fp8", boundary="total")
    )
    assert cache["core_us"] == bf["core_us"] and cache["route"] == bf["route"]
    assert cache["cache_write_bytes"] == bf["cache_write_bytes"] // 2
    assert cache["boundary_us"]["convert"] == 0
    assert low["schedule"]["grid"] == [2, 8, 2] and low["schedule"][
        "issued_kv_tiles"
    ] == 16 * (2 + 3)
    times = low["boundary_us"]
    assert (
        low["latency_us"]
        == times["total"]
        == times["prepare_core"] + times["kv_update"]
    )
    assert times["prepare_core"] > low["core_us"]
    with pytest.raises(ValueError):
        predict(dict(spec, prefill_compute_dtype="fp8"))
    assert (
        predict(dict(spec, requests=[dict(id="a", past_tokens=1, query_tokens=2)]))[
            "geometry"
        ]["history_pairs"]
        == 16
    )


def test_paired_replay(tmp_path):
    cfg = verified(SUITE / "prefill_precision.json")
    assert (
        cfg["shared"] == 904
        and cfg["holdout"] == verified(SUITE / "prefill_nonsplit.json")["holdout"]
    )
    assert len({tuple(s) for s in cfg["holdout"]} & catalog().keys()) == 48
    lock = tmp_path / "lock.json"
    freeze(lock)
    assert lock.read_bytes() == (REPORT / "prefill_precision_frozen.json").read_bytes()
    out = tmp_path / "score.json"
    score(lock, RAW / "prefill_precision_holdout.json", out)
    assert out.read_bytes() == (REPORT / "prefill_precision_score.json").read_bytes()
