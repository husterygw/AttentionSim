import pytest
from harness.suites.mla_chunk import build, CAT
from harness.validation.mla_eval import verified
from attention_sim.runtime import predict
from attention_sim.schedules.mla_chunk import history_chunks


def test_packing_across_non_aligned_requests():
    assert history_chunks(3, 81, 128) == [
        dict(first=0, starts=[0], lengths=[81]),
        dict(first=1, starts=[0], lengths=[81]),
        dict(first=2, starts=[0], lengths=[81]),
    ]
    assert history_chunks(2, 193, 256) == [
        dict(first=0, starts=[0], lengths=[193]),
        dict(first=1, starts=[0], lengths=[193]),
    ]
    chunks = history_chunks(3, 129, 256)
    assert chunks == [
        dict(first=0, starts=[0, 0], lengths=[129, 64]),
        dict(first=1, starts=[64, 0], lengths=[65, 129]),
    ]
    assert history_chunks(1, 521, 256)[-1]["starts"] == [512]
    with pytest.raises(ValueError):
        history_chunks(2, 17, 103)


def test_public_chunk_boundaries_and_suite():
    assert build() == verified(CAT / "chunk.json")
    spec = dict(
        family="mla",
        q_heads=8,
        requests=[dict(id="s", past_tokens=517, query_tokens=137)],
        workspace_tokens=256,
    )
    pred = predict(dict(spec, boundary="forward_mha"))
    assert pred["latency_us"] == pred["forward_mha_us"]
    assert pred["total_us"] > pred["forward_mha_us"] > pred["core_us"] > 0
    assert pred["geometry"]["history_pairs"] == 8 * 517 * 137
    assert pred["geometry"]["new_pairs"] == 8 * 137 * 138 // 2
    assert pred["service_us"]["partial_merge"] > 0
    cache = predict(dict(spec, kv_dtype="fp8", kv_scale=0.25))
    assert cache["core_us"] == pred["core_us"]
    for key in ("cache_write_bytes", "history_cache_bytes"):
        assert cache["geometry"][key] * 2 == pred["geometry"][key]
    options = dict(spec, kv_dtype="fp8_e4m3", prefill_compute_dtype="fp8")
    low = predict(dict(options, boundary="total"))
    assert low["schedule"]["history"][0]["grid"] == [1, 8, 1]
    assert low["schedule"]["history"][-1]["issued_kv_tiles"] == 8
    assert low["latency_us"] == low["total_us"] > low["forward_mha_us"] > low["core_us"]
    assert low["service_us"]["history_latent_cast"] > 0
    assert predict(dict(options, kv_scale=0.25))["status"] == "unsupported"
    with pytest.raises(ValueError):
        predict(dict(spec, kv_dtype="bf16", prefill_compute_dtype="fp8"))
    for invalid in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            predict(dict(options, kv_scale=invalid))


def test_paired_precision_forecast_replay():
    from harness.validation.mla_chunk_precision import freeze
    from harness.suites.mla_suite import ROOT

    assert freeze(CAT / "chunk.json") == verified(
        ROOT / "reports/b200/mla/chunk_precision_frozen.json"
    )
