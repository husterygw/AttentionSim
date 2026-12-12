from pytest import approx

from attention_sim import Options, predict
from attention_sim.paths.deepseek_v4.csa_indexer import geometry

OPTIONS = Options(model="resource")


def spec(*past, **fields):
    return dict(family="deepseek_v4", variant="csa", boundary="indexer",
                requests=[dict(id=str(i), past_tokens=n, query_tokens=1) for i, n in enumerate(past)], **fields)


def test_csa_indexer_uses_compressed_lengths_and_counts_padded_output():
    r = predict(spec(2, 3, 2046, 2047, 2051, cache_dtype="fp8_e4m3", topk=512), options=OPTIONS)
    assert r["geometry"]["candidates"] == [0, 1, 511, 512, 513]
    assert r["geometry"]["selected"] == [0, 1, 511, 512, 512]
    assert r["launch"]["topk"] == [5, 8, 1]
    assert r["traffic"]["index_output_bytes"] == 5 * 512 * 4
    assert r["latency_us"] == approx(sum(r["service_us"].values()))


def test_csa_raw_history_bound_selects_the_native_persistent_kernel():
    assert geometry([98303] * 64, 148)["topk_kernel"] == "cooperative"
    assert geometry([98302] * 65, 148)["topk_kernel"] == "filtered"
    sampled = geometry([98303] * 65, 148)
    assert sampled["topk_kernel"] == "sampled"
    assert sampled["candidates"][0] == 24576
    assert sampled["selector_grid"] == [65, 1, 1]


def test_empty_csa_scan_has_no_cache_refill_and_limits_are_explicit():
    hot = predict(spec(2), options=OPTIONS)
    cold = predict(spec(2, cache="cold"), options=OPTIONS)
    assert hot["geometry"]["issued_tensor_flops"] == 0
    assert cold["service_us"] == hot["service_us"]
    assert cold["traffic"]["index_hbm_read_bytes"] == 0
    assert predict(spec(262144), options=OPTIONS)["status"] == "unsupported"
    assert predict(spec(10, topk=2048), options=OPTIONS)["status"] == "unsupported"
