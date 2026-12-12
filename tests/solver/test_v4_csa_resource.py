import pytest

from attention_sim import Options, predict


def csa(n, **extra):
    return dict(family="deepseek_v4", variant="csa", boundary="core", phase="decode",
                requests=[dict(id="request", query_tokens=1, past_tokens=n, **extra)])


OPTIONS = Options(model="resource", trace=True)


@pytest.mark.parametrize(("past", "committed", "selected"), ((2, 0, 0), (3, 1, 1), (2046, 511, 511),
                                                            (2047, 512, 512), (2051, 513, 512)))
def test_csa_commit_and_selection_saturation(past, committed, selected):
    r = predict(csa(past), options=OPTIONS)
    assert r["route"] == "csa_direct"
    assert r["geometry"]["committed"] == (committed,)
    assert r["geometry"]["compressed"] == (selected,)
    assert r["launch"] == dict(map_indices=(1, 1, 1), main=(1, 1, 1), combine=None)
    assert r["traffic"]["sink_terms"] == 64
    assert r["latency_us"] == pytest.approx(sum(r["service_us"].values()))
    assert r["trace"][0]["stage"] == "map_indices"


def test_explicit_csa_indices_use_unique_pages_and_guard_committed_range():
    selected = predict(csa(1023, selected_indices=(0, 1, 64, 255)), options=OPTIONS)
    assert selected["index_source"] == "explicit"
    assert selected["geometry"]["compressed"] == (4,)
    assert selected["geometry"]["selected_pages_per_request"] == (3,)
    assert selected["traffic"]["touched_compressed_page_bytes"] == 3 * 37440
    assert selected["traffic"]["issued_fp8_flops"] == 0
    assert selected["traffic"]["map_input_bytes"] == 512 * 4
    for invalid in ((1, 1), (256,), (-1,)):
        assert predict(csa(1023, selected_indices=invalid), options=OPTIONS)["status"] == "unsupported"
    assert predict(dict(csa(1023), topk=1024), options=OPTIONS)["status"] == "unsupported"


def test_csa_cache_control_preserves_work():
    hot = predict(csa(4096), options=OPTIONS)
    cold = predict(dict(csa(4096), cache="cold"), options=OPTIONS)
    assert hot["geometry"] == cold["geometry"]
    assert hot["index_source"] == cold["index_source"] == "synthetic_private_random"
    assert cold["validation_scope"] == "isolated_cache_control"
    assert cold["latency_us"] > hot["latency_us"]
