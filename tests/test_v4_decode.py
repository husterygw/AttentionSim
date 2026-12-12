import pytest

from attention_sim.runtime import predict
from harness.validation.v4_decode import spec


@pytest.mark.parametrize("variant", ["swa", "hca"])
def test_visible_entries_and_page_layout(variant):
    past = [0, 63, 126, 127, 128, 254, 255, 256, 65535, 65663]
    r = predict(spec(variant, past))
    total = pages = comp_pages = 0
    for i, last in enumerate(past):
        positions = range(max(0, last - 127), last + 1)
        commits = [k for k in range(127, last + 1, 128)] if variant == "hca" else []
        assert r["window_entries"][i] == len(positions)
        assert r["committed_entries"][i] == len(commits)
        pages += len({p // 64 for p in positions})
        comp_pages += len({j // 2 for j in range(len(commits))})
        total += len(positions) + len(commits)
    assert (
        r["swa_pages_touched"] == pages and r["compressed_pages_touched"] == comp_pages
    )
    assert r["head_entry_pairs"] == 64 * total
    assert r["sink_terms"] == len(past) * 64
    assert (
        r["qk_pv_flops"] == 2048 * 64 * total
        and r["data_scale_payload_bytes"] == 584 * total
    )
    assert r["core_us"] == pytest.approx(r["service_us"]["main"] + r["service_us"]["combine"] - r["service_us"]["pdl_overlap"])


def test_dispatch_uses_allocated_index_width_and_ragged_lengths():
    for past, route in [(65662, "direct"), (65663, "split")]:
        r = predict(spec("hca", [0, past]))
        assert r["dispatch"] == route
        assert r["splits_per_request"][0] == 1
        assert (r["splits_per_request"][1] > 1) == (route == "split")
    assert predict(spec("swa", [1048575]))["dispatch"] == "direct"


def test_scope():
    for s in [
        dict(spec("hca", [0]), q_heads=128),
        spec("unknown", [0]),
        spec("hca", [-1]),
        dict(
            spec("swa", [0]),
            requests=[{"id": "x", "query_tokens": 0, "past_tokens": 0}],
        ),
    ]:
        assert predict(s)["status"] == "unsupported"
    assert predict(spec("swa", [1048576]))["status"] == "unsupported"
