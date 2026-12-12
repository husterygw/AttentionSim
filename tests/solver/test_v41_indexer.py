import pytest

from attention_sim import Options, predict
from attention_sim.paths.deepseek_v41.indexer import shape
from attention_sim.state.transaction import StateStore
from microbench.v41_indexer import spec


def test_v41_reindex_uses_published_blocks_and_reuses_the_new_index():
    store = StateStore()
    tx = store.begin("a", "c1")
    full = tx.full(32, [1, 2, 9])
    tx.publish_candidates(full, [0, 1, 3], 8)
    reindexed = tx.reindex(full, [7, 11, 25], candidate_view=full)
    assert reindexed.epoch == full.epoch
    assert reindexed.index_epoch != full.index_epoch
    assert tx.reuse(reindexed) == reindexed
    with pytest.raises(ValueError, match="parent candidates"):
        tx.reindex(full, [17], candidate_view=full)
    tx.commit(1)
    assert store.begin("a", "c1").candidate_blocks(full) == (8, (0, 1, 3))
    with pytest.raises(ValueError, match="unrelated"):
        store.begin("b", "c1").reuse(reindexed)


def test_v41_rejected_candidate_versions_do_not_cross_the_commit_boundary():
    store = StateStore()
    tx = store.begin("a", "c1")
    accepted = tx.full(10, [0, 1])
    tx.publish_candidates(accepted, [0, 1], 8)
    rejected = tx.full(11, [0, 1])
    tx.publish_candidates(rejected, [0, 1], 8)
    rejected_index = tx.reindex(rejected, [0, 9], candidate_view=rejected)
    tx.commit(1)
    tx = store.begin("a", "c1")
    assert tx.candidate_blocks(accepted) == (8, (0, 1))
    for view in (rejected, rejected_index):
        with pytest.raises(ValueError, match="stale"):
            tx.reuse(view)
    next_full = tx.full(11, [0, 1])
    with pytest.raises(ValueError, match="parent candidates"):
        tx.reindex(next_full, [0, 9], candidate_view=accepted)


def test_v41_candidate_capacity_and_indexer_reuse_geometry():
    s = spec(1, "reindex", (16385,))
    c = shape(s)
    assert len(c.candidates[0]) == 2048 and c.candidates[0][-1] == 2048
    result = predict(s, options=Options(model="resource", trace=True))
    assert result["geometry"]["compressed_visible"] == (16385,)
    assert result["geometry"]["eligible"] == (16377,)
    assert [x["stage"] for x in result["trace"]] == ["clear", "scan", "mask_candidates", "topk"]
    s["requests"][0]["candidate_blocks"] = list(range(2048))
    with pytest.raises(ValueError, match="newest block"):
        shape(s)

    s = spec(2, "reuse", (9,))
    s["requests"][0]["selected_indices"] = [2, 1, 0, 3, -1]
    result = predict(s, options=Options(model="resource", trace=True))
    assert result["latency_us"] == 0
    assert result["selected_indices"] == ((2, 1, 0, 3),)
    assert result["service_us"] == {} and result["trace"] == []
    assert result["geometry"]["index_scan_requested_bytes"] == 0
    s["requests"][0]["selected_indices"] = [2, 1, -1]
    assert predict(s, options=Options(model="resource"))["status"] == "unsupported"
