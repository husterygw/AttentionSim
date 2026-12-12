import pytest

from attention_sim import Options, predict
from attention_sim.paths.deepseek_v41.replay import layout, requests, work
from harness.calibration.v41_replay import spec
from microbench.v41_replay import SIZES

CFG = dict(threshold=768, graphs=SIZES, subgraphs=list(range(128, 1025, 128)))


def test_prefix_and_cut_are_independent():
    rows = requests(spec([4096], 2048))
    assert rows["0"] == dict(query=2176, past=1920, start=1920, replay=128, end=4096)
    plan = layout(rows, CFG)
    assert plan["kept"] == list(range(2048, 2176))
    jobs = work(rows, plan)
    assert jobs["swa"]["gather"] == [2176]
    assert jobs["c2_full"]["published"] == 1024
    assert jobs["c1_full"]["outer_published"] == 2048
    assert jobs["c1_full"]["published"] == 128
    assert jobs["c1_full"]["gather"] == [255]
    assert jobs["c1_reindex"]["gather"] == [128]
    assert jobs["c1_reindex"]["published"] == jobs["c1_reuse"]["score_pairs"] == 0
    assert work(rows, layout(rows, CFG, control=True))["c1_full"]["published"] == 2048


def test_graph_threshold_uses_padded_tokens_and_per_request_kept_lengths():
    assert layout(requests(spec([736], 0)), CFG)["graph"] is None
    p = layout(requests(spec([737], 0)), CFG)
    assert (p["padded"], p["graph"]) == (768, 128)
    p = layout(requests(spec([80, 700], 0)), CFG)
    assert p["kept"] == list(range(80)) + list(range(652, 780))
    assert p["graph"] == 256
    p = layout(requests(spec([96] * 8, 0)), CFG)
    assert p["graph"] == 768 and len(p["kept"]) == 768


def test_chunk_does_not_rewind_and_short_hit_is_discarded():
    chunk = requests(spec([8192 + 256], 0))
    assert work(chunk, layout(chunk, CFG))["swa"]["gather"] == [383]
    assert requests(spec([512], 128)) == requests(spec([512], 0))
    assert requests(spec([512], 256))["0"]["query"] == 384


@pytest.mark.parametrize(
    "change",
    [
        dict(prefix_hit_tokens=129),
        dict(query_tokens=True),
        dict(past_tokens=1, prefix_hit_tokens=256),
        dict(query_tokens=0),
    ],
)
def test_reject_invalid_local_hits(change):
    data = spec([512], 0)
    data["requests"][0].update(change)
    with pytest.raises(ValueError):
        requests(data)


def test_replay_api():
    opts = Options(model="resource", trace=True)
    data = spec([4096], 2048)
    p = predict(data, options=opts)
    assert p["status"] == "estimated"
    assert p["latency_us"] == pytest.approx(p["trace"][-1]["end_us"])
    assert p["saved_us"] > 0
    assert p["kv_only_rows"] == p["scheduled_tokens"] == 2176
    assert p["decoder_graph_tokens"] == 128
    assert "c1_reuse.index" not in p["service_us"]
    assert predict(dict(data, target_spec="b300"), options=opts)["status"] == "unsupported"


def test_cache_delta_keeps_physical_rewrites_separate_from_append():
    p = predict(spec([4096], 2048), options=Options(model="resource", trace=True))
    assert p["cache_delta"]["0"] == dict(
        swa_rebuild=[1920, 2048], c1_append=[2048, 4096], c2_append=[1024, 2048], c1_rewrite=[3968, 4096]
    )
    assert p["layers"]["c1_reuse"]["main_source"] == "c1_full"
    assert p["layers"]["c1_reuse"]["index_source"] == "c1_reindex"
    assert p["layers"]["c2_full"]["ring_write_bytes"] == 8 * 4096


def test_mixed_batch_order_and_no_rows_saved():
    opts = Options(model="resource", trace=True)
    p = predict(spec([700, 80], 0), options=opts)
    assert p["request_order"] == ["1", "0"]
    assert p["layers"]["c1_full"]["rows"] == 208
    p = predict(spec([128] * 8, 0), options=opts)
    assert p["saved_us"] < 0 and p["decoder_graph_tokens"] == p["graph_tokens"]


def test_worker_rope_covers_the_capture_limit():
    from harness.collect.worker_attention import model_config
    from microbench.v41_worker_module import case

    cfg = case((1,))
    text = model_config(cfg)["text_config"]
    yarn = text["rope_scaling"]
    assert yarn["original_max_position_embeddings"] * yarn["factor"] >= cfg["capture_max_length"]


def test_archive_topology_rejects_missing_protection_and_extra_publication():
    from harness.calibration.v41_replay import topology

    rows = requests(spec([1024], 512))
    plan = layout(rows, CFG)
    actual = dict(plan, protected_pages=16, evidence={}, native={"samples": [1]})
    for name, job in work(rows, plan).items():
        actual["evidence"][name] = dict(
            gather=job["gather"],
            writes=job["rows"],
            selected=job["selected"],
            main=job["published"],
            index=job["published"],
            main_outer=job["outer_published"],
            index_outer=job["outer_published"],
        )
    topology(rows, plan, actual)
    with pytest.raises(ValueError, match="protected page"):
        topology(rows, plan, dict(actual, protected_pages=0))
    actual["evidence"]["c2_full"]["main"] += 1
    with pytest.raises(ValueError, match="publication"):
        topology(rows, plan, actual)
