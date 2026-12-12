import pytest

from attention_sim import Options, predict as predict_resource


def predict(ratio, past, *, requests=None, **kw):
    request_rows = requests if requests is not None else [dict(id=str(i), past_tokens=p) for i, p in enumerate(past)]
    spec = dict(family="deepseek_v41", boundary="core", compress_ratio=ratio, requests=request_rows)
    return predict_resource(dict(spec, **kw), options=Options(model="resource", trace=True))


def test_swa_tile_boundary_and_physical_pool():
    one = predict(0, [63])
    two = predict(0, [64])
    assert one["backend"] == "FLASHMLA_MEGA_ATTN_DSV41"
    assert one["geometry"]["tiles"] == (1,)
    assert two["geometry"]["tiles"] == (2,)
    assert two["geometry"]["window_payload_bytes"] == 65 * 528
    assert two["geometry"]["touched_pages"] == [3]
    assert two["service_us"]["map_indices"] == 0
    assert two["latency_us"] > one["latency_us"]


def test_compressed_tiles_keep_window_capacity_and_graph_padding():
    result = predict(2, [0, 1, 129], execution="vllm_worker")
    assert result["variant"] == "c2"
    assert result["geometry"]["graph_batch"] == 4
    assert result["geometry"]["valid_selected"] == (0, 1, 65)
    assert result["geometry"]["tiles"] == (2, 3, 4, 2)
    assert result["geometry"]["compressed_payload_bytes"] == 66 * 288
    assert result["launch"]["fused"] == (4, 1, 1)
    assert result["trace"][-1]["start_us"] == pytest.approx(result["service_us"]["map_indices"])
    assert result["latency_us"] == pytest.approx(sum(result["service_us"].values()))


def test_physical_pages_and_selection_can_be_supplied():
    req = dict(id="one", past_tokens=511, selected_indices=[1, 129, 510],
               compressed_pages=[12, -1, 30, 41])
    bad = predict(1, (), requests=[req])
    assert bad["status"] == "unsupported"
    req["compressed_pages"][1] = 19
    result = predict(1, (), requests=[req])
    assert result["index_source"] == "explicit"
    assert result["geometry"]["valid_selected"] == (3,)
    assert result["geometry"]["touched_pages"][1] == 3
    assert result["geometry"]["kv_unique_sector_bytes"] <= result["geometry"]["kv_requested_sector_bytes"]
    req["selected_indices"] = [1, 1]
    assert predict(1, (), requests=[req])["status"] == "unsupported"


def test_cache_control_and_scope():
    hot = predict(1, [129, 1031])
    cold = predict(1, [129, 1031], cache="cold")
    assert hot["geometry"] == cold["geometry"]
    assert cold["latency_us"] > hot["latency_us"]
    assert predict(2, [129], target_spec="b300")["status"] == "scenario"
    assert predict(2, [8192])["status"] == "unsupported"
