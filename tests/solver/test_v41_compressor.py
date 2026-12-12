from attention_sim import Options, predict
from microbench.v41_compressor import spec


def estimate(problem):
    return predict(problem, options=Options(model="resource", trace=True))


def test_v41_c2_publish_uses_active_rows_and_padded_launch_rows():
    p = estimate(spec(2, (126, 127, 128), "vllm_worker"))
    g = p["geometry"]
    assert g["graph_batch"] == 4
    assert g["published_records"] == (None, 63, None)
    assert g["visible_compressed"] == (63, 64, 64)
    assert g["launch_ctas"] == {"save": 6, "main_store": 4, "index_store": 4}
    assert p["traffic"]["state_writes"] == 3*4096
    assert p["traffic"]["main_payload_writes"] == 288
    assert p["traffic"]["index_payload_writes"] == 132
    stages = {x["stage"]: x for x in p["trace"]}
    assert stages["rope_nvfp4_store"]["start_us"] == stages["bf16_index_k_projection"]["start_us"]
    assert stages["publish_ready"]["start_us"] >= stages["norm_rope_fp8_index_store"]["end_us"]


def test_v41_c2_zero_publish_still_issues_bf16_wk_and_c1_has_no_ring():
    u = estimate(spec(2, (126, 128)))
    assert u["route"] == "c2_state"
    assert u["traffic"]["state_writes"] == 8192
    assert u["traffic"]["index_payload_writes"] == 0
    assert u["geometry"]["wk_issued_flops"] == 2*2*512*128
    assert u["service_us"]["wk"] > 0
    c1 = estimate(spec(1, (127, 128)))
    assert c1["geometry"]["published_records"] == (127, 128)
    assert c1["traffic"]["state_writes"] == 0
    assert c1["traffic"]["main_payload_writes"] == 576


def test_v41_compressor_requires_the_audited_full_layer_contract():
    p = spec(1, (127,))
    assert estimate(dict(p, mode="reuse"))["status"] == "unsupported"
    assert estimate(dict(p, target_spec="b300"))["status"] == "unsupported"
    assert estimate(spec(2, (8192,)))["status"] == "unsupported"
