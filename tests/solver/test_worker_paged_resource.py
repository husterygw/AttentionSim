from attention_sim import Options, predict as predict_resource
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.dense.paged import PAGE_BYTES, TOKEN_BYTES, load_worker_profile, predict
from harness.validation.worker_paged_decode import spec


def test_page_aliases_and_append_have_separate_traffic_and_timing():
    hw = load_resource()
    profile = load_worker_profile(hw)
    pages = [[0, 3], [0, 7], [1, 8], [1, 9]]
    hot = predict(spec(4, 17, state="warm", pages=pages), hw, profile)
    cold = predict(spec(4, 17, state="cold", pages=pages), hw, profile)
    updated = predict(spec(4, 17, pages=pages), hw, profile, trace=True)
    stage = predict(dict(spec(4, 17, pages=pages), boundary="kv_update"), hw, profile)
    assert cold["traffic"]["kv_requested_bytes"] == 8*PAGE_BYTES
    assert cold["traffic"]["unique_kv_bytes"] == 6*PAGE_BYTES
    assert cold["traffic"]["page_table_read_bytes"] == 32
    assert hot["traffic"]["estimated_hbm_kv_read_bytes"] == 0
    assert updated["traffic"]["assumed_l2_resident_bytes"] == 4*TOKEN_BYTES
    assert stage["traffic"] == {"kv_write_bytes": 4*TOKEN_BYTES}
    assert "kv_write" not in updated["service_us"]
    assert stage["latency_us"] == stage["service_us"]["kv_write"]
    assert updated["logical_tensor_flops"] == 4*4*32*17*128
    assert updated["issued_tensor_flops"] == 4*4*8*8*256*128
    assert any(row["stage"] == "first_tma_return" for row in updated["trace"])
    result = predict_resource(spec(4, 17, pages=pages), options=Options(model="resource"))
    assert result["validation_scope"] == "shared_pages_scenario"
    assert predict(spec(4, 17, pages=[[0, 3], [0, 3], [1, 8], [1, 9]]), hw, profile)["status"] == "unsupported"


def test_released_worker_scope_and_device_recipe():
    intent = spec(4, 1025)
    opts = Options(model="resource")
    result = predict_resource(intent, options=opts)
    assert result["status"] == "estimated"
    assert result["validation_scope"] == "native_worker_core"
    assert result["grid"] == [4, 8, 4]
    assert result["cluster_size"] == 4
    assert "legacy_worker_us" not in result
    writer = predict_resource(dict(intent, boundary="kv_update"), options=opts)
    assert writer["validation_scope"] == "detached_writer_diagnostic"
    assert predict_resource(dict(intent, cache="cold"), options=opts)["validation_scope"] == "isolated_cache_control"
    assert predict_resource(spec(12, 1025), options=opts)["status"] == "unsupported"
    assert predict_resource(dict(intent, kv_dtype="fp8"), options=opts)["status"] == "unsupported"
    assert predict_resource(dict(intent, target_spec="b300"), options=opts)["status"] == "scenario"
    assert predict_resource(intent, options=Options(model="resource", solver="exact_fast"))["status"] == "unsupported"
