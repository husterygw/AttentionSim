from pathlib import Path

from attention_sim import Options, predict
from attention_sim.paths.mla import worker_bf16 as worker_mla
from harness.validation.worker_mla import spec


def test_absorbed_pages_and_active_split_workspace():
    internal = dict(q_tile=16, kv_tile=256, partners=1, v_parts=2)
    before = worker_mla.work(1, 2304, internal, 148)
    after = worker_mla.work(1, 2305, internal, 148)
    assert before["active_splits"] == after["active_splits"] == 9
    assert before["issued_tiles_per_request"] == 9
    assert after["issued_tiles_per_request"] == 18
    assert after["logical_tensor_flops"] == 2 * 128 * 2305 * (576 + 512)
    assert before["reducer_grid"] is None

    external = dict(q_tile=64, kv_tile=128, partners=2, v_parts=1)
    case = worker_mla.work(4, 319, external, 148)
    assert case["grid"] == [36, 1, 4]
    assert case["reducer_grid"] == [8, 2, 4]
    assert case["active_splits"] == 3
    assert case["unique_kv_bytes"] == 4 * 10 * 32 * 576 * 2
    assert case["partial_o_write_bytes"] == 4 * 128 * 3 * 512 * 2
    assert case["partial_read_bytes"] == 4 * 128 * 3 * (512 * 2 + 8)
    assert case["partial_workspace_reserved_bytes"] > case["partial_read_bytes"]


def test_mla_worker_route_and_write_boundary_use_the_frozen_profile():
    options = Options(model="resource", trace=True)
    request = spec(4, 500)
    core = predict(request, options=options)
    profile = Path(__file__).resolve().parents[2] / "data/profiles/b200" / worker_mla.PROFILE
    if profile.is_file():
        assert core["validation_scope"] == "native_worker_core"
        assert core["merge"] == "separate"
        assert core["main_us"] + core["merge_us"] == core["latency_us"]
        assert core["trace"][-1]["stage"] == "visible_split_merge"
        writer = predict(dict(request, boundary="kv_update"), options=options)
        assert writer["traffic"] == {"kv_write_bytes": 4 * 1152}
        assert writer["validation_scope"] == "detached_writer_diagnostic"
    else:
        assert core["status"] == "unsupported"
        assert "verified" in core["reason"]
    assert predict(dict(request, kv_dtype="fp8"), options=options)["status"] == "unsupported"
    assert predict(spec(3, 500), options=options)["status"] == "unsupported"
