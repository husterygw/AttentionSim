from pathlib import Path

from attention_sim import Options, predict
from attention_sim.paths.dense import paged as bf16, paged_fp8 as fp8
from attention_sim.hardware.resource import load_resource
from harness.validation.worker_paged_fp8 import case_spec


def test_fp8_uses_half_sized_pages_and_counts_shared_reads():
    hw = load_resource()
    rows = [[0, 7], [0, 11], [1, 16], [1, 17]]
    cases = {state: bf16.spec_shape(case_spec("bf16", 4, 17, state=state, pages=rows)) for state in bf16.CACHE_STATES}
    probe = dict(resident_kv_bytes=2**20, l2_miss_requests_per_byte=.5)
    cold = fp8.traffic(cases["cold"], hw, probe)
    assert fp8.PAGE_BYTES * 2 == bf16.PAGE_BYTES
    assert cold["page_table_read_bytes"] == 8 * 4
    assert cold["kv_requested_bytes"] == 8 * fp8.PAGE_BYTES
    assert cold["unique_kv_bytes"] == 6 * fp8.PAGE_BYTES
    assert cold["estimated_hbm_kv_read_bytes"] == 6 * fp8.PAGE_BYTES
    assert fp8.traffic(cases["warm"], hw, probe)["estimated_hbm_kv_read_bytes"] == 0
    written = fp8.traffic(cases["after_kv_write"], hw, probe)
    assert written["assumed_l2_resident_bytes"] == 4 * fp8.TOKEN_BYTES


def test_fp8_public_route_is_bound_to_the_packaged_worker_profile():
    options = Options(model="resource")
    intent = case_spec("fp8", 4, 1025)
    got = predict(intent, options=options)
    profile = Path(__file__).resolve().parents[2] / "data/profiles/b200" / fp8.PROFILE
    if profile.is_file():
        assert got["status"] == "estimated"
        assert got["tensor_dtype"] == got["kv_dtype"] == "fp8_e4m3"
        assert got["input_dtype"] == got["output_dtype"] == "bf16"
        assert got["query_prepare_execution"] == "fused_upstream"
        assert got["grid"] == [4, 8, 4]
        assert "legacy_worker_us" not in got
    else:
        assert got["status"] == "unsupported"
        assert "verified" in got["reason"]
    assert predict(dict(intent, target_spec="b300"), options=options)["status"] == "scenario"
    fp8_page64 = predict(dict(intent, page_size=64), options=options)
    assert fp8_page64["status"] == "unsupported"
