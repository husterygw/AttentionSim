from math import isclose
from pathlib import Path

from attention_sim import Options, predict
from attention_sim.paths.mla import worker_bf16 as bf16, worker_fp8 as fp8
from attention_sim.hardware.resource import load_resource
from harness.validation.mla_eval import verified
from harness.validation.worker_mla_fp8 import spec


def test_e4m3_halves_latent_traffic_and_preserves_bf16_partial_output():
    card = dict(q_tile=64, kv_tile=128, partners=2, v_parts=1)
    original = bf16.work(4, 319, card, 148)
    compressed = fp8.work(4, 319, card, 148)
    assert compressed["unique_kv_bytes"] * 2 == original["unique_kv_bytes"]
    assert compressed["kv_requested_bytes"] * 2 == original["kv_requested_bytes"]
    assert compressed["issued_tensor_flops"] == original["issued_tensor_flops"]
    assert compressed["partial_o_write_bytes"] == 4 * 3 * 128 * 512 * 2
    assert compressed["partial_stats_write_bytes"] == 4 * 3 * 128 * 8
    assert compressed["reducer_grid"] == [8, 2, 4]


def test_fp8_worker_release_separates_query_prep_core_and_writer():
    intent = spec("fp8", 4, 500)
    options = Options(model="resource", trace=True)
    root = Path(__file__).resolve().parents[2]
    hardware = load_resource()
    evidence = verified(root / "reports/b200/resource/worker_mla_fp8/frozen.json")
    candidate = evidence["profiles"]["fp8"]
    result = fp8.predict(intent, hardware, candidate, trace=True)
    assert result["fmha_q_dtype"] == result["tensor_dtype"] == "fp8_e4m3"
    assert result["partial_o_dtype"] == result["output_dtype"] == "bf16"
    assert isclose(result["main_us"] + result["merge_us"], result["latency_us"])
    assert all(r["stage"] != "query_concat_and_quantize" for r in result["trace"])
    ready = fp8.predict(dict(intent, boundary="q_core"), hardware, candidate, trace=True)
    assert ready["trace"][0]["stage"] == "query_concat_and_quantize"
    assert isclose(ready["latency_us"], result["latency_us"] + ready["query_prepare_us"])
    writer = fp8.predict(dict(intent, boundary="kv_update"), hardware, candidate)
    assert writer["traffic"]["kv_write_bytes"] == 4 * 576
    assert writer["validation_scope"] == "detached_writer_diagnostic"
    assert fp8.predict(dict(intent, page_size=64), hardware, candidate)["status"] == "unsupported"

    path = root / "data/profiles/b200" / fp8.PROFILE
    published = fp8.load_worker_profile(hardware)["verified_boundaries"] if path.is_file() else ()
    for boundary in ("core", "q_core"):
        public = predict(dict(intent, boundary=boundary), options=options)
        assert public["status"] == ("estimated" if boundary in published else "unsupported")
