from math import isclose
from pathlib import Path

from attention_sim import Options, predict
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.hardware.resource import load_resource
from harness.validation.dsa_indexer_resource import spec
from harness.validation.mla_eval import verified


def test_scan_counts_full_issued_splits_and_private_pages():
    qty = dsa_indexer.scan_geometry(4, 257, 148)
    payload = dsa_indexer.scan_payload(4, 257, qty)
    assert qty["splits"] == 8 and qty["active_scan_ctas"] == 8
    assert qty["valid_candidates"] == 4 * 257
    assert qty["issued_tensor_flops"] == 2 * 8 * 256 * 128 * 128
    assert payload["unique_index_cache_bytes"] == 4 * 5 * 64 * 132
    assert payload["requested_index_cache_bytes"] == 4 * 8 * 64 * 132
    assert dsa_indexer.selection_launch(33, 2048) == ([33, 4, 1], 4)
    assert dsa_indexer.selection_launch(34, 2048) == ([34, 2, 1], 2)
    assert dsa_indexer.selection_launch(64, 2048) == ([64, 2, 1], 2)
    assert dsa_indexer.selection_route(65, 65535) == ("persistent", "filtered")
    assert dsa_indexer.selection_route(65, 65536) == ("persistent", "sampled")


def test_indexer_core_stages_and_public_gating():
    root = Path(__file__).resolve().parents[2]
    profile = verified(root / "reports/b200/resource/dsa_indexer/frozen.json")["profile"]
    hardware = load_resource()
    intent = spec(16, 4097)
    result = dsa_indexer.predict(intent, hardware, profile, trace=True)
    assert result["status"] == "estimated"
    assert isclose(result["latency_us"], sum(result["service_us"].values()))
    intervals = {r["stage"]: r for r in result["trace"]}
    assert intervals["topk_local_selection"]["start_us"] == result["service_us"]["scan"]
    assert result["traffic"]["index_output_bytes"] == 16 * 2048 * 4
    cold = dsa_indexer.predict(dict(intent, cache="cold"), hardware, profile)
    assert cold["traffic"]["index_hbm_read_bytes"] == result["traffic"]["unique_index_cache_bytes"]
    assert cold["service_us"]["scan"] > result["service_us"]["scan"]

    location = root / "data/profiles/b200" / dsa_indexer.PROFILE
    released = dsa_indexer.load_indexer_profile(hardware)["verified_kernels"] if location.is_file() else ()
    public = predict(intent, options=Options(model="resource"))
    assert public["status"] == ("estimated" if "cooperative" in released else "unsupported")
    assert predict(dict(intent, phase="prefill"), options=Options(model="resource"))["status"] == "unsupported"
