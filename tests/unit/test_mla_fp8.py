import pytest
from attention_sim.runtime import predict
from attention_sim.paths.mla.decode import shape_spec
from harness.suites.mla_suite import ROOT, SUITE
from harness.validation.mla_eval import verified
from harness.validation.mla_fp8 import freeze, score


def test_fp8_mla_storage_and_boundaries():
    spec = dict(shape_spec(2, 32, 65), kv_dtype="fp8")
    core = predict(spec)
    g = core["geometry"]
    assert g["allocated_cache_bytes"] == 2 * 2 * 64 * 576
    assert g["cache_bytes"] == 2 * 65 * 576
    assert g["q_and_output_bytes"] == 2 * 32 * (576 + 512 * 2)
    t = core["boundary_us"]
    assert core["latency_us"] == t["core"] == core["core_us"]
    assert t["total"] == t["q_core"] + t["kv_update"]
    for boundary in ("total", "q_core"):
        assert (
            predict(dict(spec, kv_dtype="fp8_e4m3", boundary=boundary))["latency_us"]
            == t[boundary]
        )
    assert predict(dict(spec, q_heads=3))["status"] == "unsupported"
    with pytest.raises(ValueError):
        predict(spec, sm_budget=45)
    chunk = predict(
        dict(spec, requests=[dict(id="0", past_tokens=1, query_tokens=128)])
    )
    assert chunk["route"] == "flash_attn_mla_chunked_prefill"


def test_fp8_paired_evidence_replays(tmp_path):
    suite = verified(SUITE / "fp8_decode.json")
    assert suite["source_rows"] == 4416 and suite["count"] == 1472
    assert suite["holdout"] == verified(SUITE / "confirmation.json")["holdout"]
    frozen = tmp_path / "frozen.json"
    freeze(SUITE / "fp8_decode.json", frozen)
    assert (
        frozen.read_bytes()
        == (ROOT / "reports/b200/mla/fp8_decode_frozen.json").read_bytes()
    )
    result = tmp_path / "score.json"
    score(frozen, ROOT / "data/raw/b200/mla/fp8_decode.json", result)
    assert (
        result.read_bytes() == (ROOT / "reports/b200/mla/fp8_decode_score.json").read_bytes()
    )
