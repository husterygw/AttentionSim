from collections import Counter
import gzip
import hashlib
import pytest

from attention_sim.hardware.loader import profile_path
from attention_sim.paths.mla.prefill import shape_spec
from attention_sim.runtime import predict
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import catalog, freeze, REPORT, SUITE, RAW, score


def test_context_catalog_and_replay(tmp_path):
    cfg = verified(SUITE / "prefill_suite.json")
    content = gzip.decompress((SUITE / "context.csv.gz").read_bytes())
    assert cfg["catalog_content_sha256"] == hashlib.sha256(content).hexdigest()
    assert Counter(catalog().values()) == {"FLASH_ATTN": 904, "FLASHINFER_MLA": 72}
    lock = tmp_path / "prefill.json"
    freeze(lock, profile=profile_path("mla_prefill.json"))
    original_path = REPORT / "prefill_frozen.json"
    original = verified(original_path)
    current = verified(lock)
    assert original["catalog_routes"] == current["catalog_routes"]
    assert [(r["shape"], r["profile_id"], r["core_us"]) for r in current["rows"]] == [
        (r["shape"], r["profile_id"], r["core_us"]) for r in original["rows"]
    ]
    groups = Counter(r["cohort"] for r in verified(lock)["rows"])
    assert groups == {"holdout": 48, "single_token": 72, "split_and_length": 4}
    assert (
        score(original_path, RAW / "prefill_holdout.json")["cohorts"]["holdout"][
            "trace_matches"
        ]
        == 37
    )


def test_dispatch_diagnostics():
    from harness.validation.mla_prefill_diagnostics import diagnostics

    evidence = diagnostics()
    for name in ("original_trace_replay", "new_dispatch_confirmation"):
        assert evidence[name]["matches"] == evidence[name]["cases"]
    assert sum(evidence["new_dispatch_confirmation"]["matches"].values()) == 3
    assert evidence["reserved_depth_7"]["n"] == 18


def test_causal_tile_tail_and_separate_merge():
    r = predict(shape_spec(2, 8, 257))
    s, g = r["schedule"], r["geometry"]
    assert s["q_stages"] == 2 and s["query_blocks_per_head"] == 2
    assert s["causal_k_tiles"] == 2 * 8 * (2 + 3)
    assert g["valid_pairs"] == 2 * 8 * 257 * 258 // 2
    assert (
        g["qk_flops"] == 384 * g["valid_pairs"]
        and g["pv_flops"] == 256 * g["valid_pairs"]
    )
    for length, stages in ((128, 1), (129, 2)):
        assert predict(shape_spec(1, 1, length))["schedule"]["q_stages"] == stages
    split = predict(shape_spec(1, 1, 8192))
    assert split["schedule"]["splits"] == 4 and split["schedule"]["token_tile"] == 64
    assert split["service_us"]["split_merge"] > 0
    assert predict(shape_spec(1, 1, 1))["route"] == "flashinfer_mla_decode"


def test_expanded_boundary():
    spec = shape_spec(2, 8, 256)
    for key, val in [("kv_dtype", "fp8_e5m2"), ("boundary", "unknown_boundary"), ("cache", "cold")]:
        with pytest.raises(ValueError):
            predict(dict(spec, **{key: val}))
    spec["requests"][1]["query_tokens"] = 128
    with pytest.raises(ValueError, match="uniform"):
        predict(spec)
    spec["requests"][0]["past_tokens"] = 1
    with pytest.raises(ValueError, match="uniform history"):
        predict(spec)
