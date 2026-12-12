from math import isclose
from pathlib import Path

from attention_sim import Options, predict
from attention_sim.paths.dsa import prefill_indexer_resource as dsa_prefill_indexer
from attention_sim.hardware.resource import load_resource
from harness.validation.dsa_prefill_indexer_resource import spec
from harness.validation.mla_eval import verified


def test_prefill_indexer_uses_full_tiles_across_odd_request_boundaries():
    q = dsa_prefill_indexer.chunk_work(2, 257, 148)
    assert q.tokens == 514 and q.tiles == 257
    assert q.valid_pairs == 2 * 257 * 258 // 2
    assert q.splits == 259
    assert q.issued_flops == 2 * 259 * 256 * 128 * 128
    assert q.logits_stride == 1024
    assert q.gather_ctas == 17


def test_prefill_indexer_worker_skips_and_orders_workspace_chunks():
    root = Path(__file__).resolve().parents[2]
    p = verified(root / "reports/b200/resource/dsa_prefill_indexer/frozen.json")["profile"]
    hw = load_resource()
    skipped = dsa_prefill_indexer.predict(spec(1, 1025), hw, p, trace=True)
    assert skipped["latency_us"] == 0 and skipped["trace"] == []
    assert skipped["route"]["main"] == "dense_mha"
    result = dsa_prefill_indexer.predict(spec(5, 503, 4), hw, p, trace=True)
    assert result["geometry"]["chunk_requests"] == [2, 2, 1]
    assert isclose(result["latency_us"], sum(result["service_us"].values()))
    gather = [r for r in result["trace"] if r["stage"] == "gather_paged_index_k"]
    for before, after in zip(gather, gather[1:]):
        assert after["start_us"] > before["end_us"]
    location = root / "data/profiles/b200" / dsa_prefill_indexer.PROFILE
    public = predict(spec(5, 503, 4), options=Options(model="resource"))
    assert public["status"] == ("estimated" if location.is_file() else "unsupported")
    assert dsa_prefill_indexer.predict(dict(spec(5, 503), graph_mode="eager"), hw, p)["status"] == "unsupported"
