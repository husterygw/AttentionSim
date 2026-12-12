from pathlib import Path

from attention_sim import Options, predict
from attention_sim.paths.mla import worker_expanded as mla
from attention_sim.hardware.resource import load_resource
from harness.validation.worker_mla_expanded import spec


def test_fa4_counts_causal_and_history_pairs_separately():
    hw = load_resource()
    first = mla.attention_work(129, [129, 129], hw, causal=True)
    assert first["grid"] == [148, 1, 1]
    assert first["logical_flops"] == 2 * 128 * 129 * 130 // 2 * 640
    assert first["issued_flops"] == 2 * 128 * 256 * 128 * 2 * 640
    history = mla.attention_work(129, [320, 128], hw, causal=False)
    assert history["logical_flops"] == 128 * 129 * (320 + 128) * 640
    assert history["issued_flops"] >= history["logical_flops"]


def test_paged_history_keeps_continuation_and_final_merge_distinct():
    case = mla.parse(spec(8, 33, 8224))
    stages, history = mla.recipe(case, load_resource(), {"1": 2., "65536": 1600.})
    assert sum(sum(c["lengths"]) for c in history) == 8 * 8224
    assert len(history) == 2
    assert history[1] == dict(first=7, starts=[7968], lengths=[256])
    assert [s["kind"] for s in stages].count("merge") == 2
    assert [s["kind"] for s in stages].count("gather") == 2
    assert [s["kind"] for s in stages if mla.core_stage(s)].count("projection") == 0


def test_native_prefill_uses_verified_boundaries_and_rejects_shared_pages():
    opts = Options(model="resource", trace=True)
    intent = spec(1, 127, 0)
    profile_path = Path(__file__).resolve().parents[2] / "data/profiles/b200" / mla.PROFILE
    estimate = predict(intent, options=opts)
    if not profile_path.is_file():
        assert estimate["status"] == "unsupported"
        return
    published = mla.load_worker_profile(load_resource())
    for phase, request in (("prefill", intent), ("chunk", spec(1, 127, 256))):
        for boundary in ("core", "forward_mha"):
            r = predict(dict(request, boundary=boundary), options=opts)
            if boundary in published["verified_boundaries"][phase]:
                assert r["validation_scope"] == "native_worker_prefill"
                assert r["trace"]
                assert r["latency_us"] == r["boundary_us"][boundary]
            else:
                assert r["status"] == "unsupported"
    kw = dict(spec(2, 18, 0, pages=[[3], [3]]), boundary="core")
    assert predict(kw, options=opts)["status"] == "unsupported"
    writer = predict(dict(intent, boundary="kv_update"), options=opts)
    assert writer["traffic"]["kv_write_bytes"] == 127 * 1152
