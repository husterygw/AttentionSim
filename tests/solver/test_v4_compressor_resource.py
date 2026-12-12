import pytest

from attention_sim import Options, predict


OPTIONS = Options(model="resource", trace=True)


def compress(variant, past, **fields):
    spec = dict(family="deepseek_v4", variant=variant, boundary="compressor",
                requests=[dict(id=str(i), past_tokens=p) for i, p in enumerate(past)], **fields)
    return predict(spec, options=OPTIONS)


@pytest.mark.parametrize(("kind", "dim", "record"), (("main", 512, 584), ("index", 128, 132)))
def test_csa_first_window_overlap_and_guard(kind, dim, record):
    r = compress("csa", (2, 3, 7), cache_kind=kind)
    g, w = r["geometry"], r["traffic"]
    assert g["visible_compressed"] == [0, 1, 2]
    assert g["committed_records"] == [None, 0, 1]
    assert g["state_read_rows"] == [0, 4, 8]
    assert w["state_read_bytes"] == 12 * dim * 8
    assert w["state_write_bytes"] == 3 * dim * 16
    assert w["committed_payload_bytes"] == 2 * record
    assert r["layout"]["cache"]["shape"] == [64, record]
    assert r["latency_us"] == pytest.approx(sum(r["service_us"].values()))


def test_hca_guard_keeps_state_write_and_both_commit_launches():
    a = compress("hca", (126, 254))
    b = compress("hca", (127, 255))
    assert a["route"] == b["route"] == "hca_main"
    assert a["scope"] == "prepared_cuda_graph_compressor"
    assert [x["stage"] for x in a["trace"]][:3] == ["state_update", "pool", "store"]
    assert a["traffic"]["state_write_bytes"] == b["traffic"]["state_write_bytes"] == 8192
    assert a["traffic"]["state_read_bytes"] == a["traffic"]["committed_payload_bytes"] == 0
    assert b["traffic"]["state_read_bytes"] == 2 * 128 * 512 * 8
    assert b["traffic"]["pool_scratch_read_bytes"] == b["traffic"]["pool_scratch_write_bytes"] == 4096
    assert b["traffic"]["committed_payload_bytes"] == 1168
    assert b["latency_us"] > a["latency_us"]


@pytest.mark.parametrize(("variant", "fields"), (("hca", {"cache_kind": "index"}), ("swa", {}),
                                                 ("csa", {"cache": "cold"}), ("csa", {"phase": "prefill"}),
                                                 ("hca", {"target_spec": "b300"})))
def test_unsupported_compressor_routes(variant, fields):
    assert compress(variant, (127,), **fields)["status"] == "unsupported"
