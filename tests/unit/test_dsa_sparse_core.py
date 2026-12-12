import json
import pytest

from attention_sim.runtime import predict
from attention_sim.paths.dsa.sparse_core import geometry
from harness.calibration.dsa_sparse_core import build
from harness.suites.dsa_sparse_core import problem
from harness.validation.mla_eval import verified
from harness.validation.dsa_sparse_core import EXAMPLE, RAW, ROOT


def test_sparse_slots_and_sentinel():
    spec = problem(16, 128, [[7, 0]], [[62, 63, 64, -1]])
    out = predict(spec)
    g = out["geometry"]
    assert g["unique_pages"] == 2 and g["selected_payload_bytes"] == 3 * 576 * 2
    assert g["adjacent_slot_fraction"] == 0.5 and g["output_shape"] == [1, 16, 512]
    assert out["latency_us"] == sum(out["service_us"].values())
    assert out["independent_gather_us"] > 0


@pytest.mark.parametrize("ids", [[1, 1], [64], [-1], [-1, 0], [-2]])
def test_illegal_sparse_ids(ids):
    with pytest.raises(ValueError):
        geometry(problem(16, 64, [[0]], [ids]))


def test_sparse_order_and_page_map_have_physical_effects():
    a = geometry(problem(32, 128, [[1, 2]], [[62, 63, 64, 65]]))
    b = geometry(problem(32, 128, [[1, 2]], [[62, 64, 63, 65]]))
    c = geometry(problem(32, 128, [[2, 1]], [[62, 63, 64, 65]]))
    assert a[:-1] == b[:-1] == c[:-1]
    assert a[-1][0] == b[-1][0] == c[-1][0]
    assert a[-1][1:] != b[-1][1:] and a[-1][1:] != c[-1][1:]


def test_sparse_profile_and_indexer_example():
    assert build(RAW / "sparse_primitives.json") == verified(
        ROOT / "data/profiles/b200/dsa_sparse_core.json"
    )
    spec = json.loads(EXAMPLE.read_text())
    assert predict(spec)["geometry"]["selected_per_request"] == 2048
    assert predict(dict(spec, q_heads=7))["status"] == "unsupported"


def test_sparse_capacity_support():
    from harness.suites.dsa_sparse_core import access

    table, ids = access(33, 2048, 2048, "recent", "sorted", "linear", 420)
    spec = problem(8, 2048, table, ids)
    out = predict(spec)
    assert out["status"] == "estimated"
    assert (
        out["profile_id"]
        == verified(ROOT / "data/profiles/b200/dsa_sparse_capacity.json")["id"]
    )
    for req in spec["requests"]:
        req["selected_ids"].pop()
    assert predict(spec)["status"] == "unsupported"
