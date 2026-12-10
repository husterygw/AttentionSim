import pytest

from attention_sim.runtime import predict
from harness.validation.dsa_prefill_indexer import problem


@pytest.mark.parametrize(
    "length,route,skipped",
    [
        (1024, "sparse_mqa", False),
        (1025, "dense_mha", True),
        (2048, "dense_mha", True),
        (2049, "sparse_mqa", False),
        (4096, "masked_mha", False),
        (4097, "sparse_mqa", False),
    ],
)
def test_first_prefill_dispatch(length, route, skipped):
    eager = predict(problem(1, length))
    full = predict(problem(1, length, "full"))
    assert eager["route"]["main"] == full["route"]["main"] == route
    assert (eager["latency_us"] == 0) == skipped
    assert full["latency_us"] > 0
    g = full["geometry"]
    assert g["visible_pairs"] == length * (length + 1) // 2
    assert g["selected_pairs"] == sum(min(i, 2048) for i in range(1, length + 1))


def test_native_workspace_request_groups():
    out = predict(problem(4, 1024, "full", 4))
    assert out["geometry"]["chunk_requests"] == [1] * 4
    assert out["latency_us"] == pytest.approx(
        4 * predict(problem(1, 1024, "full"))["latency_us"]
    )
    assert predict(problem(1, 4096, "full", 4))["status"] == "unsupported"
    assert predict(problem(2, 8192))["status"] == "unsupported"


def test_prefill_input_boundaries():
    spec = problem(2, 128)
    spec["requests"][0]["past_tokens"] = 1
    with pytest.raises(ValueError, match="zero history"):
        predict(spec)
    with pytest.raises(ValueError, match="graph_mode"):
        predict(problem(2, 128, "unknown"))
    spec = problem(3, 16)
    spec["requests"][0]["query_tokens"] = 2
    with pytest.raises(ValueError, match="uniform"):
        predict(spec)
