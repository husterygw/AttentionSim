import pytest

from attention_sim.paths.dsa import module as dsa_module
from attention_sim.runtime import predict
from harness.validation.dsa_module import problem


def test_module_default_selection_and_parallel_accounting(monkeypatch):
    monkeypatch.setattr(dsa_module, "linear_us", lambda *dims: 8.0)
    monkeypatch.setattr(dsa_module, "gemm_profile", lambda: {"id": "test"})
    spec = problem(2, 256)
    default = predict(spec)
    assert default == predict(dict(spec, selection_seed=dsa_module.SEED))
    assert default["selection"] == "synthetic_uniform"
    assert default["geometry"]["output_shape"] == [2, 7168]
    assert default["topk_backend"] == "cooperative"
    overlap = default["parallel_us"]["concat_q_and_index_mapping"]
    assert 0 < overlap <= default["service_us"]["concat_q"]
    assert default["latency_us"] == sum(default["service_us"].values()) - overlap
    for i, r in enumerate(spec["requests"]):
        r.update(
            page_table=list(range(i * 4, (i + 1) * 4)), selected_ids=list(range(256))
        )
    trace = predict(spec)
    assert trace["selection"] == "supplied"
    for stage, elapsed in trace["service_us"].items():
        if stage != "sparse_core":
            assert elapsed == default["service_us"][stage]
    for r in spec["requests"]:
        r["selected_ids"].pop()
    with pytest.raises(ValueError, match="exactly"):
        predict(spec)


def test_module_rejects_incomplete_traces_and_unsupported_shapes():
    assert predict(problem(64, 512))["status"] == "unsupported"
    spec = problem(2, 512)
    spec["requests"][0]["selected_ids"] = [0]
    with pytest.raises(ValueError, match="complete"):
        predict(spec)
    with pytest.raises(ValueError, match="128-head"):
        predict(dict(problem(1, 512), q_heads=32))
