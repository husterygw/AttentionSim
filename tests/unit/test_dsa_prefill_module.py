import pytest

from attention_sim.paths.dsa import prefill_module as dsa_prefill_module
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.dsa.prefill_indexer import service
from attention_sim.runtime import predict
from harness.validation.dsa_prefill_core import problem


@pytest.mark.parametrize(
    "n,route", [(16, "sparse_mqa"), (1536, "dense_mha"), (4096, "masked_mha")]
)
def test_module_uses_native_prefill_stages(monkeypatch, n, route):
    dimensions = []

    def projection(m, width, depth):
        dimensions.append(m)
        return 9.0

    monkeypatch.setattr(dsa_prefill_module, "linear_us", projection)
    monkeypatch.setattr(dsa_prefill_module, "gemm_profile", lambda: {"id": "test"})
    for mode in ("eager", "full"):
        out = predict(dict(problem(2, n), boundary="module", graph_mode=mode))
        stages = out["service_us"]
        assert out["geometry"]["output_shape"] == [2 * n, 7168]
        assert out["route"]["main"] == route
        assert (stages["indexer"] == 0) == (route == "dense_mha" and mode == "eager")
        assert ("q_absorb" in stages) == (route == "sparse_mqa" or mode == "full")
        assert ("expanded_kv_proj" in stages) == (route != "sparse_mqa")
        assert ("v_up" in stages) == (route == "sparse_mqa")
        if route == "sparse_mqa":
            assert out["selection"] == "ordered_curve"
            mapping = read_profile("dsa_prefill_core.json")["workers"]["short"][
                "ordered"
            ]["mapping"]
            fraction = read_profile("dsa_prefill_module.json")["overlap_fraction"][
                mode + "/short"
            ]
            assert out["parallel_us"]["concat_and_remap"] == pytest.approx(
                fraction * min(stages["sparse_q_concat"], service(mapping, 2, n))
            )
        assert stages["index_q_proj"] > 0 and stages["index_kw_proj"] > 0
        assert out["latency_us"] == pytest.approx(
            sum(stages.values()) - sum(out["parallel_us"].values())
        )
    assert set(dimensions) == {2 * n}


def test_module_prefill_rejects_unsupported_geometry():
    assert predict(dict(problem(3, 4096), boundary="module"))["status"] == "unsupported"
    spec = dict(problem(2, 256), boundary="module")
    spec["requests"][0]["past_tokens"] = 20
    with pytest.raises(ValueError, match="history"):
        predict(spec)
