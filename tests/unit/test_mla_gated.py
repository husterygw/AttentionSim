import pytest

from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from harness.calibration.mla_gated import build
from harness.validation.mla_eval import verified
from harness.validation.mla_gated import PROFILE, RAW, REPORT, freeze


def gated(b, h, k, **fields):
    return predict(dict(shape_spec(b, h, k), boundary="gated_module", **fields))


def test_nope_and_supported_geometry():
    assert gated(1, 32, 64)["status"] == "unsupported"
    assert gated(512, 96, 8192)["status"] == "unsupported"
    with pytest.raises(ValueError, match="NoPE"):
        gated(2, 96, 64, position_encoding="rope")
    with pytest.raises(ValueError, match="kv_dtype"):
        gated(1, 12, 16, kv_dtype="fp8")
    spec = shape_spec(2, 12, 64)
    spec["requests"][0]["query_tokens"] = 2
    with pytest.raises(ValueError, match="single-token"):
        predict(dict(spec, boundary="gated_module"))


def test_native_gate_switch_and_accounting(monkeypatch):
    from attention_sim.paths.mla import gated as mla_gated

    monkeypatch.setattr(mla_gated, "linear_us", lambda m, n, k: 120.0)
    monkeypatch.setattr(mla_gated, "gemm_profile", lambda: {"id": "fixture"})
    parallel, fused = (gated(b, 24, 64) for b in (511, 512))
    assert parallel["geometry"]["latent_cache_dim"] == 576
    assert parallel["geometry"]["output_shape"] == [511, 7168]
    assert parallel["core_backend"] == "cute-dsl"
    assert parallel["projection_mode"] == "parallel"
    t = parallel["service_us"]
    assert parallel["latency_us"] == pytest.approx(sum(t.values()) - t["gate_proj"])
    assert fused["projection_mode"] == "fused"
    assert "gate_proj" not in fused["service_us"]
    assert fused["latency_us"] == pytest.approx(sum(fused["service_us"].values()))


def test_gated_probes_reproduce():
    assert build(RAW / "gated_primitives.json") == verified(PROFILE)


def test_gated_forecast_lock():
    pytest.importorskip("gemm_sim")
    assert freeze() == verified(REPORT / "gated_frozen.json")
