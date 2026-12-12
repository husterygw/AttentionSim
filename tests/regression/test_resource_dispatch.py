"""One timed model per request, including the runtime and CLI adapters."""

import json

import pytest

from attention_sim.cli import main
from attention_sim.paths.dsa import prefill_core as dsa_prefill_core
from attention_sim.paths.mla import worker_services as mla_worker_decode
from attention_sim.paths.deepseek_v4 import prepared_decode as v4_decode
from attention_sim.paths.sm100 import worker_attention
from attention_sim import predict as predict_resource
from attention_sim.runtime import predict
from attention_sim.session import PredictionSession


def request(**fields):
    return dict(boundary="core", requests=[dict(id="r", query_tokens=1, past_tokens=511)]) | fields


@pytest.mark.parametrize(
    "spec",
    [
        request(family="dense", execution="vllm_worker", kv_heads=8),
        request(family="dense", execution="vllm_worker", kv_heads=8, kv_dtype="fp8_e4m3"),
        request(family="mla", execution="vllm_worker"),
        request(family="deepseek_v4", variant="hca"),
        request(family="deepseek_v41", compress_ratio=2),
        request(family="kda", route="native_fused", heads=48),
        request(family="gdn", route="packed_decode", heads=16),
        request(family="dsa", requests=[dict(id="r", query_tokens=127, past_tokens=0)]),
    ],
)
def test_session_uses_resource_once(monkeypatch, spec):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected comparison model")

    monkeypatch.setattr(worker_attention, "predict", forbidden)
    monkeypatch.setattr(mla_worker_decode, "main_features", forbidden)
    monkeypatch.setattr(dsa_prefill_core, "predict", forbidden)
    monkeypatch.setattr(v4_decode, "predict", forbidden)
    y = predict_resource(spec)
    assert y["status"] == "estimated"
    assert not {"legacy", "legacy_worker_us"}.intersection(y)
    session = PredictionSession()
    got = session.predict(spec)
    assert got["engine"] == y["engine"]
    assert got["latency_us"] == y["latency_us"]
    assert session.predict(spec) == got
    assert session.cache_info().misses == 1


def test_dispatch_does_not_fall_back_on_rejection(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("rejected resource request ran a second model")

    monkeypatch.setattr(worker_attention, "predict", forbidden)
    bad = request(family="dense", execution="vllm_worker", kv_heads=8, page_size=64)
    assert predict(bad)["status"] == "unsupported"


def test_distinct_batch_still_uses_specialized_worker():
    spec = request(family="dense", execution="vllm_worker", kv_heads=8)
    spec["requests"] = [dict(spec["requests"][0], id=str(i)) for i in range(3)]
    assert predict_resource(spec)["status"] == "unsupported"
    assert predict(spec) == worker_attention.predict(spec)
    assert predict(spec)["status"] == "estimated"


def test_cli_default_and_resource_are_identical(tmp_path, capsys):
    spec = request(q_heads=32, kv_heads=8, qk_dim=128)
    path = tmp_path / "dense.json"
    path.write_text(json.dumps(spec))
    for extra in ([], ["--backend", "resource"]):
        main(["predict", "--problem", str(path), *extra])
        result = json.loads(capsys.readouterr().out)
        assert result["latency_us"] == predict_resource(spec)["latency_us"]
        assert result["engine"] == "resource"


def test_public_engine_for_local_projection_and_rejections():
    from attention_sim import Options, predict

    local = request(q_heads=32, kv_heads=8, qk_dim=128)
    for spec, status in (
        (local, "estimated"),
        (dict(local, target_spec="b300"), "scenario"),
        (dict(local, target_spec="unknown"), "unsupported"),
        (None, "invalid"),
    ):
        result = predict(spec, options=Options())
        assert result["status"] == status
        assert result["engine"] == "resource"
