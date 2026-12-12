import json
from attention_sim.hardware.loader import profile_path, digest
from attention_sim.microarch.mla_prefill_split import work
from attention_sim.paths.mla.prefill import shape_spec
from attention_sim.runtime import predict
from harness.calibration.mla_prefill_split import build
from harness.suites.mla_prefill_split import suite
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill_split import (
    SUITE,
    RAW,
    LOCK,
    SCORE,
    forecast,
    score,
)


def test_split_metadata_and_accounting():
    for b, h, q, s, active in [
        (1, 1, 8065, 4, 3),
        (1, 1, 8192, 4, 2),
        (2, 1, 8192, 2, 1),
    ]:
        r = predict(shape_spec(b, h, q))
        w = work(b, h, q, q, s, 148)
        assert w["active_splits"] == r["schedule"]["active_splits"] == active
        g = r["geometry"]
        assert g["partial_bytes"] == b * h * q * 129 * 4 * s
        assert (
            g["partial_read_bytes"]
            == g["partial_write_bytes"]
            == b * h * q * 129 * 4 * active
        )
        assert sum(r["service_us"].values()) == r["core_us"]
        assert r["schedule"]["causal_k_tiles"] == w["causal_k_tiles"]


def test_split_release(tmp_path):
    assert digest(suite()) == digest(verified(SUITE / "prefill_split.json"))
    path = tmp_path / "split.json"
    build(RAW / "prefill_split_primitives.json", path)
    assert path.read_bytes() == profile_path("mla_prefill_split.json").read_bytes()
    assert forecast(path) == verified(LOCK)
    report = score()
    assert report == json.loads(SCORE.read_text())
    assert report["route_matches"] == 14 and report["archive_each_le30"]
    assert report["synthetic"]["meets_target"] and report["regressions"] == {
        "holdout": 48,
        "single_token": 72,
    }
