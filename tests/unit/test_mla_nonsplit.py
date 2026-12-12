import json
from attention_sim.hardware.loader import profile_path
from attention_sim.microarch.mla_nonsplit import static_features, varlen_features
from attention_sim.paths.mla.prefill import shape_spec
from attention_sim.runtime import predict
from harness.calibration.mla_nonsplit import build
from harness.suites.mla_nonsplit import select
from harness.validation.mla_eval import verified
from harness.validation.mla_nonsplit import LOCK, SCORE, SUITE, RAW, forecast, score


def test_wave_edges_and_causal_tail():
    for n, first, full, tail in [
        (1, 1 / 148, 0, 0),
        (148, 1, 0, 0),
        (149, 1, 0, 1),
        (296, 1, 1, 0),
    ]:
        f = static_features(1, n, 64, 64, 148)
        assert (f["first_fill"], f["full_waves"], f["partial_wave"]) == (
            first,
            full,
            tail,
        )
    # One request/head: two workers finish on separate SMs, with 2 and 3 KV tiles.
    f = varlen_features(1, 1, 257, 257, 148)
    assert f["balanced_tile_units"] == 7 / 148
    assert f["balanced_tile_units"] + f["drain_tile_units"] == 4


def test_nonsplit_confirmation(tmp_path):
    assert select() == verified(SUITE / "prefill_nonsplit.json")
    path = tmp_path / "profile.json"
    build(RAW / "nonsplit_primitives.json", path)
    assert path.read_bytes() == profile_path("mla_nonsplit.json").read_bytes()
    lock = verified(LOCK)
    assert forecast(path) == lock
    report = score()
    assert report == json.loads(SCORE.read_text()) and report["passed"]
    assert report["trace_matches"] == 48 and report["regressions"] == {
        "split": 14,
        "single_token": 72,
    }
    for r in lock["rows"]:
        pred = predict(shape_spec(*r["shape"]))
        assert (pred["profile_id"], pred["core_us"]) == (
            lock["profile_id"],
            r["core_us"],
        )
