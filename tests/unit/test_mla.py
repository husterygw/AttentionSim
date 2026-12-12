import csv
import gzip
import hashlib

import numpy as np
import pytest

from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from benchmarks.reference.mla import absorb, absorbed, expanded
from harness.calibration.mla_profile import build
from harness.suites.mla_suite import CATALOG, ROOT, SUITE, select
from harness.validation.mla_eval import LOCK, freeze, verified


@pytest.mark.parametrize("k", [1, 63, 64, 65, 129])
def test_projected_equivalence(k):
    rng = np.random.default_rng(73)
    h, r, d, v, rope = 3, 21, 11, 7, 5
    q, qr, c, kr, wk, wv = [
        rng.normal(size=shape)
        for shape in [(h, d), (h, rope), (k, r), (k, rope), (h, d, r), (h, r, v)]
    ]
    ref = expanded(q, qr, c, kr, wk, wv)
    for chunk in (13, k):
        z = absorbed(absorb(q, qr, wk), c, kr, (d + rope) ** -0.5, chunk)
        np.testing.assert_allclose(np.einsum("hr,hrv->hv", z, wv), ref, atol=1e-12)


def test_mla_boundary_and_sharing():
    spec = shape_spec(2, 32, 65)
    result = predict(spec)
    geom = result["geometry"]
    assert geom["cache_bytes"] == 2 * 65 * 1152 and geom["pages_per_request"] == 2
    assert (
        geom["latent_output_dim"] == 512 and geom["pv_flops"] == 2 * 2 * 32 * 65 * 512
    )
    assert geom["qk_flops"] == 2 * 2 * 32 * 65 * 576 and geom["tail_tokens"] == 1
    for field, value in [
        ("boundary", "unknown_boundary"),
        ("kv_dtype", "fp8_e5m2"),
        ("page_size", 32),
    ]:
        with pytest.raises(ValueError):
            predict(dict(spec, **{field: value}))
    spec["requests"][0]["past_tokens"] += 1
    with pytest.raises(ValueError):
        predict(spec)


def test_catalog_holdout_and_frozen(tmp_path):
    cfg = verified(SUITE / "suite.json")
    data = gzip.decompress((SUITE / CATALOG).read_bytes())
    assert hashlib.sha256(data).hexdigest() == cfg["catalog_content_sha256"]
    shapes = {
        tuple(map(int, row)) for row in list(csv.reader(data.decode().splitlines()))[1:]
    }
    assert len(shapes) == cfg["count"] == 1472
    assert cfg["holdout"] == select(shapes)
    assert len({tuple(r) for r in cfg["holdout"]}) == 48
    assert all(predict(shape_spec(*s))["core_us"] > 0 for s in shapes)
    build(ROOT / "data/raw/b200/mla/primitives.json", tmp_path / "profile.json")
    assert (tmp_path / "profile.json").read_bytes() == (
        ROOT / "data/profiles/b200/mla.json"
    ).read_bytes()
    freeze(
        SUITE / "suite.json",
        tmp_path / "frozen.json",
        ROOT / "data/profiles/b200/mla.json",
    )
    original, replay = verified(LOCK), verified(tmp_path / "frozen.json")
    for field in ("rows", "profile_id", "boundary", "suite_id"):
        assert original[field] == replay[field]


def test_worker_confirmation_and_trace():
    from harness.suites.mla_confirmation import select as confirmation_shapes
    from harness.validation.mla_workers import REPORT, confirmation, diagnostics
    from harness.validation.mla_workers import intervention

    suite = verified(SUITE / "confirmation.json")
    assert suite == confirmation_shapes()
    assert len({tuple(s) for s in suite["holdout"]}) == 48
    assert not set(map(tuple, suite["holdout"])) & set(
        map(tuple, verified(SUITE / "suite.json")["holdout"])
    )
    fresh = confirmation()
    assert fresh["trace_matches"] == 48 and fresh["unresolved"] == 0
    assert fresh["meets_target"] and fresh["actual_kernel"]["separate"]["n"] == 4
    old = diagnostics()
    assert old["trace_matches"] == 48 and old["detached_depth_3"]["n"] == 40
    split = intervention()
    assert split["isolated"] == 5 and split["direction_correct"] == 5
    locked = verified(REPORT / "confirmation_frozen.json")
    for r in locked["rows"]:
        current = predict(shape_spec(*r["shape"]))
        assert (
            current["schedule"] == r["schedule"] and current["core_us"] == r["core_us"]
        )
