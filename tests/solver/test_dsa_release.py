"""Regression checks for the B200 module and explicit sparse services."""

import json
from math import ceil

import pytest

from attention_sim.paths.dsa import decode_services, prefill_core
from harness.validation import dsa_release as release


@pytest.mark.parametrize("n", [2, 128, 129, 2048, 2049, 3072, 8192])
def test_causal_tile_work(n):
    # Count actual 128-slot issues per row, including partial and capped rows.
    waves, steady = prefill_core.wave_work(2, n, 148)
    issued = sum(ceil(min(i, 2048) / 128) for i in range(1, n + 1))
    assert waves == ceil(2 * n / 74)
    assert steady == pytest.approx(2 * (issued - n) / 74)


def test_fresh_lock_and_branch_gates():
    data = json.loads(release.OUT.read_text())
    lock = release.verified(release.EXTRA / "forecast.json")
    assert lock == release.dsa_followup.freeze()
    assert len({tuple(row["shape"]) for row in lock["rows"]}) == 25
    assert data["passed"] and sum(data["inventory"].values()) <= 62
    assert release.inventory() == data["inventory"]
    assert data["scenarios"] == release.scenarios()
    assert data["sparse"]["fresh"]["forecast_id"] == lock["id"]
    assert data["sparse"]["fresh"]["groups"]["all"]["core"]["count"] == 50
    assert data["latency"]["module/observed_ids"]["n"] == 44
    for name, panel in data["sparse"].items():
        assert panel["passed"], name
        assert all(panel["checks"].values())
        for h in (8, 16, 32, 64, 128):
            backend = decode_services.backend(h)
            assert panel["groups"][backend]["core"]["count"]
            assert data["explicit_parameters"][backend]["service"][-1] <= 7


def test_thresholds_have_different_boundaries():
    assert release.metrics([10, 10], primitive=True)["passed"]
    assert not release.metrics([15, 15])["passed"]
    assert not release.metrics([11, 11], primitive=True)["passed"]
