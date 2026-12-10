"""Pre-register the unseen B200 split prompts and pin the original regressions."""

from attention_sim.hardware.loader import digest
from attention_sim.schedules.mla_prefill import schedule
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import catalog, REPORT, SUITE


def suite():
    primary = verified(REPORT / "prefill_frozen.json")
    dispatch = verified(REPORT / "prefill_dispatch_frozen.json")
    seen = {tuple(r["shape"]) for lock in (primary, dispatch) for r in lock["rows"]}
    archive = sorted(
        s
        for s in catalog()
        if s not in seen and s[2] > 1 and schedule(*s, 148)["splits"] > 1
    )
    if archive != [(1, 1, 16384), (2, 1, 8192)]:
        raise ValueError("archive has changed")
    synthetic = [
        (1, 1, 14337),
        (1, 1, 17409),
        (1, 2, 8449),
        (2, 1, 8961),
        (1, 1, 9729),
        (1, 1, 10513),
        (1, 1, 11393),
        (1, 1, 12289),
        (1, 1, 8065),
        (1, 1, 8321),
        (1, 1, 8705),
        (1, 1, 9217),
    ]
    if set(synthetic).intersection(catalog()) or len(set(synthetic)) != 12:
        raise ValueError("synthetic cohort overlap")
    if [schedule(*s, 148)["splits"] for s in synthetic] != [2] * 4 + [3] * 4 + [4] * 4:
        raise ValueError("unexpected split strata")
    doc = dict(
        archive=archive,
        synthetic=synthetic,
        baseline_lock=primary["id"],
        diagnostics_lock=dispatch["id"],
    )
    doc["id"] = digest(doc)
    return doc


if __name__ == "__main__":
    persist(SUITE / "prefill_split.json", suite())
