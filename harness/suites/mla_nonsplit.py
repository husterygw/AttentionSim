"""Lock unseen archive shapes by heads, prompt length, and physical wave occupancy."""

from hashlib import sha256
from itertools import combinations

from attention_sim.hardware.loader import digest
from attention_sim.schedules.mla_prefill import schedule
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import REPORT, SUITE, catalog


def select():
    seen = set()
    for name in ("prefill_frozen", "prefill_dispatch_frozen", "prefill_split_frozen"):
        seen.update(
            tuple(r["shape"]) for r in verified(REPORT / f"{name}.json")["rows"]
        )
    shapes = {
        s
        for s in catalog()
        if s not in seen
        and s[2] > 1
        and s[0] * s[1] * s[2] <= 2**21
        and s[0] * s[1] * s[2] ** 2 <= 2**38
        and schedule(*s, 148)["splits"] == 1
    }
    rows = []
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        for lo, hi in ((2, 128), (129, 2048), (2049, 32768)):
            pairs = combinations(
                sorted(s for s in shapes if s[1] == h and lo <= s[2] <= hi), 2
            )

            def priority(pair):
                x, y = pair
                same_wave = (schedule(*x, 148)["workers"] > 148) == (
                    schedule(*y, 148)["workers"] > 148
                )
                return (
                    same_wave,
                    x[0] == y[0],
                    x[2] == y[2],
                    sha256(f"b200-nonsplit/{pair}".encode()).digest(),
                )

            rows.extend(min(pairs, key=priority))
    doc = dict(
        source_suite=verified(SUITE / "prefill_suite.json")["id"],
        holdout=list(map(list, rows)),
    )
    doc["id"] = digest(doc)
    return doc


if __name__ == "__main__":
    persist(SUITE / "prefill_nonsplit.json", select())
