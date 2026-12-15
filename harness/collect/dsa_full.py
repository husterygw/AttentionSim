"""Additional B200 FULL prefill holdout, with repeat seeds for both masked shapes."""

from argparse import ArgumentParser
from pathlib import Path
from attention_sim.hardware.loader import digest
from attention_sim.runtime import predict
from harness.validation.dsa_prefill_module import problem
from harness.native import persist


def freeze():
    rows = []
    for b, n in [(b, n) for b in (1, 2, 3, 4) for n in (1088, 1200, 1328, 1568, 1696, 1952)] + [
        (1, 4096),
        (2, 4096),
    ]:
        y = predict(dict(problem(b, n), boundary="module", graph_mode="full"))
        rows.append(
            dict(
                shape=[b, n],
                mode="full",
                prediction=dict(route=y["route"], latency_us=y["latency_us"], profile_ids=y["profile_ids"]),
            )
        )
    doc = dict(rows=rows, seed=81719)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work
    from harness.collect.dsa_prefill_module import collect

    lock = work / "forecast.json"
    if not lock.exists():
        persist(lock, freeze())
    collect(lock, work / "measured.json", work / "samples")
