"""Record predictions before opening a new full-kernel holdout."""

import json
from pathlib import Path
from attention_sim.problem import Problem, from_shape
from attention_sim.solvers.event_sim import predict
from attention_sim.hardware.loader import load
from .native import persist, sha


def freeze(suite, output, profile_path=None):
    p = load(profile_path)
    cases = json.loads(Path(suite).read_text())
    from attention_sim.solvers import event_sim as solver

    persist(
        output,
        dict(
            profile_id=p["id"],
            suite_sha256=sha(suite),
            solver_sha256=sha(solver.__file__),
            rows=[
                dict(shape=s, us=predict(Problem.parse(from_shape(s)), p)["latency_us"])
                for s in cases["fixed_holdout"]
            ],
        ),
    )


if __name__ == "__main__":
    import sys

    freeze(*sys.argv[1:])
