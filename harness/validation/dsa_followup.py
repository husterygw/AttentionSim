"""Independent paired sparse decode checks on the installed native backend."""

from attention_sim.hardware.loader import digest
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.dsa_sparse_core import RAW, operands, problem, verified


def freeze():
    seen = set()
    for name in ("sparse", "sparse_capacity"):
        seen.update((r["b"], r["h"], r["n"]) for r in verified(RAW / f"{name}_primitives.json")["rows"])
        seen.update(tuple(r["shape"]) for r in verified(RAW / f"{name}_inputs.json")["rows"])
    rows = []
    for heads in (8, 16, 32, 64, 128):
        for batch, length in ((3, 768), (7, 3072), (20, 6144), (52, 4608), (92, 5120)):
            shape = (batch, heads, length)
            if shape in seen:
                raise ValueError("reused calibration or validation shape")
            for variant in ("random" if length > 2048 else "recent", "shuffled"):
                row = dict(
                    shape=list(shape), variant=variant, seed=23517 + batch + heads, source="additional"
                )
                request = problem(heads, length, *operands(row))
                rows.append(dict(row, input_id=digest(request), prediction=predict(request)))
    doc = dict(rows=rows)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    persist(parser.parse_args().out, freeze())
