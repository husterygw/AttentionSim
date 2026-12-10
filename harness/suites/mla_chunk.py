"""Predeclare MLA (batch, heads, history, new tokens) geometries before calibration."""

import csv
import gzip
from pathlib import Path
from attention_sim.hardware.loader import digest
from harness.native import persist

CAT = Path(__file__).resolve().parents[2] / "configs/suites/mla"


def build():
    with gzip.open(CAT / "context.csv.gz", "rt") as f:
        context = {
            (int(r["batch"]), int(r["heads"]), int(r["prompt_tokens"]))
            for r in csv.DictReader(f)
        }
    with gzip.open(CAT / "catalog.csv.gz", "rt") as f:
        decode = {
            (int(r["batch"]), int(r["heads"]), int(r["kv_tokens"]))
            for r in csv.DictReader(f)
        }
    shapes = [(1, 4, 8192, q) for q in (17, 127, 128, 129, 384, 511, 512, 513, 1024)]
    shapes += [(8, 2, p, 64) for p in (8128, 8192, 8200, 8201, 8256, 16384)]
    shapes += [(2, 4, 16385, 193), (4, 8, 20000, 33), (8, 1, 12003, 257)]
    target_p = [64, 128, 512, 1024, 2048, 4096, 16384, 256, 32, 8192]
    for i in range(30):
        b = (1, 2, 4, 8, 2)[i % 5]
        h = (1, 2, 4, 8, 16, 32, 64, 128)[i % 8]
        q = (16, 32, 64, 128, 256, 512, 1024)[(i // 3 + i) % 7]
        p = target_p[i % 10]
        shapes.append((b, h, p, q))
    assert len(set(shapes)) == len(shapes) == 48
    rows = [
        dict(
            shape=list(s),
            archive_context=(s[0], s[1], s[3]) in context,
            archive_decode_kv_length=(s[0], s[1], s[2]) in decode,
        )
        for s in shapes
    ]
    doc = dict(shape_order=["batch", "heads", "past_tokens", "query_tokens"], rows=rows)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    persist(CAT / "chunk.json", build())
