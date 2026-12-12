"""Calibrate a two-value resident protocol and freeze its next disjoint confirmation."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import resident as mla_resident
from attention_sim.paths.mla.module import linear
from harness.native import persist
from harness.suites.mla_projection import LOCK
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified
from harness.validation.mla_module import pred

PROFILE = ROOT / "data/profiles/b200/mla_resident.json"
FROZEN = ROOT / "reports/b200/mla/projection_frozen.json"


def build(path):
    data = verified(path)
    values = {}
    for r in data["rows"]:
        c = r["case"]
        h = c["h"]
        m = c["q"]
        g = c["gemm"]
        if c["split"] != "projection_primitive":
            raise ValueError("expected isolated native projection")
        # Low M and resident single weight isolate startup/cache-protocol delta.
        for key, n, k in (
            ("fused_qkv_a_proj", 2112, 7168),
            ("q_b_proj", 192 * h, 1536),
            ("o_proj", 7168, 128 * h),
            ("mla_attn.kv_b_proj", 256 * h, 512),
        ):
            if m <= 67 and 2 * n * k <= 132644864:
                delta = linear("b200", g, m, n, k) - median(r["primitive_us"][key])
                values.setdefault(g, []).append(delta)
    obj = dict(
        raw_id=data["id"],
        resident_saving_us={k: max(0, median(v)) for k, v in values.items()},
    )
    return dict(obj, id=digest(obj))


def combine(work, split):
    suite = verified(LOCK)
    rows = []
    for i, c in enumerate(suite["rows"]):
        if c["split"] != split:
            continue
        r = json.loads((work / f"{i}.json").read_text())
        if r["case"] != c or r["suite_id"] != suite["id"]:
            raise ValueError("geometry/suite mismatch")
        rows.append(r)
    doc = dict(rows=rows, suite_id=suite["id"])
    return dict(doc, id=digest(doc))


def freeze():
    rows = []
    for c in verified(LOCK)["rows"]:
        if c["split"] != "projection_blind":
            continue
        a = pred(c, "b200")
        r = mla_resident.correct(a, c["b"], c["h"], c["q"], c["gemm"], "b200")
        rows.append(
            dict(case=c, baseline_us=a["latency_us"], resident_us=r["latency_us"])
        )
    doc = dict(
        rows=rows, suite_id=verified(LOCK)["id"], profile_id=verified(PROFILE)["id"]
    )
    persist(FROZEN, dict(doc, id=digest(doc)))


def score():
    from collections import defaultdict

    from harness.validation.mla_archive import stats

    lock = verified(FROZEN)
    raw = verified(RAW / "projection_confirmation.json")
    if raw["suite_id"] != lock["suite_id"]:
        raise ValueError("unmatched suite")
    pairs = defaultdict(list)
    for r, f in zip(raw["rows"], lock["rows"], strict=True):
        c = r["case"]
        if c != f["case"] or not r["graph"]:
            raise ValueError("unmatched replay")
        for name in ("baseline_us", "resident_us"):
            for group in [
                c["phase"],
                "/".join(c[k] for k in ("phase", "compute", "cache", "gemm")),
            ]:
                pairs[name + "/" + group].append((f[name], r["archive_protocol_us"]))
    return dict(
        forecast_id=lock["id"],
        raw_id=raw["id"],
        errors={k: stats(v) for k, v in sorted(pairs.items())},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "score"))
    p.add_argument("work", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        path = RAW / "projection_primitives.json"
        persist(path, combine(a.work, "projection_primitive"))
        persist(PROFILE, build(path))
        freeze()
    else:
        persist(
            RAW / "projection_confirmation.json", combine(a.work, "projection_blind")
        )
        persist(ROOT / "reports/b200/mla/projection_score.json", score())
