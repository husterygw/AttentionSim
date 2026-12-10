"""Freeze only training cells. Report untouched probe errors separately."""

import csv
import json
from pathlib import Path
from statistics import median
from collections import defaultdict
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths import sm100 as model
from harness.native import persist, sha
from harness.scoring import summary


def from_training(raw, diagnostics=False, *, launch_profile=None):
    raw = Path(raw)
    prior = read_profile("vllm.json", launch_profile)
    obj = {
        k: prior[k]
        for k in (
            "base_id",
            "device",
            "runtime",
            "clear",
            "common_intercept",
            "admission",
            "kv_update",
        )
    }
    source = raw / "wave_primitives.json"
    cluster = raw / "wave_cluster.csv"
    obj["sources"] = {source.name: sha(source), cluster.name: sha(cluster)}
    native = raw / "wave_native.json"
    read = raw / "wave_kv_read.json"
    obj["sources"][read.name] = sha(read)
    obj["sources"][native.name] = sha(native)
    obj["launch_profile_id"] = prior["id"]
    obj["services"] = tables = {}
    for r in (
        json.loads(source.read_text())["samples"]
        + json.loads(native.read_text())["samples"]
        + json.loads(read.read_text())["samples"]
    ):
        if r["partition"] != "train":
            continue
        if "steps" in r:
            keys = ("ctas", "steps")
        elif "tokens" in r:
            keys = ("ctas", "rows", "tokens")
        else:
            keys = ("rows", "splits")
        tab = tables.setdefault(r["probe"], {})
        for k in keys[:-1]:
            tab = tab.setdefault(str(r[k]), {})
        tab[str(r[keys[-1]])] = median(r["samples_us"])
    cells = defaultdict(list)
    capacities = {}
    with cluster.open() as f:
        for r in csv.DictReader(f):
            c, s = int(r["rows"]), int(r["splits"])
            capacities[str(s)] = max(
                capacities.get(str(s), 0), int(r["capacity_clusters"])
            )
            if c in (1, 16, 64, 128):
                cells[(str(c), str(s))].append(float(r["us"]))
    tables["cluster"] = {}
    for (c, s), v in cells.items():
        tables["cluster"].setdefault(c, {})[s] = median(v)
    obj["cluster_capacity"] = capacities
    if not diagnostics:
        active = (
            "decode_wide_pipe",
            "decode_wide_stats",
            "prefill_common",
            "kv_read",
            "publish",
            "reduce",
            "cluster",
        )
        obj["services"] = {key: tables[key] for key in active}
        obj["short_decode_us"] = {
            c: {r: pts["1"] for r, pts in by_row.items()}
            for c, by_row in tables["compound"].items()
        }
    obj["id"] = digest(obj)
    return obj


def build(raw, out, launch_profile=None):
    persist(out, from_training(raw, launch_profile=launch_profile))


def validate(raw, profile, out):
    raw = Path(raw)
    p = model.runtime_profile(profile)
    if p != from_training(raw):
        raise ValueError("training/profile mismatch")
    diagnostic = from_training(raw, diagnostics=True)
    rows = []

    def add(name, r, value):
        rows.append(
            dict(
                probe=name,
                axes={
                    k: v
                    for k, v in r.items()
                    if k not in ("samples_us", "partition", "probe")
                },
                actual_us=median(r["samples_us"]),
                predicted_us=value,
            )
        )

    for r in (
        json.loads((raw / "wave_primitives.json").read_text())["samples"]
        + json.loads((raw / "wave_native.json").read_text())["samples"]
        + json.loads((raw / "wave_kv_read.json").read_text())["samples"]
    ):
        if r["partition"] != "test":
            continue
        add(r["probe"], r, model.probe_time(diagnostic, r["probe"], r))
    groups = defaultdict(list)
    with (raw / "wave_cluster.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["rows"]) in (8, 32):
                groups[(int(r["rows"]), int(r["splits"]))].append(float(r["us"]))
    for (c, s), times in groups.items():
        r = dict(rows=c, splits=s, samples_us=times)
        add("cluster", r, model.probe_time(diagnostic, "cluster", r))
    persist(
        out,
        dict(
            profile_id=p["id"],
            overall=summary(rows),
            groups={
                k: summary([r for r in rows if r["probe"] == k])
                for k in sorted({r["probe"] for r in rows})
            },
            rows=rows,
        ),
    )


if __name__ == "__main__":
    import sys

    {"build": build, "validate": validate}[sys.argv[1]](*sys.argv[2:])
