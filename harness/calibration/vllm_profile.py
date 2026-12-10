"""Build the runtime profile from isolated service measurements and freeze a holdout."""

import json
import csv
from statistics import median
from pathlib import Path
from attention_sim.hardware.loader import digest, load
from attention_sim.paths import sm100 as model
from harness.native import sha, persist


def build(raw, out, *, base_profile=None):
    raw = Path(raw)
    source = raw / "vllm_primitives.json"
    launch = raw / "vllm_launch.json"
    admission = raw / "vllm_admission.csv"
    basic = load(base_profile)
    p = dict(
        base_id=basic["id"],
        device="B200",
        runtime="vLLM 0.32.0 / FlashInfer 0.7.0.post1",
        sources={f.name: sha(f) for f in (source, launch, admission)},
        qk_stats={},
        pv={},
        merge={},
        kv_update={},
        clear={},
        admission={},
    )
    for r in json.loads(source.read_text())["samples"]:
        name = r["probe"]
        keys = {
            "qk_stats": ("ctas", "rows", "tokens"),
            "pv": ("ctas", "rows", "tokens"),
            "merge": ("rows", "splits"),
            "kv_update": ("kv_heads", "tokens"),
        }[name]
        table = p[name]
        for k in keys[:-1]:
            table = table.setdefault(str(r[k]), {})
        table[str(r[keys[-1]])] = median(r["samples_us"])
    ctl = json.loads(launch.read_text())
    p["clear"] = {str(r["bytes"]): median(r["samples_us"]) for r in ctl["clear"]}
    for phase in ("prefill", "decode"):
        pts = {}
        for r in ctl["common"]:
            if r["route"] == phase:
                pts.setdefault(r["ctas"], {})[r["steps"]] = median(r["samples_us"])
        p.setdefault("common_intercept", {})[phase] = {
            str(c): max(0.0, 2 * v[4] - v[8]) for c, v in pts.items()
        }
    with admission.open() as f:
        cells = {}
        for r in csv.DictReader(f):
            cells.setdefault((r["route"], r["ctas"]), []).append(float(r["us"]))
    for (route, c), values in cells.items():
        p["admission"].setdefault(route, {})[c] = median(values)
    p["id"] = digest(p)
    persist(out, p)


def freeze(suite, out, profile_path=None, *, solver=model):
    base = load()
    profile = solver.runtime_profile(profile_path)
    cases = json.loads(Path(suite).read_text())["holdout"]
    rows = [
        dict(id=c["id"], **solver.estimate(c["shape"], c["window"], base, profile))
        for c in cases
    ]
    persist(
        out,
        dict(
            profile_id=profile["id"],
            base_id=base["id"],
            solver_sha256=sha(solver.__file__),
            suite_sha256=sha(suite),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    import sys

    {"build": build, "freeze": freeze}[sys.argv[1]](*sys.argv[2:])
