"""Replay isolated-stage diagnostics and blind MLA confirmation independently."""

import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import numpy as np
from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.microarch.mla_worker import worker_time
from attention_sim.paths.mla.decode import predict, shape_spec
from harness.native import persist
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import score, verified

REPORT = ROOT / "reports/b200/mla"
RAW = ROOT / "data/raw/b200/mla"


def observed(row):
    launches = row["launches"]
    if not launches:
        return None
    name = launches[0]["name"]
    match = re.search(
        r"HQk576HV512(?:HVPerCta(\d+))?PagedKvDenseP64.*?VarSeqQ(\d+)Kv(\d+)", name
    )
    if not match:
        return None
    v, q, k = match.groups()
    peers = 2 if "2Cta" in name else 1
    separate = len(launches) == 2 and "fmhaReductionKernel" in launches[1]["name"]
    if len(launches) != (2 if separate else 1):
        return None
    merge = (
        "separate" if separate else "inline" if "MultiCtasKv" in name else "persistent"
    )
    grid = launches[0]["grid"]
    return dict(
        head_tile=int(q),
        token_tile=int(k),
        v_per_cta=int(v or 512),
        cta_group=peers,
        merge=merge,
        grid=grid,
        splits=grid[0] // peers,
        reduction_grid=launches[1]["grid"] if separate else None,
    )


def metrics(values):
    return dict(
        n=len(values),
        p50_pct=float(np.percentile(values, 50)),
        p90_pct=float(np.percentile(values, 90)),
    )


def differences(s, obs):
    return [k for k, v in obs.items() if s.get(k) != v] if obs else ["unresolved"]


def ablations(shape, final, legacy, base):
    # Controlled replacements: old 64-token proxy and original shared services under the new launch.
    b, h, k = shape
    s = final["schedule"]
    g = final["geometry"]
    n = s["workers"]
    splits = s["splits"]
    pages = ceil(k / 64)
    qt = max(16, s["head_tile"])
    tile = legacy["tile_us"][str(qt)]
    math = max(
        tile["isolated"]
        + (ceil(pages / splits) - 1) * tile["per_tile_saturated"] * base["sm"],
        b * ceil(h / qt) * pages * tile["per_tile_saturated"],
    )
    tier = g["assumed_memory_tier"]
    bw = base["l2_bw" if tier == "l2" else "hbm"]
    io = sum(
        g[key] for key in ("cache_bytes", "q_and_output_bytes", "page_table_bytes")
    ) / min(legacy["page_bytes_per_us"][tier], curve(bw, n))
    merge = 0.0
    if splits > 1:

        def merge_cost(key):
            return curve({a: x[key] for a, x in legacy["merge_us"].items()}, splits)

        merge = max(
            merge_cost("isolated"),
            b * h * merge_cost("per_head_saturated"),
            2 * b * h * splits * (512 * 4 + 4) / max(bw.values()),
        )
    fixed = legacy["launch_us"] + merge
    return dict(
        schedule_only=fixed + max(math, io),
        plus_worker=fixed + max(final["service_us"]["resident_mainloop"], io),
        complete=final["core_us"],
    )


def diagnostics():
    original = verified(REPORT / "frozen.json")
    evidence = verified(RAW / "holdout.json")
    if evidence["forecast_id"] != original["id"]:
        raise ValueError("original holdout mismatch")
    legacy = read_profile("mla.json")
    p = read_profile("mla_worker.json")
    base = load()
    rows = []
    errors = defaultdict(list)
    for before, r in zip(original["rows"], evidence["rows"], strict=True):
        if before["shape"] != r["shape"]:
            raise ValueError("shape mismatch")
        pred = predict(shape_spec(*r["shape"]))
        times = dict(
            baseline=before["core_us"], **ablations(r["shape"], pred, legacy, base)
        )
        measured = median(r["samples_us"])
        for label, value in times.items():
            errors[label].append(abs(value / measured - 1) * 100)
        actual = observed(r)
        rows.append(
            dict(
                shape=r["shape"],
                measured_us=measured,
                estimates_us=times,
                schedule=pred["schedule"],
                observed=actual,
                mismatches=differences(pred["schedule"], actual),
            )
        )
    raw = json.loads((RAW / "workers.json").read_text())
    checks = []
    curves = []
    for v in raw["rows"]:
        fam = f"{v['q_tile']}/{v['v_width']}/{v['cta_group']}"
        step = 128 if v["q_tile"] == 64 else 256
        service = p["worker"][fam]
        for r in v["observations"]:
            if r["depth"] == 3:
                us = worker_time(service, r["workers"], 3, step, step) + p["launch_us"]
                checks.append(100 * abs(us / median(r["samples_us"]) - 1))
        curves.append(
            dict(
                family=fam,
                groups=1,
                two_cta_mma=v["two_cta_mma"],
                depth_to_us={
                    str(r["depth"]): median(r["samples_us"])
                    for r in v["observations"]
                    if r["groups"] == 1
                    and r["placement"] == "shared"
                    and r["tokens"] == step * r["depth"]
                },
            )
        )
    return dict(
        profile_id=p["id"],
        trace_matches=sum(not r["mismatches"] for r in rows),
        ablation={n: metrics(err) for n, err in errors.items()},
        detached_depth_3=metrics(checks),
        worker_curves=curves,
        rows=rows,
    )


def confirmation():
    lock = verified(REPORT / "confirmation_frozen.json")
    raw = verified(RAW / "confirmation.json")
    out = score(REPORT / "confirmation_frozen.json", RAW / "confirmation.json")
    errors = defaultdict(list)
    old = []
    unresolved = 0
    match = 0
    for r, pred in zip(raw["rows"], lock["rows"], strict=True):
        obs = observed(r)
        t = median(r["samples_us"])
        match += not differences(pred["schedule"], obs)
        unresolved += obs is None
        errors[obs["merge"] if obs else "unresolved"].append(
            100 * abs(pred["core_us"] / t - 1)
        )
        old.append(100 * abs(pred["baseline_us"] / t - 1))
    out.update(
        baseline_same_shapes=metrics(old),
        actual_kernel={k: metrics(v) for k, v in errors.items()},
        unresolved=unresolved,
        trace_matches=match,
    )
    return out


def intervention():
    raw = json.loads((RAW / "worker_intervention.json").read_text())
    lock = verified(REPORT / "worker_intervention_frozen.json")
    prior = json.loads((RAW / "intervention.json").read_text())
    if raw["forecast_id"] != lock["id"]:
        raise ValueError("intervention lock mismatch")
    pairs = []
    for old, r, frozen in zip(prior["rows"], raw["rows"], lock["rows"], strict=True):
        if old["shape"] != r["shape"] or r["shape"] != frozen["shape"]:
            raise ValueError("intervention shape mismatch")
        expected = (
            frozen["budgets"]["32"]["core_us"] - frozen["budgets"]["148"]["core_us"]
        )
        measured = median(r["budgets"]["32"]["samples_us"]) - median(
            r["budgets"]["148"]["samples_us"]
        )
        pairs.append(
            dict(
                shape=r["shape"],
                isolated=r["same_kernel_changed_kv_grid"],
                measured_delta_us=measured,
                predicted_delta_us=expected,
                baseline_delta_us=old["predicted_delta_us"],
            )
        )
    isolated = [r for r in pairs if r["isolated"]]
    return dict(
        n=len(pairs),
        isolated=len(isolated),
        direction_correct=sum(
            r["predicted_delta_us"] * r["measured_delta_us"] > 0 for r in isolated
        ),
        delta_ape=metrics(
            [
                100 * abs(r["predicted_delta_us"] / r["measured_delta_us"] - 1)
                for r in isolated
            ]
        ),
        rows=pairs,
    )


def plot(path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    curves = json.loads((REPORT / "worker_diagnostics.json").read_text())[
        "worker_curves"
    ]
    with plt.rc_context({"svg.hashsalt": "b200-mla-worker", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(
            1, 3, figsize=(11, 3.8), sharex=True, sharey=True, layout="constrained"
        )
        for ax, q, step in zip(axes, (8, 16, 64), (256, 256, 128)):
            for r in curves:
                qt, width, peers = map(int, r["family"].split("/"))
                if qt != q:
                    continue
                vals = r["depth_to_us"]
                x = sorted(map(int, vals))
                ax.plot(
                    x,
                    [vals[str(n)] for n in x],
                    marker="o",
                    markersize=3,
                    linestyle="--" if peers == 2 else "-",
                    label=f"V{width}, {peers} CTA",
                )
            ax.set_title(f"Q{q} / KV{step}")
            ax.xaxis.set_major_locator(FixedLocator([1, 4, 8, 12, 16]))
            ax.set_xlabel("Consecutive KV tiles")
            ax.grid(axis="y", alpha=0.24)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Median GPU time (µs)")
        fig.suptitle(
            "B200 BF16 MLA fixed workers · one synthetic request, resident pages"
        )
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["diagnostics", "confirmation", "intervention", "plot"]
    )
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.action == "plot":
        plot(a.out)
        raise SystemExit(0)
    persist(
        a.out,
        {
            "diagnostics": diagnostics,
            "confirmation": confirmation,
            "intervention": intervention,
        }[a.action](),
    )
