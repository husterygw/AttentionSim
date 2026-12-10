"""Build worker services exclusively from synthetic isolated B200 probes."""

from collections import defaultdict
import json
from statistics import median
from attention_sim.hardware.loader import digest, load
from attention_sim.microarch.service_curve import curve
from harness.native import persist, sha


def build(raw, io, launch_profile, out, base_path=None, prepare=None):
    from attention_sim.hardware.loader import read_profile

    base = load(base_path)
    start = read_profile("mla.json", launch_profile)
    w = json.loads(raw.read_text())
    io_data = json.loads(io.read_text())
    traffic = io_data["rows"]
    fp8 = w.get("input_dtype") == "fp8_e4m3"
    if fp8 != (prepare is not None) or io_data.get("page_bytes", 73728) != (
        36864 if fp8 else 73728
    ):
        raise ValueError("worker, page and preparation precision mismatch")
    if (
        start["base_id"] != base["id"]
        or w["sm"] != base["sm"]
        or w["device"] != "NVIDIA B200"
    ):
        raise ValueError("incompatible MLA calibration inputs")
    launch = start["launch_us"]
    bw = {"hbm": {}, "l2": {}}
    merges = {}
    for r in traffic:
        us = max(0.0, median(r["samples_us"]) - launch)
        if r["kind"] == "page":
            bw[r["tier"]][str(r["workers"])] = r["bytes"] / us
        else:
            key = f"{r['kind']}/{r['tile']}"
            merges.setdefault(key, {}).setdefault(str(r["splits"]), {})[
                str(r["heads"])
            ] = us
    workers = {}
    penalties = defaultdict(lambda: defaultdict(list))
    for variant in w["rows"]:
        qt, v, peers = (variant[f] for f in ("q_tile", "v_width", "cta_group"))
        step = 128 if qt == 64 else 256
        key = f"{qt}/{v}/{peers}"
        work = {}
        for n in sorted({r["workers"] for r in variant["observations"]}):
            rows = [r for r in variant["observations"] if r["workers"] == n]
            costs = {
                r["depth"]: median(r["samples_us"]) - launch
                for r in rows
                if r["placement"] == "shared" and r["tokens"] == r["depth"] * step
            }
            # Pairwise slope excludes the independent depth-3 check.
            depths = (2, 4, 8, 16)
            slope = median(
                (costs[b] - costs[a]) / (b - a) for a in depths for b in depths if b > a
            )
            work[str(n)] = dict(first_us=costs[1], next_us=max(0.0, slope))
            for r in rows:
                if r["placement"] == "private":
                    excess = max(
                        0.0, median(r["samples_us"]) - launch - costs[r["depth"]]
                    )
                    tier = "l2" if r["unique_bytes"] <= base["l2"] else "hbm"
                    io_us = r["unique_bytes"] / curve(bw[tier], n)
                    penalties[tier][str(n)].append(excess / io_us)
        tails = {
            str(r["tokens"]): median(r["samples_us"])
            for r in variant["observations"]
            if r["groups"] == 1 and r["placement"] == "shared" and r["depth"] == 1
        }
        workers[key] = dict(
            service=work,
            tail_delta_us={k: x - tails[str(step)] for k, x in tails.items()},
        )
    profile = dict(
        kind="mla_fixed_worker",
        device="b200",
        base_id=base["id"],
        launch_us=launch,
        sources={raw.name: sha(raw), io.name: sha(io), "launch_profile": start["id"]},
        worker=workers,
        page_bytes_per_us=bw,
        partial_us=merges,
        private_page_increment={
            t: {n: median(v) for n, v in pts.items()} for t, pts in penalties.items()
        },
    )
    if fp8:
        data = json.loads(prepare.read_text())
        if data["uuid"] != w["uuid"]:
            raise ValueError("FP8 preparation probes must use the same GPU")
        curves = {}
        for r in data["rows"]:
            key = f"{r['dtype']}/{r['kind']}/{r.get('heads', 0)}"
            curves.setdefault(key, {})[str(r["batch"])] = median(r["samples_us"])
        profile.update(
            kind="mla_fp8_fixed_worker", input_element_bytes=1, preparation_us=curves
        )
        profile["sources"][prepare.name] = sha(prepare)
    profile["id"] = digest(profile)
    persist(out, profile)
    return profile


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from attention_sim.hardware.loader import profile_path

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--workers", type=Path, required=True)
    args.add_argument("--io", type=Path, required=True)
    args.add_argument("--launch-profile", type=Path, default=profile_path("mla.json"))
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--prepare", type=Path)
    options = args.parse_args()
    build(
        options.workers,
        options.io,
        options.launch_profile,
        options.out,
        prepare=options.prepare,
    )
