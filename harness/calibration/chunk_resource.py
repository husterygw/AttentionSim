"""Freeze single-node primitive measurements. No end-to-end observations are inputs."""

import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/resource/rm20"


def build(root=RAW):
    sources = {}

    def read(name, *, source_id=None):
        path = root / name
        data = json.loads(path.read_text())
        sources[source_id or name] = sha(path)
        return data

    def probes(family):
        data = read(f"isolated_{family}.json")
        if (data["device"], data["family"], data["vllm"]) != ("NVIDIA B200", family, "0.32.0"):
            raise ValueError("incompatible probe")
        return {
            (r["b"], r["h"], r["q"], r["cp"]): {k: median(v) for k, v in r["samples"].items()}
            for r in data["rows"]
        }

    hw = load_resource()
    sm = hw["inventory"]["sm_count"]
    k = probes("kda")

    def time(b, h, q, key="propagate"):
        return k[b, h, q, None][key]

    def interval(b, h):
        return median((time(b, h, t * 16) - time(b, h, 16)) / (t - 1) for t in (33, 65))

    prep = median(
        (time(1, h, 2064, "prepare") - time(1, h, 16, "prepare")) * sm / (128 * h) for h in (48, 96)
    )
    kda = dict(
        prepare_sm=prep,
        prepare_fill=median(time(1, h, 16, "prepare") - prep * h / sm for h in (48, 96)),
        split_first=time(1, 48, 16),
        split_step=interval(1, 48),
        first=time(1, 96, 16),
        step=interval(1, 96),
        dual_first=median(time(b, 48, 16) for b in (4, 6)),
        dual_step=median(interval(b, 48) for b in (4, 6)),
    )
    # AUX is reserved on Windows. Keep the signed source key stable across the rename.
    aux = read("auxiliary.json", source_id="aux.json")
    ck = {
        (r["b"], r["q"], r["checkpoint"]): {k: median(v) for k, v in r["samples"].items()} for r in aux["kda"]
    }
    kda["checkpoint_ratio"] = median(
        t["propagate"] / ck[b, q, False]["propagate"] for (b, q, c), t in ck.items() if c
    )
    for h, key in ((48, "split_tail"), (96, "tail")):
        kda[key] = (time(1, h, 79) - time(1, h, 65)) / 14
    g = probes("gdn")

    def cp(tiles, segments, key):
        return g[1, 32, 64 * tiles * segments, 64 * tiles][key]

    gdn = {stage: cp(1, 1, stage) for stage in ("ut", "transfer", "fixup", "readout")}
    # State admission at a single 64-row iteration. More than two sequences
    # force a different CP launch geometry, outside this slope's scope.
    gdn["stream"] = (g[2, 32, 64, 64]["readout"] - gdn["readout"]) / 32
    gdn.update(
        ut_sm=(cp(15, 8, "ut") - gdn["ut"]) * sm / (119 * 32),
        fixup_step=(cp(1, 8, "fixup") - gdn["fixup"]) / 7,
        step=median((cp(15, 1, key) - gdn[key]) / 14 for key in ("transfer", "readout")),
    )
    side = {}
    for f, h in (("gdn", 64), ("kda", 96)):
        for key in ("conv", "gate"):
            start, *_, end = [r for r in aux["vector"] if r["heads"] == h]
            width = 32 if key == "gate" and f == "gdn" else h
            rate = (median(end[key]) - median(start[key])) / ((end["tokens"] - start["tokens"]) * width)
            side[f + "_" + key] = [median(start[key]) - start["tokens"] * width * rate, rate]

    def export(b):
        return median(row["export"] for (n, q, c), row in ck.items() if n == b and c)

    slope = (export(6) - export(1)) / 5
    side["export"] = [export(1) - slope, slope]
    profile = dict(kind="rm20", resource_id=hw["id"], sources=sources, kda=kda, gdn=gdn, aux=side)
    return dict(profile, id=digest(profile))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200/chunk_resource.json", build())
