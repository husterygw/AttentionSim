"""Freeze RM21 coefficients from standalone GPU operations only."""

from pathlib import Path
from statistics import median
import json
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/resource/rm21"
PROFILE = "delta_module_resource.json"


def duration(events):
    return median(map(sum, zip(*(e["samples"] for e in events), strict=True)))


def endpoints(rows, key, units):
    a, b = rows[0], rows[-1]
    slope = (duration(b[key]) - duration(a[key])) / (b[units] - a[units])
    return [duration(a[key]) - slope * a[units], slope]


def build(root=RAW):
    p = dict(
        kind="rm21",
        hardware=load_resource()["id"],
        sources={},
        shared={
            key: read_profile(key + ".json")["id"]
            for key in (
                "recurrent_resource",
                "recurrent_warp",
                "recurrent_cache",
                "chunk_resource",
                "gdn_packed",
            )
        },
    )
    for f in ("kda", "gdn"):
        source = root / f"{f}.json"
        doc = json.loads(source.read_text())
        if (doc["device"], doc["family"], doc["vllm"]) != ("b200", f, "0.32.0"):
            raise ValueError("unexpected projection probe")
        p["sources"][f] = sha(source)
        states = doc["states"]
        model = p[f] = dict(publish=endpoints(states, "put", "b"))
        if f == "kda":
            for key in ("read", "zero"):
                model[key] = endpoints(states, key, "b")
        else:
            # The one-row indexed gather cannot use the batched vectorized path.
            model.update(read=endpoints(states[1:], "read", "b"), single_read=duration(states[0]["read"]))
            prep = doc["prepare"]
            model["pack"] = endpoints(prep, "pack", "n")
            model["pointwise"] = median(duration(prep[0][key]) for key in ("clear", "copy", "exp"))
    previous = root / "predecessor.json"
    p["sources"]["predecessor"] = sha(previous)
    p["kda"]["beta"] = endpoints(json.loads(previous.read_text())["beta"], "layout", "n")
    return dict(p, id=digest(p))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200" / PROFILE, build())
