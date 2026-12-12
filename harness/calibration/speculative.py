"""Freeze SM100 speculative services. Never reads a Worker timing."""

import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/resource/speculative"
PROFILE = "speculative_resource.json"


def build(root=RAW):
    hw = load_resource()
    sm = hw["inventory"]["sm_count"]
    result = dict(
        hardware=hw["id"],
        sources={},
        shared={
            s: read_profile(s + ".json")["id"]
            for s in ["recurrent_resource", "recurrent_cache", "delta_module_resource", "chunk_resource"]
        },
    )
    for f in ("kda", "gdn"):
        path = root / (f + ".json")
        d = json.loads(path.read_text())
        h = 96 if f == "kda" else 32
        if (d["device"], d["family"], d["vllm"]) != ("NVIDIA B200", f, "0.32.0"):
            raise ValueError("unexpected native primitive")
        result["sources"][f] = sha(path)
        rows = {}
        for r in d["rows"]:
            if (
                r["h"] != h
                or r["q"] not in (1, 6, 7)
                or ("fused_recurrent_kda" if f == "kda" else "gdn_decode_post_conv_mtp")
                not in r["core"]["kernel"]
            ):
                raise ValueError("unexpected shape or kernel")
            rows[r["b"], r["q"]] = r
        big = max(b for b, q in rows)

        def us(b, q, k):
            return median(rows[b, q][k]["samples_us"])

        def line(fn):
            first = fn(1)
            return [first, median((fn(q) - first) / (q - 1) for q in (6, 7))]

        # Marginal SM service from saturated grids after removing one resident group.
        def rate(q):
            return (us(big, q, "core") - us(1, q, "core")) * sm / ((big - 1) * h)

        def conv_rate(q):
            return (us(big, q, "conv") - us(1, q, "conv")) / ((big - 1) * h)

        values = dict(first=line(lambda q: us(1, q, "core")), sm=line(rate), conv=line(conv_rate))
        if f == "kda":
            # The hot steady cost excludes the preceding GEMMs. Isolate the
            # extra setup with page-strided state after both TP1 projections.
            source = root / "predecessor.json"
            result["sources"]["predecessor"] = sha(source)
            samples = json.loads(source.read_text())
            post = {(r["b"], r["q"]): r for r in samples}
            if post.keys() != rows.keys() or any(
                "_causal_conv1d_update" not in r["after"]["kernel"] for r in samples
            ):
                raise ValueError("invalid projection/conv control")

            def warm(q):
                return (
                    median(post[big, q]["hot"]["samples_us"]) - median(post[1, q]["hot"]["samples_us"])
                ) / ((big - 1) * h)

            def fill(q):
                return median(
                    median(r["after"]["samples_us"]) - r["b"] * h * warm(q) for r in samples if r["q"] == q
                )

            values.update(conv=line(warm), conv_fill=line(fill))
        if any(x <= 0 for v in values.values() for x in v):
            raise ValueError("invalid probe increments")
        result[f] = values
    return dict(result, id=digest(result))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200" / PROFILE, build())
