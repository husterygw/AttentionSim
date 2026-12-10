"""CPU throughput of repeated public path queries, with identical response contents."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from attention_sim.runtime import predict
from attention_sim.session import PredictionSession
from harness.native import persist
from harness.validation.delta import ROOT


def benchmark():
    files = (
        "gqa_decode",
        "mla_decode",
        "dsa_indexer",
        "v4_decode",
        "v4_hca_module",
        "kda_module",
        "cp_prefill",
    )
    specs = [
        json.loads((ROOT / "configs/cases" / (k + ".json")).read_text()) for k in files
    ]
    specs.extend(
        [
            dict(
                family="gdn",
                route="recurrent",
                heads=16,
                boundary="core",
                requests=[dict(id="x", query_tokens=2)],
            ),
            dict(
                family="deepseek_v41",
                boundary="core",
                compress_ratio=2,
                requests=[dict(id="x", past_tokens=512)],
            ),
        ]
    )
    session = PredictionSession()
    base = [predict(s) for s in specs]
    timings = {}
    for name, fn in (("direct", predict), ("cached", session.predict)):
        assert [fn(s) for s in specs] == base
        times = []
        for _ in range(11):
            start = perf_counter_ns()
            result = [fn(s) for s in specs]
            times.append((perf_counter_ns() - start) / 1000)
            assert result == base
        timings[name] = median(times)
    return dict(
        queries=len(specs),
        repeats=11,
        median_us_per_suite=timings,
        cache_info=session.cache_info()._asdict(),
        scope="warm repeated identical JSON workloads; includes serialization, excludes GPU and external API",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    persist(parser.parse_args().out, benchmark())
