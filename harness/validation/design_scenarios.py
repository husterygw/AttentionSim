"""Reproducible counterfactuals at fixed native schedules using the released hardware inventory."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v41 import prepared_decode as v41
from attention_sim.runtime import predict
from harness.native import persist


def scenarios():
    requests = [dict(id=str(i), past_tokens=2047, query_tokens=4) for i in range(32)]
    cases = {
        "kda_draft": dict(
            family="kda",
            heads=48,
            boundary="core",
            route="speculative",
            requests=requests,
        ),
        "gdn_chunk": dict(
            family="gdn",
            heads=16,
            boundary="core",
            route="chunk",
            requests=[dict(id=str(i), query_tokens=128) for i in range(4)],
        ),
        "v41_core": dict(
            family="deepseek_v41",
            boundary="core",
            compress_ratio=2,
            topk=512,
            requests=[dict(id=str(i), past_tokens=2047) for i in range(8)],
        ),
        "v4_csa_module": dict(
            family="deepseek_v4",
            variant="csa",
            boundary="module",
            requests=[dict(id=str(i), past_tokens=1023) for i in range(4)],
        ),
    }
    return dict(
        hardware=read_profile("dsa_portable.json")["targets"],
        cases={
            name: dict(
                request=spec,
                predictions={
                    target: (v41.predict if name == "v41_core" else predict)(dict(spec, target_spec=target))
                    for target in ("b200", "b300", "dv100p", "dv105")
                },
            )
            for name, spec in cases.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    persist(parser.parse_args().out, scenarios())
