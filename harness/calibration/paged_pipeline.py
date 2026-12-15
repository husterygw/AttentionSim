"""Compress independent CUTLASS decode probes, without any worker latency inputs."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from attention_sim.paths.dense import paged
from attention_sim.paths.sm100 import runtime_profile, probe_time
from harness.native import persist


def calibrate(waves):
    # The four verified dispatches expose 128 CTAs once a second tile is needed.
    # 80 is the active-CTA proxy for the two reduced-SM scenarios.
    anchors = {}
    for active in (80, 128):

        def sample(kind, tiles):
            axes = dict(rows=paged.Q_HEADS // paged.KV_HEADS, ctas=active, tokens=tiles * paged.KV_TILE)
            return probe_time(waves, "decode_wide_" + kind, axes) * paged.Q_TILE / 128

        online = sample("stats", 2) - sample("stats", 1)
        steady = (sample("pipe", 16) - sample("pipe", 4)) / 12
        credit = 3 * steady - (sample("pipe", 4) - sample("pipe", 1))
        if min(online, steady, credit) < 0:
            raise ValueError("nonphysical decode pipeline")
        anchors[str(active)] = dict(online=online, pipe=steady, credit=credit)
    body = dict(waves_id=waves["id"], anchors=anchors)
    return dict(body, id=digest(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    persist(parser.parse_args().out, calibrate(runtime_profile()))
