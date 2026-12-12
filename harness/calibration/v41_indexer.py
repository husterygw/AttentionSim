"""Build a B200 V4.1 indexer profile from independent stage-timing probes."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import indexer as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.native import persist
from harness.validation.mla_eval import verified


def build(probes, worker):
    hw = load_resource()
    if (probes["protocol"], probes["device"], worker["protocol"], worker["vllm"]) != (
        "v41_dense_indexer_probes", "NVIDIA B200", "v41_index_sharing_worker", "0.32.0"
    ):
        raise ValueError("requires native B200 indexer evidence")
    layouts = {}
    for role in worker["layers"].values():
        if "index" in role:
            index = role["index"]
            layout = {k: index[k] for k in ("shape", "strides")}
            if (index["heads"] != model.HEADS or index["fp4"]
                    or layout != probes["layouts"][str(role["ratio"])]):
                raise ValueError("the native FP8 index cache disagrees with the stage probes")
            layouts[str(role["ratio"])] = layout
    measured = {key: ([], []) for key in model.STAGES}
    for row in probes["rows"]:
        case = model.shape(row["spec"])
        g = model.geometry(case, hw, layouts[str(case.ratio)])
        features = model.features(g)
        scan, = [k for k in row["kernels"] if "::sm100_paged_mqa_logits" in k["kernel"]]
        topk, = [k for k in row["kernels"] if "cooperative_topk" in k["kernel"]]
        if scan["launch"]["grid"] != [hw["inventory"]["sm_count"], 1, 1] or topk["launch"]["grid"] != g["topk_grid"]:
            raise ValueError("native indexer schedule changed")
        for stage, values in row["partitions"].items():
            x, y = measured[stage]
            x.append(features[stage])
            y.append(median(values))
    stages = {key: nonnegative_fit(np.array(x), np.array(y)) for key, (x, y) in measured.items()}
    body = dict(kind="b200_v41_dense_indexer", base_id=hw["id"], worker_id=worker["id"], probe_id=probes["id"],
                layouts=layouts, stages=stages, verified_routes=[])
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probes", "worker", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    persist(args.out, build(verified(args.probes), verified(args.worker)))
