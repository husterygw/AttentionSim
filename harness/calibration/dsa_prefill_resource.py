"""Build the sparse resource profile exclusively from independent service probes."""
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, load, read_profile
from harness.validation.mla_eval import verified


def build(raw, base_path=None, launch_path=None):
    raw = Path(raw)
    probes = verified(raw / "dsa/prefill_resource_primitives.json")
    times = {k: median(v) for k, v in probes["rows"].items()}
    base = load(base_path)
    launch = read_profile("mla.json", launch_path)
    if probes["device"] != "NVIDIA B200" or launch["base_id"] != base["id"]:
        raise ValueError("B200 resource calibration platform mismatch")
    tensor = json.loads((raw / "tensor_bf16.json").read_text())["by_cta_group"]["2"]
    mma = dict(zip(tensor["widths"], tensor["flops_per_us"], strict=True))
    rates = {}
    for name, size in (("resident", 16384), ("streaming", 262144)):
        for pattern in ("ordered", "shuffled"):
            key = f"gather_{name}_{pattern}"
            rates[key] = size * 576 * 2 / (times[key] - launch["launch_us"])
    rates.update(
        qk_flops_per_us=mma[128],
        pv_flops_per_us=mma[256],
        soft_scores_per_us=2048**2 * 32 / (times["soft_33"] - times["soft_1"]),
        map_rows_per_us=4095 / (times["map_4096"] - times["map_1"]),
        map_one_us=times["map_1"],
        launch_us=launch["launch_us"],
    )
    if any(v <= 0 for v in rates.values()):
        raise ValueError("nonpositive measured service")
    doc = dict(kind="dsa_sm100_head128_resource", device="b200", base_id=base["id"],
               primitives_id=probes["id"], tensor_id=digest(tensor),
               launch_profile_id=launch["id"], rates=rates)
    return dict(doc, id=digest(doc))
