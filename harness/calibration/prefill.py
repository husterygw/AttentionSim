"""Compress paired CUTLASS controls before inference. No worker timings."""
from statistics import median

from attention_sim.hardware.resource import load_resource
from attention_sim.hardware.loader import digest
from harness.calibration.delta_module import ROOT
from harness.native import persist


def build():
    hw = load_resource()
    route = hw["routes"]["prefill"]
    rows = {}
    for count in ("32", str(hw["inventory"]["sm_count"])):
        def cost(probe, key):
            return median(t[count][key] for t in route["compound"][probe].values())

        rows[count] = dict(
            fill=cost("pipe","setup_us") + max(0, cost("stats","setup_us") - cost("common","setup_us")),
            pipe=cost("pipe","step_us"),
            online=max(0, cost("stats","step_us") - cost("common","step_us")),
        )
    phases = route["phases_us"]
    # Per-CTA instruction latency varies little with grid size. Remove the
    # paired barrier at calibration, once per timing loop.
    fixed = {name: median(v.values()) for name,v in phases.items() if name not in ("kv_wait","barrier")}
    for key in ("qk","pv"):
        fixed[key] -= median(phases["barrier"].values())
    # The fixed BF16 path has the same issued MAC count for QK and PV.
    fixed["mma"] = median((fixed.pop("qk"), fixed.pop("pv")))
    doc = dict(source=hw["id"], steady=rows, phases=fixed,
               first=median(hw["first_ready_extra_us"][route["transport"]].values()))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200/dense_prefill.json",build())
