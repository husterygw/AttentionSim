"""Freeze sparse-specific services from detached controls and existing counters."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.geometry import QK, TILE, VALUE
from attention_sim.hardware.resource import load_resource, stream_rate
from harness.calibration.dsa_pipeline import build_cluster
from harness.native import persist
from harness.validation.mla_eval import verified


def build(probe, counters, order, followup=None, combined=None):
    hardware = load_resource()
    primitives, counter_data, order_data = map(verified, (probe, counters, order))
    pipeline = build_cluster(probe)
    sm = hardware["inventory"]["sm_count"]
    slots = sm // 2
    samples = {(r["mode"], r["rows"], r["valid"], r["reuse"], r["cold"]): median(r["samples_us"])
               for r in primitives["rows"]}
    reads = {(r["mode"], r["reuse"], r["cold"]): r["dram_read_bytes"] for r in counter_data["rows"]}
    # Difference-in-differences removes non-KV DRAM reads from the detached probe.
    retained = ((reads["gather", 0, 1] - reads["gather", 1, 1])
                - (reads["gather", 0, 0] - reads["gather", 1, 0]))
    retained = min(hardware["inventory"]["l2_bytes"], max(0, retained))

    def gap(k):
        return samples["gather", slots, k, False, False] - samples["gather", slots, k, True, False]

    # A data beat for a miss occupies both tiers. The exposed prefix is the
    # incremental gather slope while the remainder can overlap the L2 return.
    hbm = stream_rate(hardware, "hbm", 32768, sm)
    exposed = (gap(2048) - gap(512)) * hbm / (slots * (2048 - 512) * 2 * QK)
    if not 0 < retained or not 0 < exposed <= 1:
        raise ValueError("invalid detached cache and gather calibration")
    t = {(r["rows"], r["valid"], r["private"], r["order"]): median(r["samples_us"])
         for r in order_data["rows"] if r["mode"] == "gather"}
    matched = [(rows, k, private) for rows, k, private, name in t
               if name == "ordered" and (rows, k, private, "shuffled") in t and k >= 512]
    layout_extra = max(0.0, median(t[key + ("shuffled",)] / t[key + ("ordered",)] - 1 for key in matched))
    timing = pipeline["timing"]
    doc = dict(
        schema=1, device="b200", vllm="0.32.0", base_id=hardware["id"],
        recipe="flashmla_sm100_bf16_h128_d576",
        services=dict(
            launch_us=timing["launch_us"], shell_us=timing["shell_us"],
            first_fill_us=timing["first_tile_us"], tensor_tile_us=timing["compute_full_us"],
            gather_bytes_per_cluster_us=2 * (QK + VALUE) * TILE / timing["gather_full_us"],
            soft_scores_per_us=pipeline["soft_scores_per_us"],
            single_wave_fill_us=pipeline["single_wave_fill_us"],
            map_one_us=pipeline["map_one_us"], map_rows_per_us=pipeline["map_rows_per_us"],
            retained_kv_bytes=retained, hbm_prefix_fraction=exposed, layout_extra=layout_extra,
        ),
        provenance=dict(gather_pipeline=primitives["id"], gather_counters=counter_data["id"],
                        gather_order=order_data["id"], remap=pipeline["map_profile_id"],
                        flashmla_source="0eee43b12f034b657133cf2afca6a72ebb6efccf"),
    )
    if followup is not None:
        extra = verified(followup)
        if extra["device"] != primitives["device"] or extra["binary"] != primitives["binary"]:
            raise ValueError("follow-up probes must use the same binary and SKU")
        t = {(r["rows"], r["length"], r["shared"], r["order"], r["mode"], r["cache"]): median(r["samples_us"])
             for r in extra["rows"]}

        def penalty(n, k, shared):
            return t[n, k, shared, "shuffled", "gather", "steady"] - t[n, k, shared, "ordered", "gather", "steady"]

        # Paired gathers isolate the extra DRAM service associated with
        # scattered misses. Remove the order cost already visible in L2 hits.
        hbm_order = median((penalty(n, k, False) - penalty(n, k, True)) * hbm
                           / ((n*k*2*QK - retained) * exposed)
                           for n in (74, 147) for k in (1920, 2048))

        def cold_delta(n, mode):
            return t[n, 512, True, "ordered", mode, "cold"] - t[n, 512, True, "ordered", mode, "warm"]

        # Same single-node graph on both sides. Compute retains the initial
        # loads and captures cold shell cost, so this is a conservative extra
        # wait attributable to the gather path.
        first_miss = median(cold_delta(n, "gather") - cold_delta(n, "compute")
                            - (512+n-1)*2*QK/hbm for n in (74, 147))
        if min(hbm_order, first_miss) <= 0:
            raise ValueError("missing separated sparse HBM effects")
        doc["services"].update(hbm_scatter_extra=hbm_order, first_miss_us=first_miss)
        doc["provenance"]["matched_gather"] = extra["id"]
    if combined is not None:
        paired = verified(combined)
        if paired["device"] != primitives["device"] or paired["binary"] != primitives["binary"]:
            raise ValueError("combined probes must use the same binary and SKU")
        t = {(r["rows"], r["length"], r["shared"], r["order"]): median(r["samples_us"])
             for r in paired["rows"] if r["mode"] == "overlap" and r["cache"] == "steady"}

        def order_gap(n, k, shared):
            return t[n, k, shared, "shuffled"] - t[n, k, shared, "ordered"]

        # The overlap probe observes the part of layout-dependent work that
        # remains visible to the Tensor pipeline. Calibrate this time outside
        # the shared-byte queue, whose modeled cohorts can align artificially.
        domains = [(n, k) for n in (74, 147) for k in (1536, 1920, 2048)]
        l2 = stream_rate(hardware, "l2", 32768, sm)
        layout_l2 = median(order_gap(n, k, True)*l2/(n*k*2*(QK+VALUE)) for n, k in domains)
        layout_hbm = median((order_gap(n, k, False)-order_gap(n, k, True))*hbm/(n*k*2*QK-retained)
                            for n, k in domains)
        doc["services"].update(layout_extra=max(0., layout_l2), hbm_scatter_extra=max(0., layout_hbm))
        doc["provenance"]["gather_tensor_overlap"] = paired["id"]
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("probe", "counters", "order", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--combined", type=Path)
    args = parser.parse_args()
    persist(args.output, build(args.probe, args.counters, args.order, args.followup, args.combined))
