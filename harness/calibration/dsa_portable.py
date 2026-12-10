"""Build the release snapshot from primitive probes and physical target inventories."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, load, read_profile
from attention_sim.microarch.dsa_prefill_resource import HEADS, TILE, QK, VALUE
from harness.native import persist, sha
from harness.validation.dsa_prefill_indexer import RAW, ROOT
from harness.validation.mla_eval import verified


def import_specs(inventory):
    migration = ROOT / "configs/migration/b200_to_b300.json"
    inventory = Path(inventory)
    sources = {migration.name: sha(migration)}
    targets = {}
    for item in json.loads(migration.read_text())["specs"]:
        sku = item["sku"]
        path = inventory / "b200.json"
        sources[path.name] = sha(path)
        scalar = json.loads(path.read_text())["physical"]["scalar_flops_s"]
        targets[sku] = dict(
            sm=item["compute"]["sm_count"],
            l2_bytes=item["on_chip"]["l2_bytes"],
            dense_bf16_flops_s=item["compute"]["dense_flops_per_s"]["bf16"],
            dram_bytes_s=item["hbm"]["nominal_bytes_per_s"],
            memory="HBM",
            scalar_flops_s=scalar,
            scalar_source="B200 inventory" if sku == "b200" else "B200 proxy",
        )
    for sku, memory in (("dv100p", "LPDDR6"), ("dv105", "LPDDR5X")):
        path = inventory / (sku + ".json")
        sources[path.name] = sha(path)
        p = json.loads(path.read_text())["physical"]
        targets[sku] = dict(
            sm=p["num_sms"],
            l2_bytes=p["l2_capacity_bytes"],
            memory=memory,
            dense_bf16_flops_s=p["bf16_tensor_flops_s"],
            dram_bytes_s=p["hbm_bandwidth_Bps"],
            scalar_flops_s=p["scalar_flops_s"],
            scalar_source="DV planning assumption",
        )
    return dict(targets=targets, inventories=sources)


def build():
    base = load()
    timing = read_profile("dsa_cluster_pipeline.json")
    legacy = timing["timing"]
    suite = verified(RAW / "portable_primitives.json")
    counters = verified(RAW / "pipeline_counters.json")
    if suite["binary"] != verified(RAW / "pipeline_primitives.json")["binary"]:
        raise ValueError("portable and original primitive binaries differ")
    snapshot = json.loads(
        (ROOT / "configs/migration/dsa_sm100_targets.json").read_text()
    )
    sources, targets = snapshot["inventories"], snapshot["targets"]
    source = targets["b200"]
    pairs = source["sm"] // 2
    tile_flops = TILE * 2 * HEADS * (QK + VALUE)
    times = {
        (r["rows"], r["valid"], r["private"], r["order"], r["mode"]): median(
            r["samples_us"]
        )
        for r in suite["rows"]
    }
    fill = verified(RAW / "portable_fill.json")
    if fill["binary"] != suite["binary"]:
        raise ValueError("incompatible wave timing fixture")
    wave = {
        (r["rows"], r["k"]): median(r["samples_us"])
        for r in fill["rows"]
        if r["mode"] == "overlap"
    }
    # Include the scheduling overhead of extra CTAs. The partial tail follows
    # an already full wave and has its own directly measured service difference.
    ks = (128, 256, 384, 512, 640, 1024)
    fill_low = median(wave[37, k] - wave[1, k] for k in ks)
    fill_high = median(wave[74, k] - wave[37, k] for k in ks)
    tail_fill = median(wave[148, k] - wave[75, k] for k in ks)
    # Paired address permutations preserve the same working set and issued instructions.
    random_factor = median(
        times[74, k, True, "shuffled", "gather"]
        / times[74, k, True, "ordered", "gather"]
        for k in (384, 768, 1024, 1536, 2048)
    )

    def hit_bytes(reuse):
        return next(
            r
            for r in counters["rows"]
            if r["mode"] == "gather" and r["reuse"] == reuse and r["cold"] == 0
        )

    # Use the excess DRAM bytes seen for private KV, subtracting the shared shell.
    private_miss = max(
        0.0,
        (hit_bytes(0)["dram_read_bytes"] - hit_bytes(1)["dram_read_bytes"])
        / ((74 - 1) * 1024 * 2 * QK),
    )
    params = dict(
        launch_us=legacy["launch_us"],
        shell_us=legacy["shell_us"],
        first_sync_us=max(
            0.0,
            legacy["first_tile_us"]
            - legacy["gather_full_us"]
            - legacy["compute_full_us"],
        ),
        gather_issue_us=legacy["gather_full_us"],
        mma_efficiency=pairs
        * tile_flops
        / (legacy["compute_full_us"] * source["dense_bf16_flops_s"] / 1e6),
        softmax_scores_us=timing["soft_scores_per_us"],
        map_start_us=timing["map_one_us"],
        map_rows_us=timing["map_rows_per_us"],
        fill_low_us=fill_low,
        fill_high_us=fill_high,
        tail_fill_us=tail_fill,
        l2_bytes_us=max(base["l2_bw"].values()),
        dram_efficiency=max(base["hbm"].values()) / (source["dram_bytes_s"] / 1e6),
        shuffle_factor=random_factor,
        private_miss_fraction=min(1.0, private_miss),
    )
    doc = dict(
        kind="dsa_sm100_portable",
        device="b200",
        base_id=base["id"],
        parameters=params,
        targets=targets,
        sources=dict(
            inventories=sources,
            cluster=timing["id"],
            counters=counters["id"],
            primitive=suite["id"],
            fill=fill["id"],
        ),
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--import-specs", type=Path, metavar="LLMINFERSIM_PHYSICAL_PROFILES"
    )
    a = parser.parse_args()
    persist(a.out, import_specs(a.import_specs) if a.import_specs else build())
