"""Consume primitive measurements only. Complete attention latency is held out."""

import csv
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from .native import sha


def build(raw, suite_path, output):
    raw = Path(raw)

    def read(name):
        return json.loads((raw / name).read_text())

    cfg = json.loads(Path(suite_path).read_text())
    obs = read("primitive.json")
    inv = read("inventory.json")
    if obs["mode"] != "primitive" or obs["suite_sha256"] != sha(suite_path):
        raise ValueError("primitive suite differs from locked suite")
    p = dict(
        schema=1,
        device="b200",
        source="isolated and compound microbenchmarks",
        routes={},
    )
    inputs = [
        "inventory.json",
        "primitive.json",
        "scalar.csv",
        "tensor_bf16.json",
        "memory.json",
        "paged_primitives.json",
    ]
    controls = {mode: read(mode + ".json") for mode in ("stats", "common")}
    for mode, table in controls.items():
        if table["mode"] != mode or table["suite_sha256"] != sha(suite_path):
            raise ValueError("mismatched compound probe")
        inputs.append(mode + ".json")
    inputs.extend(
        ["head_pack.json", "query_rows.json", "stream.csv", "inventory_controls.json"]
    )
    extra_inventory = read("inventory_controls.json")
    for mode, data in controls.items():
        for route in ("prefill", "decode"):
            control = extra_inventory["kernels"][route + "_" + mode]
            if data["binaries"][route] != control["binary_sha256"]:
                raise ValueError("control binary signature mismatch")
    p["sources"] = {f: sha(raw / f) for f in inputs}
    hw = inv["device"]["inventory"]
    p["sm"] = hw["compute"]["sm_count"]
    p["l2"] = hw["on_chip"]["l2_bytes"]
    p["global_bytes"] = hw["hbm"]["capacity_bytes"]
    p["tensor"] = read("tensor_bf16.json")["by_cta_group"]["1"]
    p["hbm"] = dict(
        zip(
            map(str, read("memory.json")["bandwidth"]["hbm"]["blocks"]),
            read("memory.json")["bandwidth"]["hbm"]["bytes_per_us"],
        )
    )
    with (raw / "scalar.csv").open() as f:
        scalar = list(csv.DictReader(f))
    for route in ("decode", "prefill"):
        bq, bk, w = (128, 64, 32) if route == "decode" else (256, 128, 128)
        rows = [r for r in obs["rows"] if r["split"] == "train" and r["route"] == route]
        kernel = inv["kernels"][route]
        if (
            not kernel["instructions"]["matrix"]
            or not kernel["instructions"]["exp2"]
            or obs["binaries"][route]
            != inv["kernels"][route + "_pipe"]["binary_sha256"]
        ):
            raise ValueError("wrong kernel profile")
        scope = dict(
            tile_q=bq,
            tile_k=bk,
            resources=dict(
                registers_per_thread=kernel["registers"],
                # Both actual kernels allocate the entire per-SM TMEM.
                tmem_columns=512,
                smem_bytes=rows[0]["smem_bytes"],
            ),
            pipe={},
            online={},
            sass=kernel["sass_sha256"],
        )
        if scope["resources"]["smem_bytes"] > hw["on_chip"]["limits"]["smem_per_block"]:
            raise ValueError("invalid shared buffer")
        for blocks in cfg["primitive_train_blocks"]:
            measurements = {
                int((r["shape"][3] + r["shape"][4]) / bk): median(r["samples_us"])
                for r in rows
                if r["shape"][1] == blocks
            }
            if set(measurements) != {2, 8, 32}:
                raise ValueError("missing AB07 training coordinates")
            step = (measurements[32] - measurements[8]) / 24
            startup = measurements[2] - 2 * step
            if min(step, startup) <= 0:
                raise ValueError("unidentifiable pipeline service")
            entry = dict(step_us=step, setup_us=startup)
            for mode, table in controls.items():
                samples = {
                    int(sum(r["shape"][3:]) / bk): median(r["samples_us"])
                    for r in table["rows"]
                    if r["split"] == "train"
                    and r["route"] == route
                    and r["shape"][1] == blocks
                }
                slope = (samples[32] - samples[8]) / 24
                entry[mode + "_step_us"] = slope
                entry[mode + "_setup_us"] = samples[2] - 2 * slope
            scope["pipe"][str(blocks)] = entry

            def sample(n):
                return median(
                    float(r["us"])
                    for r in scalar
                    if r["probe"] == "online"
                    and int(r["width"]) == w
                    and int(r["blocks"]) == blocks
                    and int(r["repeats"]) == n
                )

            scope["online"][str(blocks)] = max(0.0, (sample(32) - sample(8)) / 24)
        p["routes"][route] = scope
    pack = read("head_pack.json")
    p["routes"]["decode"]["packed"] = {}
    for group in (4, 32):
        grid = {}
        for c in (1, 8, 32):
            entry = {}
            for mode, prefix in [
                ("primitive", ""),
                ("stats", "stats_"),
                ("common", "common_"),
            ]:
                m = {
                    r["tiles"]: median(r["samples_us"])
                    for r in pack["rows"]
                    if r["pack"] == group and r["blocks"] == c and r["mode"] == mode
                }
                rate = (m[32] - m[8]) / 24
                entry[prefix + "step_us"] = rate
                entry[prefix + "setup_us"] = max(0.0, m[2] - 2 * rate)
            grid[str(c)] = entry
        p["routes"]["decode"]["packed"][str(group)] = grid
    qrows = read("query_rows.json")
    if qrows["suite_sha256"] != sha(suite_path) or pack["suite_sha256"] != sha(
        suite_path
    ):
        raise ValueError("unmatched shape-conditioned probe suite")
    grouped = {}
    for r in qrows["rows"]:
        cell = grouped.setdefault(str(r["rows"]), {}).setdefault(str(r["blocks"]), {})
        cell.setdefault(r["mode"], {})[r["tiles"]] = median(r["samples_us"])
    for blocks in grouped.values():
        for c, controls_by_mode in blocks.items():
            entry = {}
            for mode, prefix in [
                ("primitive", ""),
                ("stats", "stats_"),
                ("common", "common_"),
            ]:
                samples = controls_by_mode[mode]
                near = (samples[8] - samples[2]) / 6
                far = (samples[32] - samples[8]) / 24
                if min(near, far) <= 0:
                    raise ValueError("invalid query probe slope")
                entry[prefix + "step_us"] = near
                entry[prefix + "long_step_us"] = far
                entry[prefix + "setup_us"] = max(0.0, samples[2] - 2 * near)
            blocks[c] = entry
    p["routes"]["prefill"]["query_rows"] = grouped
    streams = list(csv.DictReader((raw / "stream.csv").read_text().splitlines()))
    p["kv_service"] = {}
    for packet in (16384, 32768):
        p["kv_service"][str(packet)] = {}
        for c in cfg["primitive_train_blocks"]:
            p["kv_service"][str(packet)][str(c)] = {
                label: median(
                    float(r["us"])
                    for r in streams
                    if int(r["packet_bytes"]) == packet
                    and int(r["blocks"]) == c
                    and int(r["streaming"]) == value
                )
                for value, label in [(0, "hot_us"), (1, "stream_us")]
            }
    p["l2_bw"] = dict(
        zip(
            map(str, read("memory.json")["bandwidth"]["l2"]["blocks"]),
            read("memory.json")["bandwidth"]["l2"]["bytes_per_us"],
        )
    )
    paged = read("paged_primitives.json")
    if any(
        r["probe"] not in ("score", "normalize_value", "merge") for r in paged["rows"]
    ):
        raise ValueError("unexpected paged calibration record")
    p["paged"] = {}
    for r in paged["rows"]:
        axis = r["splits"] if r["probe"] == "merge" else r["tokens"] // 16
        bucket = p["paged"].setdefault(r["probe"], {}).setdefault(str(r["ctas"]), {})
        bucket.setdefault(str(axis), []).append(median(r["samples_us"]))
    for probes in p["paged"].values():
        for coords in probes.values():
            for axis, values in coords.items():
                coords[axis] = median(values)
    p["id"] = digest(p)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(p, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return p
