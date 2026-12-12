"""Build and independently score an attention resource profile from detached probes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, load
from attention_sim.microarch.service_curve import curve
from attention_sim.hardware.resource import phase, service, stream_rate
from harness.native import persist, sha
from harness.scoring import summary


def _line(points):
    ordered = sorted(points)
    slopes = [(y2 - y1) / (x2 - x1)
              for i, (x1, y1) in enumerate(ordered)
              for x2, y2 in ordered[i + 1:]]
    slope = max(0.0, median(slopes))
    return dict(setup_us=max(0.0, median(y - slope * x for x, y in ordered)),
                step_us=slope)


def _memory(rows):
    samples = defaultdict(list)
    for row in rows:
        tier = "hbm" if int(row["streaming"]) else "l2"
        packet, blocks = int(row["packet_bytes"]), int(row["blocks"])
        samples[tier, packet, blocks].append(packet * blocks / float(row["us"]))
    memory = {"l2": {}, "hbm": {}}
    for (tier, packet, blocks), rates in samples.items():
        memory[tier].setdefault(str(packet), {})[str(blocks)] = median(rates)
    return memory


def _bulk_memory(path, sms):
    samples = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            tier = "hbm" if int(row["streaming"]) else "l2"
            transport = row["transport"]
            packet, blocks = int(row["packet_bytes"]), int(row["blocks"])
            if (transport, packet, int(row["outstanding"])) not in (
                ("tma", 32768, 3), ("cp_async", 16384, 8),
            ):
                raise ValueError("bulk probe does not match the native issue recipe")
            samples[tier, packet, blocks].append(float(row["bytes_per_us"]))
    expected = {(tier, packet, blocks) for tier in ("l2", "hbm")
                for packet in (16384, 32768) for blocks in (1, 8, 32, sms)}
    if samples.keys() != expected or any(len(rates) != 7 or min(rates) <= 0 for rates in samples.values()):
        raise ValueError("incomplete bulk bandwidth sweep")
    memory = {"l2": {}, "hbm": {}}
    for (tier, packet, blocks), rates in samples.items():
        memory[tier].setdefault(str(packet), {})[str(blocks)] = median(rates)
    return memory


def _first_ready(path, sms):
    samples = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            packet, blocks = int(row["packet_bytes"]), int(row["blocks"])
            transport = row["transport"]
            if int(row["outstanding"]) != 1 or (transport, packet) not in (
                ("tma", 32768), ("cp_async", 16384),
            ):
                raise ValueError("expected a single outstanding transfer of a native packet")
            samples[transport, blocks, int(row["streaming"])].append(
                packet * blocks / float(row["bytes_per_us"])
            )
    expected = {(transport, blocks, cold) for transport in ("tma", "cp_async")
                for blocks in (1, 8, 32, sms) for cold in (0, 1)}
    if samples.keys() != expected or any(len(values) != 7 for values in samples.values()):
        raise ValueError("incomplete first-ready sweep")
    return {
        transport: {
            str(blocks): max(0.0, median(samples[transport, blocks, 1]) -
                             median(samples[transport, blocks, 0]))
            for blocks in (1, 8, 32, sms)
        }
        for transport in ("tma", "cp_async")
    }


def build(raw, inventory_path, bulk=None, ready=None):
    data = json.loads(raw.read_text())
    measured = json.loads(inventory_path.read_text())
    base = load()
    native = measured["cuda_attributes"]
    if (native["sm_count"], native["l2_bytes"]) != (base["sm"], base["l2"]):
        raise ValueError("B200 inventory differs from the fixed recipe evidence")
    routes = {}
    for route, geometry, depth, transport in (
        ("prefill", 256, 3, "tma"), ("decode", 32, 8, "cp_async"),
    ):
        kernel = measured["kernels"][route]
        if kernel["binary_sha256"] != data["binaries"][route]:
            raise ValueError(f"{route} native binary differs from the probe campaign")
        instructions = kernel["instructions"]
        if not instructions["UTCHMMA"] or not instructions["UTMA" if transport == "tma" else "LDGSTS"]:
            raise ValueError(f"{route} native binary does not use {transport} and BF16 MMA")
        shared = {r["smem_bytes"] for r in data["probes"]
                  if r["route"] == route and r["probe"] == "pipe"}
        if len(shared) != 1 or native["shared_bytes_per_sm"] // next(iter(shared)) != 1:
            raise ValueError(f"{route} differs from the one-CTA residency recipe")
        points = defaultdict(list)
        phases = defaultdict(dict)
        for row in data["probes"]:
            if row["route"] != route or row["split"] != "train":
                continue
            if row.get("phase_ns"):
                for name, (cycles, count) in row["phase_ns"].items():
                    selected = (row["probe"] == "resource_stats"
                                if name in ("online_to_p", "score_read", "final_stats")
                                else row["probe"] == "resource_pipe")
                    if selected:
                        phases[name][str(row["ctas"])] = cycles / (1000 * count)
            else:
                points[row["probe"], row["geometry"], row["ctas"]].append((row["steps"], row["us"]))
        compounds = {}
        for (mode, g, ctas), measurements in points.items():
            compounds.setdefault(mode, {}).setdefault(str(g), {})[str(ctas)] = _line(measurements)
        required = {"qk", "pv", "barrier", "copy_issue", "online_to_p", "score_read", "final_stats"}
        if required - phases.keys():
            raise ValueError(f"{route} missing phase evidence: {sorted(required - phases.keys())}")
        routes[route] = dict(
            geometry=geometry, kv_credits=depth, transport=transport,
            resident_ctas_per_sm=1, compiled_shared_bytes=next(iter(shared)),
            phases_us=dict(phases), compound=compounds,
        )
    clocks = defaultdict(list)
    for row in data["scalar"]:
        if row["probe"] == "dispatch":
            clocks[row["blocks"]].append(float(row["us"]))
    profile = dict(
        schema=2,
        device="b200",
        architecture="sm100",
        inventory=dict(native, global_bytes=base["global_bytes"], base_profile_id=base["id"]),
        memory=_bulk_memory(bulk, native["sm_count"]) if bulk is not None else _memory(data["stream"]),
        launch_us=median(clocks["1"]),
        routes=routes,
        provenance=dict(
            raw_sha256=sha(raw), inventory_sha256=sha(inventory_path),
            device=data["device"], binaries=data["binaries"],
            timing="detached probe graph windows, isolated phase globaltimer windows",
            rate_unit="bytes/us", duration_unit="us",
            coverage=dict(
                copy_issue="producer LSU/TMA issue and commit, no HBM completion",
                mma="operand-ready atom block and its completion barrier",
                score_read="score TMEM read with completion",
                online_to_p="mask, online max/exp/cast, handoff and P store",
                final_stats="row-sum update and correction handshake",
                pipe="unresolved copy/MMA/handoff from detached graph, applied as a floor",
                stats="explicit statistics-release wait from paired stats/common controls",
            ),
        ),
    )
    if bulk is not None:
        profile["provenance"]["bulk_sha256"] = sha(bulk)
        profile["provenance"]["coverage"]["memory"] = (
            "transport-specific rotating TMA and cp.async rings without scalar consumer; "
            "TMA 32 KiB with three slots, cp.async 16 KiB with eight slots"
        )
    if ready is not None:
        if bulk is None:
            raise ValueError("first-ready timing requires transport-matched bandwidth")
        profile["first_ready_extra_us"] = _first_ready(ready, native["sm_count"])
        profile["provenance"]["ready_sha256"] = sha(ready)
        profile["provenance"]["coverage"]["first_ready"] = (
            "streaming minus warm for one outstanding packet; concurrent with bulk fill, "
            "anchors only the first K-dependent recurrence in a resident group"
        )
    return dict(profile, id=digest(profile))


def validate_probes(raw, profile):
    rows, by_key = [], defaultdict(list)
    for row in json.loads(raw.read_text())["probes"]:
        if row["split"] != "holdout":
            continue
        route, probe, ctas = (row[key] for key in ("route", "probe", "ctas"))
        if not row.get("phase_ns"):
            params = service(profile, route, probe, row["geometry"], ctas)
            predicted = params["setup_us"] + row["steps"] * params["step_us"]
            scored = dict(route=route, probe=probe, ctas=ctas, steps=row["steps"],
                          geometry=row["geometry"], predicted_us=predicted, actual_us=row["us"])
            rows.append(scored)
            by_key[probe].append(scored)
            continue
        for name, (elapsed, count) in row["phase_ns"].items():
            if name not in profile["routes"][route]["phases_us"]:
                continue
            preferred = ("resource_stats" if name in ("online_to_p", "score_read", "final_stats")
                         else "resource_pipe")
            if preferred != probe:
                continue
            scored = dict(
                route=route, probe=name, ctas=ctas,
                geometry=row["geometry"], predicted_us=phase(profile, route, name, ctas),
                actual_us=elapsed / (1000 * count),
            )
            if scored["actual_us"] > 0:
                rows.append(scored)
                by_key[name].append(scored)
    compounds = {"pipe", "stats", "common"}
    outer = [r for r in rows if r["probe"] in compounds]
    return dict(compounds=summary(outer), isolated=summary([r for r in rows if r["probe"] not in compounds]),
                by_probe={name: summary(points) for name, points in by_key.items()}, rows=rows)


def validate_transport(bulk_path, ready_path, profile):
    bandwidth, ready = defaultdict(list), defaultdict(list)
    for path, points in ((bulk_path, bandwidth), (ready_path, ready)):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                points[row["transport"], int(row["packet_bytes"]), int(row["blocks"]),
                       int(row["streaming"])].append(float(row["bytes_per_us"]))
    bandwidth_rows = []
    for (transport, packet, blocks, cold), rates in sorted(bandwidth.items()):
        tier = "hbm" if cold else "l2"
        predicted_rate = stream_rate(profile, tier, packet, blocks)
        work = packet * blocks
        bandwidth_rows.append(dict(
            transport=transport, ctas=blocks, tier=tier,
            actual_us=work / median(rates), predicted_us=work / predicted_rate,
        ))
    ready_rows = []
    for transport, packet, blocks, cold in sorted(ready):
        if not cold:
            continue
        work = packet * blocks
        hot = median(ready[transport, packet, blocks, 0])
        evicted = median(ready[transport, packet, blocks, 1])
        ready_rows.append(dict(
            transport=transport, ctas=blocks, actual_us=work / evicted - work / hot,
            predicted_us=curve(profile["first_ready_extra_us"][transport], blocks),
        ))
    return dict(
        profile_id=profile["id"], bandwidth_holdout_sha256=sha(bulk_path),
        readiness_holdout_sha256=sha(ready_path), bandwidth=summary(bandwidth_rows),
        readiness=summary(ready_rows), bandwidth_rows=bandwidth_rows, readiness_rows=ready_rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--bulk", type=Path, help="matched transport-only bandwidth sweep")
    parser.add_argument("--ready", type=Path, help="single-outstanding-packet timing sweep")
    parser.add_argument("--bulk-holdout", type=Path)
    parser.add_argument("--ready-holdout", type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    args = parser.parse_args()
    profile = build(args.raw, args.inventory, args.bulk, args.ready)
    receipt = validate_probes(args.raw, profile)
    if args.bulk_holdout or args.ready_holdout:
        if not (args.bulk_holdout and args.ready_holdout and args.ready):
            parser.error("provide both memory holdouts and the readiness calibration")
        receipt["transport"] = validate_transport(args.bulk_holdout, args.ready_holdout, profile)
    persist(args.profile, profile)
    persist(args.score, receipt)


if __name__ == "__main__":
    main()
