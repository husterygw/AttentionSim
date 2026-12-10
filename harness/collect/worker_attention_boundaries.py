"""Extract native attention boundaries from scheduler-partitioned GPU traces."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from harness.collect.worker_attention import activity, gpu_events
from harness.collect.worker_attention_followup import (
    DSA_INDEX,
    DSA_MAIN,
    FLASH_KDA,
    GATED_CORE,
    MEGA_MAIN,
    MLA_CORE,
    V4_MAIN,
)


SPEC = {
    "gdn": re.compile(r"gdn_decode_post_conv_mtp_kernel"),
    "kda": re.compile(r"fused_recurrent_kda_fwd_kernel"),
}
EMBED = re.compile(r"embedding_rms_norm|_fused_embed_norm_kernel")
FFN = re.compile(r"fused_(?:_to_copy_)?add_rms_norm")
NCCL = re.compile(r"ncclDevKernel_.*(?:AllGather|ReduceScatter)", re.I)
DECODE_MAIN = re.compile(r"fmhaSm.*ForGen|fmhaReduction", re.I)
MEGA_GATHER = re.compile(
    r"_dequantize_and_gather_k_(?:nvfp4|cache_triton)"
    r"|kernel_cutlass_device_kernel_tensorptrbf16gmem.*"
    r"tensorptri8gmemalign32o(?P<block>\d+)512i64div325121_"
    r"tensorptri8gmemalign32o(?P=block)16i64div32161"
)


def selected(events, pattern):
    return [e for e in events if pattern.search(e["name"])]


def layer_events(events):
    begin = next(i for i, event in enumerate(events) if EMBED.search(event["name"]))
    end = next(
        i for i in range(begin + 1, len(events)) if FFN.search(events[i]["name"])
    )
    return events[begin + 1 : end]


def leaf(stages, pattern):
    if not stages:
        raise ValueError("missing native attention boundary")
    trace = activity(stages)
    names = [pattern.search(e["name"])[0] for e in stages]
    return {"us": trace["busy_us"], "route": names, "span_us": trace["span_us"]}


def compact(stages):
    if not stages:
        raise ValueError("missing measured stage")
    timing = activity(stages)
    return {
        "us": timing["busy_us"],
        "span_us": timing["span_us"],
        "route": [e["name"].split("<", 1)[0][:160] for e in stages],
    }


def mla_core(events):
    series = selected(events, MLA_CORE)
    if len(series) < 3 or "merge_attn_states" not in series[-1]["name"]:
        raise ValueError("missing tail, history or merge")
    current = compact(series[:1])
    history = compact([e for e in series[1:-1] if "FlashAttention" in e["name"]])
    merge = compact([e for e in series if "FlashAttention" not in e["name"]])
    return {
        "current": current,
        "history": history,
        "merge": merge,
        "core": leaf(series, MLA_CORE),
    }


def sharded(events, case):
    kind = case["kind"]
    kernel = DECODE_MAIN if kind == "dcp" else MLA_CORE
    main = selected(events, kernel)
    if not main:
        raise ValueError("native CP attention did not run")
    first, last = events.index(main[0]), events.index(main[-1])
    prefix = [i for i, e in enumerate(events[:first]) if NCCL.search(e["name"])]
    if not prefix:
        raise ValueError("no attention-associated NCCL gather")
    if kind == "dcp":
        tail = [
            i
            for i in range(last + 1, len(events))
            if re.search(r"ncclDevKernel_.*ReduceScatter", events[i]["name"], re.I)
        ]
        if not tail:
            raise ValueError("no DCP output reduce scatter")
        start, end = prefix[-1], tail[0]
    else:
        start, end = prefix[-2] if len(prefix) > 1 else prefix[-1], last
    rank = events[start : end + 1]
    return {
        "core": leaf(main, kernel),
        "collective": leaf(selected(rank, NCCL), NCCL),
        "rank_interval": compact(rank),
    }


def extract(path, case, *, record_v41_chunk_geometry=False):
    _, steps, partitions = gpu_events(path)
    if not steps:
        raise ValueError("worker step missing")
    kind, phase = case["kind"], case["phase"]
    b, q = case["b"], case["q"]
    schedule = [s[0] for s in steps]
    if case.get("draft_tokens"):
        requested = case["draft_tokens"] + 1
        draft = [
            leaf(selected(kernels, SPEC[kind]), SPEC[kind])
            for step, (kernels, graphs) in zip(schedule, partitions, strict=True)
            if step == (0, 0, b, b * requested) and graphs == 1
        ]
        if not draft:
            raise ValueError("no full-batch speculative step with the requested drafts")
        return {
            "spec_steps": draft,
            "schedule": schedule,
            "draft_query_tokens": requested,
        }

    if kind == "kda" and phase == "chunk":
        if sum(s[1] for s in schedule) != b * q or any(
            s[0] != b or s[2:] != (0, 0) for s in schedule
        ):
            raise ValueError(f"prefix reuse schedule mismatch: {schedule}")
        native = [
            leaf(selected(events, FLASH_KDA), FLASH_KDA) for events, _ in partitions
        ]
        return {"steps": native, "schedule": schedule}

    expected = (0, 0, b, b) if phase == "decode" else (b, b * q, 0, 0)
    effective_geometry = None
    if schedule[-1] != expected:
        scheduled_batch, scheduled_tokens, decode_batch, decode_tokens = schedule[-1]
        if (
            record_v41_chunk_geometry and kind == "v41" and phase == "chunk"
            and len(schedule) == 1 and scheduled_batch == b and not decode_batch
            and not decode_tokens and scheduled_tokens % b == 0
            and 0 < scheduled_tokens < b * (q + case["p"])
        ):
            executed = scheduled_tokens // b
            effective_geometry = {"q": executed, "p": q + case["p"] - executed}
        else:
            raise ValueError(f"expected {expected}, observed {schedule}")
    events, graphs = partitions[-1]
    if phase == "decode" and graphs != 1:
        raise ValueError("missing final CUDA Graph decode replay")
    if kind in ("dcp", "pcp"):
        return {**sharded(events, case), "schedule": schedule}
    if kind == "v41":
        # The SWA fixture has three layers. Select the SWA leaf before the two
        # compressed layers and leave its full layer boundary unqualified.
        candidates = selected(events, MEGA_MAIN)
        count = 1 if case["ratio"] else 3
        if len(candidates) != count:
            raise ValueError(
                f"expected {count} fused attention calls, got {len(candidates)}"
            )
        boundaries = {"core": leaf(candidates[:1], MEGA_MAIN), "schedule": schedule}
        if effective_geometry is not None:
            boundaries["effective_geometry"] = effective_geometry
        if phase != "decode":
            before_core = events[:events.index(candidates[0])]
            gather = selected(before_core, MEGA_GATHER)
            expected_gathers = 2 if case["ratio"] else 1
            if len(gather) == expected_gathers:
                boundaries["kv_prepare"] = compact(gather)
        return boundaries
    if kind in ("gated", "kda"):
        pattern = GATED_CORE if kind == "gated" else FLASH_KDA
        boundaries = {"core": leaf(selected(events, pattern), pattern)}
        try:
            if kind == "gated":
                focus = next(
                    i for i, e in enumerate(events) if pattern.search(e["name"])
                )
                start = max(
                    i
                    for i in range(focus)
                    if "vllm::rms_norm_kernel" in events[i]["name"]
                )
                end = next(
                    i
                    for i in range(focus + 1, len(events))
                    if FFN.search(events[i]["name"])
                )
                boundaries["module"] = compact(events[start + 1 : end])
            else:
                boundaries["module"] = compact(layer_events(events))
        except (StopIteration, ValueError):
            pass
        return {**boundaries, "schedule": schedule}
    if kind == "v4":
        try:
            start = next(
                i for i, e in enumerate(events) if "mhc_pre_big_fuse" in e["name"]
            )
            end = next(
                i
                for i in range(start + 1, len(events))
                if re.search(r"mhc_(?:fused|post)_tilelang", events[i]["name"])
            )
        except StopIteration as e:
            raise ValueError("V4 first attention-layer boundaries are absent") from e
        layer = events[start + 1 : end]
        return {
            "core": leaf(selected(layer, V4_MAIN), V4_MAIN),
            "module": compact(layer),
            "schedule": schedule,
        }
    try:
        layer = layer_events(events)
    except StopIteration as e:
        raise ValueError("no unambiguous attention layer start/end in step") from e
    boundaries = {}
    if kind == "mla":
        boundaries = mla_core(layer)
    elif kind == "dsa":
        for name, pattern in (("core", DSA_MAIN), ("indexer", DSA_INDEX)):
            stages = selected(layer, pattern)
            if stages:
                boundaries[name] = leaf(stages, pattern)
                if name == "indexer":
                    boundaries["indexer_steps_us"] = [e["dur"] for e in stages]
    return {**boundaries, "module": compact(layer), "schedule": schedule}


def pack(panel, incoming, output, *, replace=False, record_v41_chunk_geometry=False):
    candidates, traces = {}, defaultdict(list)
    for folder in incoming:
        for path in sorted(folder.glob("*.json")):
            if path.stem in candidates and not replace:
                raise ValueError(f"duplicate worker case {path.stem}")
            candidates[path.stem] = path
        for path in sorted((folder / "traces").rglob("*.pt.trace.json.gz")):
            match = re.match(r"case-(.+)-([0-9]+)_", path.name)
            if match:
                traces[(folder, match[1], int(match[2]))].append(path)
    rows = []
    for case in json.loads(panel.read_text())["rows"]:
        key = case["id"]
        origin = candidates.get(key)
        if origin is None:
            continue
        row = json.loads(origin.read_text())
        record = {k: v for k, v in row.items() if k != "samples"}
        if row["case"] != case:
            raise ValueError(f"trace geometry mismatch {key}")
        if not row.get("error"):
            try:
                n = 2 if case["kind"] in ("dcp", "pcp") else 1
                samples = []
                for j in range(len(row["samples"])):
                    paths = traces[origin.parent, key, j]
                    if len(paths) != n:
                        raise ValueError(f"expected {n} rank files, got {len(paths)}")
                    samples.append([
                        extract(path, case, record_v41_chunk_geometry=record_v41_chunk_geometry)
                        for path in paths
                    ])
                record["samples"] = samples
            except ValueError as e:
                record["error"] = str(e)
        rows.append(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("incoming", type=Path, nargs="+")
    p.add_argument(
        "--replace",
        action="store_true",
        help="later folders contain deliberate retries",
    )
    p.add_argument("--record-v41-chunk-geometry", action="store_true")
    a = p.parse_args()
    pack(a.panel, a.incoming, a.output, replace=a.replace,
         record_v41_chunk_geometry=a.record_v41_chunk_geometry)


if __name__ == "__main__":
    main()
