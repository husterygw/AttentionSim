"""Score the matched-write MLA diagnosis without changing publication thresholds."""

import argparse
from itertools import permutations
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla.worker_bf16 import PAGE, STATES
from harness.calibration.worker_mla import counter_evidence, geometry
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.worker_mla_fp8 import check_launch
from harness.validation.worker_paged_decode import compare


WRITERS = ("kv_update", "kv_update_scratch")
ORDERS = tuple(permutations(STATES))
# Each group visits every state in every graph position exactly once.
ORDER_GROUPS = ((0, 3, 4), (1, 2, 5))
STAGES = ("main_us", "reducer_us", "gap_us", "core_us", "kernel_sum_us")
CONTROLS = {"warm": ("warm", WRITERS[0]), "cold": ("cold", WRITERS[0]),
            "after_kv_write": ("after_kv_write", WRITERS[0]),
            "after_scratch_write": ("after_kv_write", WRITERS[1])}


def validate_timing(row, forecast):
    b, k = row["batch"], row["length"]
    page_map = row["page_table"]
    pages = {p for table in page_map for p in table}
    if (len(page_map) != b or any(len(table) != ceil(k / PAGE) for table in page_map) or
        pages != set(range(b * ceil(k / PAGE))) or
        row["slots"] != [table[-1] * PAGE + (k - 1) % PAGE for table in page_map] or
        not row["reference"]["within_reference_tolerance"]):
        raise ValueError(f"invalid FP8 MLA diagnostic fixture {(b, k)}")
    check_launch(row["launch"], forecast, low=True)
    has_merge = len(row["launch"]) == 2
    samples = {}
    for entry in row["samples"]:
        order, state, writer = tuple(entry["order"]), entry["state"], entry["writer"]
        key = order, state, writer
        if key in samples or order.index(state) != entry["position"]:
            raise ValueError("sampling repeated a graph position")
        if any(len(entry[stage]) != (5 if stage == "main_us" or has_merge else 0) or
               any(not isfinite(x) for x in entry[stage]) for stage in STAGES[:3]):
            raise ValueError("incomplete MLA timing")
        core = kernel_sum = entry["main_us"]
        if has_merge:
            kernel_sum = [main + merge for main, merge in zip(entry["main_us"], entry["reducer_us"], strict=True)]
            core = [total - min(merge, max(0., -gap)) for total, merge, gap in zip(
                kernel_sum, entry["reducer_us"], entry["gap_us"], strict=True)]
        samples[key] = dict(entry, core_us=core, kernel_sum_us=kernel_sum)
    expected = {(order, state, writer) for order in ORDERS for state in STATES for writer in WRITERS}
    if samples.keys() != expected:
        raise ValueError("cache states and writers must span all graph orders")
    return samples


def measurements(samples, names, stage, orders):
    values = {}
    for name in names:
        state, writer = CONTROLS[name]
        # Both writers see the same work in warm/cold because neither writes.
        sources = WRITERS if state in ("warm", "cold") else (writer,)
        values[name] = [v for i in orders for w in sources for v in samples[ORDERS[i], state, w][stage]]
    return values


def contrast(samples, before, after):
    paired = {}
    for stage in STAGES:
        groups = []
        for orders in (*ORDER_GROUPS, range(len(ORDERS))):
            v = measurements(samples, (before, after), stage, orders)
            if v[before]:
                groups.append(compare(v[before], v[after], {}, {}))
        if groups:
            paired[stage] = groups
    return paired


def stable_direction(contrast_groups):
    if not contrast_groups or not all(p["decisive"] for p in contrast_groups):
        return 0
    signs = {1 if p["actual_delta_us"] > 0 else -1 for p in contrast_groups}
    return signs.pop() if len(signs) == 1 else 0


def ordered_medians(series):
    result = {}
    for state in CONTROLS:
        stages = {stage: [] for stage in STAGES}
        for i in range(len(ORDERS)):
            for stage, values in stages.items():
                group = measurements(series, (state,), stage, (i,))[state]
                if group:
                    values.append(median(group))
        result[state] = stages
    return result


def observed_ranges(series):
    result = {}
    for state in CONTROLS:
        stages = {}
        for stage in STAGES:
            values = measurements(series, (state,), stage, range(len(ORDERS)))[state]
            if values:
                stages[stage] = [min(values), median(values), max(values)]
        result[state] = stages
    return result


def summarize(timings, evidence, frozen, serialized=None):
    if (timings["protocol"] != "all_orders_matched_writer" or timings["vllm"] != "0.32.0" or
        {r["uuid"] for r in evidence["rows"]} != {timings["uuid"]}):
        raise ValueError("timing and counter evidence must use the matched protocol and the same B200")
    forecasts = {(r["batch"], r["length"]): r["forecasts"]["after_kv_write"] for r in frozen["controls"]}
    counters = {(r["batch"], r["length"], r["state"]): r["stages"] for r in evidence["rows"]}
    cases = [(r["batch"], r["length"]) for r in timings["rows"]]
    if (len(set(cases)) != len(cases) or {b for b, _ in cases} != {1, 2, 4, 8, 16, 32} or
        counters.keys() != {(*shape, state) for shape in cases for state in CONTROLS} or len(counters) != len(evidence["rows"])):
        raise ValueError("missing MLA diagnostic shape or counter state")
    serial_rows = {}
    if serialized is not None:
        if (serialized["protocol"] != timings["protocol"] or serialized["pdl"] != "off" or
            (serialized["uuid"], serialized["vllm"]) != (timings["uuid"], timings["vllm"]) or
            [(r["batch"], r["length"]) for r in serialized["rows"]] != cases):
            raise ValueError("PDL contrast differs in device, version, or shapes")
        serial_rows = {(r["batch"], r["length"]): r for r in serialized["rows"]}

    rows = []
    for sample in timings["rows"]:
        b, k = sample["batch"], sample["length"]
        forecast = forecasts[b, k]
        series = validate_timing(sample, forecast)
        workloads = {state: counters[b, k, state] for state in CONTROLS}
        for stages in workloads.values():
            if ([s["grid"] for s in stages] != geometry(forecast["geometry"], forecast["launch"]) or
                stages[0]["kernel"] != sample["launch"][0]["kernel"] or
                stages[0]["tensor_flops"] != forecast["geometry"]["issued_tensor_flops"] or stages[0]["bf16_tensor_flops"] != 0):
                raise ValueError(f"profiling changed FP8 MLA kernel or issued work {(b, k)}")
            # Nsight and CUPTI spell CUDA C++ template arguments differently.
            if len(stages) == 2 and any("fmhaReductionKernel" not in name for name in (
                    stages[1]["kernel"], sample["launch"][1]["kernel"])):
                raise ValueError("unexpected MLA reduction kernel in the counter trace")

        comparisons = {name: contrast(series, before, after) for name, before, after in (
            ("warm_to_cold", "warm", "cold"), ("append_to_cold", "after_kv_write", "cold"),
            ("scratch_to_cold", "after_scratch_write", "cold"), ("append_to_scratch", "after_kv_write", "after_scratch_write"))}
        reads = {state: [dict(dram=s["dram_read"], l2=s["l2_read"]) for s in stages] for state, stages in workloads.items()}
        stable = {stage: stable_direction(groups) for stage, groups in comparisons["append_to_scratch"].items()}
        residency = (stable["main_us"] == stable["core_us"] == 1 and
                     reads["after_scratch_write"][0]["dram"] > reads["after_kv_write"][0]["dram"])
        reducer = (stable.get("reducer_us") == stable["core_us"] == 1 and
                   reads["after_scratch_write"][1]["dram"] > reads["after_kv_write"][1]["dram"])
        row = dict(batch=b, length=k, medians_by_order=ordered_medians(series), contrasts=comparisons, reads_bytes=reads,
                   main_residency_supported=residency, reducer_residency_supported=reducer)
        if serialized is not None:
            control = serial_rows[b, k]
            if any(sample[key] != control[key] for key in ("launch", "page_table", "slots")):
                raise ValueError("PDL contrast changed launch or logical-to-physical mapping")
            serial = validate_timing(control, forecast)
            row["pdl_comparison"] = dict(automatic=observed_ranges(series), disabled=observed_ranges(serial))
        rows.append(row)

    supporting = {stage: [[r["batch"], r["length"]] for r in rows if r[f"{stage}_residency_supported"]]
                  for stage in ("main", "reducer")}
    doc = dict(timing_id=timings["id"], counter_id=evidence["id"], forecast_id=frozen["id"],
               order_groups=ORDER_GROUPS, rows=rows, supporting_shapes=supporting,
               supports_recalibration=any(len(shapes) >= 2 for shapes in supporting.values()))
    if serialized is not None:
        doc["timing_no_pdl_id"] = serialized["id"]
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("timings", "csv", "log", "frozen", "counters", "report"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--no-pdl-timings", type=Path)
    a = parser.parse_args()
    counters = counter_evidence(a.csv, a.log, fp8=True)
    report = summarize(verified(a.timings), counters, verified(a.frozen),
                       verified(a.no_pdl_timings) if a.no_pdl_timings else None)
    persist(a.counters, counters)
    persist(a.report, report)
