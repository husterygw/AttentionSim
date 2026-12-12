"""Offline RM20 checks for local B200 worker and independent prepared holdouts."""

import json
from statistics import median

from attention_sim import Options, predict
from harness.calibration.chunk_resource import RAW
from harness.validation.evidence import forecast_digest
from harness.validation.worker_paged_decode import compare, direction_summary


def worker_shapes(f, phase):
    panel = []
    for b in (1, 2, 3, 4, 5, 6, 7, 8):
        sizes = [49, 59, 104, 225, 472, 832, 944]
        if b == 1:
            sizes += [
                2,
                5,
                14,
                15,
                16,
                17,
                18,
                30,
                48,
                62,
                63,
                64,
                65,
                66,
                94,
                126,
                130,
                160,
                254,
                258,
                510,
                514,
                770,
                1010,
                1792,
                2050,
                3328,
                4352,
            ]
        for q in sorted(sizes):
            panel.append((b, 0 if phase == "prefill" else 512, q))
    return panel


def prediction(f, phase, h, p, lens, worker, target="b200"):
    spec = dict(
        family=f,
        phase=phase,
        heads=h,
        execution="vllm_worker" if worker else "prepared",
        target_spec=target,
        requests=[dict(id=str(i), query_tokens=q, past_tokens=p) for i, q in enumerate(lens)],
    )
    return predict(spec, options=Options(model="resource"))


def forecast(f, phase, *, expected=None):
    return forecast_digest(
        [
            (prediction(f, phase, 96 if f == "kda" else 32, p, [q] * b, True), legacy(f, phase, b, p, q))
            for b, p, q in worker_shapes(f, phase)
        ], expected
    )


def legacy(f, phase, b, p, q):
    from attention_sim.paths.sm100 import worker_attention, worker_attention_services

    case = dict(kind=f, phase=phase, b=b, p=p, q=q)
    if f == "gdn":
        return worker_attention.estimate(case, worker_attention.profile())["latency_us"]
    if phase == "prefill":
        return worker_attention_services.prediction(
            dict(case, heads=96, cohort="kimi-kda-prefill"), "core", worker_attention_services.profile()
        )["core"]


LAUNCHES = dict(
    prepare=(128, 55, 21504),
    propagate=(256, 128, 98432),
    ut=(128, 64, 24960),
    transfer=(384, 168, 159744),
    fixup=(256, 120, 164864),
    readout=(384, 168, 225280),
    chunked=(384, 168, 226304),
    packed=(32, 211, 64),
)


def validate_launches(step, observed):
    for expected, event in zip(step["stages"], observed, strict=True):
        key = expected["stage"]
        physical = LAUNCHES[key]
        if key == "propagate" and step["value_rows"] == 64:
            physical = (192, 167, 68608)
        if (
            key != event["stage"]
            or event["grid"] != expected["grid"]
            or event["block"] != [physical[0], 1, 1]
            or event.get("registers", event.get("registers per thread")) != physical[1]
            or event.get("shared", event.get("shared memory")) != physical[2]
        ):
            raise ValueError(f"launch mismatch {expected} {event}")


def worker_samples(row, y, meta, repeats=5):
    f = y["family"]
    b, p, q = row["b"], row["p"], row["q"]
    if len(row["samples"]) != repeats or y["state_versions"] != {str(i): p + q for i in range(b)}:
        raise ValueError("samples or state versions")
    times = []
    aux = {}
    for sample in row["samples"]:
        total = 0
        extras = {}
        exports = list(sample["exports"])
        for step, obs in zip(y["steps"], sample["steps"], strict=True):
            if step["lengths"] != [obs["tokens"]] * b:
                raise ValueError("wrong schedule")
            offset = step.get("checkpoint_offset", 0)
            if offset:
                (event,) = exports
                slots = event["slots"]
                if (
                    event["stride"] != 49376
                    or event["offsets"] != [offset] * b
                    or len(slots) != b
                    or len(set(slots)) != b
                    or min(slots) < 1
                    or max(slots) >= meta["state_shape"][0]
                ):
                    raise ValueError("bad checkpoint")
                exports.clear()
            kernels = obs["launches"]
            names = ["conv"] * (3 if f == "kda" else 1) + [s["stage"] for s in step["stages"]]
            if offset:
                names.append("export")
            if [e["stage"] for e in kernels] != names + ["output_gate"]:
                raise ValueError("unexpected kernel path")
            validate_launches(step, [e for e in kernels if e["stage"] in LAUNCHES])
            for e in kernels:
                key = e["stage"]
                if key in LAUNCHES:
                    total += e["us"]
                else:
                    extras[key] = extras.get(key, 0) + e["us"]
        if exports:
            raise ValueError("unexpected checkpoint")
        times.append(total)
        for k, v in extras.items():
            aux.setdefault(k, []).append(v)
    return times, {
        key: dict(actual=median(v), estimate=sum(x["auxiliary_us"][key] for x in y["steps"]))
        for key, v in aux.items()
    }


def summarize(rows):
    from harness.validation.dsa_resource import percentiles

    def errors(model):
        values = [
            100 * abs(row[model] / median(row["samples"]) - 1) for row in rows if row.get(model) is not None
        ]
        return dict(n=len(values), **percentiles(values)) if values else None

    score = errors("resource")
    result = dict(
        resource=score, legacy=errors("legacy"), latency_passed=score["p50"] < 15 and score["p90"] < 30
    )
    return result


def directions(rows):
    pairs = []
    panel = {(r["b"], r["q"]): r for r in rows}
    for (b, q), row in panel.items():
        for axis, index in [("batch", (2 * b, q)), ("length", (b, q * 8))]:
            if index not in panel:
                continue
            other = panel[index]

            def models(r):
                return {m: r[m] for m in ("resource", "legacy") if r[m] is not None}

            pairs.append(
                dict(
                    axis=axis,
                    b=b,
                    q=q,
                    to=index,
                    **compare(row["samples"], other["samples"], models(row), models(other)),
                )
            )
    return dict(
        resource=direction_summary(pairs, "resource"),
        legacy=direction_summary(pairs, "legacy"),
        by_axis={
            key: direction_summary([p for p in pairs if p["axis"] == key], "resource")
            for key in ("length", "batch")
        },
        pairs=pairs,
    )


def worker(f, phase):
    import gzip

    with gzip.open(RAW / f"confirm_{f}_{phase}.json.gz") as stream:
        doc = json.load(stream)
    meta = doc["meta"]
    h = 96 if f == "kda" else 32
    (cache,) = meta["cache"].values()
    width = (3 * h if f == "kda" else 32 + h) * 128
    if (
        doc["forecast"] != forecast(f, phase, expected=doc["forecast"])
        or doc["budget"] != 8192
        or doc["vllm"] != "0.32.0"
        or doc["device"] != "b200"
        or doc["family"] != f
        or doc["phase"] != phase
        or meta["runner"] != "V2"
        or meta["precision"] != ["torch.bfloat16", "torch.float32"]
        or meta["state_shape"][1:] != [h, 128, 128]
        or meta["state_stride"][1:] != [16384, 128, 1]
        or meta["conv_shape"][1:] != [3, width]
        or cache["block_size"] != (16 if phase == "chunk" else 8192)
        or cache["bytes_per_page"] != meta["state_stride"][0] * 4
    ):
        raise ValueError("worker contract or prediction digest changed")
    rows = []
    for (b, p, q), r in zip(worker_shapes(f, phase), doc["rows"], strict=True):
        if (b, p, q) != (r["b"], r["p"], r["q"]):
            raise ValueError("changed worker panel")
        y = prediction(f, phase, h, p, [q] * b, True)
        samples, aux = worker_samples(r, y, meta)
        rows.append(
            dict(
                b=b,
                p=p,
                q=q,
                backend=y["steps"][0]["backend"],
                samples=samples,
                actual=median(samples),
                resource=y["latency_us"],
                legacy=legacy(f, phase, b, p, q),
                aux=aux,
                core_parameters=y["calibrated_parameters"],
                aux_parameters=len(y["auxiliary_parameters"]),
            )
        )
    groups = {
        name: summarize([r for r in rows if r["backend"] == name])
        for name in sorted({r["backend"] for r in rows})
    }
    aux = {}
    for name in ("conv", "output_gate", "export"):
        values = [r["aux"][name] for r in rows if name in r["aux"]]
        if values:
            aux[name] = summarize([dict(resource=v["estimate"], samples=[v["actual"]]) for v in values])[
                "resource"
            ]
    return dict(
        **summarize(rows),
        by_backend=groups,
        directions=directions(rows),
        auxiliary_diagnostics=aux,
        rows=rows,
    )


def prepared(f):
    doc = json.loads((RAW / f"archive_{f}.json").read_text())
    catalog = doc["catalog"]["shapes"]
    count = 428 if f == "kda" else 368
    if (
        len(catalog) != count
        or len(doc["rows"]) != count + (4 if f == "kda" else 7)
        or doc["device"] != "b200"
        or doc["vllm"] != "0.32.0"
    ):
        raise ValueError("incomplete native measurements")
    groups = {}
    for i, r in enumerate(doc["rows"]):
        lens = r["lengths"]
        h = r["heads"]
        b = len(lens)
        y = prediction(f, "prefill", h, 0, lens, False)
        (step,) = y["steps"]
        validate_launches(step, r["stages"])
        if f == "kda" and r["workspace"] != step["workspace_bytes"]:
            raise ValueError("workspace mismatch")
        if i < count and (len(set(lens)) != 1 or [h, b, lens[0]] != catalog[i]):
            raise ValueError("archive mismatch")
        samples = list(map(sum, zip(*(e["samples"] for e in r["stages"]), strict=True)))
        if len(samples) != 5:
            raise ValueError("missing native replay")
        key = "archive" if i < count else "ragged" if len(set(lens)) > 1 else "long_cp"
        groups.setdefault(key, []).append(
            dict(
                heads=h,
                b=b,
                q=lens[0] if len(set(lens)) == 1 else lens,
                backend=step["backend"],
                samples=samples,
                actual=median(samples),
                resource=y["latency_us"],
            )
        )
    results = {key: summarize(rows)["resource"] for key, rows in groups.items()}
    results["by_backend"] = {
        key: summarize([r for r in groups["archive"] if r["backend"] == key])["resource"]
        for key in sorted({r["backend"] for r in groups["archive"]})
    }
    return results


def state_checks(f):
    rows = json.loads((RAW / f"check_{f}.json").read_text())
    fields = {"output", "state", "split_output", "split_final"}
    if f == "kda":
        fields.update(("checkpoint", "split_checkpoint"))
    expected_heads = (12, 24, 48, 96) if f == "kda" else (16, 32, 48, 64)
    shapes = ((15, 16, 17), (63,), (64,), (65,), (63, 64, 65), (127, 128, 129))
    if {(r["heads"], tuple(r["lengths"])) for r in rows} != {(h, q) for h in expected_heads for q in shapes}:
        raise ValueError("incomplete state panel")
    if len(rows) != 24 or any(
        any(not 0 <= v <= 0.004 for v in r["max_abs"].values())
        or (f == "kda" and min(r["split"]) >= 16 and not fields <= r["max_abs"].keys())
        or r["family"] != f
        or not {"output", "state", "split_output", "split_final"} <= r["max_abs"].keys()
        for r in rows
    ):
        raise ValueError("missing FP64 checks")
    return dict(
        n=len(rows),
        max_abs={k: max(r["max_abs"][k] for r in rows if k in r["max_abs"]) for k in sorted(fields)},
    )


def long_diagnostic():
    failure = json.loads((RAW / "diag_kda_failure.json").read_text())
    doc = json.loads((RAW / "diag_kda_long.json").read_text())
    (row,) = doc["rows"]
    b, p, q = (row[k] for k in ("b", "p", "q"))
    if (b, p, q) != (8, 6144, 384) or doc["budget"] != 8192 or failure["latency_us"] is not None:
        raise ValueError("unexpected long history control")
    y = prediction("kda", "chunk", 96, p, [q] * b, True)
    samples, _ = worker_samples(row, y, doc["meta"], repeats=3)
    stride = row["samples"][0]["exports"][0]["stride"]
    return dict(
        failed_budget=failure["max_num_batched_tokens"],
        safe_budget=doc["budget"],
        max_primer_qkv_offset=(b * (p + 1) - 2) * stride + 36864 - 1,
        status="diagnostic_only",
        median_us=median(samples),
        prediction_us=y["latency_us"],
    )


def score():
    from attention_sim.hardware.loader import read_profile
    from harness.calibration.chunk_resource import build

    profile = build()
    if profile != read_profile("chunk_resource.json"):
        raise ValueError("isolated raw samples or calibration changed")
    report = dict(profile=profile["id"], worker={}, native={}, state={}, conditional_us={})
    for f in ("kda", "gdn"):
        report["state"][f] = state_checks(f)
        report["native"][f] = prepared(f)
        for phase in ("prefill", "chunk"):
            report["worker"][f + "_" + phase] = worker(f, phase)
        report["conditional_us"][f] = {
            sku: prediction(f, "prefill", 96 if f == "kda" else 32, 0, [1024], True, sku)["latency_us"]
            for sku in ("b200", "b300", "dv100p", "dv105")
        }
    report["long_history"] = long_diagnostic()
    report["core_passed"] = all(
        w["latency_passed"]
        and w["directions"]["resource"]["passed"]
        and all(r["latency_passed"] and r["resource"]["n"] >= 24 for r in w["by_backend"].values())
        for w in report["worker"].values()
    )
    return report


if __name__ == "__main__":
    import argparse

    from harness.native import persist

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out")
    args = cli.parse_args()
    report = score()
    if args.out:
        persist(args.out, report)
    for key, value in report["worker"].items():
        print(
            key,
            value["resource"],
            value["legacy"],
            value["directions"]["resource"],
            value["directions"]["by_axis"],
        )
    for key in ("native", "state", "conditional_us"):
        print(key, report[key])
