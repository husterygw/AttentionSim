"""Re-score the public worker calls. No calibration or selection using measured totals."""

import argparse
from collections import defaultdict
import gzip
import json
from statistics import median

from gemm_sim.io import score, sha
from attention_sim import predict
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.projections import worker_profile
from attention_sim.runtime import predict as runtime
from harness.validation import (
    delta_module as delta,
    speculative,
    dsa_module,
    dsa_prefill_module,
)
from harness.validation import mla_worker_module as worker, mla_worker_decode as decode
from harness.validation import (
    mla_local_module as isolated,
    mla_local,
    worker_mla_expanded as expanded,
)
from harness.validation.mla_release import spec as isolated_spec
from harness.validation.mla_eval import verified
from harness.validation.m7 import RAW, REPORTS

OUT = REPORTS / "audit/projection_release.json"
FRESH = RAW / "projections"


def metric(pairs):
    result = score(pairs)
    result["passed"] = result["p50_pct"] < 15 and result["p90_pct"] < 30
    return result


def timings(groups):
    return {k: metric(v) for k, v in sorted(groups.items())}


def delta_report():
    normal = delta.score()
    draft = speculative.score()
    current = {}
    fresh = {}
    for key, panel in normal["worker"].items():
        current[key] = panel["timing"]
        with gzip.open(FRESH / f"new_{key}.json.gz") as src:
            doc = json.load(src)
        if (doc["device"], doc["vllm"], doc["family"] + "_" + doc["phase"]) != (
            "b200",
            "0.32.0",
            key,
        ):
            raise ValueError("invalid worker")
        prior = set(delta.panel(doc["phase"]))
        from microbench.delta_worker import additional_panel

        if [(r["b"], r["p"], r["q"]) for r in doc["rows"]] != additional_panel(
            doc["phase"]
        ):
            raise ValueError("incomplete delta regression")
        rows = []
        for row in doc["rows"]:
            if (row["b"], row["p"], row["q"]) in prior:
                raise ValueError("reused delta shape")
            y = delta.worker_row(doc["family"], doc["phase"], row)
            rows.append((y["resource"], y["actual"]))
        fresh[key] = metric(rows)
    return dict(
        regular=current,
        overall=normal["gpu_span"],
        fresh=fresh,
        speculative=draft["overall"],
        by_query={f: w["module"]["by_q"] for f, w in draft["worker"].items()},
        directions={
            k: {t: v["directions"][t] for t in ("correct", "decisive")}
            for k, v in normal["worker"].items()
        },
        scenarios=normal["scenarios"],
        latency_passed=delta.latency_passed(normal)
        and speculative.latency_passed(draft),
        including_directions=normal["passed"] and draft["passed"],
    )


def v4():
    first = verified(RAW / "v4_worker_module/holdout.json")
    extra = verified(FRESH / "v4.json")
    from microbench.v4_worker_module import additional_panel

    if [(r["variant"], r["past"]) for r in extra["rows"]] != [
        (r["variant"], r["past"]) for r in additional_panel()
    ]:
        raise ValueError("incomplete V4 regression")
    old = {(r["variant"], tuple(r["past"])) for r in first["rows"]}
    groups = defaultdict(list)
    for tag, data in (("primary", first), ("additional", extra)):
        if (data["device"], data["vllm"]) != ("NVIDIA B200", "0.32.0"):
            raise ValueError("different worker protocol")
        for r in data["rows"]:
            variant = r["variant"]
            if tag == "additional" and (variant, tuple(r["past"])) in old:
                raise ValueError("reused worker shape")
            y = predict(
                dict(
                    family="deepseek_v4",
                    variant=variant,
                    execution="vllm_worker",
                    boundary="module",
                    requests=[
                        dict(id=str(i), past_tokens=p) for i, p in enumerate(r["past"])
                    ],
                )
            )
            if (r["mode"], r["graph_batch"], r["finite"]) != (
                "FULL",
                y["graph_batch"],
                True,
            ):
                raise ValueError("worker dispatch drift")
            groups[tag + "/" + variant].append(
                (y["latency_us"], median(r["samples_us"]))
            )
    return timings(groups)


def example(rows, key, spec, result, shape):
    from harness.validation.runtime_parameters import audit

    if rows is None:
        return
    group = rows.setdefault(key, [])
    if group and not isinstance(rows, FullPanel):
        return
    item = dict(shape=shape, **audit(spec))
    if item["latency_us"] != result["latency_us"]:
        raise ValueError("runtime replay changed latency")
    group.append(item)


class FullPanel(dict):
    """Collect all shapes only for the separate, expensive sensitivity audit."""


def mla(examples=None):
    groups = defaultdict(list)
    for label, lock, source in (
        ("isolated", isolated.FORECAST, isolated.OBS),
        ("regression", isolated.LOCK, mla_local.LOCAL_RAW),
        ("worker", worker.FORECAST, worker.OBSERVATIONS),
        ("decode", decode.DECODE_LOCK, decode.DECODE_OBS),
    ):
        old, raw = verified(lock), verified(source)
        if old.get("measurement_lock_id", old["id"]) != raw["forecast_id"]:
            raise ValueError("invalid MLA evidence")
        for case, r in zip(old["rows"], raw["rows"], strict=True):
            if case != r["case"] or r["vllm"].split("+")[0] != "0.32.0":
                raise ValueError("MLA route drift")
            if label in ("isolated", "regression"):
                spec = isolated_spec(case, "b200", "local")
                measured = median(r["samples_us"])
            else:
                spec = worker.case_spec(case)
                measured = median(s["busy_us"] for s in r["samples"])
            y = runtime(spec)
            key = "/".join(
                [label, *(case[k] for k in ("phase", "compute", "cache", "gemm"))]
            )
            example(examples, key, spec, y, case)
            groups[key].append((y["latency_us"], measured))
    for name in ("first", "history"):
        for r in verified(RAW / f"worker_mla_expanded/native_{name}.json")["rows"]:
            c = r["case"]
            for boundary in ("core", "forward_mha"):
                y = predict(expanded.spec(c["b"], c["q"], c["p"], boundary=boundary))
                measured = median(x["times_us"][boundary] for x in r["samples"])
                groups["expanded/" + name + "/" + boundary].append(
                    (y["latency_us"], measured)
                )
    return timings(groups)


def dsa(examples=None):
    groups = defaultdict(list)
    for key, model in (("module", dsa_module), ("prefill_module", dsa_prefill_module)):
        report = verified(dsa_module.RAW / f"{key}_holdout.json")
        for r in report["rows"]:
            if r.get("mode", "full") != "full":
                continue
            req = dict(model.problem(*r["shape"]), boundary="module")
            if key == "prefill_module":
                req["graph_mode"] = "full"
            y = runtime(req)
            route = r["route"]["main"] if key == "prefill_module" else "decode"
            if key == "prefill_module" and y["route"] != r["route"]:
                raise ValueError("prefill route drift")
            example(examples, "dsa/" + route, req, y, r["shape"])
            groups[route].append((y["latency_us"], median(r["samples_us"])))
    return timings(groups)


def additional_dsa(examples=None):

    data = verified(RAW / "dsa_full/measured.json")
    if (data["device"], data["vllm"]) != ("NVIDIA B200", "0.32.0"):
        raise ValueError("DSA FULL holdout drift")
    groups = defaultdict(list)
    for a in data["rows"]:
        if a["mode"] != "full":
            raise ValueError("DSA FULL dispatch drift")
        key = a["route"]["main"]
        req = dict(
            dsa_prefill_module.problem(*a["shape"]),
            boundary="module",
            graph_mode="full",
        )
        current = runtime(req)
        if current["route"] != a["route"]:
            raise ValueError("DSA FULL live dispatch drift")
        groups[key].append((current["latency_us"], median(a["samples_us"])))
        example(examples, "extra/" + key, req, current, a["shape"])
    return timings(groups)


def report():
    from harness.calibration import prefill, worker_projection, mla_projection

    for k, builder in (
        ("dense_prefill", prefill),
        ("v4_projection", worker_projection),
        ("mla_projection", mla_projection),
    ):
        if read_profile(k + ".json") != builder.build():
            raise ValueError("calibration drift: " + k)
    from harness.calibration import (
        dsa_transfers,
        dsa_decode,
        dsa_indexer,
        dsa_prefill_indexer,
        dsa_prefill_core,
    )

    for name, model, src in (
        ("dsa_scan", dsa_indexer, "primitives"),
        ("dsa_index_stages", dsa_prefill_indexer, "prefill_index_primitives"),
        ("dsa_prefill_stages", dsa_prefill_core, "prefill_core_primitives"),
    ):
        if model.compact(dsa_decode.RAW / f"{src}.json") != read_profile(
            name + ".json"
        ):
            raise ValueError("calibration drift: " + name)
    if read_profile("dsa_masked.json") != dsa_prefill_core.masked(
        dsa_decode.RAW / "prefill_core_primitives.json"
    ):
        raise ValueError("masked calibration drift")
    if read_profile("dsa_decode_services.json") != dsa_decode.build():
        raise ValueError("sparse decode calibration drift")

    if dsa_transfers.build() != read_profile(
        "dsa_transfers.json"
    ) or dsa_transfers.uniform() != read_profile("dsa_uniform.json"):
        raise ValueError("DSA stage calibration drift")
    gemm = worker_profile()
    shared = read_profile("v41_resources.json")
    if shared["id"] != gemm["sources"]["shared"] or any(
        gemm["parameters"][field] != value
        for key in ("rates", "graph", "projection", "aux")
        for field, value in shared["parameters"][key].items()
    ):
        raise ValueError("SM100 shared resource mismatch")
    examples = {}
    groups = dict(
        v4=v4(), mla=mla(examples), dsa=dsa(examples), dsa_additional=additional_dsa()
    )
    recurrent = delta_report()
    passed = recurrent["latency_passed"] and all(
        x["passed"]
        for panel in (*groups.values(), recurrent["fresh"])
        for x in panel.values()
    )
    return dict(
        gemm_id=gemm["id"],
        additional_sha256={f.name: sha(f) for f in sorted(FRESH.glob("*.json.gz"))},
        latency_passed=passed,
        runtime_examples={k: v[0] for k, v in examples.items()},
        **groups,
        delta=recurrent,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(report(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if OUT.read_text() != text:
            raise ValueError("projection report drift")
    else:
        OUT.write_text(text)
    print(OUT)
