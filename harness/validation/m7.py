"""Offline M7 acceptance using immutable B200 holdouts and untimed worker evidence."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.native import persist
from harness.validation import (
    v4_compressor_resource,
    v4_csa_indexer_resource,
    v4_csa_resource,
    v4_decode_resource,
    v4_worker_module,
    v41_compressor,
    v41_decode_resource,
    v41_indexer,
    v41_replay,
)
from harness.validation.mla_eval import verified as read
from harness.validation.worker_paged_decode import direction_summary

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/resource"
REPORTS = ROOT / "reports/b200/resource"
PANELS = {
    "v4_decode": v4_decode_resource,
    "v4_csa": v4_csa_resource,
    "v4_csa_indexer": v4_csa_indexer_resource,
    "v4_compressor": v4_compressor_resource,
    "v4_worker_module": v4_worker_module,
    "v41_decode": v41_decode_resource,
    "v41_indexer": v41_indexer,
    "v41_compressor": v41_compressor,
    "v41_replay": v41_replay,
}


def rescore(name):
    raw = RAW / name
    frozen = REPORTS / name / "frozen.json"
    native = raw / "holdout.json"
    f = read(frozen)
    score = PANELS[name].score
    if name == "v4_decode":
        report = score(
            frozen,
            native,
            (raw / "worker_swa.json", raw / "worker_hca.json"),
            raw / "edges.json",
        )
    elif name == "v4_csa":
        report = score(frozen, native, raw / "worker.json")
    elif name == "v4_csa_indexer":
        report = score(frozen, native)
    elif name == "v41_decode":
        report = score(f, read(native), read(raw / "worker.json"))
    else:
        report = score(f, read(native))
    if report["id"] != read(REPORTS / name / "score.json")["id"]:
        raise ValueError(f"{name} score changed")
    return f, report


def summarize(name, report):
    gates = {}
    if "metrics" in report:
        for route, metrics in report["metrics"].items():
            gates[route] = dict(
                n=metrics["count"], **metrics.get("resource", metrics)["total"]
            )
        directions = report["interventions"]
        overall = direction_summary(
            [p for pairs in report["pairs"].values() for p in pairs], "resource"
        )
    elif name == "v41_replay":
        gates = report["errors"]
        overall = report["directions"]["all"]
        directions = {k: v for k, v in report["directions"].items() if k != "all"}
    else:
        for route, g in report["groups"].items():
            stats = g.get("graph", g.get("latency", g))
            gates[route] = dict(
                n=g.get("n", g.get("count")),
                p50=stats["p50"],
                p90=stats["p90"],
                direction=g["direction"],
            )
        if name == "v4_worker_module":
            pairs = [p for group in report["groups"].values() for p in group["pairs"]]
            overall = direction_summary(pairs, "module")
            directions = {}
        else:
            pairs = report["directions"]
            overall = direction_summary(pairs, "resource")

            def kind(p):
                return p.get("kind", p.get("cohort", "publication"))

            directions = {
                k: direction_summary([p for p in pairs if kind(p) == k], "resource")
                for k in sorted({kind(p) for p in pairs})
            }
    primary_n = (
        gates["overall"]["n"]
        if name == "v41_replay"
        else sum(g["n"] for g in gates.values())
    )
    passed = overall["passed"] and all(
        g["p50"] < 15 and g["p90"] < 30 and g.get("direction", overall)["passed"]
        for g in gates.values()
    )
    passed &= report.get("passed", report.get("verified", True))
    passed &= all(g.get("passed", True) for g in report.get("groups", {}).values())
    if "verified_routes" in report:
        passed &= set(report["verified_routes"]) == set(gates)
    return dict(
        score_id=report["id"],
        primary_n=primary_n,
        routes=gates,
        direction=overall,
        interventions=directions,
        passed=passed,
    )


def evaluate(witnesses=RAW / "m7"):
    from harness.validation.m7_parameters import audit
    from harness.validation.m7_state import publication, sharing

    hca = read(witnesses / "hca.json")
    worker = read(witnesses / "sharing.json")
    for doc in (hca, worker):
        if (doc["device"], doc["vllm"], doc["sm_count"]) != (
            "NVIDIA B200",
            "0.32.0",
            148,
        ):
            raise ValueError("expected local B200, vLLM 0.32 worker evidence")
    state = sharing(worker)
    unsupported = [publication(hca)]
    panels = {}
    for name, panel in PANELS.items():
        if name in ("v41_replay", "v4_worker_module"):
            continue  # Evaluated by the replay and projection panels.
        frozen, report = rescore(name)
        panels[name] = dict(
            **summarize(name, report), parameters=audit(name, panel, frozen)
        )
    limited = [
        f"{name}.{axis}"
        for name, p in panels.items()
        for axis, d in p["interventions"].items()
        if d["decisive"] and not d["passed"]
    ]
    inconclusive = [
        f"{name}.{axis}"
        for name, p in panels.items()
        for axis, d in p["interventions"].items()
        if not d["decisive"]
    ]
    pairs = {
        k: sum(p["direction"][k] for p in panels.values())
        for k in ("correct", "decisive")
    }
    passed = all(p["passed"] for p in panels.values()) and state["passed"]
    body = dict(
        scope="B200 vLLM 0.32 M7",
        supported_panels_passed=passed,
        all_decisive_axes_passed=passed and not limited,
        primary_samples=sum(p["primary_n"] for p in panels.values()),
        predictions_checked=sum(p["parameters"]["reproduced"] for p in panels.values()),
        direction=pairs,
        below_direction_target=limited,
        within_noise=inconclusive,
        unsupported=unsupported,
        state=state,
        panels=panels,
    )
    return dict(body, id=digest(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--witnesses", type=Path, default=RAW / "m7")
    parser.add_argument(
        "--strict-directions",
        action="store_true",
        help="Also require 85% for each intervention type with decisive evidence",
    )
    args = parser.parse_args()
    result = evaluate(args.witnesses)
    persist(args.out, result)
    print({k: v for k, v in result.items() if k not in ("panels", "state")})
    if not result["supported_panels_passed"] or (
        args.strict_directions and result["below_direction_target"]
    ):
        raise SystemExit(1)
