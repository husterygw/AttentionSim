"""Compare like-for-like B200 latency groups and per-call calibration sensitivity."""

import argparse
import json

from harness.validation.m7 import REPORTS, ROOT

OUT = ROOT / "docs/projection_release.md"


def summary(resource, runtime, scores, closure, compact):
    reps, panels = {}, {}
    for family, panel in resource.items():
        rows = panel["examples"]
        reps[family] = {
            k: [r["read"], r["service"], r["critical"]] for k, r in rows.items()
        }
        for key, r in panel.get("all_cases", {}).items():
            panels[f"{family}/{key}"] = [
                r["n"],
                r["minimum"],
                r["median"],
                r["maximum"],
            ]
    calls = {k: [v["n"], *v["service"]] for k, v in runtime.items()}
    metrics = {}

    def group(key, rows):
        rows = list(rows)

        def peak(field):
            return round(
                max(x[field] if field in x else x[field + "_pct"] for x in rows), 3
            )

        metrics[key] = [sum(x["n"] for x in rows), peak("p50"), peak("p90")]

    for phase in ("decode", "prefill"):
        group("Dense / " + phase, [closure["dense"]["new"][phase + "_warm"]])
    for k in ("v4", "mla"):
        for prefix in sorted({name.split("/")[0] for name in scores[k]}):
            group(
                k + " / " + prefix,
                (x for name, x in scores[k].items() if name.startswith(prefix + "/")),
            )
    for key in ("dsa", "dsa_additional"):
        for name, x in scores.get(key, {}).items():
            group(key + " / " + name, [x])
    for phase in ("prefill", "chunk"):
        group(
            "MLA FP8 展开 / " + phase,
            [closure["mla_fp8"][phase][k] for k in ("core", "forward_mha")],
        )
    for phase in ("primary", "fresh"):
        group("V4.1 Replay / " + phase, [compact["replay"][phase]["errors"]["overall"]])
    d = scores["delta"]
    group("Delta / 整层", [d["overall"]])
    group("Delta / 补测", d["fresh"].values())
    group("Delta / 投机验证", [d["speculative"]["module"]])
    return dict(representatives=reps, panels=panels, calls=calls, metrics=metrics)


def render():
    def load(name):
        return json.loads((REPORTS / (name + ".json")).read_text())

    runtime = load("audit/runtime_parameters")
    scores = load("audit/projection_release")
    if not scores["latency_passed"]:
        raise ValueError("B200 latency regression")
    data = summary(
        load("audit/current_parameters"),
        runtime,
        scores,
        load("closure"),
        load("audit/compact"),
    )
    dsa = load("audit/dsa_release")
    if not dsa["passed"]:
        raise ValueError("DSA services failed validation")
    lines = [
        "# B200 发布模型的耗时与参数",
        "",
        "实测来自本机 vLLM 0.32.0 和固定 kernel。每个形状先取重复测量的中位数，再计算绝对百分比误差。合并显示的组取各子组最差的 P50 和 P90。不同计时边界有重叠，样本数不能相加为独立形状数。",
        "",
        "总耗时按 P50 < 15%、P90 < 30% 验收。分项诊断、干预方向及未开放路径见[验收范围](resource_closure.md)。",
        "",
        "| 路径 | 调用数 | P50 | P90 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("module/observed_ids",):
        r = dsa["latency"][name]
        data["metrics"]["DSA / " + name] = [r["n"], r["p50"], r["p90"]]
    for name, panel in dsa["sparse"].items():
        r = panel["groups"]["all"]["core"]
        data["metrics"]["DSA 显式 Decode / " + name] = [r["count"], r["p50"], r["p90"]]
    for name, (n, p50, p90) in data["metrics"].items():
        lines.append(f"| {name} | {n} | {p50:.2f}% | {p90:.2f}% |")
    lines.extend(
        [
            "",
            "## MLA 与 DSA 整层",
            "",
            "对每个读取的非零校准值增加 0.01%，观测阶段和总耗时。共享字段只计一次。下表按调用给出生效项数的最小值、中位数和最大值。并集按同一组所有调用去重。包含 GemmSim 投影与辅助操作。",
            "",
            "| 路径 | 调用数 | 生效项数 | 字段并集 |",
            "|---|---:|---:|---:|",
        ]
    )

    def span(row):
        return " / ".join(f"{v:g}" for v in row)

    for name, r in runtime.items():
        lines.append(
            f"| {name} | {r['n']} | {span(r['service'])} | {r['distinct_fields']} |"
        )
    lines.extend(
        [
            "",
            "## 资源入口",
            "",
            "[代表调用与字段分类](resource_parameters.md) · [DSA 详细说明](dsa_services.md)",
            "",
            "| 路径 | 调用数 | 生效项数 |",
            "|---|---:|---:|",
        ]
    )
    for name, (n, *counts) in data["panels"].items():
        lines.append(f"| {name} | {n} | {span(counts)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        if OUT.read_text() != text:
            raise ValueError("outdated current release table")
    else:
        OUT.write_text(text)
