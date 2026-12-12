"""Offline audit of final SM100 resource forecasts. No calibration or GPU jobs."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from harness.validation import audit_metrics as metrics
from harness.validation import audit_parameters as parameters
from harness.validation import audit_replay as replay
from harness.validation import audit_transfer
from harness.validation.m7 import PANELS, REPORTS, ROOT

LABELS = {
    "dense": "固定 BF16",
    "worker_paged": "分页 BF16",
    "worker_paged_fp8": "分页 FP8",
    "worker_mla": "MLA BF16",
    "worker_mla_fp8": "MLA FP8",
    "worker_mla_expanded": "MLA 展开",
    "expanded_fp8": "MLA FP8 展开",
    "dsa": "DSA 稀疏",
    "dsa_indexer": "DSA Decode",
    "dsa_prefill_indexer": "DSA Prefill",
    "recurrent": "递归",
    "rm20": "分块",
    "rm21": "整层",
    "speculative": "推测解码",
}
STATUS = {
    "in_scope": "范围内通过",
    "diagnostic": "诊断",
    "latency_only": "仅耗时",
    "direction_limited": "方向不足",
    "panel_warning": "分项受限",
}
TRANSFER = {
    "conditional_scenario": "条件估计",
    "offline_scenario": "离线情景",
    "no_resource_transfer": "无迁移",
}
CANDIDATES = {
    "worker_paged_fp8": "共享启动项或去掉访存倍率",
    "worker_mla_fp8": "共享归并项",
    "v41_module": "合并 3 项偏移",
}


def counts(row, params):
    panel = params[row["panel"]]
    key = row["example"]
    if "all_cases" in panel:
        matched = [
            v
            for k, v in panel["all_cases"].items()
            if key == "panel" or k == key or k.startswith(key + "_hot") or k.startswith(key + "_cold")
        ]
        if not matched:
            raise ValueError(f"no matching parameter route {key}")
        low, high = min(v["minimum"] for v in matched), max(v["maximum"] for v in matched)
    else:
        examples = panel["examples"]
        values = [v["service"] for v in examples.values()] if key == "panel" else [examples[key]["service"]]
        low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def table(score, params, transfer):
    lines = [
        "# B200 冻结基线分路径验收",
        "",
        "本表用于回归核对。更新后的模型见 [当前校准参数](resource_parameters.md) 和 [独立补测](resource_closure.md)。",
        "",
        "[审计说明与限制](resource_audit.md) · [逐项数据](../reports/b200/resource/audit/score.json) · [校准参数](../reports/b200/resource/audit/parameters.json)",
        "",
        "耗时列为 APE 百分数。方向只计可区分对照，括号标注对照范围。同一组对照可能服务多个边界，行间不可加总。参数为对阶段或总耗时有影响的标量，V4 系列使用全量范围，其余为代表调用。精简列是候选。状态仅反映表内证据，未改变 API。",
        "",
        "| 路径 | 边界或分组 | n | P50 | P90 | 方向 | 参数 | 精简 | 同架构 | 审计状态 |",
        "|---|---|---:|---:|---:|---|---:|---|---|---|",
    ]
    for row in score["primary"]:
        panel = row["panel"]
        trend = row["direction"]
        ratio = f"{trend['correct']}/{trend['decisive']}" if trend and trend["decisive"] else "—"
        if row["direction_scope"] != "route":
            ratio += f" ({row['direction_scope']})"
        link = replay.snapshot(panel).relative_to(ROOT)
        route = row["example"] if panel == "v41_decode" else row["route"]
        lines.append(
            f"| [{LABELS.get(panel, panel)}](../{link}) | {route} | {row['n']} | {row['p50']:.2f} | {row['p90']:.2f} | {ratio} | {counts(row, params)} | {CANDIDATES.get(panel, '—')} | {TRANSFER[transfer['by_panel'][panel]]} | {STATUS[row['status']]} |"
        )
    lines.extend(["", "## 干预未通过或证据不足", "", "| 路径与干预 | 正确 / 显著 |", "|---|---:|"])
    for name, d in score["interventions"].items():
        if not d["passed"]:
            ratio = f"{d['correct']}/{d['decisive']}" if d["decisive"] else "噪声内"
            lines.append(f"| {name} | {ratio} |")
    lines.extend(
        [
            "",
            "## 代表调用的参数敏感性",
            "",
            "数值按不同字段去重。读取包含扫描插值表时访问的格点。阶段列含最终延迟，括号中的数字为其中来自外部 GemmSim 的敏感项。行号从 0 开始。",
            "",
            "| 路径 | 分组 | 样本或形状 | 读取 | 阶段及总耗时 (GemmSim) | 最终延迟 |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for panel, doc in params.items():
        for route, r in doc["examples"].items():
            external = sum(n for k, n in r["by_source"].items() if k.startswith("gemm_"))
            lines.append(
                f"| {LABELS.get(panel, panel)} | {route} | {r['case']} | {r['read']} | {r['service']} ({external}) | {r['critical']} |"
            )
    lines.extend(
        [
            "",
            "## 同架构情景",
            "",
            "列为 µs，括号为 B200 预测耗时除以目标预测耗时。没有独立的目标芯片验收。DSA 输入为 B、Q，其余为 B、历史长度、新增长度。",
            "",
            "| 路径 | 输入 | B200 | B300 | DV100P | DV105 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for key, v in transfer["scenarios"].items():
        values = " | ".join(f"{d['latency_us']:.2f} ({d['speedup']:.3f}×)" for d in v["targets"].values())
        lines.append(f"| {key} | {v.get('b_p_q', v.get('b_q'))} | {v['b200_us']:.2f} | {values} |")
    return "\n".join(lines) + "\n"


def release_parameters(baseline):
    """Keep old evidence reproducible. Only the changed routes need another measurement."""
    panels = {name: data for name, data in baseline.items() if name != "worker_mla_fp8"}
    for name in ("dense", "dsa", "worker_paged_fp8", "expanded_fp8"):
        panels[name] = parameters.audit(name, live=True)
    rows = {}
    for name, panel in panels.items():
        examples = {}
        for route, example in panel["examples"].items():
            if sum(example["by_category"].values()) != example["service"]:
                raise ValueError(f"incomplete parameter accounting: {name}/{route}")
            examples[route] = {
                key: example[key]
                for key in (
                    "case",
                    "latency_us",
                    "read",
                    "service",
                    "critical",
                    "by_category",
                    "service_fields",
                    "latency_fields",
                )
            }
        rows[name] = dict(profile_ids=panel["profile_ids"], examples=examples)
        if "all_cases" in panel:
            rows[name]["all_cases"] = panel["all_cases"]
    return rows


def parameter_table(panels):
    lines = [
        "# 当前资源入口的校准参数",
        "",
        "用 B200 的代表调用做单项扰动。将每个非零校准值单独提高 0.01%，观察阶段时间与最终耗时的变化。按来源和字段去重，曲线只统计有影响的采样值。硬件规格、请求形状、分派坐标和兼容模型的对照值不计入。",
        "",
        "阶段列包含对最终耗时有影响的项。公共服务、复合探针、本路径、复用子模型、投影网格和外部 GemmSim 六列之和等于阶段列。最终列是阶段列的子集。各行对应独立调用，不能相加。",
        "",
        "Dense 样本依次给出 B、Hq、Hkv、Q、历史长度。分页样本给出 B、可见长度。展开式 FP8 MLA 给出 B、Q、历史长度。V4 系列样本号从 0 开始。吸收式 FP8 MLA 仍为诊断候选，未纳入当前入口。",
        "",
        "[具体字段和 V4 全量范围](../reports/b200/resource/audit/current_parameters.json) · [实测与限制](resource_closure.md) · [冻结基线](resource_audit_tables.md)",
        "",
        "| 路径 | 分组 | 样本 | 读取 | 公共 | 复合 | 本路径 | 复用 | 投影网格 | GemmSim | 阶段 | 最终 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, doc in panels.items():
        for key, r in doc["examples"].items():
            fields = ("shared_service", "compound", "local", "reused", "projection_grid", "external_gemm")
            values = [
                LABELS.get(panel, panel),
                key,
                r["case"],
                r["read"],
                *(r["by_category"].get(k, 0) for k in fields),
                r["service"],
                r["critical"],
            ]
            lines.append("| " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines) + "\n"


def build(fixtures=None):
    scores, hashes, probes, checks = replay.evaluate()
    result = metrics.summarize(scores, probes, checks)
    result.update(
        replayed=hashes,
        dense_checks=checks,
        evidence=replay.evidence(scores),
        origin="Local B200, fixed or native or vLLM 0.32.0. Overlapping scopes, do not pool.",
    )
    for row in result["primary"]:
        row["status"] = metrics.status(row, result["interventions"])
    panels = ["dense", "dsa", *replay.WORKERS, *PANELS, *replay.DELTA]
    params = {name: parameters.audit(name) for name in panels}
    for name in PANELS:
        params[name]["all_cases"] = scores["m7"]["panels"][name]["parameters"]["by_route"]
    for name in ("rm21", "speculative"):
        key = "parameter_ranges" if name == "rm21" else "counts"
        params[name]["selected_plan_counts"] = {k: v[key] for k, v in scores[name]["worker"].items()}
    current = release_parameters(params)
    transfer = audit_transfer.transfer(scores, panels, fixtures)
    ablation = parameters.experiments(scores)
    ablation["new_worker_holdout"] = replay.supplemental()
    return {
        REPORTS / "audit/score.json": result,
        REPORTS / "audit/parameters.json": params,
        REPORTS / "audit/current_parameters.json": current,
        ROOT / "docs/resource_parameters.md": parameter_table(current),
        REPORTS / "audit/ablation.json": ablation,
        ROOT / "reports/migration/resource_audit/transfer.json": transfer,
        ROOT / "docs/resource_audit_tables.md": table(result, params, transfer),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check existing outputs without writing")
    parser.add_argument(
        "--dsa-fixtures",
        type=Path,
        help="Also replay all 32 native DSA target cases with original physical indices",
    )
    args = parser.parse_args()
    from harness.validation import closure

    artifacts = build(args.dsa_fixtures)
    if args.dsa_fixtures:
        closure.replay_physical_rows(args.dsa_fixtures)
    artifacts[closure.OUTPUT] = closure.build_report()
    for path, obj in artifacts.items():
        content = (
            obj
            if isinstance(obj, str)
            else json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
        )
        if args.check:
            if path.read_text() != content:
                raise ValueError(f"stale audit: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
                f.write(content)
            tmp = Path(f.name)
            tmp.chmod(0o644)
            tmp.replace(path)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
