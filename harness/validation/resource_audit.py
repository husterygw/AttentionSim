"""Offline audit of final SM100 resource forecasts. No calibration or GPU jobs."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from harness.validation import audit_parameters as parameters
from harness.validation import panels as replay
from harness.validation.m7 import PANELS, REPORTS, ROOT

LABELS = {
    "dense": "固定 BF16",
    "worker_paged": "分页 BF16",
    "worker_paged_fp8": "分页 FP8",
    "worker_mla": "MLA BF16",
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


def release_parameters():
    names = [
        "dense",
        "dsa",
        *replay.WORKERS,
        *PANELS,
        *replay.DELTA,
        "expanded_fp8",
        "v41_module",
    ]
    active = {
        "dense",
        "dsa",
        "worker_paged",
        "worker_paged_fp8",
        "v41_replay",
        "v41_module",
        "rm21",
        "speculative",
        "v4_worker_module",
        "worker_mla_expanded",
        "expanded_fp8",
    }
    panels = {name: parameters.audit(name, live=name in active) for name in names}
    for name in PANELS.keys() - active:
        panel = PANELS[name]
        frozen = replay.m7.read(REPORTS / name / "frozen.json")
        panels[name]["all_cases"] = parameters.mp.audit(name, panel, frozen)["by_route"]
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
        "用 B200 的代表调用做单项扰动。将每个非零校准值单独提高 0.01%，观察阶段时间与最终耗时的变化。按来源和字段去重，曲线只统计有影响的采样值。硬件规格、请求形状、分派坐标不计入。",
        "",
        "阶段列包含对最终耗时有影响的项。公共服务、复合探针、本路径、复用子模型、独立投影和外部 GemmSim 六列之和等于阶段列。最终列是阶段列的子集。各行对应独立调用，不能相加。",
        "",
        "Dense 样本依次给出 B、Hq、Hkv、Q、历史长度。分页样本给出 B、可见长度。展开式 FP8 MLA 给出 B、Q、历史长度。V4 系列样本号从 0 开始。资源入口未开放吸收式 FP8 MLA。",
        "",
        "[具体字段与全量范围](../reports/b200/resource/audit/current_parameters.json) · [实测与限制](resource_closure.md)",
        "",
        "| 路径 | 分组 | 样本 | 读取 | 公共 | 复合 | 本路径 | 复用 | 独立投影 | GemmSim | 阶段 | 最终 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, doc in panels.items():
        for key, r in doc["examples"].items():
            fields = (
                "shared_service",
                "compound",
                "local",
                "reused",
                "projection_grid",
                "external_gemm",
            )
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


def build():
    current = release_parameters()
    return {
        REPORTS / "audit/current_parameters.json": current,
        ROOT / "docs/resource_parameters.md": parameter_table(current),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check existing outputs without writing"
    )
    args = parser.parse_args()
    artifacts = build()
    for path, obj in artifacts.items():
        content = (
            obj
            if isinstance(obj, str)
            else json.dumps(
                obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
            )
            + "\n"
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
