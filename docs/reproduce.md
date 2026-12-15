# 在 CPU 上复核 B200 结果

日常推演只需安装预测包。离线复核需要完整源码、[原始证据](../data/raw/b200/)、[固定参数](../data/profiles/b200/)和[验收报告](../reports/b200/)。使用 Python 3.10 以上、NumPy、pytest 和提供 `predict_projection` 的 GemmSim。整层回归按项目声明的 GemmSim 1.6.0 验证。

## 从工程根目录运行

```bash
export PYTHONPATH="$PWD:$PWD/../gemm-sim${PYTHONPATH:+:$PYTHONPATH}"
out=$(mktemp -d)
python -m harness.reproduce profiles "$out/profiles"
python -m harness.reproduce scores "$out/scores"
python -m pytest -q
```

[复核程序](../harness/reproduce.py)要求独立的空输出目录。两条命令都不会覆盖发布参数和报告，失败时应先核对环境、文件摘要、模型输入和计时边界。

## 参数来源

- `profiles` 对 65 份档案运行校准构建器，用保留的原始输入重建并逐字节核对。部分构建器依赖共享硬件参数、投影服务或上一层已校准的原语。
- 另外 27 份由各自的独立流程发布，清单见构建器中的 `frozen`。复核时检查内容摘要后复制。该步骤不代表重新标定，也无法证明参数能从目标芯片直接测得。
- wheel 携带 90 份运行档案。仅用于离线构建的 `mla.json` 和 `vllm.json` 以及原始测量、测试和报告均不打包。

## 验收证据

`scores` 用当前预测实现核对十份主要报告，并检查[耗时表](projection_release.md)与[资源参数表](resource_parameters.md)。核对使用 JSON 内容，键顺序和缩进不影响结果。

| 检查范围 | 报告 |
|---|---|
| 原生 worker 及补充形状 | [首组](../reports/b200/worker_attention/score.json) · [补充组](../reports/b200/worker_attention/followup_score.json) |
| 定时、状态、方向、同架构假设 | [综合验证](../reports/b200/resource/closure.json) |
| 分页 BF16 / FP8 与 V4.1 图执行 | [分页和图执行](../reports/b200/resource/audit/compact.json) |
| V4.1 单层与其他 DeepSeek 准备态分支 | [单层](../reports/b200/resource/audit/v41_resources.json) · [准备态](../reports/b200/resource/m7/score.json) |
| 投影、稀疏分支和整层 | [投影与整层](../reports/b200/resource/audit/projection_release.json) · [显式索引](../reports/b200/resource/audit/dsa_release.json) |
| 按字段扰动的单次参数统计 | [运行时](../reports/b200/resource/audit/runtime_parameters.json) · [资源入口](../reports/b200/resource/audit/current_parameters.json) |

用例中的 `measurement_lock_id` 关联采集时的锁定摘要。模型在 CPU 上重新计算预测，形状、实测样本与原生执行路径来自保留的证据。归档形状只用于覆盖检查或同架构诊断。复核不重新启动 vLLM，不代表新一轮 GPU 盲测。部分物理矩阵未随工程保存，范围见[验收限制](resource_closure.md)。

## 分项检查

```bash
python -m harness.validation.closure --check
python -m harness.validation.compact_services --check
python -m harness.validation.v41_resources --check
python -m harness.validation.projection_release --check
python -m harness.validation.dsa_release --check
python -m harness.validation.resource_audit --check
```

重新采集须匹配实际 worker 的布局、精度、图模式和软件版本。先确定计时边界和独立验证形状，再采集原语和实测。具体示例见 [DSA](dsa_services.md) 与 [V4.1](v41_worker_module.md)。
