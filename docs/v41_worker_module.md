# B200 DeepSeek V4.1 单层 decode attention

资源入口 `predict` 的 `boundary="module"` 从本层 BF16 hidden states 计到 `wo_b` 输出，覆盖本机 vLLM 0.32、B200 TP1、FULL CUDA Graph、batch 1–32、单 token 和最长 8192 可见位置。投影采用 V4.1 Flash 的 hidden size 5120、Q LoRA rank 1280、64 个 attention head，以及 8 组 rank 1024 的输出投影。六层测试 worker 使用有限的测试权重，保留 vLLM 已创建的物理权重布局。整层测速使用同一原生 attention 层、实际 worker 页表和有限的测试历史。 [官方模型规格](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json)

```python
from attention_sim import Options, predict

prediction = predict({
    "family": "deepseek_v41",
    "boundary": "module",
    "execution": "vllm_worker",
    "compress_ratio": 2,
    "mode": "full",
    "requests": [
        {"id": "a", "past_tokens": 254},
        {"id": "b", "past_tokens": 255},
        {"id": "c", "past_tokens": 256},
    ],
}, options=Options(model="resource", trace=True))
```

三个请求按 4 行发射，只有 `b` 在 C2 Full 发布压缩记录。SWA 用 `compress_ratio=0`、`mode="swa"`。C1/C2 支持 Full 与 Reuse，C1 还支持 Reindex。可逐请求传入 `selected_indices`、`swa_pages` 和 `compressed_pages`。C1 Reindex 可传入 `candidate_blocks`，当前长度范围内完整候选表由可见长度确定。形状模式使用合成选区和页表。返回的时间线包含 stream、依赖与各段开始和结束时间。

## 当前默认模型

**用于估算一次单层 Decode 的设备耗时。** 在 B200 上，155 个未参与校准和模型选择的新形状共 730 个调用，整层误差 P50 为 3.96%，P90 为 8.71%。结果以本地 vLLM 0.32.0、TP1、FULL CUDA Graph、12 GiB KV 缓存、最大序列数 32 和 token 预算 40960 为准。新样本使用测试权重和构造的历史 KV，校准完成并冻结预测后才开始计时。

**不要用两次预测之差选择 batch。** 对实测差值超过噪声阈值的批量变化，要求预测差值同向且也超过阈值。新样本跨图判对 0/108，同图判对 0/59。其中 105 对和 59 对预测变化小于阈值。角色变化判对 408/408，上下文变化判对 198/215。接口用 `diagnostic_scope` 标记方向和瓶颈诊断的实验性质。独立阶段探针中，输入投影、准备阶段、索引到核心的交接时间 P90 误差分别约 38%、39%、47%，各阶段偏差会抵消。

| 路径 | 回归 P50 / P90 | 新样本数 | 新样本 P50 / P90 | 单次影响阶段时间的参数 |
| --- | ---: | ---: | ---: | ---: |
| SWA | 2.83% / 9.42% | 115 | 2.82% / 8.91% | 7–8 |
| C1 Full | 3.77% / 6.48% | 115 | 3.65% / 6.36% | 14–15 |
| C1 Reindex | 5.87% / 8.74% | 115 | 5.56% / 8.04% | 13–14 |
| C1 Reuse | 1.82% / 8.68% | 115 | 1.69% / 8.12% | 10 |
| C2 Full 只更新 ring | 4.86% / 9.24% | 102 | 4.71% / 9.09% | 13–15 |
| C2 Full 有发布 | 6.60% / 10.17% | 53 | 7.23% / 10.38% | 13–15 |
| C2 Reuse | 1.70% / 8.56% | 115 | 1.68% / 8.04% | 10 |
| **整体** | **4.12% / 8.80%** | **730** | **3.96% / 8.71%** | **7–15** |

回归沿用 3080 条整层记录，另有 24 个只做发布状态对照的调用。对回归和新样本的全部 3834 个调用，逐项将校准值提高 0.01%。影响整层耗时的有 7–14 项，影响任一阶段的有 7–15 项。以前达到 41 项的 C1 Full 两条 516 历史请求，现有 15 项影响阶段，其中 14 项影响总耗时。参数档案总共 19 项，所有样本中累计有 16 项改变过阶段耗时。其余三项是饱和 HBM 带宽、BF16 和标量吞吐，在本次 B200 样本上未成为限制，迁移时仍用于计算资源上限。

### 19 项参数如何使用

[冻结参数](../data/profiles/b200/v41_resources.json)按六组保存，[计算实现](../attention_sim/paths/deepseek_v41/resources.py)只读取固定值和布局。没有按具体请求形状保存时间。计算吞吐和带宽分别使用操作数/µs、字节/µs，时间使用 µs。

| 分组 | 数量 | 数据来源及含义 |
| --- | ---: | --- |
| rates | 7 | B200 的 32 KiB 流式访问微基准给出 HBM 和 L2 各自的单 CTA、饱和带宽。另用 BF16、MXFP8 矩阵乘和 FP32 FMA 测三种吞吐 |
| graph | 2 | 图内最小加法 kernel 的平均服务开销，以及同一操作经辅助流分叉和汇合的额外开销 |
| projection | 1 | BF16 Split-K 的共享额外开销，来自压缩投影和索引权重投影的独立探针 |
| aux | 1 | Norm、SWA、压缩与写入共享的最短向量服务时间 |
| core | 5 | 首个 tile、后续 tile、额外 KV 池、跨页服务和 HBM 暴露比例 |
| index | 3 | 一轮扫描的服务下限、超过 512 个候选时的选择开销、C1 发布候选块的额外开销 |

1. 每个存储层取 `min(活跃 CTA 数 × 单 CTA 带宽, 饱和带宽)`。投影按发射的矩阵块、量化值及 scale 算出计算量和流量，在计算、L2 访问和超出 L2 容量的权重回填之间取最长服务时间，再加实际 kernel 调度开销。Grouped GEMM 直接使用组数、工作量和相同资源上限，没有单独拟合时间。权重回填使用稳态工作集超出容量的比例，属于乐观近似。
2. 辅助算子使用逻辑字节、标量操作量和向量服务下限的最大值。保留发布条件及实际记录数。索引器沿用扫描分片、候选工作区和 Top-K 分派。Reuse 跳过扫描，保留全局地址映射。
3. 核心按实际发射的 tile、有效载荷、唯一字节和关键行的跨页次数计算。后续 tile 流水线与 L2 访问取较大值。独立热态探针确定稳态周期，成对冷热探针确定 HBM 暴露比例 0.815，再从带前序投影的分项探针求首块、额外池和跨页开销。当前模型没有逐 CTA 跟踪提前完成后释放的带宽。
4. 按原生多流依赖求关键路径。整层实测仅用于比较。验收要求配置不超过 22 项，回归和独立样本的整体及逐路径均满足 P50 < 15%、P90 < 30%。[完整报告](../reports/b200/resource/audit/v41_resources.json)含各步消融、参数、方向和分项误差。

### 同架构推演

传入 `target_spec="b300"`、`"dv100p"` 或 `"dv105"` 返回 `scenario`。固定 kernel 路径，重新计算 SM 并发、L2 容量、扫描轮次和各阶段服务时间。MXFP8 吞吐比例参考 BF16，时钟及单 SM 的 L2 服务参考每 SM 标量吞吐。调度、同步及额外池和页延迟沿用 B200。目标硬件缺少实测时，低并发带宽有两种假设，分别是按接口带宽同比变化，以及保留单 CTA 带宽仅调整总上限。

以 C1 Full、两条历史长度 516 的请求为例，单位为 µs。两种假设只表示敏感性，迁移误差尚未验证。

| 硬件 | 带宽同比变化 | 只调整总上限 |
| --- | ---: | ---: |
| B200 基准预测 | 149.38 | 149.38 |
| B300 | 149.37 | 149.38 |
| DV100P | 234.66 | 227.69 |
| DV105 | 414.32 | 367.04 |

### 复核与重采集

在项目根目录按[复现说明](reproduce.md)设置导入路径。CPU 复核运行 `python -m harness.validation.v41_resources --check`。本地 B200 重采集时使用归档回归时的 GPU 2 并保留原始归档。以下命令将新证据放在临时目录。

```bash
out=$(mktemp -d)
python -m microbench.v41_resources "$out/hardware.json.gz"
python -m harness.calibration.v41_resources "$out/profile.json" --hardware "$out/hardware.json.gz"
python -m harness.validation.v41_resources --profile "$out/profile.json" --freeze "$out/lock.json.gz"
python -m microbench.v41_layout "$out/native.json.gz" --frozen "$out/lock.json.gz"
python -m harness.validation.v41_resources --profile "$out/profile.json" --data "$out" --out "$out/report.json"
```
