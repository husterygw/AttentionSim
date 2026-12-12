# M8.3 · KDA 与 GDN 完整 Attention 模块

[模型](../attention_sim/paths/delta/module.py) · [投影](../attention_sim/paths/delta/projection.py) · [校准](../data/profiles/b200/delta_module_resource.json) · [本机采样](../data/raw/b200/resource/rm21) · [逐例报告](../reports/b200/resource/rm21/score.json)

本模型估算一个 TP1 Attention 模块从第一个输入投影开始到输出投影完成的 **GPU 执行时间**。计入投影、状态搬运、卷积、递归、门控和需要的归并。分多步时累加每步的设备时间。CPU 提交停顿、步间调度、前缀预热、MLP 和跨卡通信均在边界外。在本机 B200 上，设备时间达到目标，计入主机提交空档的 Worker 跨度误差仍然很大。

## 调用示例

在工程根目录运行 `python -m pip install ../gemm-sim '.[delta-module]'`。使用源码时也可按文末设置 PYTHONPATH。离线预测无需 GPU。

```python
from attention_sim import Options, predict

result = predict(
    dict(family="gdn", phase="chunk", execution="vllm_worker",
         boundary="module", target_spec="b200",
         requests=[dict(id=str(i), past_tokens=512, query_tokens=65)
                   for i in range(4)]),
    options=Options(model="resource", trace=True),
)
print(result["latency_us"], result["core_us"], result["state_versions"])
for step in result["steps"]:
    print(step["backend"], step["tokens"], step["m"], step["service_us"])
print(result["parameters"])
```

本例预测 **164.43 µs**。4 条请求各新增 65 个 token，分两次执行。第一步每条做 64 个，第二步走单 token packed decode。状态版本从 512 推进到 576，再到 577。每一步都需要重新投影。换为 KDA 时，单步执行 65 个 token，并在偏移 64 处导出 checkpoint。

| 阶段 | 请求条件 | 本机验证范围 |
|---|---|---|
| decode | 每条新增 1，历史 1～8190 | B=1～64，历史 96 |
| prefill | 历史为零 | B=1～8，每条新增 2～6144，含 63、64、65 |
| chunk | 复用已缓存的正历史，按 16 对齐 | 同上，历史 512 |

Prefill 和 chunk 要求等长、等历史，单条总长和批次新增总量均不超过 8192。仅覆盖 BF16 输入、FP32 递归状态、128 维 K/V、TP1、非投机的本机 vLLM V2 路径。跨调用缓存管理、回滚和多 rank 投影重叠未验收。核心入口和数值验证见 [RM19](m8_recurrent.md) 和 [RM20](m8_prefill.md)。

## 一次仿真怎样计费

```mermaid
flowchart TD
  M[有效 token 和图补齐行数] --> P[输入投影 1 → 输入投影 2]
  P --> K{执行路径}
  K -->|KDA 单 token| F[融合卷积、递归与输出门控]
  K -->|GDN 单 token| D[BA 布局及清零 → 卷积更新 → packed 递归]
  K -->|多 token| A[卷积、布局、初态准备]
  A --> C[FlashKDA 或 FlashInfer CP / chunked]
  C --> S[可选 checkpoint → 发布终态及必要拷贝]
  S --> G[输出归一化与门控]
  D --> G
  G --> O[输出投影及必要的 split-K 归并]
  F --> O
```

- **投影和权重**。KDA 的三组权重按 N×K 为 49376×7168、12288×128、7168×12288，GDN 为 12288×4096、64×4096、4096×4096。M 取图补齐后的总行数。GemmSim 搜索 BF16 调度，估计计算、L2、HBM、启动和 split-K 归并。大于 L2 的矩阵按一次流式权重读取估算下限，取 GemmSim 时间和该下限的较大值，避免权重重复计费。小矩阵沿用六权重工作集近似。实测 GDN 首个投影 M=1 时单权重约 18.5 µs，轮换约 23.2 µs。未逐缓存行追踪驻留。
- **状态和辅助操作**。每条请求的逻辑状态为 H×128×128×4 字节，KDA 的 H=96，GDN 的 H=32。首次初始化与历史读取分开处理。独立探针比较热读、驱逐后读取、实际输入投影后的读取，辅助服务采用固定开销加每批或每行增量。物理读写量会受到融合、补齐、缓存和 checkpoint 影响，逻辑字节不能直接当作 HBM 事务数。
- **调度和融合**。TP1 实测各步均为单流，参考求解器串行连接各服务。KDA 源码的投影重叠条件要求 TP8，此处没有重叠折扣。Decode 使用 FULL 图，补齐至 1、2、4、8 或后续 8 的倍数。多 token 步总行数不超过 16 时走 PIECEWISE，更大时按本机默认调度走 NONE。没有强制 eager。有效长度决定状态推进，图补齐决定投影和输出门控行数。已由融合核心执行的操作不会再次计时。
- **输出**。`latency_us` 包含 `core_us`。每步的 `core_covers` 说明融合范围，`service_us` 给出可加的服务时间，`projections` 给出投影调度。开启 trace 后可以检查关键路径、状态、权重和内部核心，不能再把内部核心耗时加到模块总和上。

## B200 实测

本机 vLLM 0.32.0 V2 Worker 使用单层模型和 dummy 权重。在确认采样前固定每组形状与预测的摘要，部分边界形状与诊断轮重复。预热后每个配置各取 5 次中位数，逐配置计算绝对百分比误差。检查权重形状、调度步、图和补齐、流、kernel 顺序、核心网格，以及对照两条时间线的 kernel 名称和启动几何。投影检查实现家族和角色顺序，GemmSim 搜索的具体 tile 未逐个与库内选择核对。

| 路径 | 配置 | GPU 跨度 P50 / P90 | 普通 Worker GPU 活动 P50 / P90 | 含提交空档 P50 / P90 | 显著方向 |
|---|---:|---:|---:|---:|---:|
| KDA Decode | 64 | 8.97% / 10.22% | 8.97% / 10.22% | 8.97% / 10.22% | 30/31 |
| KDA Prefill | 182 | 7.39% / 12.63% | 6.52% / 11.18% | 64.18% / 77.73% | 162/163 |
| KDA 续算 | 182 | 8.74% / 13.52% | 7.55% / 11.68% | 60.61% / 76.63% | 162/163 |
| GDN Decode | 64 | 6.73% / 8.89% | 6.57% / 8.36% | 6.73% / 8.89% | 28/28 |
| GDN Prefill | 182 | 9.36% / 14.80% | 7.34% / 10.80% | 87.43% / 91.44% | 158/160 |
| GDN 续算 | 182 | 8.80% / 13.55% | 5.92% / 8.41% | 86.67% / 89.93% | 159/161 |
| 合计 | 856 | **8.38% / 13.28%** | **7.00% / 10.54%** | **72.57% / 89.21%** | **699/706** |

**如何解读跨度**。Decode 直接用 FULL 图。Prefill 和续算交替采集普通 Worker 与提前排队两组。提前排队时在有 prefill 的步准备好元数据后、进入模块前调用 `torch.cuda._sleep(12_000_000)`，让主机提前提交工作。等待本身在计时区间外。GPU 跨度保留首尾之间剩余的间隔。普通 Worker 的活动时间为 GPU 事件区间并集，普通跨度则包括中间所有空档。两种跨度都不含步间调度。Profiler 可能放大提交间隔，不能从此直接推算生产服务延迟。

例如 GDN 首次 B=1、q=5，预测 108.96 µs，普通 GPU 活动为 119.84 µs，提前排队跨度为 129.09 µs，普通跨度为 965.76 µs。报告的 `passed` 只针对设备时间和干预方向。若上层仿真需要包含主机发射时间，应单独建模并用未插桩的服务验证。

**干预**。比较 batch 翻倍或 query 变为 8 倍。取两组较小中位数的 3% 和较大 MAD 的 3 倍中的较大值为阈值。共 716 对，706 对实测差值超过阈值，699 对预测同向且超过阈值。该测试不验证任意 kernel 改写的性能收益。

**局部误差**。GDN 的 CP 和 chunked 分组都通过设备目标。按普通时间线拆开投影并合入相邻 split-K 归并，KDA 的小投影 fb 在三组中的 P90 为 55.4%～60.9%，GDN 的 ba 为 42.4%～54.4%，两者普遍低估。分组绝对误差中位数为 2.61～4.94 µs。部分输出投影的 P50 也超过 15%。不能据整层结果断定单个投影达标。逐项数据在 `projection_busy` 下。

## 校准与同架构预测

[冻结脚本](../harness/calibration/delta_module.py) 只读取独立微基准，绑定源文件、设备和既有核心参数的摘要。Worker 总耗时和投影对照均未用来拟合辅助系数。KDA 固化 8 项，分别描述状态发布、历史读取、零初始化和 beta 布局的固定开销及增量。GDN 固化 8 项，包含状态发布、批量读取、卷积后打包的三对系数，以及单条读取和逐点操作启动。单次只用其中一部分。

| 路径 | 本模块新增 | 共享核心和辅助 | GemmSim 选中调度 | 合计 |
|---|---:|---:|---:|---:|
| KDA Decode | 0 | 5～7 | 24～26 | 29～33 |
| KDA Prefill | 6 | 9～13 | 10～26 | 26～44 |
| KDA 续算 | 6 | 9～16 | 10～26 | 29～47 |
| GDN Decode | 1 | 10～12 | 28～33 | 39～44 |
| GDN Prefill | 6～7 | 9～13 | 17～36 | 34～53 |
| GDN 续算 | 6～7 | 9～21 | 28～44 | 44～69 |

按一次调用使用的不同标量去重，含多步和三种投影共享的插值点。GemmSim 只统计选中调度引用的系数，含两个 TMA 就绪锚点。没有统计未入选候选、硬件规格和算法常数。各列为跨形状独立范围，极值不一定同时出现。

**同架构情景**。核心继承 RM19 和 RM20 的目标 SM 数、波次、计算与带宽迁移规则。投影在 B300 使用 GemmSim 的 B300 BF16 profile，DV 使用目标 SM、L2、Tensor 和 HBM 规格迁移 B200 profile 后重新搜索。辅助流式增量和 GDN 单条状态读取按显存带宽反比缩放，沿用启动开销与 TP1 执行策略。L2 驻留、编译和库行为变化可能带来偏差。

以下均为模型预测，单位 µs。B300、DV100P 和 DV105 返回 `status="scenario"`，没有在对应目标机验证精度。

| 算例 | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| KDA Decode，B=16，历史 96 | 184.31 | 183.23 | 726.99 | 2143.08 |
| GDN Decode，B=16，历史 96 | 56.49 | 56.28 | 160.07 | 420.48 |
| KDA Prefill，B=1，q=1024 | 736.59 | 736.07 | 2510.30 | 5342.57 |
| GDN Prefill，B=1，q=1024 | 219.88 | 219.61 | 555.99 | 1238.60 |
| KDA 续算，B=4，历史 512，q=65 | 328.81 | 328.14 | 1072.69 | 2992.72 |
| GDN 续算，B=4，历史 512，q=65 | 164.43 | 164.10 | 438.39 | 1081.83 |

## 复现

在 attention-sim 目录离线复算。保存报告时可额外指定 `--out <新路径>`。

```bash
export PYTHONPATH="$PWD:$(realpath ../gemm-sim):${PYTHONPATH:-}"
python -m harness.validation.delta_module
python -m pytest -q tests/solver/test_delta_module.py
```

重新采集需要空闲 B200、本机 vLLM 0.32.0 V2 和 RM19、RM20 的已冻结参数。以下在临时副本中重测，不改动工程内的原始数据。单卡依次执行六组即可。

```bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1
work=$(mktemp -d)
mkdir -p "$work/data"
cp -r attention_sim harness microbench benchmarks configs "$work/"
cp -r data/profiles "$work/data/"
export PYTHONPATH="$work:$(realpath ../gemm-sim):${PYTHONPATH:-}"
cd "$work"
out=data/raw/b200/resource/rm21
mkdir -p "$out"
mv data/profiles/b200/delta_module_resource.json "$work/original.json"
for family in kda gdn; do
  python -m microbench.delta_module "$family" "$out/$family.json"
done
python -m microbench.delta_predecessor "$out/predecessor.json"
python -m harness.calibration.delta_module
for family in kda gdn; do
  for phase in decode prefill chunk; do
    python -m microbench.delta_worker "$family" "$phase" "$out/confirm_${family}_$phase.json.gz" --confirm
  done
done
python -m harness.validation.delta_module --out "$work/score.json"
```
