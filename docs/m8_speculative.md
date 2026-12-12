# M8.4 · KDA 和 GDN 投机解码

[资源模型](../attention_sim/paths/delta/speculative.py) · [冻结参数](../data/profiles/b200/speculative_resource.json) · [B200 实测](../data/raw/b200/resource/speculative) · [逐例报告](../reports/b200/resource/speculative/score.json)

## 一轮验证的时间与状态

目标模型收到一个当前位置和 D 个草稿，一次验证 Q = D + 1 个位置。同一请求的递归计算按位置顺序执行，每一步把 FP32 状态写到一个独立的 checkpoint 槽。不同的请求和头可并行。验证之后才知道本轮接受几个位置，因此拒绝后缀不会减少这一轮的工作量。

```mermaid
flowchart LR
    P[上一轮接受 2 个位置] --> S[选槽 1 和卷积偏移 1]
    S --> C[连续计算 4 个位置]
    C --> A[槽 0 / 版本 129]
    A --> B[槽 1 / 版本 130]
    B --> D[槽 2 / 版本 131]
    D --> E[槽 3 / 版本 132]
    D --> F[本轮接受 3 个位置]
    F --> G[下一轮从槽 2 和卷积偏移 2 恢复]
    E -.-> H[拒绝后缀不可见]
```

槽号从 0 开始，接受数从 1 开始。接受 1 表示全部草稿被拒，当前位置仍推进 1。卷积宽度为 4，因而每次需要 3 行历史。缓存保留 Q+2 行，下一轮从接受数减一处读取 3 行。这里的回滚依靠选择已保存的状态，无需额外拷贝或重新计算。模型以请求 ID 和槽号标识存储，真实 Worker 页号在采集与审计中核对。

```python
from attention_sim import Options, commit_speculative, predict

spec = dict(
    family="kda", phase="speculative", execution="vllm_worker",
    boundary="module", draft_tokens=3, target_spec="b200",
    requests=[dict(id="r", past_tokens=128, query_tokens=4,
                   previous_accepted_tokens=2)],
)
opts = Options(model="resource", trace=True)
result = predict(spec, options=opts)
print(result["latency_us"], result["core_us"], result["pending"])
print(result["traffic"], result["parameters"])
requests = commit_speculative(result, {"r": 3})
next_step = predict(dict(spec, requests=requests), options=opts)
assert next_step["state_events"][0]["read_version"] == 131
assert next_step["state_events"][0]["read_slot"] == 2
```

- `past_tokens` 已包含上一轮接受的位置。`previous_accepted_tokens` 默认为 1，仅用于选槽。若本轮已知结果，可直接传每个请求的 `accepted_tokens`。缺省时旧版本仍可见，`pending` 列出尚未提交的请求。`commit_speculative` 接收全部待定 ID 的决定，返回下一轮请求列表，保留已决定的行，不修改原始预测。
- 运行中保持同一家族和验证宽度。支持 1～64 个请求，Q 为 2～8，单条历史加 Q 不超过 8192。每条请求都验证相同数量的位置，允许接受数不同。Worker 确认覆盖 Q 为 2、3、4、5、8。Q 为 6、7 只有独立原语校准，未验证 Worker。
- 模型对应本机 vLLM 0.32.0 V2、TP1、BF16 输入、FP32 状态，KDA 为 96 个头，GDN 为 16 个 K 头和 32 个 V 头。仅支持默认多槽路径。RecoverSSM、混合 Prefill、变长验证、跨卡通信、草稿生成与采样器耗时均在范围外。没有强制 eager。
- 完整模块依赖 GemmSim。独立算子使用 `execution="prepared", boundary="core"`，可选 `cache="hot"`、`"cold"` 或 `"rotating"`。Worker 自动采用投影和卷积后的流式场景。API 只保存逻辑版本，调用者负责真实缓存的生命周期。

## 资源分解

**核心**。KDA 的 `fused_recurrent_kda_fwd_kernel` 在一条 warp 中处理状态的 8 行，图补齐后为两个请求时处理 16 行。GDN 的 `gdn_decode_post_conv_mtp_kernel` 每个请求、每个 V 头分配一个 256 线程 CTA，包含输出归一化和门控。按每线程 71 个寄存器向上对齐到 72、每 CTA 45120 B 共享内存估计，B200 每 SM 最多同驻 3 个 CTA。空槽不推进版本。

每个 V 头持有 128×128 个 FP32 数，共 65536 字节。对于 B 个请求、H 个 V 头，令 S = B × H × 65536。核心逻辑读取 S 字节，写入 Q × S 字节，checkpoint 容量为 Q × S。KDA 的 B=16、Q=4 需要 384 MiB，GDN 同样配置为 128 MiB。HBM 服务按热驻留、轮换或冷写回估算，复用 RM19 的 L2 有效容量和延迟写回比例。

核心时间取启动及间接寻址开销，加上 SM、L2、HBM 三项服务时间的最大值。SM 服务依据最小网格首轮成本、逐位置增量、饱和时每 SM 的头吞吐估算。KDA 两种分块共享单位头服务率，GDN 按并发容量和尾波估算。SM 项来自独立融合原语，含内部访存影响。瓶颈标签是服务时间比较，不能单凭它证明指令级瓶颈。

**模块**。从第一项输入投影开始，到输出投影和可能的 split-K 归并结束。三次投影沿用 [M8.3](m8_module.md) 的 GemmSim BF16 搜索与权重读取下限。投影和 KDA 外部门控使用图补齐行数，状态使用真实请求数。GDN 单列清零和卷积，融合核心已包含输出门控。KDA 单列卷积和输出门控。各服务按单流依赖串行连接。延迟不含跨步的主机调度。

## 微基准和计数

冻结脚本读取独立卷积、原生融合递归算子和 KDA 投影后卷积探针。融合递归本身作为校准原语，使用 Q=1、6、7 的小网格和饱和网格差值估计每增加一个位置的成本。这里的校准粒度是整个原生核心 kernel。没有用完整 Attention 模块或 Worker 耗时拟合。Q=8 超出校准长度，按相同串行增量外推。

首轮诊断发现独立卷积低估了 KDA 的启动成本。增加保留实际页跨度的独立对照，只计最后的卷积 kernel。B=2、Q=6 时热卷积为 3.26 µs，接在两次真实输入投影后为 10.50 µs。模型用热卷积估算稳态增量，扣除稳态部分后取各 batch 的中位数作为启动成本。两种核心 warp 分块共享单位头服务率。此处未拆开前序 GEMM、L2 竞争和发射依赖的各自贡献。

| Worker 边界 | 新增 | 共享 | GemmSim 选中调度 | 总计 |
|---|---:|---:|---:|---:|
| KDA 或 GDN 核心 | 4 | 4 | 0 | 8 |
| KDA 模块 | 8 | 6 | 20～26 | 34～40 |
| GDN 模块 | 6 | 5 | 24～36 | 35～47 |

核心新增两对参数，分别给出首组和饱和网格每 SM 服务的初始值与逐位置增量。模块另外计卷积单位头服务的两个参数。KDA 还有投影后卷积启动的两个参数。共享项包括启动、间接访存、L2、HBM 服务率及适用的门控或清零。计数按所选调度引用的不同标量去重，不含硬件规格和搜索中未选中的候选。

## B200 确认方法

使用单层 dummy 权重和本机 ngram proposer。确认前按家族和 Q 冻结预测摘要。首轮诊断后重新冻结并复测同一组形状，因此结果是新采样，部分形状与诊断重合。每组含 19 个历史为 128 的 batch、3 个历史为 512 的配置和 2 个历史为 2048 的配置，B=1～64。每个配置预热后重复 5 次，每次取连续两轮的平均值，再对 5 次取中位数。误差为逐配置绝对百分比误差。

每一轮检查 FULL 图、真实有效长度、补齐行、权重形状、状态页跨度、槽位唯一性和补齐槽号、流、kernel 顺序与核心网格。三项投影检查实现家族和角色，没有要求搜索结果与库内 tile 完全相同。核心计单个原生递归 kernel。模块计从输入投影到输出投影结束的 GPU 时间跨度，另报 GPU 活动时间。没有人为延迟 GPU 提交，也没有计入整个请求的 CPU 时间。

常规面板记录首轮后实际传入第二轮的接受数。受控补测在 Q=4、B=3、8、16 下使用受限采样和不同的历史，强制同批出现接受 1 和接受 4，单列六组，未加入主面板。中间位置的选择另用独立算子验证。FP64 对照在两种家族、5 种 Q、每批 4 条请求下连续执行 4 轮，逐头检查所有 checkpoint、卷积输出与历史、递归输出、空槽不变性。状态最大绝对误差为 2.81×10⁻⁸。Worker 时间线检查元数据和物理分派，数值对照在独立原生算子完成。

## 结果与限制

| 边界 | 配置 | P50 | P90 | 最大误差 | 显著方向 |
|---|---:|---:|---:|---:|---:|
| KDA 核心 | 120 | 7.42% | 10.72% | 26.32% | 143/143 |
| GDN 核心 | 120 | 3.73% | 11.35% | 24.75% | 135/135 |
| KDA 模块 | 120 | 8.42% | 9.59% | 12.71% | 139/143 |
| GDN 模块 | 120 | 3.76% | 6.50% | 15.45% | 135/141 |
| 核心合计 | 240 | 5.89% | 10.88% | 26.32% | 278/278 |
| 模块合计 | 240 | 6.50% | 9.24% | 15.45% | 274/284 |

各 Q 子组均达到 P50 < 15%、P90 < 30%。KDA 和 GDN 的独立卷积阶段误差分别为 8.46% / 19.10%、8.68% / 15.03%。KDA 核心最大误差出现在 B=1、Q=8，预测 15.82 µs，实测 21.47 µs。GDN 核心最大误差出现在 B=9、Q=5，预测 23.09 µs，实测 30.69 µs。小网格和尾波仍是近似。

主面板中 KDA 首轮接受 1，GDN 首轮接受 Q。混合补测的模块 P50 / P90 分别为 8.73% / 9.24% 和 2.77% / 5.95%。这不能证明实际模型的草稿接受率，也不能代表投机解码带来的服务吞吐提升。

显著性阈值取两组较小中位数的 3% 和较大 MAD 的 3 倍中的较大值。实测超过阈值才计入，预测必须同向且也超过阈值。模块的 batch 翻倍、Q 翻倍、batch 增至四倍并跨越 L2 容量三类检查分别为 128/136、94/96、52/52。第三类同时改变并行度和工作集。另有 300 个独立原生算子对照，按家族、热、冷、轮换、读末槽和混合槽分别统计，每组 30 个配置。固定形状从热缓存改为冷缓存或轮换时，KDA 方向正确 18/20，GDN 为 28/32。有效 L2 容量附近的二值驻留近似仍会漏判。

## 同架构条件预测

使用目标 SM 数重算波次，按每 SM 标量吞吐比缩放核心服务，按整卡带宽和 L2 容量估算访存，沿用启动时间、融合策略与寄存器约束。L2 带宽使用标量吞吐比作代理。投影沿用 GemmSim 的 B300 BF16 参数，DV 按目标规格迁移 B200 参数后搜索。以下为 B=16、Q=4、历史 128 的模块预测，单位 µs。B300 和 DV 均未做目标机精度验收。

| 家族 | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| KDA | 251.50 | 250.57 | 955.05 | 2795.82 |
| GDN | 77.84 | 77.69 | 227.64 | 621.34 |

## 复现

在 attention-sim 根目录使用相邻的 gemm-sim 源码离线复算。

```bash
export PYTHONPATH="$PWD:$(realpath ../gemm-sim):${PYTHONPATH:-}"
python -m harness.validation.speculative
python -m pytest -q tests/solver/test_speculative.py
```

如需从微基准重新采集，使用 B200 和本机 vLLM 0.32.0 环境，在临时副本中执行以下命令。保留 RM19 至 RM21 的冻结依赖。

```bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1
work=$(mktemp -d)
mkdir -p "$work/data"
cp -r attention_sim harness microbench benchmarks configs "$work/"
cp -r data/profiles "$work/data/"
export PYTHONPATH="$work:$(realpath ../gemm-sim):${PYTHONPATH:-}"
cd "$work"
out=data/raw/b200/resource/speculative
mkdir -p "$out"
mv data/profiles/b200/speculative_resource.json "$work/original.json"
for f in kda gdn; do
  python -m microbench.speculative "$f" "$out/$f.json"
done
python -m microbench.speculative_predecessor "$out/predecessor.json"
python -m harness.calibration.speculative
python -m microbench.speculative_check "$out/check.json"
python -m microbench.speculative_native "$out/native.json"
for f in kda gdn; do
  for q in 2 3 4 5 8; do
    python -m microbench.speculative_worker "$f" "$q" "$out/$f$q.json.gz"
  done
  python -m microbench.speculative_worker "$f" 4 "$out/mixed_$f.json.gz" --controls
done
python -m harness.validation.speculative --out "$work/score.json"
```
