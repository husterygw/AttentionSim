# M8.2 · KDA 与 GDN 的 Prefill 和历史续算

[资源模型](../attention_sim/paths/delta/chunk.py) · [校准参数](../data/profiles/b200/chunk_resource.json) · [本机采样](../data/raw/b200/resource/rm20) · [逐例报告](../reports/b200/resource/rm20/score.json)

## 如何调用

```python
from attention_sim import Options, predict

result = predict(
    dict(family="gdn", phase="chunk", execution="vllm_worker",
         route="native_prefill", boundary="core", target_spec="b200",
         requests=[dict(id="request-0", past_tokens=512, query_tokens=65)]),
    options=Options(model="resource", trace=True),
)
print(result["latency_us"], result["state_versions"])
for step in result["steps"]:
    print(step["backend"], step["lengths"], step["stages"])
```

这里 prefix cache 已经保留第 512 个 token 后的状态。GDN 先处理 64 个 token，得到版本 576，再调用 [RM19](m8_recurrent.md) 的 packed decode 处理 1 个 token，得到版本 577。改成 KDA 时，FlashKDA 一次处理 65 个 token，在偏移 64 处保存 checkpoint，最终版本同样为 577。历史长度只决定状态版本与调度，无需重读前 512 个 token。

- 普通首次输入使用 `phase="prefill"`，历史长度为零。`chunk` 要求正历史长度。每个请求提供唯一字符串 ID 和正整数的 query 长度。输入 BF16，状态 FP32，K、V 维度都为 128。
- `execution="vllm_worker"` 覆盖本机 vLLM 0.32.0 的 V2 runner，TP1。Kimi K3 使用 96 头，Qwen3.5 使用 16 个 K 头与 32 个 V 头。支持 1～8 条等长请求，历史一致且按 16 对齐，单条总长和批次新增总量均不超过 8192。新增至少 2 个 token。单 token 入口见 RM19。
- 默认 `execution="prepared"` 直接运行已备好输入和初态的原生算子，可变长，1～64 条请求，每条 1～32768 个新 token。KDA 头数可选 12、24、48、96，GDN 固定 16 个 K 头，可选 16、32、48、64 个 V 头。此模式的单 token 强制走 context。历史初态由调用者提供，没有 Worker 的前缀缓存切分或导出。数值验证覆盖续算，prepared 的批量耗时对照使用零初态。
- `latency_us` 仅含各步核心 kernel 的 GPU 时间。卷积、输出门控和 checkpoint 导出在 `auxiliary_us` 单列。投影 GEMM、调度、权重、prefix 预热、输入变换及其它模块时间均不计入。只提供单次调用的逻辑版本，跨调用的真实缓存管理与 speculative rollback 留给后续工作。

## 一次计算怎样拆开

每个请求、每个 V 头各有一个 128×128 的 FP32 状态，布局为 value × key。对归一化的 Q、K，先衰减旧状态，再算残差并更新状态。KDA 对 key 维逐通道衰减，GDN 每个头使用一个衰减值。令 D 为衰减后的状态，则残差为 β(v − Dk)，更新为 S = D + 残差 × kᵀ，输出为 Sq / √128。分块计算把块内依赖写成下三角关系，便于并行准备。依赖上个块输出状态的部分仍有顺序约束。

```mermaid
flowchart TD
  I[逐请求长度、头数与初始状态] --> A{原生分派}
  A -->|FlashKDA| K[16 行 prepare 并行准备下三角信息]
  K --> S[全局 scratch]
  S --> R[每个头顺序传播状态并读出]
  R --> C[可选中间状态与最终状态]
  A -->|GDN 少量并行流| T[64 行 UT 预计算]
  T --> M[并行计算分段仿射变换]
  M --> F[fixup 传递段间状态]
  F --> O[各段并行 readout]
  A -->|GDN 多流| B[chunked 融合块内计算与逐块递推]
  A -->|GDN 单 token 后缀| P[packed decode]
  C --> V[发布新版本]
  O --> V
  B --> V
  P --> V
```

**KDA** 按请求统计 64 行逻辑块，实际计时粒度为 16 行。prepare 的 x 维网格为 ceil(总 token / 16) + B，分配每个 head tile 13,824 B。按请求向上取整求有效 tile，区分预留容量和实际工作量。传播按 B×H 条流执行。小批量将 V 分成两块，每块 64 行。其余情况按每 SM 同驻一个或两个 CTA 的波次计算首块和后续块时间。尾部用隔离的残行斜率。历史请求在严格早于末尾的最后一个 16 对齐位置保留快照，传播内的快照开销与后续独立导出各计一次。

**GDN** 依据本机 FlashInfer 的 SM100 分派，4×B×H 小于 SM 数时采用单卡分段并行 CP。UT 计算块内三角变换。transfer 为各段生成变换，fixup 顺序传递状态，readout 使用修正后的初态并行输出。CP 长度随总长、头数和 SM 数变化，短序列按平方根平衡，长序列按 512 的倍数选段。多波次用最早空闲的 SM 接收新 CTA，短尾段可以先释放资源。其它情况使用融合的 chunked kernel，按每 SM 一条流及每条流的 64 行迭代数估计。独立 CP readout 的并发差值描述同波次内共享资源的增量，未用完整 chunked kernel 耗时反推系数。

**资源和状态** 每个原生 kernel 在参考求解器中比较复合流水线、L2 与显存字节服务时间，取最大值。不同 kernel 按真实启动顺序串行。逻辑状态在每个调度步只计一次读写。trace 中的 tile 版本边和三角元素数用于解释依赖，已融合的操作不会再计时。scratch 访问量是算法估计，未用硬件计数器确认 DRAM 事务。不同长度共享一个波次时，KDA 与融合 GDN 采用最长序列近似，极不均衡场景的精度尚未验证。

## 验证和迁移

在 B200 的真实 Worker 中用 dummy 权重运行目标层，保留实际分派和前缀调度。确认前冻结预测、旧基线及形状的摘要。每个配置预热后采 5 次，逐次累加调度步中的目标 kernel 时间，再取中位数。逐例计算绝对百分比误差。对照组覆盖 B=1～8，query=2～4352，续算时 past=512。部分边界形状与诊断轮重复。四组共 336 个配置，整体 P50 为 3.35%，P90 为 8.73%，最大误差为 13.43%。

| Worker 核心 | 配置数 | 旧模型 P50 / P90 | 资源模型 P50 / P90 | 显著干预方向 | 核心生效参数 | 另计辅助参数 |
|---|---:|---:|---:|---:|---:|---:|
| KDA 首次 | 84 | 9.24% / 22.56% | 2.88% / 8.06% | 45/45 | 5～9 | 4 |
| KDA 续算 | 84 | 无同口径路径 | 3.57% / 10.32% | 45/45 | 5～10 | 4 或 6 |
| GDN 首次 | 84 | 4.59% / 16.87% | 3.99% / 10.46% | 44/44 | 5～9 | 4 |
| GDN 续算 | 84 | 5.97% / 49.95% | 2.82% / 7.42% | 44/44 | 5～14 | 4 或 6 |

GDN 首次和续算分别包含 35 个 CP 与 49 个融合配置。首次两组 P90 为 4.81% 和 11.86%，续算为 4.36% 和 7.85%。各核心路径均满足 P50 < 15%、P90 < 30%。辅助项中，卷积 P90 为 16.39%～23.80%，门控 P90 为 16.69%～21.93%，79 个 KDA checkpoint 导出 P90 为 10.13%。

每组比较 batch 翻倍和 query 变成 8 倍的配对。阈值为两组较小中位数的 3% 与较大 MAD 的 3 倍中的较大值。180 对中 2 对实测差异未超过阈值，另外 178 对均预测同向且超过阈值。这个检查只支持所测的两类干预，不能推出任意硬件变化或 kernel 优化的收益。参数数目按一次请求实际用到的不同标量统计，包括共享带宽和单 token 后缀继承的 RM19 参数。硬件规格和逻辑常数单列在模型中。

从 ops_simu 只提取 context 形状，在本机原生算子重新测量，归档时间未进入校准或评分。这批数据用于检查覆盖和诊断，独立 Worker 结果见上表。GDN 双请求各 32768 token 的尾波模型在查看该例后修正，又补测三个长度。

| Prepared 核心 | 形状数 | P50 | P90 | 最大 |
|---|---:|---:|---:|---:|
| KDA 归档形状 | 428 | 3.41% | 8.28% | 12.38% |
| GDN 归档形状 | 368 | 7.95% | 13.16% | 18.86% |
| KDA 变长 | 4 | 3.06% | 6.25% | 6.83% |
| GDN 变长 | 4 | 6.47% | 10.83% | 11.72% |
| GDN 双请求长 CP 补测 | 3 | 9.85% | 9.89% | 9.90% |

### 证据边界

校准输入仅有两个 isolated 文件及 aux 文件，重建参数时会校验来源摘要。独立捕获原生 CUDA Graph，每次只使能一个指定节点，核对七次重放都只有目标 kernel。KDA 用 prepare 和 recurrence，GDN 强制进入 CP 分别测 UT、transfer、fixup、readout。保留了原生算子的融合粒度，没有细分到每条指令。完整 kernel 组合与 Worker 的总时间不进入校准。旧 GDN packed 的短卷积复用已冻结的独立参数。输出门控探针中，KDA 调用原生 sigmoid 门控，GDN 用匹配 8 行布局的 Triton SiLU 门控与 vLLM 数值比对。后者每线程使用 40 个寄存器，Worker 为 48。辅助项独立报告，不作为完整模块的精度结论。

**状态验证** 覆盖两类各 4 种头数、每种 6 组长度。逐 token 的 FP64 参考与原生输出、终态、两段续算做容差比较。KDA 额外核对对齐 checkpoint、导出到真实槽位的卷积历史和递归状态。48 组均通过，分段终态最大绝对差为 0.000977。Worker 的检查针对实际调度、内存布局、checkpoint 位置和槽位，不对 dummy 模型的层输出作 FP64 验证。

**KDA 长历史异常** B=8、past=6144、query=384，原调度预算 52232、缓存 926941184 B 时，在预热前缀阶段同步复现非法访存，栈指向 vLLM 的 `store_cache_checkpoints_kernel`。按对照中观测的 raw QKV 行跨度 49376 推算，原批次末尾的元素偏移可达 2427262271，超过有符号 32 位范围。这是潜在原因。对照同时使用 8192 预算及 4 GiB 缓存，不能据此单独判定根因。采集器加入了启动前上界检查，未修改 vLLM。失败行不赋耗时，成功对照单列，不进入精度分位数。

**同架构条件预测** 复用 B200 的冻结参数，据目标 SM 数重新决定流分派、分段大小和波数。算术部分分别按每 SM 的 BF16 Tensor 和标量吞吐比缩放，显存按整卡带宽比，L2 使用标量吞吐比作代理。启动时间与同一实现的并发策略沿用源端假设。目标架构、库、编译器行为或缓存驻留不同都会引入额外误差。B300 的 SM、BF16 和标量假设与 B200 相同，非带宽受限时得到相同预测。报告中的 B300、DV100P 和 DV105 均未经过目标机实测。

### 复现

在 attention-sim 目录运行 `python -m harness.validation.chunk_score` 离线复算，使用 `--out <新文件路径>` 保存逐例结果。实测复现请在空闲 B200 上使用本机 vLLM 0.32.0、FlashInfer 0.7.0.post1 与 PyArrow。下面在临时副本中运行以保留已有数据。原始失败摘要仅用于记录，复现过程不主动触发非法访存。

```bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1
work=$(mktemp -d)
mkdir -p "$work/data"
cp -r attention_sim harness microbench benchmarks configs "$work/"
cp -r data/profiles "$work/data/"
out=data/raw/b200/resource/rm20
mkdir -p "$work/$out"
cp "$out/diag_kda_failure.json" "$work/$out/"
archive=$(realpath ../ops_simu)
export PYTHONPATH="$work:$(realpath ../gemm-sim):${PYTHONPATH:-}"
cd "$work"
mv data/profiles/b200/chunk_resource.json "$work/source_profile.json"
for family in kda gdn; do
  python -m microbench.chunk_check "$family" "$out/check_$family.json"
  python -m microbench.chunk_stages "$family" "$out/isolated_$family.json"
done
python -m microbench.chunk_aux "$out/aux.json"
python -m harness.calibration.chunk_resource
python -m microbench.chunk_worker kda long "$out/diag_kda_long.json"
for family in kda gdn; do
  python -m microbench.chunk_native "$family" "$out/archive_$family.json" --archive "$archive"
  for phase in prefill chunk; do
    dest="$out/confirm_${family}_$phase.json"
    python -m microbench.chunk_worker "$family" "$phase" "$dest" --confirm
    gzip -n "$dest"
  done
done
python -m harness.validation.chunk_score --out "$work/score.json"
```
