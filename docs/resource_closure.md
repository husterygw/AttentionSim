# Attention 资源模型的补测与适用范围

本轮覆盖 M0–M8。M9 的通信、端点竞争和跨算子联合调度暂缓。代码入口为 [predict](../attention_sim/api.py)，默认使用资源模型。入口选择见[调用说明](../README.md#如何选择入口)。

[建模原理](architecture.md) · [当前参数](resource_parameters.md) · [新评分](../reports/b200/resource/closure.json) · [预测与原始对照](../data/raw/b200/resource/closure/) · [冻结基线审计](resource_audit.md) · [重放工具](../harness/validation/closure.py)

## B200 的预测精度

各组按 shape 计算绝对百分比误差，实测取重复采样的中位数。固定 CUTLASS 核、真实 worker、独立控制实验各自评价。同一 shape 的不同边界有包含关系，不能相加或合成一个总分。验收要求耗时 P50 < 15%、P90 < 30%，微基准 P50 ≤ 10%、P90 ≤ 20%，可区分干预的方向正确率 ≥ 85%。

| 边界 | 样本数 | P50 | P90 |
|---|---:|---:|---:|
| 固定 BF16 Prefill，原留出集重放 | 24 | 8.49% | 13.90% |
| 固定 BF16 Decode，原留出集重放 | 24 | 7.69% | 13.35% |
| 固定 BF16 Prefill，新热图 | 24 | 8.83% | 13.35% |
| 固定 BF16 Decode，新热图 | 24 | 7.97% | 12.44% |
| 分页 GQA FP8 core，新 worker | 24 | 5.01% | 18.24% |
| 展开式 MLA FP8 Prefill core | 24 | 6.32% | 17.40% |
| 展开式 MLA FP8 Prefill forward_mha | 24 | 4.33% | 11.82% |
| 展开式 MLA FP8 Chunk core | 24 | 4.64% | 12.94% |
| 展开式 MLA FP8 Chunk forward_mha | 24 | 3.93% | 7.26% |
| DSA 原始页表与物理索引，含 mapping | 32 | 10.65% | 20.05% |
| DSA 新的行重排实验，仅 attention | 48 | 11.83% | 14.89% |
| DeepSeek V4.1 整层角色与 batch 补测 | 154 | 1.99% | 3.70% |

旧组只用于回归。新测前保存了预测，评分按 shape、缓存状态或 worker case ID 关联。worker 使用本机 vLLM 0.32.0。分页 Decode 每个样本核对一次图回放。展开式 MLA 由默认 FULL_AND_PIECEWISE 配置选择，Prefill 和 Chunk 观测到的 graph_launches 均为 0。这里没有强制启用 eager，也没有把这些样本标记为 FULL 图。

## 原理与参数变化

- 固定 Dense 的 Prefill 尾波需要 k 个 SM 时，按前一波第 k 个完成的 CTA 开始计时。每个 CTA 的结束时刻由最后一次 PV 完成和末尾统计耗时估计。该近似没有把两波的共享带宽重新联合求解。持续搬运按已有并发曲线的发射速率和整卡上限取小值。新测 L2、HBM 各 18 点，P90 分别为 8.33%、11.70%。
- Dense 长 Decode 增加 [一个耗时标量](../data/profiles/b200/dense_steady.json)。每个 CTA 从 64 步增加到 384 步，以 stats 的增量减去 common 的增量，再除以 320。1 和 8 CTA 取中位数得 0.11004 µs/步。4 CTA 的独立误差为 9.71%，仅一个点。只在每个 KV 头对应 32 个 Q 头、至多 8 个 CTA 的已测域，且超过 32 步后使用。其他几何保留原公式。
- 分页 FP8 复用底层带宽，资源入口不再依赖专属倍率。冻结档案保留旧值供重放。旧倍率在同批样本为 9.14% / 23.21%。切换 BF16 到 FP8 的方向为 24/24，改变形状为 30/32。
- 展开式 MLA FP8 每行从 P32 缓存读 576 B，再写 1152 B 的 BF16 展开数据。投影和 FA4 复用 BF16 服务。core 不含历史 gather 和投影，forward_mha 包含这些阶段。新路径不支持独立 FP8 写入预测。多段历史和自定义 workspace 超出这次独立样本覆盖。
- DSA 对 128 个选中位置按 32 个一组，计算组内有跳址的比例，作用于已有 K 就绪和 L2 布局项。旧的组间重排方向从 0/2 改为 2/2。新实验覆盖 74、147–149、152、221–223 行，16 对组间重排均未超过噪声，逐行随机重排的 4 对显著变化全部判对。新样本尚不能独立证明组间方向。
- IR 用版本号、写入范围、显式提交或回滚约束消费者。校验器拒绝未提交读取、重复决策、越界和缺失的依赖。物理 region 缓存合并未完成填充，统计脏淘汰字节。稀疏行依赖仍由事件回调唤醒。静态和动态求解共用按活跃请求均分并受发射上限约束的速率公式。尚未将所有家族的状态存储迁到同一实现。

## 干预和分项的失败证据

| 场景 | 结论 |
|---|---|
| 固定 Dense 单次冷热 | 原协议 Decode 为 0/6。将单次计时事件移进 CUDA Graph 后 Prefill 为 10/10，Decode 为 0/2。后者仍无法解释。图内测量的冷 Prefill、热和冷 Decode 分别为 20.77%/27.27%、21.69%/30.70%、21.05%/28.89%。常规热图使用多个节点摊薄提交成本 |
| 计算及搬运探针 | [混合 warp 探针](../microbench/cuda/sm100/warp_mix.cu)对 512 与 2048 步做差，隔离 MMA、exp2、读写复制，再用三者独立时间最大值预测混合时间。四种组合各 5 点，最高 P90 为 5.63%。该探针使用 mma.sync 与普通 load/store，不能证明 tcgen05 与 TMA 的联合速率。实际 KV 等待 P50 为 11.97%，超过微基准目标 |
| 吸收式 MLA FP8 | 同一套冷热对照复测 9/12，换成 BF16 merge 仍为 9/12，继续禁用该候选 |
| DSA Prefill indexer | 既有 worker 留出集整体 13.16%/29.08%。gather 与 Top-K 的 P90 分别为 46.68%、52.70%，单阶段归因受限 |
| DeepSeek V4.0 HCA | FULL 图在 past=127、255、65663 没有正确更新 C128，直接执行对照正常，整层仍拒绝预测。准备好状态的 core 是独立边界 |
| DeepSeek V4.1 | batch 的 60 对对照中有 15 对显著，判对 4 对。C2 奇偶 22 对均未超过噪声，无法判断发布收益 |
| KDA/GDN | 回放 856 条整层记录，Decode 小投影 fb 和 ba 的 P90 分别为 55.42%、42.45%。可拆分的 gate 绝对误差中位数为 0.59–0.91 µs，五个分组均未满足微基准双门槛。KDA Decode 的 gate 已融合进 core，不重复计费 |

## 同架构推演

```python
from attention_sim.problem import from_shape
from attention_sim import Options, predict

spec = from_shape([5, 32, 8, 1, 6446])
for target in ("b200", "b300", "dv100p", "dv105"):
    result = predict(dict(spec, target_spec=target), options=Options(model="resource"))
    print(target, result["status"], result.get("latency_us"), result.get("policies_us"))
```

[迁移实现](../attention_sim/hardware/migration/resource.py)读取同一份目标规格，按目标 SM 数重算活跃度、波次或 split。单 CTA 计算耗时按源和目标每 SM 的吞吐比缩放，整卡工作按总吞吐比缩放，标量吞吐用于在线统计等阶段。L2 采用目标活跃 CTA 数对应的 B200 曲线。启动时间沿用源值。没有目标芯片的首包延迟实测。

两种显存假设分别将整条带宽曲线按标称带宽比缩放，或保留源曲线并以目标持续带宽封顶。以 B=4、KV=4097 的分页 BF16 GQA 为例，单位为 µs。

| 模型假设 | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| 保持带宽利用率 | 19.44 | 19.41 | 80.78 | 225.25 |
| 只限制持续带宽上限 | 19.44 | 19.44 | 51.78 | 139.06 |

新增路径返回 `scenario`。两种结果之间的差异反映模型对假设的敏感性，不构成统计置信区间。缺失的 ISA、SMEM、TMEM 和 cluster 规格列入 `assumed_limits`，仅对配方已知的约束进行检查。目标 kernel 调度和低精度相对吞吐仍待硬件验证。新增推演限固定 Dense、分页 core、已发布的 MLA core、DSA core 和 indexer、V4/V4.1 core。未验证的写入与整层边界返回 `unsupported`。KDA/GDN 保留现有迁移入口及状态约定。

## 复现

```bash
export PYTHONPATH="$PWD:$PWD/../gemm-sim${PYTHONPATH:+:$PYTHONPATH}"
python -m harness.validation.closure --check
python -m harness.validation.resource_audit --check
python -m harness.validation.closure --benchmark
python -m pytest -q
```

统一审计同时核对冻结基线和补测结果。若保有原 32 组索引矩阵，可给第一条检查命令追加 `--dsa-fixtures <目录>` 完整重算。普通检查只需归档摘要、实测和预存的原矩阵重放值。测试通过表示证据可重放，失败的验收项仍在报告中。

`approx_fast` 仅在固定长 Decode 内部包一致、步数超过 128、无需 trace 时，用 48 和 80 步的执行差外推，保留尾包和完整流量统计。其余固定配方回退到精确求解。102 个新配置相对 reference 最大耗时偏差为 0.00247%。本机单次 CPU 用时取 7 次中位数，B=1、Hq/Hkv=32/1、KV=25087 从 57.45 ms 降至 18.02 ms。主机性能随环境变化，未作为冻结指标。
