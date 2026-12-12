# B200 Attention 仿真的发布边界、参数与迁移证据

本页记录兼容路径的验收口径。使用 `Options(model="resource")` 时，请查看[资源模型实测与限制](resource_closure.md)。

DeepSeek-V3 MLA 的单独验收覆盖完整模块、128 头 decode、带历史 prefill 和 Kimi K3。完整模块以本机 vLLM 0.32.0 为 B200 主验收，vLLM 0.24 数据用于历史及跨卡对照。逐精度误差见 [MLA 验收报告](mla_acceptance.md)。

本文对应设计文档第 5.3、5.4 节。接口面向推理仿真中的单个 attention 调用，输入包括请求、执行阶段、后端和状态布局。主要计时单位为 GPU µs。已有 dense、MLA、DSA 的验证集与结果列在工程首页。本页详细列出后续的 V4、KDA、GDN、双卡工作以及 DSA 物理地址复用实验。[原设计](../../Attention_Sim_Design.md) · [已有算子验收](../README.md) · [B200 分项原始评分索引](../reports/design_acceptance.json)

## 怎样读结果

先确定调用边界。prepared core 从准备好的 Q 与缓存或状态开始。压缩器从已经投影的 KV/gate 开始。整层从 hidden states 开始，到输出投影结束。双卡 distributed core 另计本次局部 attention 和通信。时间相加时必须先选定一个边界。一个同时测 core 和 module 的 shape 会产生两条计时记录。

延迟参数取自 B200 原语或可隔离的原生阶段。冻结预测后采集新的 shape，再将每个 shape 的预测与本机 GPU 计时中位数比较。APE 为 `100 × |预测 / 实测 − 1|`。分别对每个 family、阶段、实现和口径计算 P50、P90。最终索引有 **68 个分组、1,527 条边界计时，68 组均满足 P50 < 15%、P90 < 30%**。表中两列分别取该行所含分组的最大 P50、最大 P90。小组有的只有 4 个 shape，P90 对单个 shape 较敏感。下表覆盖的 shape 包括独立构造的比值边界、异长请求、tile 尾部和状态提交场景；并非每行都来自 ops_simu。归档对照另列。

| B200 范围 | 边界计时数 | 最大分组 P50 | 最大分组 P90 |
|---|---:|---:|---:|
| DSA 已准备物理索引，head128，共享 / 私有 KV | 64 | 14.07% | 16.27% |
| V4.0 SWA/HCA/CSA decode、prefill 和带历史 chunk，prepared core | 390 | 10.06% | 17.56% |
| V4.0 HCA/CSA 主压缩器，graph / eager device | 184 | 10.98% | 19.06% |
| V4.0 CSA 原生 indexer，decode / prefill / chunk | 35 | 7.76% | 20.01% |
| V4.0 HCA/CSA 单卡 FP8 block 整层，decode / prefill / chunk | 68 | 3.53% | 7.67% |
| V4.1 MXFP8 窗口、NVFP4 压缩缓存，prepared decode | 100 | 7.39% | 11.06% |
| V4.1 prepared prefill / chunk，SWA / C1 / C2 | 96 | 7.43% | 17.48% |
| V4.1 有现成 logits 的层级候选块发布和掩码，decode / packed | 48 | 4.74% | 9.40% |
| KDA / GDN 准备好输入的 FLA recurrence 和 chunk | 156 | 11.90% | 23.14% |
| KDA fused decode，core 与带 BF16 投影的 module | 48 | 9.99% | 26.04% |
| GDN packed decode，core 与带 BF16 投影的 module | 48 | 5.85% | 19.58% |
| KDA / GDN 原生 prefill 和带历史 chunk，core 与 module | 144 | 5.18% | 10.36% |
| KDA / GDN 逐草稿写独立 FP32 checkpoint | 36 | 6.90% | 20.01% |
| KDA / GDN 固定 Q/K/V、轮换 FP32 状态池 | 30 | 10.07% | 19.21% |
| 双 rank FP32 partial merge、vLLM DCP head scatter | 44 | 8.57% | 19.41% |
| 双 rank 固定调度 MHA，DCP decode / PCP prefill | 36 | 6.21% | 13.06% |

### 从 GPU 工作量到预测

- **DSA 物理地址复用** 在 `physical_sparse_core` 边界，输入真实调度的 query 行数、每行有效槽数与不同物理 KV 行数。相同 K/V 数值可共享地址，也可给每个 query 一份私有副本；算术量相同，L2 工作集不同。用独立 gather/overlap worker 找到 L2 开始发生明显置换的工作集比例，以及不能被计算隐藏的传输比例，共增加 2 项。新留出集 32 对中方向判对 29 对，其中超过噪声阈值的 21 对全部判对。这个时间不含逻辑索引 remap，旧 shape-only 接口继续使用原有证据。[模型与参数](../attention_sim/paths/dsa/reuse.py) · [逐对证据](../reports/b200/dsa/reuse_score.json)
- **V4.0** 每个 query 只访问窗口和已提交的压缩条目。HCA 每 128 个 token 提交一次，CSA 每 4 个 token 提交一次且读取相邻组的状态。decode 将选中行转换为物理槽，根据 FlashMLA 的调度计主 kernel 与可选 split 合并。prefill 按实际请求划分 workspace，计 paged gather、压缩长度转换、索引合并、稀疏 QK/PV 和一次含 sink 的归一化。独立 FP64 参考检查真实页表、提交内容、RoPE 和输出。单卡整层调用 AIConfigurator 构造的 vLLM 0.24.0 V4-Flash wrapper，输入、准备、core 和输出之间的权重竞争单独测量。该组是 TP1、FP8 block 投影、测试权重和 warm graph。整层核验有限值与重复输出，各组件另做数值验证。[压缩器样本](../data/raw/b200/v4/timing_holdout.json) · [CSA indexer 实测与同分数 Top-K 核查](../microbench/v4_indexer.py) · [整体调用](../benchmarks/vllm/v4_module.py) · [权重干预](../microbench/v4_weight_reuse.py)
- **V4.1** B200 的局部窗口每行 528 B，压缩行 288 B。解包、索引和 BF16 sparse MMA 分别计费。SWA-only prefill 的短窗口按可并行 query 的 CTA 波次数计费。Full 发布候选块时原生 kernel 按块内最大值排序并保留最新块，Reindex 消费候选掩码，Reuse 可引用有效的同版本 ID。发布和掩码的计时从已有 logits 开始，完整 Q 投影、打分、最终 token Top-K 与多层执行另有成本。状态回放跟踪 request、share group、主 KV 版本、索引版本和每个消费层的窗口驻留。拒绝草稿后，已被覆盖的历史行按需重放。[原生候选算子对照](../benchmarks/vllm/v41_candidates.py) · [V4.1 prefill 实测](../benchmarks/vllm/v41_prefill.py) · [部分接受示例](../configs/cases/v41_state.json)
- **KDA / GDN** 每个请求、每个 value head 维护一个 `128 × 128` FP32 矩阵。普通 recurrence 读取一个起始状态并按 token 更新；chunk 另外计算三角解与跨 chunk 传播。投机路径将每一步写入独立槽，读哪个旧槽由已接受的前缀决定。原生实验连续执行两轮，逐 checkpoint 与 FP64 对照，并核查空槽。KDA 调用 vLLM 0.32 的 `fused_recurrent_kda_fwd`，外层 `fused_recurrent_kda` 在该包内把 accepted-token 参数固定成 None。完整投影路径使用 gemm-sim 的 B200 BF16 模型；GDN packed decode 支持 16 个 K head 与 16/32/48/64 个 V head。当前整层不含 TP collective。[递归与 checkpoint 数值检查](../benchmarks/vllm/delta_draft.py) · [整层预填充](../benchmarks/vllm/delta_prefill_module.py) · [GEMM 入口](../attention_sim/microarch/projections.py)
- **CP / DCP / PCP** 两块 NV18 B200 上用实测的通信、打包、局部 attention、稳定 LSE 合并估计每个 rank 的完成时间，输出两个 rank 中的较慢值。DCP decode 复制 Q、交错切 KV，再按 head all-to-all；PCP prefill 连续切分 Q/KV，先交换 KV，第二个 rank 合并本地 causal 部分与前一 rank 的历史部分。对照路径是明确构造的原生 ATen FlashAttention、NCCL 和 vLLM DCP 算子。将 rank 数、拓扑或切分方法换掉需要新的通信证据。[双 rank 调用和数值检查](../benchmarks/vllm/cp_attention.py) · [独立结果](../reports/b200/cp/attention_score.json)

### 固定参数的数量与解释

下列数量区分本路径新引入的量与复用量。张量维度、字节数、目标芯片规格、库规定的 tile / page 大小不是校准参数。一次完整模块如果调用 gemm-sim，还要使用对应 GEMM 的冻结参数；下表不会把它们算成新增 attention 系数。日常预测无设备探测、重新训练或端到端时延查表。[发布参数](../data/profiles/b200)

| 路径 | 使用的冻结量及其解释 |
|---|---|
| V4.0 compressor | CSA 3 项、HCA 5 项，分别描述保存、空提交与实际提交，HCA 另外有每 token 检查及状态字节服务；graph/eager 的启动口径与 CSA overlap 再共享 3 项。一次调用按实际分支启用。 |
| V4.0 prepared prefill | gather 2 项、indices 2 项、sparse 4 项；另复用 graph 计时与压缩长度转换 launch。CSA decode 的 ID 映射用首轮和后续轮 2 项。 |
| V4.0 CSA indexer | 从已准备的 QR、投影结果和索引权重开始，计 Q 投影与量化、索引压缩器和实际 Top-K。准备阶段 2 项，decode 的 3 项区分空池、短池和需要搜索的池；prefill 的 4 项包括搜索启动与每行候选工作量。另复用 graph 截距。 |
| V4.0 整层 | core 以外，HCA 用 6 项，CSA 用 7 项，分别衡量输入、准备和输出的固定成本与令牌工作量。另加 **1 项共享缓存置换代价**，由热权重和受干扰权重的配对微基准得到，等于 0.1442 µs/MB。源端区间还使用 1 个残差分位数，点预测不读取它。 |
| V4.1 | prepared decode、C1/C2 prefill 复用已有服务，新增 0 项。SWA-only prefill 用 3 项描述首波、后续波和索引启动。已有 logits 的候选发布与掩码各用 2 项，引用已有候选 ID 新增 0 项。 |
| KDA/GDN 准备好输入的 FLA | 单个 recurrence 用 4 项；chunk 用 KDA 7 项或 GDN 6 项。区分启动、串行深度、并行流与算术工作量。投机路径只修改 checkpoint 数和字节数，新增 0 项。轮换状态池共用 2 项，描述首次 miss 和暴露的传输时间。 |
| 带投影 KDA/GDN | KDA fused decode core 新增 2 项。GDN packed decode core 用 2 项，连卷积共 4 项，gate 另复用 prompt profile。KDA/GDN native prefill 的 conv + core + gate 分别用 7 / 6 项。以上 module 另复用 GEMM。 |
| 双 rank | 通用 partial merge 有 2 个阶段，各有启动和字节成本。DCP 复用 pack/combine，通信曲线只有 3 个采样点，单次插值至多读 2 个。PCP 的局部/远端 attention、KV 交换和归并随 tile 或消息工作量变化。 |

## 迁移到 B300、DV100P 与 DV105

在相同 kernel 合法且调度不变的条件下，模型用目标 SM 数重算并行波数，用每 SM 计算或标量吞吐缩放对应工作段。缓存容量决定是否跨过工作集阈值；片外传输下限为实际读写字节除以目标带宽。通信和整层 GEMM 若缺少目标服务模型，入口只在有依据的边界上给值。V4.0 整层另外输出固定调度资源情景区间，另列由 B200 留出残差扩展的区间。后者使用 68 个源端 shape 的第 63 个绝对相对残差，约 4.97%。目标没有参与校准。[规格与来源摘要](../data/profiles/b200/dsa_portable.json) · [可重算的场景](../reports/migration/transfer_bounds.json)

| 算例，单位 µs | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| KDA 草稿验证，B=32，H=48，q=4，FP32 checkpoints | 70.60 | 70.60 | 275.64 | 819.20 |
| GDN chunk core，B=4，H=16，q=128 | 47.88 | 47.88 | 69.60 | 90.16 |
| V4.1 C2 prepared core，B=8，past=2047，Top-K=512 | 25.75 | 25.75 | 42.46 | 75.18 |
| V4.0 CSA 整层，B=4，past=1023，q=1，物理情景 | 91.88 | 91.29–91.75 | 91.88–387.45 | 91.88–1151.50 |

KDA 第一个算例一份状态为 96 MiB，四份 checkpoint 共 384 MiB；输入读一份、输出写四份，共 480 MiB。在 DV105 的 614.4 GB/s 规格下，仅搬运这些字节就需 819.2 µs。B200/B300 的相同点预测来自此处采用的 SM、L2、BF16 和标量规格及当前工作阶段，两个 DV 的标量吞吐仍是规划假设。整层区间很宽，尤其不适合拿中点给未流片芯片排出确定名次。

### 目标侧有实测的部分

| 对照 | 配对数 | B300 绝对 P50 / P90 | B200→B300 加速比 P50 / P90 |
|---|---:|---:|---:|
| GDN 等头、D=128 的 Triton chunk，ops_simu | 40 | 7.19% / 12.50% | 5.99% / 10.34% |
| KDA fused decode，AIConfigurator | 28 | 15.65% / 29.55% | 1.74% / 9.73% |
| KDA FlashKDA prefill，AIConfigurator | 105 | 17.26% / 29.48% | 4.87% / 8.74% |

GDN 同条件归档中另有 71 个 shape 超出本模型边界。40 对预测的 B200/B300 加速比均为 1；这些样本支持耗时量级的比较，不能验证模型区分小幅加速和减速的能力。KDA 归档的 kernel 名和几何已配对，归档与本地 vLLM 版本不同。B200 归档上 KDA fused / FlashKDA 的 P50/P90 分别为 14.31%/33.80%、18.90%/31.56%。[GDN 匹配记录](../reports/migration/b200_to_b300/delta/b300_archive.json) · [KDA 匹配记录](../reports/migration/b200_to_b300/delta/kda_b300_archive.json)

V4.0 另外读取 ops_simu 配置指向的 vLLM 0.24 原始表，核对 SHA，保留 TP1 同模型、同精度、同 kernel 的 354 对 shape。下表中“基线”直接把 B200 模型点值与 B300 实测作比较；正式 B300 整层预测输出区间。四组原始物理区间共包含 16/354 个实测，叠加源端误差后包含 242/354。目标图调度和时钟等变化仍可能使测量落在区间外。[逐 shape 配对、区间和误差](../reports/migration/b200_to_b300/v4/b300_source_adjusted.json)

| 边界 | 配对数 | B200 模型对 B200 归档 P50/P90 | B200 点值对 B300 归档基线 P50/P90 | 源端误差扩展后包含的 B300 实测 |
|---|---:|---:|---:|---:|
| CSA context | 99 | 5.02% / 17.83% | 6.10% / 16.83% | 43/99 |
| CSA decode | 78 | 7.00% / 10.26% | 3.32% / 5.93% | 57/78 |
| HCA context | 99 | 2.06% / 13.34% | 3.86% / 14.77% | 73/99 |
| HCA decode | 78 | 4.30% / 7.82% | 2.40% / 4.69% | 69/78 |

## 方案逐项验收

| 阶段 | 已执行 | 仍需另行验证的边界 |
|---|---|---|
| P2 多架构、Fast Solver | 34 个固定 dense shape，fast/event 最大绝对差约 1.14e−13 µs。补了按设备识别的 BF16 MMA、softmax、copy 和 gather 采集入口，在 B200 四种原语各测三档。 | A800、H200、RTX PRO 6000 未取得本轮目标机器上的专项微基准与独立 holdout。SM80/90/120 需要各自的合法 kernel、profile 与验收。 |
| P4 稀疏与压缩 | V4.0 三种 core、主压缩器、单独实测的 CSA indexer、HCA/CSA 完整 attention 模块；既有 DSA indexer/core/module 报告继续保留。 | 完整层目前覆盖 TP1、FP8 block 和给定长度范围；V4.0 SWA 的独立 core 有实测。 |
| P5 recurrence | KDA/GDN 核心、投影模块、状态生命周期、缓存干预与原生草稿 checkpoint。 | 各路径适用固定精度/布局；扩到其他 state dtype 或更大 cluster 须重新核对 kernel。 |
| P6 并行与跨层 | 实测双 B200 DCP/PCP、partial merge、head scatter；V4.1 数值检查、物理格式、候选块及时序、带拒绝的跨层窗口状态回放。 | V4.1 整模型多层 token 验证及有界窗口重放的完整 GPU 耗时、跨 rank 稀疏模型和其他拓扑仍缺少独立整链路实测。 |
| P7 迁移与归因 | 已归档目标只用于评分；已测 KDA/GDN 固定输入轮换缓存，在 30 对上方向一致 27 对（90%）。旧 DSA 决定性访存干预为 2/12；新增显式物理工作集路径的独立验证为 29/32，决定性方向 21/21。 | 各 family 的方向准确率分别报告；跨全算子的 85% 目标仍待验收。DV 的资源情景需未来硅后验证。 |
| P7 探针预算 | 预先冻结固定顺序、24 种随机顺序、自适应 6/12 探针和全部探针预测，再测每个 family 18 个新 shape。KDA 自适应 P50/P90 为 10.44%/19.18%，GDN 为 6.50%/13.89%。 | 同预算的随机顺序中位运行分别为 6.44%/18.13%、6.87%/17.32%。目前 GDN 的尾部改善，KDA 的随机对照仍略好。发布参数仍取全量原语。 |
| P8 上层服务 | 新增有界的 CPU `PredictionSession`，结果可由调用方安全修改。9 个跨 family 重复查询整组实测为直接调用 6.31 ms、命中缓存 0.073 ms，均为 11 次的中位数。 | 实测覆盖重复输入；LLMInferSim 接入属于可选项。 |

[快速求解误差](../reports/b200/fixed/fast_solver.json) · [本机多平台采集入口与 B200 样本](../data/raw/b200/platform_primitives.json) · [状态轮换](../reports/b200/delta/cache_score.json) · [自适应盲测](../reports/b200/delta/adaptive_score.json) · [CPU 缓存耗时](../reports/b200/fixed/session_cpu.json)

## 复现

CPU 预测和评分均用冻结参数。以下命令在工程根目录运行。重建和评分应使用新的输出目录。

```bash
python -m pip install -e ../gemm-sim -e .
attention-sim predict --backend vllm --problem configs/cases/v4_hca_module.json
attention-sim predict --backend vllm --problem configs/cases/kda_module.json
attention-sim predict --backend vllm --problem configs/cases/cp_prefill.json
attention-sim state-replay --problem configs/cases/v41_state.json
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores
python -m harness.validation.design_acceptance outputs/acceptance.json
python -m harness.validation.design_scenarios outputs/targets.json
python -m pytest -q
```

新 GPU 测量与旧证据分开保存。例如在 B200 / vLLM 0.32 上复采下列 holdout，脚本会先核对发布锁，再运行真实 kernel。双卡需要在同一节点选择有对应 NVLink 连接的两块空闲卡。跨架构原语在目标机器上直接采集。V4.0 整层需带 AIConfigurator 的 vLLM 0.24 collector 环境，具体调用见上文链接。ops_simu 和 AIConfigurator 只读。

```bash
python -m microbench.platform outputs/platform.json
python -m harness.validation.v41_prompt measure outputs/v41-prompt.json
python -m harness.validation.v41_swa measure outputs/v41-swa.json
python -m harness.validation.delta_draft measure outputs/draft.json
python -m microbench.delta_cache measure outputs/cache.json
torchrun --standalone --nproc-per-node=2 -m microbench.cp_attention measure outputs/cp.json
python -m harness.validation.v4_weights measure outputs/v4-full-module.json
python -m harness.validation.v4_archive .. outputs/v4-b300.json
python -m harness.validation.kda_archive ../aiconfigurator/aic-core/src/aiconfigurator_core/systems/data outputs/kda-b300.json
python -m harness.validation.delta_transfer ../ops_simu/data/gdn/calibration outputs/gdn-b300.json
```
