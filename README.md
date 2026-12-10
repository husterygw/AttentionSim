# Attention-Sim

在 CPU 上预测大模型推理中的 attention 耗时。B200 路径覆盖 MHA/GQA/MQA、MLA、DSA、DeepSeek V4、KDA 和 GDN，并提供固定双 rank 的 DCP/PCP 实验。请求可选择 prepared core、KV/状态更新、特定整层等边界。预测只读随包发布的微基准参数。B300 有配对归档验证，DV100P 和 DV105 使用目标资源规格做固定调度情景预测。[发布范围、误差与待验收项](docs/design_acceptance.md)

## 两个预测示例

在工程根目录安装并运行。第一个请求使用固定 kernel，第二个请求使用 vLLM 后端、BF16 输入和 FP8 KV cache。

```bash
python -m pip install .
attention-sim predict --problem configs/cases/gqa_decode.json
attention-sim predict --backend vllm --problem configs/cases/fp8_kv_decode.json
```

两个例子均为一个请求、32 个 query head、8 个 KV head、head dimension 128、4095 个历史 token 和 1 个新 token。固定 CUTLASS decode 的预测为 **77.07 µs**。vLLM 的 FP8 KV decode 预测 core 为 **12.14 µs**，加上本步 KV 写入为 **14.94 µs**。在 vLLM 路径，`core_us` 包含从准备好的 Q/K/V 开始的 attention 计算和适用的 Q 量化，`update_us` 为本步 KV 写入，`combined_us` 为两者之和。固定 kernel 的 core 时间在 `latency_us` 字段。

## 一次预测如何执行

1. 根据每个请求的历史长度、query 长度和滑窗确定可见 KV，校验页表与共享前缀，区分唯一 KV 字节数和 CTA 请求字节数。
2. 固定路径把请求拆成 Q/KV tile，生成 CTA 和工作区。事件求解器按搬运、QK、在线 softmax、PV 的依赖计算各波结束时间。固定路径支持连续布局，以及单独建模的分页 SIMT 路径。[逐步算例](docs/dense.md)
3. vLLM 路径根据 head 分组、KV 长度和 SM 预算决定 grid、split 和归并方式；用独立探针估计流水、数据读取、启动及归并。当前覆盖 D=128、均匀请求、64-token 私有页和热重放。FP8 路径另计 Q 转换和量化写入；BF16 长 KV 在已验证的配置上按首个页到达、稳态传输和排空估计耗时。[vLLM 路径](docs/vllm.md) · [FP8 KV](docs/fp8_kv.md)

MLA 示例使用已吸收投影的 576 维 Q、分页 latent cache 和 512 维输出。新 48 个确认样本整体达到延迟目标，独立归并子集仍有高估。[MLA 建模与实测](docs/mla.md)

DeepSeek-V3.2 的 DSA decode 可用 `family="dsa", boundary="indexer"` 预测分页 FP8 index 打分和 Top-K，也可查看不同 batch 下上下文增长的分段耗时。[DSA 索引选择与实测](docs/dsa_indexer.md)

给定 indexer 已选出的逻辑 ID 和页表，`boundary="sparse_core"` 可预测 B200 BF16 sparse MLA，包括 ID 映射和 vLLM 的融合 attention。随包算例使用本机 FP8 indexer 的真实输出。[稀疏 core 的建模、实测与适用范围](docs/dsa_sparse_core.md)

首次 prefill 沿用 `family="dsa", boundary="indexer"`，输入 prompt 长度即可查看主 attention 分派、是否执行索引和分段耗时。[首次 prefill 索引、B200 验证与真实选区](docs/dsa_prefill_indexer.md)

首次 prefill 的主 attention 使用 `family="dsa", boundary="core"`。稀疏路径只给形状时使用有序访问曲线，提供真实逐行选区时按局部性预测。支持稀疏 MQA、稠密 MHA 和带掩码 MHA 三种原生路径。[core 边界、B200 误差和用例](docs/dsa_prefill_core.md)
同一稀疏 core 可用 `model="resource"` 检查双 CTA 流水线的实际 tile 数、首尾和稳态耗时。最终 32 个冻结新形状的误差 P50/P90 为 9.68%/19.53%，跨 tile 方向为 27/27，全部可区分干预为 69/83。默认耗时预测使用曲线。[建模原理、B200 微基准和验证](docs/dsa_prefill_resource.md)

同一路径可用 `model="portable", target_spec="dv105"` 按 SM100 规格预测 DV100P、DV105 和 B300。43 个独立 B200 shape 的误差 P50/P90 为 9.20%/25.53%，干预方向正确率为 76.35%。DV 结果为预硅估计。[使用方法、芯片对照与访存诊断](docs/dsa_portable.md)

首次 prefill 的完整 attention 层也可使用 `family="dsa", boundary="module"`，给出请求长度即可预测 hidden states 到输出投影的设备耗时，支持 eager 和 FULL CUDA Graph。[整层示例与 B200 验收](docs/dsa_prefill_module.md)

完整 V3.2 attention decode 可用 `family="dsa", boundary="module"` 从 hidden states 计至输出投影，支持只给 shape 或提供真实 Top-K 选区。[完整模块建模、算例与 B200 实测](docs/dsa_module.md)

Kimi K3 的 BF16 单 token 解码可用 `boundary="gated_module"` 从 hidden states 计到整层输出，包含 NoPE、全秩输出 gate、并行或融合投影和 `o_proj`。[建模、安装与 B200 实测](docs/mla_gated.md)

服务仿真可用 `boundary="projected_decode"` 计入本步 KV 更新、Q absorb、Q 准备、core 和 V-up，得到每头 128 维输出的耗时。[B200 两种精度与投影占比](docs/mla_projected_decode.md)

```bash
attention-sim predict --backend vllm --problem configs/cases/mla_decode.json
```

BF16 带历史 prefill 接受每轮不同的新增 token 数。可选择只计 core、计入历史 gather 和 K/V 展开的 forward，或再计入本步 cache 写入。[BF16 建模与实测](docs/mla_chunk.md) · [FP8 cache 与 FP8 计算的同卡对照](docs/mla_chunk_precision.md)

FP8 MLA decode 把已量化 Q 的 core、Q 准备加 core、当步 KV 写入加 Q 准备加 core 作为三个可选边界。示例输出可以直接读取同一形状三个边界的预测耗时。[FP8 MLA 模型与配对实测](docs/mla_fp8.md)

```bash
attention-sim predict --backend vllm --problem configs/cases/mla_fp8_decode.json
```

首次 prefill 使用已准备好的 192 维 Q/K 和 128 维 V。输入示例为 1 个请求、8 个头、1024 个 prompt token，预测 core 为 21.49 µs。[建模与分组实测](docs/mla_prefill.md)

```bash
attention-sim predict --backend vllm --problem configs/cases/mla_prefill.json
```

首次 prefill 也支持 E4M3 cache 和 E4M3 计算，可分别查看已准备输入的 core、类型转换加 core、包含本步 cache 写入的 total。输入示例可直接切换两种精度。[FP8 prefill 的路径、参数和配对实测](docs/mla_prefill_precision.md) · [输入示例](configs/cases/mla_fp8_prefill.json)

DeepSeek V4.0 支持 SWA、HCA、CSA 的 prepared core，以及 HCA/CSA 的压缩器和单卡 FP8 block 整层。V4.1 的 MXFP8 窗口与 NVFP4 压缩 cache 独立建模。KDA/GDN 支持递归、chunk、投机 checkpoint 和带投影的指定单卡路径。双 rank B200 可选择 DCP decode 或 PCP prefill 的固定 MHA 调度。[各路径与验收边界](docs/design_acceptance.md) · [V4.0 decode 原理](docs/v4_decode.md)

## 目录

```text
attention_sim/
  problem.py, runtime.py, cli.py       请求、vLLM Python API、命令行
  semantics/  state/  geometry/       可见区间、页快照、共享页计数
  ir/  schedules/                    tile 与 launch 几何
  paths/sm100/                       B200 dense、FP8 KV、固定 kernel 与 worker 后端
  paths/{sm80,sm90}/                 Ampere 与 Hopper 后端预留
  microarch/  solvers/  diagnostics/  服务曲线、流水与归并、事件求解、诊断
  hardware/                          按 SKU 加载参数与跨设备规格映射
microbench/cuda/{sm80,sm90,sm100}/     按架构组织 CUDA 探针，当前构建 SM100
benchmarks/                           数学参考、固定 schedule、FlashInfer 实测入口
harness/                              采集、校准、验证与报告复算
configs/{hardware,suites,cases,migration}/
data/raw/<sku>/                       独立探针、实测留出集与证据
data/profiles/<sku>/                  随包发布的冻结参数
reports/<sku>/<family>/               设备验收与预测锁
reports/migration/                    B200→B300 配对对照与 DV 迁移情景
tests/                                单元、求解器、硬件参数与回归测试
```

A800 和 H200 已预留代码、CUDA 探针、实测、冻结 profile 和报告位置。未来同架构的设备共享 `paths/<arch>/`，原始样本与冻结参数各用自己的 SKU 目录。当前已发布的实测 profile 为 B200。[硬件目录说明](configs/hardware/README.md) · [复现入口](docs/reproduce.md)

## 验证与复现

新增路径的 B200 实测按算子、阶段和计时边界分别判定。跨芯片结果同时列出同 shape 的 B300 归档误差与 DV 情景假设。[分项验收与复现](docs/design_acceptance.md) · [机器可读成绩](reports/design_acceptance.json)

| 验证集 | 计时边界 | 样本数 | 绝对百分比误差 P50 / P90 |
|---|---|---:|---:|
| B200 固定 CUTLASS，BF16 | core | 34 | 6.85% / 23.62% |
| B200 vLLM，BF16 通用留出集 | core | 128 | 7.66% / 18.13% |
| B200 vLLM，BF16 长 KV 专项留出集 | core | 48 | 11.66% / 22.46% |
| B200 MLA decode，BF16 / FP8 | 含 Q absorb、V-up 与 KV 更新 | 各 48 | BF16 6.81% / 13.45%，FP8 6.66% / 12.66% |
| B200 vLLM，BF16 MLA 独立确认集 | prepared absorbed decode core | 48 | 5.32% / 16.89% |
| B200 vLLM，FP8 MLA 配对验证 | 已量化 Q 的 decode core | 48 | 6.11% / 22.80% |
| B200 vLLM，FP8 MLA 配对验证 | 本步 KV 写入 + Q 准备 + core | 48 | 5.79% / 15.63% |
| B200 vLLM，BF16 MLA 首次 prefill，非 split 独立确认集 | prepared expanded core | 48 | 7.19% / 19.96% |
| B200 vLLM，E4M3 MLA 首次 prefill | prepared ragged core | 48 | 5.24% / 11.17% |
| B200 vLLM，E4M3 MLA 首次 prefill | 本步 KV 写入 + Q/K/V 转换 + core | 48 | 4.81% / 13.01% |
| B200 MLA 带历史 prefill，BF16 计算 + E4M3 cache | vLLM forward_mha | 48 | 8.98% / 16.39% |
| B200 MLA 带历史 prefill，E4M3 计算 + E4M3 cache | vLLM forward_mha | 48 | 8.67% / 15.68% |
| B200 DeepSeek-V3.2 DSA，FP8 index Q/K | prepared indexer 打分 + Top-K | 49 | 6.35% / 11.45% |
| B200 V3.2 DSA 首次 prefill，FP8 index Q/K | indexer，含分页 gather、打分与 Top-K | 200 执行，16 跳过 | 1.56% / 5.64% |
| B200 V3.2 DSA 首次 prefill，BF16 主 cache | 已准备输入的主 attention core，只给形状 | 67 | 3.07% / 10.45% |
| B200 V3.2 DSA 首次 prefill，BF16 主 cache | 完整 attention 层，只给形状，eager / FULL（实测回放） | 67 / 67 | 3.97% / 7.60%，3.83% / 7.46% |
| B200 DeepSeek-V3.2 DSA，BF16 sparse MLA | 逻辑 ID 到 absorbed core 输出，B=1–32 / B=48–128 两组 | 73 / 35 | 1.85% / 5.56%，0.72% / 10.20% |
| B200 DeepSeek-V3.2 DSA，BF16 投影和主 cache，FP8 index cache | 完整 attention decode，只给 shape | 44 | 5.02% / 9.06% |
| B200 DeepSeek V4.0 Flash SWA / HCA | 64 头单 token decode，已准备 Q、KV 与索引的热 core | 各 67 | SWA 4.67% / 6.71%，HCA 3.66% / 7.46% |
| B200 本机 vLLM 0.32.0，DeepSeek-V3 MLA 首次 prefill | 完整模块，TP1，CUDA Graph | 216 | 4.19% / 17.81% |
| B200 本机 vLLM 0.32.0，DeepSeek-V3 MLA 单 token generation | 完整模块，TP1，CUDA Graph | 144 | 8.36% / 23.30% |
| B200 Kimi K3 Gated MLA，BF16 | 原生 attention 完整模块，单 rank | 36 | 14.52% / 27.39% |
| B200 BF16 MLA 带历史 prefill | vLLM forward_mha | 48 | 9.15% / 17.11% |
| B200 BF16 MLA 首次 prefill，归档外 split-KV 专项 | prepared expanded core | 12 | 3.27% / 4.08% |
| B200→B300，归档 BF16 与 FP8 KV | 当步 KV 写入 + forward，FP8 Q 已准备 | 48,978 | 10.08% / 25.78% |

DeepSeek-V3 MLA 的真实 vLLM worker 路径通过 `execution="vllm_worker"` 选择。B200 上首次 prefill 和单 token decode 的 GPU 活动耗时误差分别为 **5.15% / 14.60%** 和 **7.07% / 12.53%**，15 个精度分组均达标。独立层另有 14/15 个分组达标。[worker 建模与验收](docs/mla_worker_module.md) · [独立层与跨芯片验收](docs/mla_acceptance.md) · [固定 kernel 验证](reports/b200/fixed/README.md) · [vLLM 各精度分项](reports/b200/vllm/README.md) · [B300 迁移验证](reports/migration/b200_to_b300/dense/README.md)

同一入口也支持本机 vLLM worker 已验收的 dense、GDN 和 KDA core。B200 上 22 组共 528 个形状，20 组通过误差及方向门槛。DSA、Kimi K3 Gated MLA、DeepSeek V4 和两卡 CP 的 worker 路径记录在同一份审计中。[完整评估](docs/worker_attention.md) · [分组分数](reports/b200/worker_attention/score.json)

续轮有 17 个边界通过独立留出验收。包括 MQA FP8 decode、DeepSeek-V3 MLA 历史模块、Kimi K3 Gated MLA 模块，以及 DSA、V4.0 和 V4.1 的部分核心路径。[续轮审计](docs/worker_attention.md#续轮数值验收) · [续轮分组分数](reports/b200/worker_attention/followup_score.json)

```bash
python -m harness.ops_shapes list --hardware B200 --phase generation --limit 1
python -m harness.reproduce profiles outputs/rebuild
python -m harness.reproduce scores outputs/scores
```

第一条命令从随包发布的 ops_simu shape 目录中查询。后两条从源码工程读取原始材料，向新的输出目录写入重建结果。重新采集才需要 GPU。[复现与采集说明](docs/reproduce.md)
