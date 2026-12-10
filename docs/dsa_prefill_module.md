# B200 上的 DeepSeek-V3.2 首次 prefill 整层预测

入口为 `family="dsa", boundary="module"`。对 B 个长度均为 N、已有历史为零的 prompt，从 BF16 hidden states 进入原生 `DeepseekV32Attention.forward` 计到输出投影生成形状为 `[B×N,7168]` 的张量。支持单卡、BF16 主 cache、FP8 index cache、私有 64-token 页、128 个主头、Top-K 容量 2048，B≤128、N≥2、B×N≤8192。只给形状时，稀疏 MQA 的 core 使用有序访问曲线。请求同时提供逐行 ID 和物理页表时，core 根据实际局部性预测。默认 `graph_mode="eager"`，可切换为 `"full"`。模拟耗时对应预热后的 GPU 工作；推理调度、CPU 请求处理和 CUDA Graph 首次捕获各有自己的耗时。

```bash
attention-sim predict --backend vllm --problem configs/cases/dsa_prefill_module.json
```

## 从输入到输出

所有路径都执行输入投影、index K 和 head 权重投影、融合 Norm/RoPE 及两份 cache 写入、主 Q 和 index Q 投影、融合 Q 处理与输出投影。普通 GEMM 使用 gemm-sim 的冻结 BF16 模型，行数为本步总 token 数 B×N。进入主 attention 前后，vLLM 按每个请求的长度选择不同的执行顺序。

| 每请求长度 | 主路径 | 主 attention 前后计入的额外工作 | 候选打分和 Top-K |
|---|---|---|---|
| 2–1024、2049–4095、4097 及以上 | 稀疏 MQA | Q 吸收、拼接、逻辑索引映射、融合 sparse FlashMLA、V 上投影 | 两种模式均执行 |
| 1025–2048 | 稠密 MHA | 拼接展开的 Q、KV 展开投影、K 拼接、因果 FA4、输出拷贝 | eager 跳过，FULL 执行 |
| 4096 | 带掩码 MHA | 展开和拼接 Q/K/V 所需的投影与搬运、散射构建掩码、FA4、输出拷贝 | 两种模式均执行 |

两条 MHA 路径在 FULL 模式下还会预先准备 absorbed Q。稠密 eager 中，扫描和选择阶段计为零，index 投影以及实际融合写入仍计时。已有 indexer 和 core 分别提供这两个边界的连续执行时间，core 已包含的映射或掩码只计一次。[Indexer](dsa_prefill_indexer.md) · [Core](dsa_prefill_core.md)

## 参数与计时

在 35 个不同的独立 (B,N) 上，从真实 forward 留下预处理和后处理各原语的输入、输出缓冲和 stride，单独采集其 CUDA 事件耗时。按总 token 数为每种原语建立服务曲线。用未对齐的操作数探测 Q 吸收和 V 上投影的 strided BMM；普通线性层复用已有 GEMM 模型。短 prompt 的 ID 映射可能走辅助流，按 concat 和 remap 时间线交叠比例的中位数扣除重叠。两者使用同一条流时按串行计费。总计为 `sum(service_us.values()) - sum(parallel_us.values())`。[独立采样](../data/raw/b200/dsa/prefill_module_primitives.json) · [冻结参数](../data/profiles/b200/dsa_prefill_module.json)

使用 [core 的 67 个验证形状](../reports/b200/dsa/prefill_core_frozen.json)，其中 58 个来自 ops_simu 的 B200 context 目录，另有阈值相邻整数和非二次幂 batch。每个形状分别冻结 eager 和 FULL 的预测。使用合成 BF16 权重和输入，在本机 vLLM 中运行真实整层，采集七次单次 forward 的 CUDA Event 时间并取中位数。eager 在起始事件前排入设备延迟以减少 Python 提交间隙，FULL 重放一份预热的完整 CUDA Graph。逐例另外采集 kernel 时间线。数值核对时先向抽查的两个 cache 写入 NaN，再执行模块；校验主 KV、反量化的 index K，以及首尾请求抽样行的 7168 个输出通道。[冻结预测](../reports/b200/dsa/prefill_module_frozen.json)

同一张 B200 上另用 vLLM 0.24 原采集器复测了四个长度，报告给出普通 eager 的 CPU 提交、设备活动时间和历史归档残差。[归档与本机复测](../reports/b200/dsa/b200_version_replay/README.md)

## 既有 B200 整层实测的离线回放

本次复用采集时冻结的投影、indexer 及其他准备阶段耗时，重新计算默认 core 和 concat/remap 重叠；两种模式各自达到整层 P50≤20%、P90≤35% 的初始目标。134 次实测的主 attention 和 indexer 分派均与冻结预测一致。抽查共 364 个输出行，独立参考计算与 BF16 层输出的最大绝对差为 0.01759 以内。[B200 整层计时、数值检查和时间线](../data/raw/b200/dsa/prefill_module_holdout.json) · [逐例评分](../reports/b200/dsa/prefill_module_score.json)

| 路径 | 每种模式形状数 | eager P50 / P90 | FULL P50 / P90 |
|---|---:|---:|---:|
| 全部 | 67 | 3.97% / 7.60% | 3.83% / 7.46% |
| 稀疏 MQA | 56 | 4.19% / 8.01% | 4.04% / 7.50% |
| 稠密 MHA | 9 | 3.37% / 4.82% | 2.58% / 3.38% |

下表给出两个合法的 masked MHA 形状，并以稠密、稀疏路径各一个实测作参照。每格单位为 µs，次序是预测 / 本机实测。

| (B,N) | 路径 | eager | FULL |
|---|---|---:|---:|
| (1,1536) | 稠密 | 783.66 / 822.24 | 854.27 / 881.66 |
| (1,3072) | 稀疏 | 2261.23 / 2204.67 | 2251.34 / 2194.43 |
| (1,4096) | 带掩码 | 2708.56 / 2846.69 | 2808.81 / 2946.05 |
| (2,4096) | 带掩码 | 5358.40 / 5528.58 | 5555.59 / 5737.47 |

两种模式各自的最大误差均出现在 (8,16)。eager 预测 153.86 µs，实测 172.03 µs，低估 10.56%；FULL 预测 147.75 µs，实测 161.79 µs，低估 8.68%。该例的 FULL 时间线中，输出投影使用 split-K GEMM 和单独的归约 kernel，分别占用 53.57 和 8.51 µs，模型对输出投影的估计为 45.93 µs。这是值得跟踪的分项误差。时间线和整层 CUDA Event 来自不同次回放，两组时长分别解读。

## 复现

发布的参数和评分可在 CPU 上通过 `python -m harness.reproduce profiles <空目录>` 及 `python -m harness.reproduce scores <另一空目录>` 重建。单独回放现有整层实测可运行 `python -m harness.validation.dsa_prefill_module replay outputs/module_replay.json`。重新生成整层预测需要可导入同一版本的 gemm-sim。重新在 GPU 采集时，在单独的工作副本为以下五个输出 JSON 使用空闲路径（先移出副本中的同名发布文件）。

```bash
python -m microbench.dsa_prefill_module data/raw/b200/dsa/prefill_module_primitives.json
python -m harness.validation.dsa_prefill_module profile data/profiles/b200/dsa_prefill_module.json
python -m harness.validation.dsa_prefill_module freeze reports/b200/dsa/prefill_module_frozen.json
python -m harness.collect.dsa_prefill_module reports/b200/dsa/prefill_module_frozen.json data/raw/b200/dsa/prefill_module_holdout.json outputs/prefill-module-checkpoints
python -m harness.validation.dsa_prefill_module score reports/b200/dsa/prefill_module_score.json
```
