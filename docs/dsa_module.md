# B200 上的 DeepSeek-V3.2 完整 attention decode

`family="dsa", boundary="module"` 从 BF16 hidden states 开始，计算一层 attention，直到输出投影产生 7168 维 hidden states。输入投影、写入本步的 index cache 和主 cache、扫描候选、选择 Top-K 以及 sparse MLA 都进入计时。模型层外的 RMSNorm、残差、MoE 和调度器各有自己的边界。B=1、已有 16383 个历史 token 时，只给 shape 预测 **127.70 µs**，本机实测 **130.42 µs**。[算例](../configs/cases/dsa_module.json)

从源码目录安装匹配的 `gemm-sim` 和本工程后，可以在 CPU 上预测。

```bash
python -m pip install ../gemm-sim '.[dsa-module]'
attention-sim predict --backend vllm --problem configs/cases/dsa_module.json
```

## 执行与建模

```mermaid
flowchart TD
  X[BF16 hidden states] --> A[主输入投影和 index K、head 权重投影]
  A --> N[融合 Norm、RoPE、清空 Top-K 槽、写两份 cache]
  N --> Q[主 Q 上投影、Q absorb、index Q 上投影]
  Q --> F[融合 Q 旋转与 index Q 的 FP8 量化]
  F --> I[扫描所有候选并选择 Top-K]
  I --> C[主流拼接 absorbed Q]
  I --> R[辅助流将逻辑 ID 映射为物理行]
  C --> M[FlashMLA 从选中行计算注意力]
  R --> M
  M --> V[V-up 及输出投影]
```

本机 vLLM 0.32.0 的 NVIDIA V3.2 decoder 实例化 `DeepseekV32Attention`。本实验使用这个类的原生 forward、128 个 query 头、64 个 index 头、YaRN、BF16 主 cache 和 E4M3 index cache。索引容量为 2048，候选长度包含本步 token。打分与选择消耗真实 FP8 index 数据，本次 forward 生成的 ID 直接交给 sparse core。[原生模块与数值核验](../benchmarks/vllm/dsa_module.py)

- **投影。** 四个普通 BF16 线性投影复用 gemm-sim 的 B200 库模型。输入 A 投影走 vLLM 的专用分派，按原生执行单测。完整层的权重工作集超过 L2，模型给权重读取施加按 B200 实测 HBM 服务率计算的时间下界。
- **融合与搬运。** 对专用输入投影、融合 Norm/RoPE 与 cache 写入、Q absorb、融合 Q、Q 拼接和 V-up，在九个 batch 上取真实操作数和 stride 单测。六条曲线共 54 个时间锚点，随包冻结。还复用先前的 indexer 和 sparse core 参数。硬件时间线上，Top-K 完成后主流拼接 Q，辅助流映射 ID，融合 attention 等待两者完成。求总时取两者服务时间的较大值；返回的 `parallel_us` 给出已扣除的重叠估计。实际启动错位可能使这两项只部分重叠。[固定参数](../data/profiles/b200/dsa_module.json) · [原语采样](../data/raw/b200/dsa/module_primitives.json) · [CPU 组合公式](../attention_sim/paths/dsa/module.py)
- **选区。** 默认从各请求可见 token 中均匀无放回抽取 `min(N,2048)` 个 ID，并随机排列私有物理页。固定种子 34137，可用 `selection_seed` 改变。当每个请求都提供 `selected_ids` 和 `page_table` 时，模型按给定的物理访问顺序预测。两种模式均计入 indexer。单独分析已准备好的 indexer 或 sparse core 可使用已有的两个分段接口。[Indexer](dsa_indexer.md) · [Sparse core](dsa_sparse_core.md)

## B200 完整 forward 验证

首轮时间线揭示了跨流重叠。修正阶段间依赖后保持全部校准参数固定，重新冻结 44 个与首轮 40 个形状互不重叠的预测。36 个形状的 batch 和可见长度来自 ops_simu B200 generation，另 8 个覆盖批量插值、刚好保留全部候选和大 batch。每个形状在本地 GPU 上测 21 次 CUDA Graph 设备时间，取中位数。所有计时完成后单独重放并记录有名称、流号和持续时间的 kernel 时间线。[冻结预测](../reports/b200/dsa/module_frozen.json) · [原始计时、选区与时间线](../data/raw/b200/dsa/module_holdout.json)

| 样本组 | 数量 | 只给 shape，P50 / P90 误差 | 同次 forward 的真实选区，P50 / P90 |
|---|---:|---:|---:|
| 全部独立案例 | 44 | 5.02% / 9.06% | 5.13% / 9.01% |
| ops_simu 形状 | 36 | 4.84% / 9.00% | 4.69% / 8.99% |
| 可见长度 ≤2048 | 21 | 3.91% / 7.41% | 3.91% / 7.58% |
| 可见长度 >2048 | 23 | 5.98% / 9.91% | 6.20% / 9.75% |
| B>32 | 6 | 6.92% / 11.20% | 6.91% / 11.61% |

只给 shape 达到完整模块 P50 ≤20%、P90 ≤35% 的初始目标。44 例均低估，最差出现在 B=80、N=4096，预测 174.88 µs，实测 206.30 µs，低估 15.23%。该例 sparse core 预测 61.99 µs，整层时间线中为 81.18 µs。换成真实 ID 后，整层预测为 174.46 µs。整组中改变选区输入方式导致的整层预测差最大 0.95 µs。[逐例评分](../reports/b200/dsa/module_score.json)

| B、可见长度 | 整层预测 / 实测 µs | 时间线上候选打分 / Top-K µs | Sparse core µs | 输出投影 µs |
|---|---:|---:|---:|---:|
| 1、64 | 101.26 / 103.98 | 4.77 / 1.25 | 10.34 | 44.74 |
| 32、65536 | 190.02 / 202.09 | 48.54 / 15.78 | 42.21 | 44.83 |
| 128、24576 | 274.10 / 288.62 | 72.16 / 14.82 | 89.31 | 50.43 |

短上下文的小 batch 里，输出投影是时间最长的单个阶段。B=32、N=65536 时，候选打分已超过输出投影。B=128、N=24576 时，读取选中行并执行注意力耗时最长。各阶段来自 profiler 的独立回放，整层来自 CUDA Event，两次采样的时间可能不同。

逐例检查全部请求的 ID 范围、唯一性、有效数和填充；对首尾请求独立重算选中门槛，核验主 BF16 与 index FP8 cache 的本步写入。对 82 个请求行的全部 7168 个输出通道，以高精度稀疏 attention 和投影参考对照，最大绝对差为 0.00708。模型验证范围为合成权重与输入、单 rank、均匀单 token decode、64-token 私有页和热 CUDA Graph。B≤32 支持 N≤65536；33≤B≤128 支持 2048≤N≤32768。

## 复现

```bash
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores
```

在配置相同的 B200 环境从头采集时，在新工作副本使用尚不存在的输出文件。

```bash
export OPENBLAS_NUM_THREADS=1
python -m microbench.dsa_module data/raw/b200/dsa/module_primitives.json
python -m harness.validation.dsa_module profile data/profiles/b200/dsa_module.json
python -m harness.validation.dsa_module freeze reports/b200/dsa/module_frozen.json
python -m harness.collect.dsa_module reports/b200/dsa/module_frozen.json data/raw/b200/dsa/module_holdout.json outputs/dsa-module-checkpoints
python -m harness.validation.dsa_module score reports/b200/dsa/module_score.json
```
