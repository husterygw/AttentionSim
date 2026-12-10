# DeepSeek-V3.2 首次 prefill 的主 attention core

一次预测回答的是：同一张 B200 上，给定每个请求的 prompt 长度、已经备好的注意力输入和主 KV，vLLM 的主 attention 要运行多久？输入限定为等长首次 prompt，每请求长度 N≥2，B≤128，B×N≤8192，128 个主头，BF16 主 cache，私有 64-token 页。indexer 可以单独预测。模型中 core 的起止张量随原生分派变化，因此后续组合完整模块时还要按路径核对前后投影。[indexer 边界](dsa_prefill_indexer.md) · [原生 core 基准](../benchmarks/vllm/dsa_prefill_core.py)

| 每请求长度 N | 已准备的输入 | core 内执行 | 每个 query 的输出 |
|---|---|---|---|
| 2–1024、2049–4095、4097 及以上 | 128×576 的 absorbed Q，分页 576 维 latent KV，每行逻辑 Top-K | 页表将逻辑 ID 映射为物理 slot，再执行融合的 sparse FlashMLA | 128×512 的 latent 输出 |
| 1025–2048 | 展开的 Q/K（每头 192 维）和 V（每头 128 维） | 全因果 FA4，复用已有 expanded MLA prefill 模型 | 128×128 |
| 4096 | 同上，外加每行逻辑 Top-K | 把选区 scatter 到掩码，再执行带掩码 FA4 | 128×128 |

以 B=1、N=3072 为例，第 100 个 query 能看到 100 个 token，全部保留。第 3072 个 query 能看到 3072 个 token，从中选 2048 个。每个所选 ID 均相对于本请求。物理 slot 等于 `page_table[id // 64] * 64 + id % 64`。相邻 ID 在真实页上的位置会影响访存。对于这个算例，可以将前一阶段保存的真实选区直接交给预测器。

```python
import numpy as np
from attention_sim.runtime import predict

request = {"id": "prompt", "past_tokens": 0, "query_tokens": 3072}
spec = {"family": "dsa", "boundary": "core", "requests": [request]}
shape_estimate = predict(spec)  # selection="ordered_curve", near_slot_fraction=None（geometry 内）
with np.load("data/raw/b200/dsa/prefill_index_selection.npz") as trace:
    request.update(selected_ids=trace["ids"], page_table=trace["page_table"][0])
    trace_estimate = predict(spec)  # selection="explicit"
```

稀疏 MQA 只传形状时，模拟器直接按 B 和 N 查有序访问探针的曲线，返回 `selection="ordered_curve"` 和 `geometry.near_slot_fraction=null`。提供真实选区时，返回 `selection="explicit"`，逐行检查因果性、唯一性和有效长度，根据实际页表计算相邻 ID 的物理距离不超过 8 个 token slot 的比例。可以传变长行，或用 -1 在右侧补齐的矩阵。[选区与局部性计算](../attention_sim/paths/dsa_prefill_selection.py)

稀疏 MQA 还提供显式选择的 SM100 资源模型，用于检查实际执行的 tile、Tensor 运算量及 L2/HBM 流量。调用时指定 `model="resource"`。[资源模型、独立计数与同形状对照](dsa_prefill_resource.md)

## 参数如何得到

在独立的 105 个稀疏 (B,N) 上，以连续有序和随机两个选区分别计时索引映射、融合 attention 及两者连跑。在 6 个额外的 (B,N) 上直接调用掩码与 FA4 原语，测量各阶段和连跑耗时。掩码探针使用 3504、3856、4032 三个长度和 B=1、2，将最后一段曲线外推 64 个 token 到原生路由长度 4096。稠密路径直接使用已冻结的 expanded MLA 参数。[原语样本](../data/raw/b200/dsa/prefill_core_primitives.json) · [固定参数](../data/profiles/b200/dsa_prefill_core.json)

CPU 预测先按 N 和 B 对每个工作阶段的采样曲线插值。稀疏路径默认使用有序探针；显式选区按物理局部性在有序和随机两组探针之间插值。对 B=1、N=3072 的默认预测，core 连跑耗时只依赖 N=2720 和 3488 两个有序探针的连跑时间。返回的 `latency_us` 使用连跑曲线，`service_us` 给出各阶段独立服务时间，`composition_us` 给出连跑与逐项求和的差值。这个局部性统计刻画行内相邻访问，对跨行复用、缓存命中和后端调度只有间接反映。固定参数的测量对象是本机 vLLM 0.32.0 及 B200。

## 既有 B200 实测的离线回放

验证使用 67 个互不重复的形状，其中 58 个来自 ops_simu 的 B200 context 目录。另取 1024、2048、4096 两侧的 6 个长度和 3 个补充形状。本次用当前预测器重新评分，计时取自此前在本机 B200 采集的原始样本。验证形状与 111 个微基准配置无交集。67/67 个 core 的 GPU 时间线均与预期分派一致。数值验证覆盖 433 个 query 行，每行抽查 3 个头，与 FP64 参考的最大绝对偏差为 0.00807 以内。[采集时的原始冻结预测](../reports/b200/dsa/prefill_core_frozen.json) · [B200 采样和 kernel 时间线记录](../data/raw/b200/dsa/prefill_core_holdout.json) · [逐例评分](../reports/b200/dsa/prefill_core_score.json)

| 范围 | 形状数 | 绝对百分比误差 P50 | P90 |
|---|---:|---:|---:|
| 全部，只给形状 | 67 | 3.07% | 10.45% |
| ops_simu 形状子集，只给形状 | 58 | 3.00% | 7.63% |
| 稀疏 MQA，只给形状 | 56 | 2.89% | 12.88% |
| 其中稀疏 MQA 长 prompt（N>2048），只给形状 | 8 | 10.08% | 16.86% |
| 同一批稀疏 MQA，给真实每行 ID 和页表 | 56 | 2.89% | 12.88% |
| 稠密 MHA | 9 | 4.06% | 7.56% |

N=4096 在当前 token 容量下只有两个合法 batch。B=1 的预测/实测为 929.85/943.50 µs，误差 1.45%。B=2 的预测/实测为 1860.71/1887.00 µs，误差 1.39%。

最大误差出现在 B=1、N=4095 的稀疏路径，预测 1594.18 µs，实测 1362.43 µs，高估 17.01%。此前默认模型在 8 个稀疏长 prompt 上的 P90 为 15.60%。用真实选区预测仍为 1576.52 µs。随包 B=1、N=3072 算例，单给形状和给真实选区的预测分别为 1069.63 和 1068.22 µs，实测 938.64 µs。对这批原生 Top-K 输出，换成真实 ID 对尾部误差改善很小。

## 复现

在项目根目录运行以下 CPU 预测命令。重建发布材料使用 `python -m harness.reproduce profiles` 和 `python -m harness.reproduce scores`，各传入一个空输出目录。

```bash
attention-sim predict --backend vllm --problem configs/cases/dsa_prefill_core.json
```

单独回放现有 core 实测可运行 `python -m harness.validation.dsa_prefill_core replay outputs/core_replay.json`。评分中的 `original_forecast_id` 指向采集时的预测，`measurement_id` 指向该次计时。

在 B200 重新采集时，请在单独的工作副本操作，先将下列五个同名发布 JSON 移出副本，然后依次执行命令。采集和冻结命令使用排他创建文件的方式。预测锁先于计时生成。采集器按原生 metadata 构造和执行完整层，以获得真实 Q、KV、选区和布局；然后只计已准备好的 core。每个采样在预热 CUDA Graph 中连续执行四次，记录七组每次平均耗时，评分使用中位数。每个形状在计时外另抓一次 GPU 时间线，并与在 FP64 中独立计算的因果注意力核对输出。

```bash
python -m microbench.dsa_prefill_core data/raw/b200/dsa/prefill_core_primitives.json outputs/core-probes
python -m harness.validation.dsa_prefill_core profile data/profiles/b200/dsa_prefill_core.json
python -m harness.validation.dsa_prefill_core freeze reports/b200/dsa/prefill_core_frozen.json
python -m harness.collect.dsa_prefill_core reports/b200/dsa/prefill_core_frozen.json data/raw/b200/dsa/prefill_core_holdout.json outputs/core-holdout
python -m harness.validation.dsa_prefill_core score reports/b200/dsa/prefill_core_score.json
```
