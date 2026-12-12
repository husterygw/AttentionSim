# DeepSeek-V3.2 解码的 BF16 稀疏 attention

每个请求生成一个 token。上游 indexer 选出最多 2048 个历史及当前 token 的逻辑 ID，主 attention 只读取这些 token 的 latent KV。给模型提供每个请求的页表和有序 ID 列表，就能预测从 ID 就绪到输出每头 512 个值的 GPU 耗时。算例使用本机 FP8 indexer 在合成输入上实际选出的 2048 个 ID。B=1、16 头、可见长度 16384 时，预测 **16.62 µs**，本机 vLLM 实测 **15.04 µs**。同一组 ID 换成 64 头，预测 **43.92 µs**，实测 **42.62 µs**。[真实 ID 算例](../configs/cases/dsa_sparse_core.json) · [上游 indexer](dsa_indexer.md)

```bash
attention-sim predict --backend vllm --problem configs/cases/dsa_sparse_core.json
```

## 哪些工作进入计时

1. **查页表。** 页长为 64。对逻辑 ID `i`，用 `page_table[i // 64] * 64 + i % 64` 得到 cache 中的物理行，保留原始顺序。每个请求的缓冲区有 2048 个槽，尾部 -1 表示无效。模型按 batch 估计原生映射的时间。
2. **读取并计算。** 每个被选的物理行包含 576 个 BF16 元素。每头用 576 维 absorbed Q 和各行计算点积，以 192 的平方根作缩放，经 softmax 后对各行前 512 维求加权和。本机 vLLM 的 8、16 个 query head 走 FlashInfer，32、64、128 个头走 FlashMLA。32 头的原生实现会补齐到 64 头。模型使用各头数对应的 worker 微基准，将数据读取、QK、softmax 和 PV 的融合耗时加到映射耗时上。[CPU 预测](../attention_sim/paths/dsa/sparse_core.py) · [vLLM 实测入口](../benchmarks/vllm/dsa_sparse_core.py)
3. **量化访问局部性。** 模型从物理行计算每请求涉及的页数、相邻行地址连续的比例、对数行间距和对数地址跨度，再用最接近的三个微基准点按距离插值，并在邻近 batch 和有效选择数之间插值。输入不需要指定“随机”或“聚集”。独立的 Triton gather 探针读取相同的 576 维行，按行输出 checksum，估计结果放在 `independent_gather_us`。融合 kernel 已完成这次读取，整段计时只相加 `index_mapping` 和 `fused_attention`。[原语采集](../microbench/dsa_sparse_core.py) · [固定参数生成](../harness/calibration/dsa_sparse_core.py)

范围为单卡 B200、BF16 主 cache、已准备的 Q、每请求私有页，以及 batch 内相同的可见长度和有效选择数。B≤32 支持可见长度至 65536、选择数 1–2048。33≤B≤128 支持可见长度至 32768、选择数 2048。独立整段留出验证的有效选择数为 512 和 2048；基础组的其他选择数使用原语锚点与插值。返回的 `selected_payload_bytes` 为选中 KV 的逻辑字节数，实际 DRAM 读取另由计数器测量。完整 DSA 层还涉及投影、cache 写入、indexer 及输出变换。

## 本机 B200 留出结果

基础校准和大 batch 校准分别有 1350、400 个原语配置。每组先发布固定参数和预测，再独立计时原生 `forward_mqa`。校准与对应留出集的 (B, 头数, 可见长度, 选择数) 无交集。验证共 26 个形状、108 个案例，其中 62 个案例的 batch 和可见长度能在 ops_simu B200 generation 目录匹配。耗时取自本机 CUDA Graph。每个案例抽查首尾请求的全部头和输出维度，对独立 FP64 参考的最大绝对偏差为 0.00639；同时核对物理 ID、填充和 gather 校验和。所有计时结束后单独抓原生 kernel 时间线。[基础实测](../data/raw/b200/dsa/sparse_holdout.json) · [大 batch 实测](../data/raw/b200/dsa/sparse_capacity_holdout.json)

| 留出集 | 案例 | 原生 core 的 P50 / P90 误差 | 独立 gather 的 P50 / P90 误差 |
|---|---:|---:|---:|
| B=1–32 | 73 | 1.85% / 5.56% | 2.53% / 9.59% |
| B=48–128 | 35 | 0.72% / 10.20% | 0.68% / 1.29% |
| 合并，逐案例计权 | 108 | 1.60% / 5.64% | 1.33% / 8.88% |

core 最大相对误差为 11.49%，出现在 B=80、8 头、可见长度 12288、随机选取后打乱次序的案例。合并百分位按全部案例重新计算。[基础组逐例误差](../reports/b200/dsa/sparse_score.json) · [大 batch 逐例误差](../reports/b200/dsa/sparse_capacity_score.json)

## 局部性改变能让整段加速多少

固定 batch、头数、上下文长度和有效选择数，改变三种因素：选取最近连续 token、分散的小簇或均匀随机 token；对相同随机集合打乱顺序；保持逻辑 ID、顺序和数据不变，替换物理页表。每个形状交错计时五轮。只有成对耗时差的中位数超过 0.3 µs、较快一方的 5% 和三倍配对差值 MAD 三项中的最大值，才对预测方向评分。基础组 64 对、大 batch 组 35 对，均未超过预先冻结的门槛。因此这批数据可以给出耗时精度，方向命中率暂时没有可评分的分母。

例如 B=128、128 头、可见长度 16384，每次选中 288 MiB BF16 KV。连续选取、按簇选取、随机有序、相同 ID 打乱和相同 ID 换为线性页表的实测依次为 **81.26、82.28、83.72、83.88、83.01 µs**。独立 gather 分别为 61.98、62.25、63.01、63.16、62.71 µs。这里每次重复同一请求与选区，实际服务中跨步变化的 ID 与共享前缀需要单独验证。

Nsight Compute 对 128 头的融合 kernel 单独预热八次，保持缓存状态。B=16 时五种选区的 DRAM 读取为 0.49–2.32 MiB；B=128 时增至 307–322 MiB。B=128 从最近连续改为随机有序，DRAM 读取从 307.12 增至 321.12 MiB，同一改动的整段耗时增幅约 3.0%。大 batch 确实产生了大量片外读取；仅凭这些配对差异，还不能确认整体瓶颈或给出稳定的排序收益。[B=16 硬件计数器](../data/raw/b200/dsa/sparse_counters.json) · [B=128 硬件计数器](../data/raw/b200/dsa/sparse_capacity_counters.json)

## 复现

CPU 可直接运行以下命令，重建并核对发布的 profile 与评分。

```bash
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores
```

在 B200 上重新采集时，使用新的工作副本，为以下各步准备尚未创建的输出文件。需要本工程的 vLLM、FlashInfer、FlashMLA、Triton 环境；计数器另需 Nsight Compute。使用已归档的真实 ID 算例即可冻结，如需从头生成算例，可先运行 `python -m harness.collect.dsa_sparse_core example configs/cases/dsa_sparse_core.json`。

```bash
export OPENBLAS_NUM_THREADS=1
for split in sparse sparse_capacity; do
    options=()
    profile=dsa_sparse_core
    if [[ "$split" == sparse_capacity ]]; then
        options=(--capacity)
        profile=dsa_sparse_capacity
    fi
    raw=data/raw/b200/dsa
    report=reports/b200/dsa
    python -m microbench.dsa_sparse_core "$raw/${split}_primitives.json" outputs/sparse-probes "${options[@]}"
    python -m harness.validation.dsa_sparse_core profile "data/profiles/b200/$profile.json" "${options[@]}"
    python -m harness.validation.dsa_sparse_core freeze "$report/${split}_frozen.json" "${options[@]}"
    python -m harness.collect.dsa_sparse_core measure "$report/${split}_frozen.json" "$raw/${split}_holdout.json"
    python -m harness.validation.dsa_sparse_core score "$report/${split}_score.json" "${options[@]}"
    python -m microbench.dsa_sparse_counters collect "$raw/${split}_counters.json" "${options[@]}"
done
```
