# 在 SM100 上预测 DSA 稀疏 prefill

`model="portable"` 从准备好的 BF16 Q、KV 和逐行逻辑 Top-K 开始，预测 remap 和双 CTA head128 融合 kernel 的设备时间。单卡、首次等长 prompt、私有 64-token 页、Top-K 容量 2048，要求 B≤128、B×N≤8192 和原生 sparse MQA 分派。N 在 1025–2048 或等于 4096 时会分派到其他 kernel。日常 B200 预测仍默认使用曲线。

```python
from attention_sim.runtime import predict

spec = {
    "family": "dsa", "boundary": "core", "model": "portable",
    "target_spec": "dv105",
    "requests": [{"id": "0", "query_tokens": 3071, "past_tokens": 0}],
}
result = predict(spec)
print(result["latency_us"], result["scenario_us"], result["sensitivity_pct"])
```

`target_spec` 接受 b200、b300、dv100p、dv105，或带 SKU 的物理参数覆盖，如 `{"sku":"dv105","sm":96}`。可覆盖的字段有 SM 数、L2 字节数、dense BF16 FLOP/s、标量 FLOP/s 和片外字节/s。省略目标时采用 B200。仅给 shape 使用有序、暖态回放假设。给每个请求补充 `selected_ids` 和 `page_table` 可计算不同物理 KV 行数和相邻访问比例。CPU 运行只读随包发布的冻结参数。[公开入口](../attention_sim/paths/dsa_prefill_core.py) · [模型](../attention_sim/microarch/dsa_portable.py)

## 计算、访存与并行度

一个 query 占用一个双 CTA cluster。模型将其有效 K 向上补到 128 的整倍数，以发出的 tile 数计算 QK、PV 的 dense BF16 FLOP；每个实际选中的 KV 行分别产生 K 和 V 读请求。两者共享底层 latent，所以片外字节单独估算。模型按活跃 cluster 分摊 L2 与片外带宽，加载服务取 gather 发射、L2 和片外传输三者的最大时间。第一个 tile 需要等待加载、MMA、归一化和同步；后续双缓冲 tile 按可重叠阶段中最长的服务计算。各 query 按 cluster 空闲事件发射，末波可以在前一批较慢的行结束前开始。

缓存估算使用整次暖态工作集、并发 Q/输出占用和不同物理 KV 行的数量。L2 容量足够时可能估出零片外流量。对于相同独立行数和相邻访问比例的两条地址序列，模型给出相同估计，无法区分更细的集合冲突和跨行复用距离。remap 的固定启动与每行扫描 2048 个索引槽单独计入。输出 `attention_resources` 中的 L2、DRAM 字节仅覆盖融合 kernel。

**15 个冻结校准量**均来自 B200 原语，原生 core 的端到端耗时用于评分。物理规格与情景倍率单列。

| 建模环节 | 数量 | 单位与证据 |
|---|---:|---|
| 启动、行级首尾、首 tile 同步余量 | 3 | µs；空、零 tile、单 tile 与分离阶段的差值 |
| gather 发射、MMA 利用率、softmax 速率 | 3 | µs/tile、无量纲、score/µs；加载、纯计算与寄存器归一化探针 |
| remap | 2 | µs 和行/µs；独立索引映射 |
| 首波低半区、高半区、末波未满的服务差值 | 3 | µs；同一常权重程序在 1/37/74 行及 75/148 行上的差值，对六个 tile 长度取中位数 |
| L2 持续速率、片外带宽效率 | 2 | 字节/µs、无量纲；B200 存储原语 |
| 乱序访问系数、私有 KV 的片外读取比例 | 2 | 无量纲；同工作集地址置换，以及纯 gather 的共享/私有计数差 |

原语新增 74 组占用及局部性计时、168 组首末波计时，复用原有流水线探针和硬件计数。NVML 在第一批各组计时后均采到 SM 1965 MHz、显存 3996 MHz。尚无独立的跨频率实测。复用到目标的固定启动、每 SM 的 L2 服务率以及每对 SM 可驻留一个 cluster 均属于迁移假设。[冻结参数](../data/profiles/b200/dsa_portable.json) · [校准推导](../harness/calibration/dsa_portable.py) · [原语采样](../data/raw/b200/dsa/portable_primitives.json) · [双波采样](../data/raw/b200/dsa/portable_fill.json)

## B200 实测和限制

GPU 2，vLLM 0.32.0，按 shape 先冻结预测，再用原生入口核对数值和分派、测量暖态 CUDA Graph 重放。最终 43 个新 shape 的绝对百分比误差如下。各行使用完全相同的 B200 观测。

| 方法 | P50 | P90 |
|---|---:|---:|
| portable | 9.20% | 25.53% |
| resource | 7.08% | 25.52% |
| 默认曲线 | 4.18% | 15.84% |

首轮 34 个新 shape 的 portable 误差为 8.08%/25.28%。首轮的 122 对可区分干预中有 66 对方向正确；用独立探针补入末波占用后，同一网格回放判对 94/122。最终另测 162 个配置，构成 360 对干预，沿用 3% 或三倍 MAD 的较大噪声门槛。148 对实测可区分，判对 **113/148（76.35%）**，低于 85%。跨 tile 判对 54/54，改变行数判对 59/92。46→63、63→72 行的增幅常被低估，109→139 行有 14 对预测变化但实测落在噪声带内。[最终逐例预测](../reports/b200/dsa/portable_frozen.json) · [GPU 实测](../data/raw/b200/dsa/portable_holdout.json) · [方向与精度评分](../reports/b200/dsa/portable_score.json)

另以 36 个固定工作量的融合 kernel 实验检验缓存。Q、各逻辑位置的 KV 数值、K 及计算量相同，只改变物理地址共享程度和排列。74 行、每行 2048 个有序 KV 时，共享→私有的 B200 实测从 **32.89 增至 43.17 µs**，预测均为 **27.07 µs**。18 对共享/私有比较中有 12 对可区分，只判对 2 对。该压测使用独立物理 KV，覆盖比首次 causal prefill 更大的活动 KV 集。对低复用输入的性能和瓶颈需保留此误差。[访存实验预测](../reports/b200/dsa/portable_memory_frozen.json) · [实测](../data/raw/b200/dsa/portable_memory.json) · [评分](../reports/b200/dsa/portable_memory_score.json)

已有原生计数还能检验字节估算。N=3072 时，预测/计数的融合 L2 流量为 10.022/10.235 GB、DRAM 为 0.733/0.871 GB；N=127 时 DRAM 为 0/0.008 GB。两例的预测 Tensor FLOP 均与计数相符。这些结果把短输入中的缓存遗漏和已发出的矩阵工作区分开来。[原生硬件计数](../data/raw/b200/dsa/prefill_resource_counters.json)

## DV 预硅预测

两款 DV 均按 SM100 执行相同 kernel。DV100P 按 600 TFLOPS dense BF16、1.826 TB/s LPDDR6，DV105 按 300 TFLOPS、0.6144 TB/s LPDDR5X。两者均暂按 80 SM、64 MiB L2 和 33 TFLOPS 标量吞吐，使用默认容量型号。表中每个时间均含 remap；中括号为 fast/slow 假设下的输出，单位 µs。[规格快照及上游文件指纹](../configs/migration/dsa_sm100_targets.json)

| B×N | B200 实测 | B200 中心预测 | DV100P 中心 [fast, slow] | DV105 中心 [fast, slow] |
|---|---:|---:|---:|---:|
| 1×38 | 15.22 | 11.55 | 13.85 [12.7, 16.5] | 16.33 [15.1, 19.8] |
| 1×42 | 15.52 | 11.66 | 19.88 [18.0, 24.3] | 24.85 [22.8, 30.9] |
| 1×229 | 35.78 | 35.29 | 64.52 [57.3, 82.7] | 86.88 [78.7, 144.4] |
| 1×237 | 36.18 | 35.60 | 65.12 [57.8, 83.4] | 87.47 [79.2, 147.5] |
| 1×3071 | 940.38 | 832.57 | 2812.66 [2692.7, 3586.3] | 5929.67 [5718.6, 7448.9] |

80 个 SM 暂对应 40 个双 CTA cluster，故 N=40→41 的 DV100P 中心预测从 13.95 跳至 19.81 µs，DV105 从 16.44 跳至 24.77 µs。229→237 行的工作集跨过 64 MiB，中心时间只小幅变化，因为此时 KV 仍有较高复用。1×3071 上 DV105 的中心模型在 BF16 速率翻倍时缩时 35.65%，片外带宽翻倍时缩时 12.75%。优先确认双 CTA 驻留上限、该指令组合的持续 BF16 吞吐，以及稀疏 LPDDR 读取时的延迟和并发度。

fast/slow 情景联动控制时钟（1.25/0.75 倍）、每 SM 的 L2 服务率（1.25/0.75）、可用 L2 容量（1/0.5）、稀疏片外持续速率（1.25/0.5，上限为标称带宽）、miss 延迟倍率（0.75/2）和 MMA 效率（1.25/0.75，利用率最高 100%）。这些是工程敏感性范围，无法指定实际结果的覆盖概率。`sensitivity_pct` 单独翻倍一个资源，记录缩时百分比；`bottleneck` 仅在三个情景的首位资源一致、且分别领先第二名至少 3 个百分点时给出模型候选。低复用压力测试已显示该判断可能漏掉访存等待。DV100P、DV105 尚无实测精度。

B300 在现有规格快照中与 B200 有相同的 SM 数、L2 和 dense BF16 峰值。1×3071 时，两者中心预测均为 832.57 µs；直接沿用 B200 实测的基线为 940.38 µs。核查本地 vLLM 0.24.0 的 B300 DSA context 表，14,640 行均为 `dsa_context_module`，仅有一个整层 `latency` 字段，采集调用覆盖从 hidden states 开始的整层 forward。没有同口径分项，因而这两种预测的 B300 实测误差均待验证。[B300 归档](../../aiconfigurator/aic-core/src/aiconfigurator_core/systems/data/b300_sxm/sparse_attention/vllm/0.24.0/dsa_context_module_perf.parquet) · [采集边界](../../aiconfigurator/collector/vllm/collect_mla_module.py)

## 复现

工程根目录下，`python -m harness.reproduce profiles <新目录>` 重建参数，`python -m harness.reproduce scores <新目录>` 回放评分。目标物理规格已随项目冻结。更新 llminfersim 规格时，用 `python -m harness.calibration.dsa_portable <新快照> --import-specs ../llminfersim/llm_sim/hardware/profiles` 导出比对。GPU 探针沿用现有的 [构建方法](dsa_prefill_resource.md)。在新的输出目录中可单独运行最终实验。

```bash
python -m harness.validation.dsa_portable freeze "$out/frozen.json"
python -m harness.collect.dsa_prefill_core "$out/frozen.json" "$out/holdout.json" "$out/work"
python -m microbench.dsa_prefill_resource cases "$out/cases.json" --lock "$out/frozen.json"
python -m harness.validation.dsa_portable score "$out/score.json" "$out/frozen.json" "$out/holdout.json" "$out/cases.json"
python -m harness.validation.dsa_portable_memory freeze "$out/memory_frozen.json"
python -m harness.validation.dsa_portable_memory collect "$out/memory.json" --lock "$out/memory_frozen.json"
python -m harness.validation.dsa_portable_memory score "$out/memory_score.json" --lock "$out/memory_frozen.json" --measurement "$out/memory.json"
```
