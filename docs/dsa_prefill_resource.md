# B200 DSA 稀疏 prefill 的双 CTA 资源模型

本页保留早期双 CTA 探针和评分的解释。独立预测请使用[当前稀疏资源模型](resource_dsa.md)。

准备好的 BF16 Q、主 KV cache 及每行的逻辑 Top-K 进入 vLLM 后，先执行索引映射，再执行 SM100 head128 融合 attention。模拟器可以按这两个 kernel 估计设备时间。适用范围为首次等长 prefill、128 个主头、64-token 私有页、Top-K 容量 2048、单卡稀疏 MQA 路由。稠密和带掩码路由返回 `unsupported`。完整计算前后投影、indexer 和 KV 更新时分别使用对应边界。

```python
from attention_sim.runtime import predict

result = predict({
    "family": "dsa", "boundary": "core", "model": "resource",
    "requests": [{"id": "r0", "query_tokens": 3072, "past_tokens": 0}],
})
print(result["service_us"])
print(result["attention_resources"]["resource_bounds_us"])
print(result["profile_id"])
```

## 从一个 query 到整个 kernel

1. **映射逻辑索引。** 每个 query 对应 2048 个索引槽。remap 读取槽位及请求页表，写入物理 KV 地址与有效长度。行数决定按固定容量扫描的工作量，时间由独立 remap 的单行启动和饱和行吞吐推导。
2. **计算真正会发射的 tile。** 第 `i` 个 query 的有效长度是 `min(i, 2048)`（从 1 计数）。两个 CTA 组成一个 cluster，每次执行 128 个槽。有效长度 129 和 256 都需要两个 tile，257 需要三个。Tensor 工作量按已发射槽位计算；每槽为 `2 × 128 × (576 + 512)` FLOP。K 和 V 使用同一 latent KV 的不同列，分别发出 1152 和 1024 字节的逻辑请求。已有原生计数在 1×127 和 1×3072 逐项验证 Tensor 运算量；后者还记录了 L2 和 HBM 总流量。[原生计数器](../data/raw/b200/dsa/prefill_resource_counters.json)
3. **计算每个 cluster 的服务时间。** kernel 启动整次计费一次。每处理一个 query 计入 TMEM 分配、Q 搬运、同步、输出转换和写回的固定时间。首 tile 加入流水线启动成本与独立测得的归一化服务时间。后续 tile 用配对探针测得的串行成本减去流水线节省的时间，同时受计算、加载和归一化服务的限制。有效 KV 字节只影响末 tile 的载荷项。本次相同 tile 数的探针对有效长度没有测到稳定的正斜率，该项固化为零。
4. **排到 74 个 cluster 上执行。** 148 个 SM 一次可容纳 74 个双 CTA cluster。下一个 query 分配给最早空闲的 cluster，最后完成的 cluster 决定融合延迟。整次 launch 只有一轮且未占满时，应用从半轮至满轮独立测得的服务差值；半轮以下使用半轮估计作为保守近似，多轮运行按满轮调度。`critical_cluster_us` 列出关键 cluster 的启动、行级首尾、第一个 tile、中间 tile 和末 tile 成本，分项之和为融合延迟。
5. **合成和解释。** 映射与融合耗时相加得到 `latency_us`。显式 ID 和页表用于统计不同物理 KV 行及访问顺序。容量模型给出暖态流量估计。本次校准适用于有跨 query 复用的暖态，顺序敏感度的两个端点给出相同时间。资源时间和流量用于核对假设。最终 32 个新形状的原生计算/访存瓶颈缺少单资源干预证据，`bottleneck` 全部返回 `undetermined`。

[流水线实现](../attention_sim/microarch/dsa_pipeline.py) · [单轮并行度处理](../attention_sim/microarch/dsa_cluster_fill.py)

## 参数如何测量

独立 CUDA 探针保留同一 head128 cluster 大小、Q/K/V 布局、gather4、两种 BF16 MMA 宽度、双缓冲、TMEM 和输出路径。用固定权重 S=1 隔离这些服务，另用独立归一化探针给首 tile 和稳态的 softmax 定价。所有计时使用设备 CUDA Event；暖态用图重放，冷态在计时区间外驱逐缓存。执行结果用所选 V 行之和核对，另以非均匀 KV、打乱 ID 验证输出。发布的 `model="resource"` 读取 12 个校准标量，另用 SM 数、L2 容量及 L2/HBM 速率描述平台和流量诊断。

| 量 | 校准方式 |
|---|---|
| 启动、每 query 首尾、首 tile（3 项） | 同配置空载、只搬 Q 和写回输出、一个 tile 连跑，扫描 1、37、73、74、75、148 个 query |
| 每完整 tile 的加载、计算、串行服务及重叠节省（4 项） | 相同输入分别执行 gather、复用已加载操作数的 MMA、串行、双缓冲重叠程序。从 2→4、4→8、8→16 个 tile 的斜率取中位数。移除强制串行也移除相应同步，节省项包含二者 |
| 末块有效载荷、轮内服务差值（2 项） | 固定发射 tile 数改变末块有效长度；固定一个 tile 改变活跃 cluster 数并扣除相同网格的空载开销 |
| softmax 服务率、映射启动及映射吞吐（3 项） | 复用已有独立归一化和 remap 探针 |

74 行、8 个完整 tile、共享 KV 的暖态探针，串行与重叠的时间分别为 29.68 和 17.58 µs。相同输入的计算、串行、重叠模式均由硬件计到 21,105,737,728 个 Tensor FLOP，纯 gather 为零。将暖态共享 KV 改成分离 KV 后，重叠程序实测为 20.94 µs；分离 KV 再驱逐缓存后为 28.67 µs。这些是受控探针观测，完整原生 kernel 的瓶颈仍需要单独验证。[104 组微基准](../data/raw/b200/dsa/pipeline_primitives.json) · [16 组硬件计数](../data/raw/b200/dsa/pipeline_counters.json) · [固定参数](../data/profiles/b200/dsa_cluster_pipeline.json)

## 冻结预测和原生 B200 实测

先用 34 个新形状检验流水线估算，P50/P90 为 **9.82%/19.19%**。其独立干预暴露出同一轮内 51 和 74 个 query 的耗时差。随后从既有的独立单 tile 探针增加轮内服务差值，再冻结 **另外 32 个新形状**和全新的干预组合。下表给出最终模型。34 例现为回放，32 例才是新增该标量后的独立验证。两轮均使用 GPU 2 原生 vLLM 入口校验数值、计时并单独抓取 kernel 时间线。完整 core 的实测时间均只用于评分。

| 数据集 | 数量 | 默认曲线 P50/P90 | 早期独立 gather 模型 P50/P90 | 最终资源模型 P50/P90 |
|---|---:|---:|---:|---:|
| 既有稀疏形状 | 56 | 2.89%/12.88% | 53.38%/70.36% | 7.50%/19.49% |
| 既有独立形状 | 18 | 2.29%/13.47% | 56.48%/83.68% | 6.50%/16.75% |
| 首轮流水线验证回放 | 34 | 4.18%/16.91% | 54.71%/83.16% | 9.82%/19.19% |
| 最终独立验证 | 32 | 4.91%/13.78% | 56.04%/82.92% | **9.68%/19.53%** |
| 其中短 prompt | 20 | 2.64%/12.99% | 46.07%/57.83% | 7.50%/15.98% |
| 其中长 prompt | 12 | 6.92%/16.12% | 78.44%/85.36% | 16.74%/20.99% |

方向判据沿用预先固定的噪声阈值，取较短耗时的 3% 和两组最大 MAD 的三倍中的较大值。观测和预测都跨过阈值且方向一致才计为正确。三组的跨 tile 干预均为 **27/27**。最终独立组共 162 对，其中 83 对实测可区分，预测判对 **69/83（83.13%）**，低于 85% 门槛。并行行数变化为 42/54；其中 12 个漏判均在 49→71 行，预测差值落在噪声带内。同一 tile 内增加一个 KV 有 1 对实测可区分，其余 26 对均无虚报。改变地址顺序有 1 对可区分，模型没有判出；页布局的 27 对均在噪声带内。默认继续使用曲线。B300 迁移尚未验证。

[最终冻结预测](../reports/b200/dsa/cluster_frozen.json) · [原生实测](../data/raw/b200/dsa/cluster_holdout.json) · [独立干预](../data/raw/b200/dsa/cluster_cases.json) · [逐项评分](../reports/b200/dsa/cluster_score.json) · [首轮流水线评分](../reports/b200/dsa/pipeline_score.json)

## 复现

CPU 回放在工程根目录运行 `python -m harness.reproduce profiles <空目录>` 和 `python -m harness.reproduce scores <另一空目录>`。全部硬件参数随包固化。重新测量 GPU 服务时，提供 CUDA 13、FlashMLA 提交 `0eee43b12f034b657133cf2afca6a72ebb6efccf` 和它的 CUTLASS 子模块提交 `147f5673d0c1c3dcf66f78d677fd647e4a020219`。以下变量分别指向两个源码根目录和新的输出目录。

```bash
mkdir -p "$out"
bash microbench/cuda/dsa/build.sh "$flashmla_src" "$cutlass_src" "$out/probe.so"
python -m microbench.dsa_pipeline "$out/probe.so" "$out/primitives.json"

python -m harness.validation.dsa_cluster_fill freeze "$out/frozen.json"
python -m harness.collect.dsa_prefill_core "$out/frozen.json" "$out/holdout.json" "$out/work"
python -m microbench.dsa_prefill_resource cases "$out/cases.json" --lock "$out/frozen.json"
python -m harness.validation.dsa_cluster_fill score "$out/score.json" "$out/frozen.json" "$out/holdout.json" "$out/cases.json"
```

上述 freeze 默认使用发布 profile。用新的原语计时生成 CPU profile 时，调用 `harness.calibration.dsa_pipeline.build_cluster(Path("…/primitives.json"))`，将返回的完整字典保存为 JSON，即可通过 `predict(spec, runtime_path=该文件)` 检验这次校准。硬件计数通过同一探针的 `--counters` 模式单独采集，NCU 使用 `--cache-control none --clock-control none --nvtx --nvtx-include 'regex:pipe_.*/' --print-nvtx-rename kernel --csv --page raw --print-units base` 并记录 Tensor BF16→FP32 运算数、L2 读 sectors、DRAM 读字节。原始 CSV 用 `python -m harness.validation.dsa_pipeline counters <输出JSON> <原始CSV>` 核对每个模式的 Tensor 工作量和计数覆盖。
