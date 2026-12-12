# B200 DSA sparse prefill 资源模型

`attention_sim.predict` 的 DSA 入口覆盖本机 vLLM 0.32.0 的单 rank BF16 FlashMLA sparse MQA kernel。输入为已准备的 Q、分页 latent KV 和 Top‑K 选择的描述。输出将逻辑 ID 转物理行的 `mapping` 与融合核 `attention` 分开，并给出两者之和。输入支持形状和完整的请求级 `selected_ids`、`page_table`。只给形状时，每一行使用最近的 `min(因果可见长度, 2048)` 个位置，各请求的物理页独立。入口限定单次首次 prefill、128 个 Q head、64 行的页、`Dqk=576`、`Dv=512`。同一 worker 的 dense MHA 和 masked MHA 分支应由现有路由处理。 [现有 DSA 路由](dsa_prefill_resource.md)

```python
from attention_sim import Options, predict

result = predict(
    {"family": "dsa", "boundary": "core", "q_heads": 128,
     "requests": [{"id": "prompt", "query_tokens": 3072, "past_tokens": 0}]},
    options=Options(model="resource", trace=False),
)
print(result["service_us"], result["attention_resources"]["resource_bounds_us"])
```

## GPU 执行和资源建模

```mermaid
flowchart LR
    A[Top-K 逻辑 ID] --> B[页表 remap]
    B --> G[物理索引和每行有效长度]
    Q[BF16 Q] --> TM[Q prologue 与 TMEM]
    G --> KG[K gather4]
    G --> VG[V gather4]
    H[HBM latent KV] --> C[共享 L2]
    C --> KG
    C --> VG
    KG --> KS[K SMEM]
    VG --> VS[V SMEM]
    KS --> QK[Tensor Core QK]
    TM --> QK
    QK --> S[TMEM score 和 online softmax]
    S --> PV[Tensor Core PV]
    VS --> PV
    PV --> E[TMEM 累积和输出 epilogue]
```

- 每个 query row 由一个包含两个 CTA 的 cluster 处理。B200 的 148 个 SM 最多容纳 74 个这样的 cluster。行结束后释放 TMEM 和 cluster，下一行按网格顺序进场。行长随因果长度增长，行间可以在不同时间结束，因此全局 L2 和 HBM 的在途请求数也会改变。
- Top‑K 以 128 个位置为一 tile。最后一 tile 只向有效 KV 行发数据请求，QK 和 PV 仍按完整 tile 的发射宽度计 Tensor FLOP。K gather 完成后可以启动 QK。QK 的部分完成信号允许 K producer 重用 SMEM 分区。V 有自己的读路径和两个流水位置。Tensor warp 按先发 `QK(i+1)`、再发 `PV(i)` 的顺序推进，`online(i)` 可以和下一次 QK 重叠。PV 完成后释放对应位置，行末的 epilogue 汇合输出。
- K 每行读 1152 B，V 每行读相同 latent 的前 1024 B。分别统计两次 L2 请求，缺失的物理 latent 数据只计一次 HBM。并发命中尚未完成的物理填充要等待同一事件。热缓存优先保留重复引用的物理行。对同样只访问一次的行，剩余热缓存容量按均匀占比估算，避免由一个任意的初始物理行子集决定耗时。
- L2/HBM 使用 B200 共用资源档案中的持续传输速率和容量，并由独立 gather4 的每 cluster 速率限制。每次请求进入或离开时重新分配可用带宽。乱序在命中部分保留独立测得的 L2 暴露服务，在未命中部分把新增等待放入 K 就绪依赖。`k_layout_ready_service_sum_us` 是各 tile 等待的总和，融合核耗时由事件求解器处理重叠后给出。HBM 字节字段覆盖 latent KV 读，全部设备读量需使用计数器。

14 项稀疏专用标量分属 launch/cluster 首尾、Tensor/softmax、索引 remap 和 gather/cache。启动、流水与 cache 阻塞来自拆分后的 CUDA 程序。QK/PV 的服务比例使用两个矩阵的已发射 Tensor 工作量。L2 和 HBM 带宽、SM 数和 L2 容量来自共用 B200 profile。未单独辨识的 SMEM 控制、TMEM 首尾和片上同步继续保留在复合服务中。 [稀疏档案](../data/profiles/b200/dsa_resource.json) · [共用 B200 档案](../data/profiles/b200/resource_profile.json) · [流水探针](../data/raw/b200/resource/dsa/pipeline.json) · [复用和乱序探针](../data/raw/b200/resource/dsa/gather_followup.json)

## B200 验证方法

每个 128 位置的 tile 按 32 个位置分组。统计组内存在跳址的比例，作用于 K 就绪等待与 L2 布局服务。这样可以区分整组搬移与组内打散，沿用原有系数。只给 shape 时无法知道实际 Top-K 的局部性。评估具体布局时请传入物理页表和逻辑 ID。

| 本地 B200 对照 | 样本 | P50 / P90 | 计时范围 |
|---|---:|---:|---|
| 原始物理索引重放 | 32 | 10.65% / 20.05% | mapping + attention |
| 新行重排实验 | 48 | 11.83% / 14.89% | 仅 attention |

原实验中两对组间重排的方向均判对。新实验中，逐行随机重排的 4 对显著变化均判对，另有 16 对组间重排没有超过噪声，无法据此确认组间重排的收益。索引器需要另计，已有 mapping 的结果不要再加一次 mapping。

[冻结实验输入](../reports/b200/resource/dsa/stages/frozen.json) · [原始实测](../data/raw/b200/resource/dsa/stages/native.json) · [当前重放和干预结论](resource_closure.md)

## 重放验证

在源码目录执行 `python -m harness.validation.closure --check --dsa-fixtures <原始矩阵目录>` 可用当前模型核对原来的 32 组物理地址。没有原始矩阵时省略该选项，使用归档的重放值。

下面是独立的阶段实验采集流程，重新生成的 Top-K 不保证与归档矩阵相同。该流程的 controls 保留阶段实验的布局算法。核对当前按 32 个位置分组的控制实验时，请使用上面的 closure 命令。在 B200 上启用本机 vLLM 0.32.0 环境，再用新的工作目录采集数据。探针二进制从档案标注的 FlashMLA 和 CUTLASS 源码编译，验收使用冻结的稀疏 profile。

```bash
run=$(mktemp -d)
python -m harness.validation.dsa_resource fixtures "$run/fixtures" --suite stage
python -m harness.validation.dsa_resource freeze "$run/fixtures" "$run/frozen.json" --suite stage
python -m harness.validation.dsa_resource native "$run/frozen.json" "$run/native.json" "$run/work" "$run/fixtures"
python -m harness.validation.dsa_resource controls "$run/frozen.json" "$run/controlled.json"
python -m harness.validation.dsa_resource cache_pairs "$run/frozen.json" "$run/cache_pairs.json"
python -m harness.validation.dsa_resource score "$run/frozen.json" "$run/native.json" "$run/controlled.json" "$run/cache_pairs.json" "$run/score.json"
```

用以下命令重新采 Tensor、L2 和 DRAM 计数器。采集器只在冻结的 kernel 调用区间启用 profiler，报告检查 native 网格和 Tensor 运算数。

```bash
ncu --profile-from-start off --cache-control none --clock-control none \
  --kernel-name 'regex:sparse_attn_fwd' --csv --page raw --print-units base \
  --metrics sm__ops_path_tensor_src_bf16_dst_fp32.sum,lts__t_sectors_op_read.sum,dram__bytes_read.sum \
  --log-file "$run/counters.csv" python -m harness.validation.dsa_resource counters "$run/frozen.json" \
  > "$run/counters.log"
python -m harness.validation.dsa_resource counter_report "$run/frozen.json" "$run/counters.csv" "$run/counters.log" "$run/counters.json"
```

重建 gather4 候选时，先用 `microbench.dsa_gather_layout` 采集 detached probe，使用 `--counters` 和相同的 Nsight Compute 指标采集读流量，再用 `harness.calibration.dsa_gather_layout` 生成候选。冻结命令选 `--suite gather4 --candidate <候选档案>`，其余采集和评分命令相同。`harness.validation.dsa_resource_readiness host` 重测 CPU 开销，`archive` 用 `shape-import` 的 PyArrow 依赖读取相邻工程的归档。

阶段实验使用 `microbench.build_dsa_stage_probe` 编译固定 FlashMLA 与 CUTLASS 源码，再用 `microbench.dsa_stage_probe` 采诊断、`--calibration` 和 `--private-calibration` 三组。采计数器时使用 `--counters`，指标取 `sm__ops_path_tensor_src_bf16_dst_fp32.sum`、`launch__registers_per_thread`、`launch__shared_mem_per_block_dynamic`、`launch__cluster_max_active`，并保留采集器 stdout。`harness.calibration.dsa_stage_probe --baseline <前一档案>` 重建 K 就绪系数。验收选择 `--suite stage --baseline <前一档案> --candidate <阶段档案>`，保留 `fixtures` 目录可用 `harness.validation.dsa_resource_transfer` 重放同一批地址的跨芯片预测。
