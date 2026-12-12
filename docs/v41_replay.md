# DeepSeek V4.1 有界滑窗重放

## 一次 prefill 要执行多少行

以 B200、TP1、本机 vLLM 0.32 的 V2 runner 和六层 Flash 测试拓扑为例。单层 decode 只有一行新输入。prefill 则需要先回答两个问题。调度器能跳过多少行历史，最后几层还需要哪些行的输出？

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v41",
    "boundary": "swa_replay",
    "execution": "vllm_worker",
    "requests": [{"id": "a", "past_tokens": 0,
                  "query_tokens": 4096, "prefix_hit_tokens": 2048}],
}, options=Options(model="resource", trace=True))
```

```text
逻辑输入 4096 行，前缀命中 2048 行
    │
    ├─ 跳过 [0,1920)，重算 [1920,2048)，新增 [2048,4096)
    │  2176 有效行，外图投影补齐为 3072 行
    ▼
SWA → C2 Full → C2 Reuse
    │  C2 写 1024 个新压缩条目，Reuse 共享选区
    ▼
C1 Full.forward_kv 为 2176 行准备 KV
    │  保护命中页，发布 2048 个新条目
    ▼
按请求取最后 128 行，重新执行 C1 Full → C1 Reindex → C1 Reuse
    │  Full 可读取 255 行滑窗，后两层只能读取保留下来的 128 行
    ▼
把保留行写回原批次位置，其余位置填零
```

前缀命中只保留可缓存的压缩 KV 与 index K。新请求的滑窗需要重建。输入 `prefix_hit_tokens` 是本地完整 128-token 页的命中长度，必须小于逻辑输入长度。命中不超过一窗时调度器放弃命中。超过一窗时从命中末尾回退 128 个位置，重放区间的压缩缓存写槽设为无效。普通续块用 `past_tokens` 表示已处理的行数，`query_tokens` 只给当前块长度。两种历史互斥。

外图按有效行总数向上选取捕获桶。本轮显式扩展了捕获范围，阈值沿用 768。736 行仍用整批，737 行补齐到 768，进入子图。每个请求独立保留至多 128 行，合并后再按 128 的倍数补齐。即使每个请求都很短，整批达到阈值也会触发额外的 KV-only 和搬运。此时 `saved_us` 可以为负。图桶见[固定档案](../data/profiles/b200/v41_replay_resource.json)。

## 耗时与缓存

模型按实际执行顺序累加下列 GPU 阶段。每个阶段的固定开销和单位工作耗时来自原生 CUDA Graph 内的分项事件。共享的投影、压缩和稀疏计算使用同一组系数。校准输入包含 39 组形状，不使用整图耗时标签。

| 阶段 | 计费依据 |
| --- | --- |
| 输入投影、规范化及并流准备 | 补齐行数和是否生成压缩 KV、索引 Q，阶段时长已含内部重叠 |
| Indexer | 有效查询行、请求内压缩打分跨度、C1 Full 的 8 槽候选块归约，Reuse 不执行 |
| MegaAttention core | MXFP8 和 NVFP4 记录读出及 BF16 展开、64 槽 tile 和行数相对 148 个 SM 的 wave 数 |
| 输出投影 | 补齐行数对应的分组投影和输出线性层 |
| KV-only | 外图行数，包括重放层首次写入的准备与发布 |
| Gather、Scatter | 固定 Flash 隐藏维度和状态布局下，保留行搬运以及原批次输出清零和复制 |

`cache_read_bytes` 和 `cache_write_bytes` 统计 KV、index K 和 C2 ring 的逻辑负载。滑窗每行 528 B，压缩主缓存和 index K 分别为 288 B、132 B。C2 只将每个请求末尾至多 8 行 KV 和 score 写入 FP32 ring。窗口收集与压缩记录收集分开统计。KV-only 之后再跑 C1 Full 的有效写入按实计费。字节数不含权重、临时缓冲和页表，也不能直接当成 HBM 计数器读数。

## 测量边界

原生 worker 负责调度、分配物理页、生成槽映射与子图 metadata。计时在相同绑定下单独捕获六个 attention 模块以及重放搬运，使用确定性的有限测试权重、独立的合成 hidden states 和测试历史。对照图保持相同请求和缓存命中，六层全部处理整批。每个样本预热后取 9 次 GPU event 耗时的中位数。额外验证重放行、实际可见窗口、有效发布数、受保护页字节、Top-K 条数和范围、Reuse ID 一致性及输出有限性。

结果仅表示这组 attention 的设备耗时。CPU 调度、模型其余层、MoE、通信、mHC 计算和真实服务的图间主机等待不在范围内。只接受单步 1–8 个 prefill 请求，每请求实际处理至少 64 行，每步总行数至多 8192。常规 decode 使用[单层 FULL 图接口](v41_worker_module.md)。这里不提供独立 eager、prompt logprobs、多卡或目标芯片外推。

时间线 `trace` 展开 6 层的阶段顺序。`layers` 中的 `main_source` 与 `index_source` 标出固定拓扑内的数据生产者。例如 C1 Reuse 读取 C1 Full 的主 KV 和 C1 Reindex 的索引。按请求返回的 `cache_delta` 使用左闭右开区间，区分重建的窗口、C1/C2 新增记录和 C1 尾部重复写入。这里只建模一个已入队的 prefill 步骤，跨步缓存驻留状态由调用者给出。可见长度上限为 16384，留出实测最长 12288，其中续块的历史长度为 8192。

本机混合长度样本在直接复用完整模型的临时工作区时曾出现非有限输出。独立图预热之前将临时工作区清零，清零耗时排除在测量外，预热和重复执行之间没有再清零。数据的适用条件包括这个初态。[M7 复测](m7.md#状态一致性与适用边界)在受控测试权重下检查五种工作区初态，六层有效输出逐值相同。测试模型压缩层的 YaRN 表长度固定为 32768，覆盖 worker 最大序列长度 24576。未修改安装的 vLLM。

## 本机验收

39 组校准形状冻结了 25 个非零标量。分项准备 6 个、索引 5 个、core 5 个、输出 2 个、KV-only 2 个、聚集 2 个和回填 3 个。捕获桶和窗口长度取自 worker 配置。以下误差按各样本绝对百分比误差计算。

| 场景 | 样本数 | P50 | P90 |
| --- | ---: | ---: | ---: |
| 普通 prefill 或一窗内短命中 | 46 | 8.96% | 15.22% |
| 前缀重放，后段整批执行 | 10 | 9.41% | 11.66% |
| 前缀重放和 decoder 子图 | 9 | 5.58% | 9.07% |
| 8192 行历史后的续块 | 9 | 3.57% | 4.89% |
| 全部 | 74 | 7.32% | 12.71% |
| 额外无裁剪对照 | 45 | 4.61% | 9.97% |

总表前四行互斥，对照实验单独统计。变化幅度超过较短耗时的 3% 和两组最大中位绝对偏差的三倍才判为显著。预测方向一致且超过同一门槛才记为正确。裁剪方向为 43/44，前缀命中方向为 15/16，合计 58/60。 [逐样本结果和干预判定](../reports/b200/resource/v41_replay/score.json)

| 输入 | 预测耗时 | 本机实测 | 预测裁剪节省 | 实测裁剪节省 |
| --- | ---: | ---: | ---: | ---: |
| 4096 行，无命中 | 3057.9 µs | 2970.6 µs | 2382.8 µs | 2422.7 µs |
| 4096 行，命中 2048 | 2308.5 µs | 2206.7 µs | 1463.4 µs | 1445.9 µs |
| 8192 行，无命中 | 5574.8 µs | 5831.7 µs | 5737.9 µs | 6011.8 µs |
| 8 个请求各 128 行 | 1661.0 µs | 1543.2 µs | -186.0 µs | -174.1 µs |

负值表示子图增加耗时。八个请求各自都在一窗内，后段没有省掉任何有效行，仍然需要额外执行 KV-only 和搬运。

## 复算与采集

从工程根目录执行。复算只需要归档和 CPU，输出用新目录以防覆盖原始样本。

```bash
set -e
raw=data/raw/b200/resource/v41_replay
report=reports/b200/resource/v41_replay
out=$(mktemp -d)
gzip -dc "$raw/probes.json.gz" > "$out/probes.json"
gzip -dc "$raw/holdout.json.gz" > "$out/holdout.json"
python -m harness.validation.v41_replay freeze "$out/probes.json" "$out/frozen.json"
python -m harness.validation.v41_replay score "$out/frozen.json" "$out/score.json" --holdout "$out/holdout.json"
python -m harness.validation.v41_replay publish "$out/frozen.json" "$out/profile.json" --holdout "$out/holdout.json"
gzip -dc "$report/frozen.json.gz" | cmp - "$out/frozen.json"
cmp "$report/score.json" "$out/score.json"
cmp data/profiles/b200/v41_replay_resource.json "$out/profile.json"
```

重新采集时使用空闲 B200 和相同软件环境。先冻结预测，再测量整图和无裁剪对照。

```bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1
out=$(mktemp -d)
python -m microbench.v41_replay probe "$out/probes.json"
python -m harness.validation.v41_replay freeze "$out/probes.json" "$out/frozen.json"
python -m microbench.v41_replay holdout "$out/holdout.json" --frozen "$out/frozen.json"
python -m harness.validation.v41_replay score "$out/frozen.json" "$out/score.json" --holdout "$out/holdout.json"
```
