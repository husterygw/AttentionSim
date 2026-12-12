# B200 DeepSeek V4.1 压缩缓存发布

`predict` 的 `boundary="compressor"` 从 Full 层准备好的 FP32 KV/score 开始，预测到 NVFP4 主 KV 和 FP8 index K 均可被消费。C1 只有 512 维 KV，逐 token 做 RMSNorm。C2 还带 512 维 score，每个有效 token 更新 8 行 FP32 ring，闭组时用逐维 softmax 权重合并当前和前一条 KV，再做 RMSNorm。两路写入从同一个 BF16 latent 分叉，分别写独立的页内数据区和 scale 区。RoPE 使用压缩组的首 token 位置。 [vLLM 压缩器](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/deepseek_v41/compressor.py) · [原生并流](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/deepseek_v41/attention.py)

```mermaid
flowchart LR
    raw["FP32 KV / score"] --> save["更新 ring · 池化 · RMSNorm"]
    save --> main["辅助流 · RoPE · NVFP4 主 KV 写入"]
    save --> wk["主流 · BF16 wk 512 → 128"]
    wk --> idx["RMSNorm · RoPE · FP8 index K 写入"]
    main --> join["两路发布完成"]
    idx --> join
    join --> topk["Indexer · Top-K"]
    topk --> attention["物理槽映射 · MegaAttention"]
```

### 发射、有效写入与耗时

- 请求已有 `past_tokens=P` 时，可见压缩记录为 `(P+1)//ratio`。C1 每步写记录 `P`。C2 在 P 为奇数时写记录 `P//2`，P 为偶数时只更新 ring。CUDA Graph 的 `wk` 和两路 paged writer 仍按捕获行数发射，writer 通过槽位和闭组谓词决定实际写入。C2 ring 的 padding 请求区间为空，槽位缓冲尾部可保留上次内容。
- ring 按请求分配，C2 每有效行保存 4096 B，闭组读取前一行。主 KV 每次发布写 288 B。index K 写 132 B，其中 4 B 是一个 FP32 量化 scale。两路分页绑定步长均为 80,896 B，C1/C2 的页有效行数分别为 128/64。返回的流量是由工作量推导的有效读写与发射字节，片外流量需结合实际驻留另行观测。 [本机 worker 归档](../data/raw/b200/resource/v41_compressor/worker.json.gz)
- 部分阶段较短，保存阶段的额外工作由 ring 读写与池化解释。两路写入按 CUDA stream 依赖求关键路径，使用独立探针估计短图的交接成本。BF16 `wk` 以已发射行数分派，1 和 17–32 行走 `nvjet`，2–16 行走 cuBLAS 选中的 CUTLASS kernel。现有 GemmSim BF16 profile 的通用预测约 3.28 µs，匹配的常驻原生分项约为 2.53 和 3.77 µs。本档案冻结这两种实测服务。 [固定参数与 GemmSim 对照](../data/profiles/b200/v41_compressor_resource.json)

### 调用

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v41",
    "boundary": "compressor",
    "compress_ratio": 2,
    "execution": "vllm_worker",
    "requests": [
        {"id": "a", "past_tokens": 254},
        {"id": "b", "past_tokens": 255},
        {"id": "c", "past_tokens": 256},
    ],
}, options=Options(model="resource", trace=True))
```

上述请求按 4 行发射，只有 `b` 发布。默认 `execution="prepared"` 按真实输入行数发射。`vllm_worker` 应用已核对的 FULL 图批量补齐，服务仍表示准备态发布边界。固定档案面向本地 vLLM 0.32、B200 TP1、热重放、单 token、batch 1–32、可见长度不超过 8192。上游投影、当前层 SWA 写入和整层并流属于更外层的边界。

### 本机实测

未插桩 worker 重放核对分派、实际并流和 padding。另在相同请求上填充目标槽，用字节变化确认主 KV、index K 和 ring 的实际写入。独立数值参考核对池化、RMSNorm、RoPE、主缓存 NVFP4 以及 index K 的 FP8 编码。组合图直接共享原生物理缓存，C2 未闭组时还检查下游能读取上一条已发布记录。

99 组独立微基准冻结了 13 个推理非零系数。另有 1 个串行图交接值用于干预对照。三个分组各有 24 个独立形状，各取 12 个形状验证发布、indexer 与 core 的组合图。

| 路径 | 发布 P50 / P90 | 发布 + indexer + core P50 / P90 | 显著干预方向 |
| --- | ---: | ---: | ---: |
| C1 发布 | 1.63% / 16.37% | 3.64% / 6.33% | 24/24 |
| C2 只更新 ring | 1.73% / 8.93% | 5.22% / 10.39% | 31/31 |
| C2 有发布 | 3.19% / 6.30% | 6.02% / 8.79% | 31/31 |

七组真实 worker 对照包含 70 个有效请求行，C1 发布 70 条，C2 更新 70 条 ring 并发布 52 条。17→24 行补齐组的 padding 无压缩槽，也无有效 ring 更新区间。独立探针上的八组 C2 奇偶配对中，闭组增加 1.03–1.53 µs，方向均判对。72 组串行与并流对照中有 70 组超过噪声门槛，方向全部判对。C1 的单行发布仍有高估，最差一个样本预测 6.66 µs、实测 5.50 µs。 [冻结留出评分](../reports/b200/resource/v41_compressor/score.json) · [实测与数值证据](../data/raw/b200/resource/v41_compressor/holdout.json.gz)

### 复算归档

校准复算需要可导入本地 GemmSim，以重建档案内的 BF16 对照。预测时直接读取固定档案。

```bash
raw=data/raw/b200/resource/v41_compressor
report=reports/b200/resource/v41_compressor
out=$(mktemp -d)
for artifact in worker probes holdout; do
    gzip -dc "$raw/$artifact.json.gz" > "$out/$artifact.json"
done
python -m harness.calibration.v41_compressor \
    "$out/worker.json" "$out/probes.json" "$out/candidate.json"
python -m harness.validation.v41_compressor freeze \
    "$out/candidate.json" "$out/worker.json" "$out/probes.json" "$out/frozen.json"
python -m harness.validation.v41_compressor score \
    "$out/frozen.json" "$out/holdout.json" "$out/score.json"
python -m harness.validation.v41_compressor publish \
    "$out/frozen.json" "$out/score.json" "$out/profile.json"
gzip -dc "$report/frozen.json.gz" | cmp - "$out/frozen.json"
cmp "$out/score.json" "$report/score.json"
cmp "$out/profile.json" data/profiles/b200/v41_compressor_resource.json
```
