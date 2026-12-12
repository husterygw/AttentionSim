# B200 DeepSeek V4.1 Full、Reindex 与 Reuse

V4.1 将压缩 KV 和 Top-K 索引交给不同的层生产。后续层通过模型配置查找最近的生产层。主 KV 的页表和索引版本随层传递，窗口 KV 继续由当前层访问。资源入口 `boundary="indexer"` 从准备好的 FP8 index Q、权重和可见的分页 index K 开始计时，到请求的局部 Top-K 写完结束。压缩器、index K 写入、Q 投影和量化属于此边界上游。可把原生或外部提供的 Top-K ID 和压缩页表传给 [MegaAttention core](v41_decode.md)。 [vLLM 配置和层选择](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/deepseek_v41/attention.py)

| 层角色 | 压缩 KV 与索引状态 | 计入的 indexer 工作 |
| --- | --- | --- |
| C2 Full | 生产 KV、index K 和 Top-K | 清空输出、分页密集打分、最终 Top-K |
| C1 Full 候选源 | 生产 KV、index K、候选块和 Top-K | 另在最终 Top-K 前发布候选块 |
| C1 Reindex | 沿用 C1 的主 KV、index K 和候选块，发布新的 Top-K | 重新密集打分、应用候选块掩码、最终 Top-K |
| C1/C2 Reuse | 引用当前可见的 Top-K | 无 indexer kernel。后续映射和融合 core 仍会执行 |

C1 候选块按块内最大分数选取，并保留最新的可见块。每块 8 个位置，容量 2048 块。Reindex 可以选中上游最终 Top-K 之外的 token，合法范围是上游候选块与当前可见位置的交集。前 16,384 个压缩位置内，每个可见块都能进入候选表。长度 16,385 时有 2049 块，掩码开始排除位置。默认路径先跑 DeepGEMM FP8 paged MQA logits，再应用掩码。候选筛选改变选择域，打分仍扫描全部可见的压缩记录。 [原生 mask/Top-K 顺序](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/sparse_attn_indexer.py) · [V4.1 Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json)

`StateStore` 继续用独立的 main 和 index epoch。Full 可发布一组版本化候选块。Reindex 验证请求、共享组、生产版本和块内约束，然后保留 main epoch 并生成新 index epoch。Reuse 引用有效索引版本。事务只提交已接受的前缀，拒绝的候选与索引随事务失效。现有状态回放可用 `candidate_blocks` 与 `candidate_block_size` 开启块语义。

## 用法与资源模型

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v41",
    "boundary": "indexer",
    "compress_ratio": 1,
    "mode": "reindex",
    "requests": [{
        "id": "request-0",
        "past_tokens": 1023,
        "candidate_blocks": list(range(128)),
    }],
}, options=Options(model="resource", trace=True))
```

`mode="full"` 由形状推导工作量。`mode="reuse"` 逐请求接收 `selected_indices` 并返回同一组索引，校验有效条数及可见范围。测速使用已准备好的单 token CUDA Graph，覆盖 batch 1–32、24,576 token 的固定 logits 配置、32 个 index heads 和热驻留。C1/C2 每个 index K 页分别放置 128/64 条记录，每条为 128 B E4M3 和 4 B scale，worker 的物理页 stride 为 80,896 B。报告给出有效打分 FLOPs、扫描工作量、logits 和候选工作区以及阶段耗时。

Full 层的上游写缓存可用 `boundary="compressor"` 单独预测。两路发布和本页 indexer 也已在同一张原生图中验证。 [压缩写入及组合实测](v41_compressor.md)

模型用 151 个独立探针冻结 11 个非零标量。清空 1 个，扫描 2 个，候选发布和掩码各 2 个，cooperative Top-K 4 个。扫描复用 SM100 页和 split 几何，每个调度 split 包含 256 个压缩位置。当前热态探针用固定段和超出首波的 split 解释扫描时间，L2 耗时项系数为零。Top-K 复用同一个 cluster 分派，按是否超过 512 和 16,384 个位置计不同工作段。C1 的候选发布包含块内最大值、PyTorch 块级选择和写候选，末尾还有单独的 token Top-K。 [固定参数](../data/profiles/b200/v41_indexer_resource.json)

## 本机验收与复现

本机 vLLM 0.32 在 B200 TP1 的六层图上执行 SWA、C2 Full、C2 Reuse、C1 Full、C1 Reindex 和 C1 Reuse。未插桩的图用于核对 kernel 顺序。另捕获带逐层快照的 FULL 图，在下游覆盖缓冲区前核对局部 ID 和候选块。准备态耗时使用独立形状、未插桩原生算子和 CUDA Graph 事件。

| 路径 | Indexer 形状 | Indexer P50 / P90 | Indexer + core 形状 | 组合 P50 / P90 | 显著方向 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 Full | 24 | 2.87% / 8.20% | 20 | 2.89% / 6.62% | 10/10 |
| C1 Full | 24 | 1.15% / 15.90% | 20 | 1.86% / 3.32% | 10/10 |
| C1 Reindex | 24 | 4.97% / 9.31% | 20 | 1.43% / 7.48% | 10/10 |

每个分组有六对上下文增长和四对同形状复用干预。两路 Reuse 在三个 worker 批量中读取了对应生产者的相同 ID，且均未发射 indexer kernel。B=8 的 C1 Reindex 共选出 897 个上游最终 Top-K 中没有的合法 ID。独立 FP64 打分对照的最大绝对误差为约 \(1.08\times10^{-6}\)。组合图直接把该步输出缓冲区交给真实物理槽映射，抽样核对 MXFP8 输出。 [评分与逐组干预](../reports/b200/resource/v41_indexer/score.json) · [worker 归档](../data/raw/b200/resource/v41_indexer/worker.json.gz)

独立 indexer 实测中，C1 Reindex 在长度 16,383、16,384、16,385 的每请求可选位置数分别为 16,383、16,384、16,377。C1 Full 的长上下文发布耗时波动较大，最差样本实测 43.01 µs、预测 53.53 µs。六层 worker 在完整 RoPE 表、受控的测试专家权重下已连续验证到可见长度 16,385。跨过容量边界时，Reindex 仍只从 Full 发布的 2,048 个候选块选择，Reuse 读取相同的 512 个 ID。[跨层状态与非有限 logits 对照](m7.md#状态一致性与适用边界) [本机留出数据](../data/raw/b200/resource/v41_indexer/holdout.json.gz)

```bash
raw=data/raw/b200/resource/v41_indexer
report=reports/b200/resource/v41_indexer
out=$(mktemp -d)
for artifact in probes worker holdout; do
    gzip -dc "$raw/$artifact.json.gz" > "$out/$artifact.json"
done
python -m harness.calibration.v41_indexer \
    "$out/probes.json" "$out/worker.json" "$out/candidate.json"
python -m harness.validation.v41_indexer freeze \
    "$out/candidate.json" "$out/probes.json" "$out/worker.json" "$out/frozen.json"
python -m harness.validation.v41_indexer score \
    "$out/frozen.json" "$out/holdout.json" "$out/score.json"
python -m harness.validation.v41_indexer publish \
    "$out/frozen.json" "$out/score.json" "$out/profile.json"
gzip -dc "$report/frozen.json.gz" | cmp - "$out/frozen.json"
cmp "$out/score.json" "$report/score.json"
cmp "$out/profile.json" data/profiles/b200/v41_indexer_resource.json
```
