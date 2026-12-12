# B200 DeepSeek V4.1 单层 decode attention

资源入口 `predict` 的 `boundary="module"` 从本层 BF16 hidden states 计到 `wo_b` 输出，覆盖本机 vLLM 0.32、B200 TP1、FULL CUDA Graph、batch 1–32、单 token 和最长 8192 可见位置。投影采用 V4.1 Flash 的 hidden size 5120、Q LoRA rank 1280、64 个 attention head，以及 8 组 rank 1024 的输出投影。六层测试 worker 使用有限的测试权重，保留 vLLM 已创建的物理权重布局。整层测速使用同一原生 attention 层、实际 worker 页表和有限的测试历史。 [官方模型规格](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json)

```python
from attention_sim import Options, predict

prediction = predict({
    "family": "deepseek_v41",
    "boundary": "module",
    "execution": "vllm_worker",
    "compress_ratio": 2,
    "mode": "full",
    "requests": [
        {"id": "a", "past_tokens": 254},
        {"id": "b", "past_tokens": 255},
        {"id": "c", "past_tokens": 256},
    ],
}, options=Options(model="resource", trace=True))
```

三个请求按 4 行发射，只有 `b` 在 C2 Full 发布压缩记录。SWA 用 `compress_ratio=0`、`mode="swa"`。C1/C2 支持 Full 与 Reuse，C1 还支持 Reindex。可逐请求传入 `selected_indices`、`swa_pages` 和 `compressed_pages`。C1 Reindex 可传入 `candidate_blocks`，当前长度范围内完整候选表由可见长度确定。形状模式使用合成选区和页表。返回的时间线包含 stream、依赖与各段开始和结束时间。

## 执行与参数

1. 输入投影以 fused Q/KV 投影为主流。Full 同时生成压缩器输入和 index 权重，Reindex 同时生成 index 权重。普通 MXFP8 线性层使用 FlashInfer CuTe-DSL，压缩器的 KV/score 投影走 BF16 输入、FP32 输出。
2. Q/KV 规范化后，第一处分叉让 Q 投影和当前层 SWA 写入与压缩器的 ring 更新或池化并流。第二处分叉让主 KV 发布与 index K、index Q 准备并流。模型复用压缩器的单项服务，并按此处的实际依赖求关键路径。 [压缩写入模型](v41_compressor.md)
3. Full 和 Reindex 运行各自的 indexer。Reuse 直接读取已发布索引，局部 ID 到物理槽的映射仍属于 core。输出的反向 RoPE 和 MXFP8 量化在 MegaAttention 内完成，分组 `wo_a` 直接消费该布局，随后执行 `wo_b`。 [原生 attention 层](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/deepseek_v41/attention.py) · [复用和候选](v41_indexer.md)

校准只使用分项 CUDA Graph、带原生前序投影的 consumer 探针和同图并流对照。前序探针先执行上一轮的输出投影，再进入本轮实际准备和 core，分别提取各阶段 GPU 时间。带此前序的 core，使用已有热态档案的绝对误差中位数是 13.96 µs，使用冷态档案是 1.26 µs，因此整层复用冷态服务。40 个探针形状共产生 170 组分项记录，冻结 25 个新增非零标量。模型由此计入准备阶段约 4.93 µs 的额外等待、输出约 4.69 µs 的权重再读，以及 C2 闭组准备约 0.75 µs 的额外等待。冻结后的整层时间用于留出评分。 [固定档案](../data/profiles/b200/v41_module_resource.json)

## 本机实测

分项探针与留出测量均使用覆盖 32768 个位置的 RoPE 表。五组未插桩六层 worker trace 核对了真实图补齐、SWA 写入、MegaAttention 网格和输出投影顺序。独立留出集中每条路由 24 个样本，覆盖混合历史、压缩发布条件和 Top-K 饱和。保留原生 Top-K 的验证逐请求检查有效条数、范围和重复 ID，索引集合相同的重复重放另核对输出数值。

| 路径 | CUDA Graph P50 / P90 | 显著干预方向 |
| --- | ---: | ---: |
| SWA | 2.10% / 4.96% | 25/26 |
| C1 Full | 1.33% / 3.16% | 29/31 |
| C2 Full 只更新 ring | 1.50% / 3.65% | 29/33 |
| C2 Full 有发布 | 1.31% / 2.94% | 29/33 |
| C1 Reindex | 1.56% / 3.13% | 54/55 |
| C1 Reuse | 2.80% / 5.25% | 31/33 |
| C2 Reuse | 3.52% / 5.54% | 79/82 |

角色切换的显著方向为 120/120，上下文长度为 33/36，单独改变 batch 为 3/15。C2 闭组对准备阶段的影响在七对分项探针中为 0.61–2.21 µs。同 batch 的 16 对整层奇偶差异有 1 对超过噪声门槛，模型未能正确判定这对变化。整层耗时和总体方向均通过验收，batch 微调和 C2 奇偶变化的整层收益仍需更强证据。 [冻结评分](../reports/b200/resource/v41_module/score.json) · [本机 worker 归档](../data/raw/b200/resource/v41_module/worker.json.gz)

## 复算归档

```bash
raw=data/raw/b200/resource/v41_module
report=reports/b200/resource/v41_module
out=$(mktemp -d)
for artifact in worker probes holdout; do
    gzip -dc "$raw/$artifact.json.gz" > "$out/$artifact.json"
done
python -m harness.calibration.v41_worker_module \
    "$out/probes.json" "$out/worker.json" "$out/candidate.json"
python -m harness.validation.v41_worker_module freeze \
    "$out/candidate.json" "$out/probes.json" "$out/worker.json" "$out/frozen.json"
python -m harness.validation.v41_worker_module score \
    "$out/frozen.json" "$out/holdout.json" "$out/score.json"
python -m harness.validation.v41_worker_module publish \
    "$out/frozen.json" "$out/score.json" "$out/profile.json"
gzip -dc "$report/frozen.json.gz" | cmp - "$out/frozen.json"
cmp "$out/score.json" "$report/score.json"
cmp "$out/profile.json" data/profiles/b200/v41_module_resource.json
```
