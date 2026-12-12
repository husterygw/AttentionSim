# B200 DeepSeek V4.1 decode 资源模型

`predict` 的 V4.1 core 边界从准备好的 BF16 Q、RoPE 位置、已发布的分页 KV 以及局部 Top-K ID 开始，到 MXFP8 输出与打包 scale 写完结束。C1/C2 的局部 ID 映射包含在这一边界中。本机 vLLM 0.32 默认 worker trace 显示三种层均调用 `FLASHMLA_MEGA_ATTN_DSV41`。默认 `execution="prepared"` 使用实际准备好的行数，`execution="vllm_worker"` 应用本次审计的 FULL graph 批量补齐规则。 [原生入口](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py) · [worker 证据](../data/raw/b200/resource/v41_decode/worker.json.gz)

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v41",
    "boundary": "core",
    "compress_ratio": 2,
    "execution": "vllm_worker",
    "requests": [
        {"id": "a", "past_tokens": 513},
        {"id": "b", "past_tokens": 2049},
        {"id": "c", "past_tokens": 127},
    ],
}, options=Options(model="resource", trace=True))
```

`compress_ratio=0/1/2` 分别选择 SWA、C1、C2。准备态档案覆盖 B200 TP1、64 头、单 token、batch 1–32、可见长度不超过 8192、窗口 128 和 Top-K 容量 512。默认热重放，`cache="cold"` 对应独立的缓存驱逐协议。压缩路径的请求可提供 `selected_indices`、`compressed_pages`，窗口可提供 `swa_pages`。页表按逻辑页 ID 排列，`-1` 可标记未访问的页。形状模式会生成可复现的私有页与 ID，结果返回 `index_source`。

需要把索引生产纳入预算时，可用同一入口的 `boundary="indexer"` 预测打分、候选发布或掩码和最终 Top-K。 [Full、Reindex 和 Reuse](v41_indexer.md)

## 从页布局到 GPU 工作量

| 池 | 物理页有效形状 | 单记录 | worker 绑定 stride |
| --- | --- | --- | --- |
| SWA | 32 行 | 512 B E4M3 数据 + 16 B UE8M0 scale | 80,896 B |
| C1 | 128 行 | 256 B E2M1 数据 + 32 B E4M3 scale | 80,896 B |
| C2 | 64 行 | 256 B E2M1 数据 + 32 B E4M3 scale | 80,896 B |

1. **还原逻辑记录和物理地址。** 请求有 P 个历史 token 时，窗口读取最后 `min(P+1,128)` 条；压缩层可从 `(P+1)//r` 条已发布记录中选择最多 512 条。分开计算有效字节、按 32 B sector 计的请求量、唯一读量、物理页及跨 tile 的页访问。每页先存各行数据，再存各行 scale。C1/C2 的映射和计数使用一个独立 Triton kernel。
2. **恢复融合核的发射量。** Head64 的 MegaAttention 每个图行启动一个 512-thread CTA，KV tile 宽 64。SWA 按有效长度取整，C1/C2 先按 128 个窗口槽安排 tile，再追加有效的压缩条目。图中补齐的行仍有发射开销。Q RoPE、KV 聚集和解包、BF16 QK/PV、同一 online softmax、输出反向 RoPE 和 MXFP8 量化在单个融合核中。18 个 Nsight 样本的 BF16 Tensor Core 发射量与铺块估算相差小于 1%。 [FlashMLA 固定源码](https://github.com/vllm-project/FlashMLA/blob/0eee43b12f034b657133cf2afca6a72ebb6efccf/csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh) · [计数器](../data/raw/b200/resource/v41_decode/counter_evidence.json)
3. **用分项微基准估计关键路径。** SWA 和同一实例化的 C1/C2 各校准固定段与最深 tile 链。链的服务时间与共享 L2 流量下限取较大值。冷态增加首读、低并发和共享 HBM 占用，并按压缩页访问计算额外暴露。索引映射沿用同一 kernel 的独立热、冷计时。312 个基本分项点和 48 个交替测量的索引布局对照共同用于冻结 11 个非零校准标量，分别为热态 4 个、冷态 5 个、映射 2 个。 [分项探针](../data/raw/b200/resource/v41_decode/probe.json.gz) · [固定档案](../data/profiles/b200/v41_decode_resource.json)

## 实测与复现

本地 B200 使用与 worker 同 stride、同网格的原生 CUDA Graph，逐请求核对局部 ID 到物理槽的映射和 padding。混合压缩页先按独立参考解包，再用 FP64 计算带 sink 的联合 softmax、输出反向 RoPE，并和实际 MXFP8 输出反量化结果对照。最终三组各 24 个独立形状，覆盖窗口边界、Top-K 饱和、混合历史长度及图批量补齐。V4.0 归档只提供 batch、历史长度的形状锚点。 [冻结预测](../reports/b200/resource/v41_decode/frozen.json.gz) · [本机观测](../data/raw/b200/resource/v41_decode/holdout.json.gz) · [评分](../reports/b200/resource/v41_decode/score.json)

| 路径 | 独立形状 | CUDA Graph P50 / P90 | CUPTI 时间跨度 P50 / P90 | 可区分方向 |
| --- | ---: | ---: | ---: | ---: |
| SWA | 24 | 5.02% / 7.02% | 2.89% / 6.00% | 12/12 |
| C1 | 24 | 1.69% / 3.73% | 2.63% / 6.44% | 11/11 |
| C2 | 24 | 2.24% / 3.66% | 3.35% / 7.27% | 12/12 |

三条路径均达到 P50 < 15%、P90 < 30%、可区分方向正确率 ≥ 85%。相同形状的 24 组驻留干预全部判对，驱逐缓存后增加约 9.5–16.9 µs。跨 tile 共 12 组，其中 11 组超过噪声门槛，方向全部判对。C1/C2 的 24 组页集中度对照在交替测量后均落在噪声门槛内，热态档案取零页集中度系数。192 个计时配置均通过抽样数值校验，余弦误差最大约 0.00040。 [干预与数值记录](../reports/b200/resource/v41_decode/score.json)

另有 24 个真实 worker 路由观测用于核对分派、绑定和批量补齐。将观测到的形状按冷态场景回算，SWA/C1/C2 的单层时间 P90 分别为 8.13%、14.18%、17.59%，热态场景为 59.07%、50.29%、52.60%。这组诊断缺少逐层实际选区和缓存驻留证据，模型输入也没有校准 worker 上的上游执行与争用。正式验收范围是 B200 单 token prepared core。 [worker 诊断](../reports/b200/resource/v41_decode/score.json)

```bash
raw=data/raw/b200/resource/v41_decode
report=reports/b200/resource/v41_decode
out=$(mktemp -d)
python -m harness.calibration.v41_decode_resource counters \
  "$raw/counters.csv" "$raw/counter_markers.txt" "$out/counters.json"
python -m harness.calibration.v41_decode_resource build \
  "$raw/probe.json" "$raw/worker.json" "$out/counters.json" "$out/candidate.json"
python -m harness.validation.v41_decode_resource freeze \
  "$out/candidate.json" "$raw/probe.json" "$raw/worker.json" "$out/counters.json" "$out/frozen.json"
python -m harness.validation.v41_decode_resource score \
  "$out/frozen.json" "$raw/holdout.json" "$raw/worker.json" "$out/score.json"
python -m harness.validation.v41_decode_resource publish \
  "$out/frozen.json" "$out/score.json" "$out/profile.json"
gzip -dc "$report/frozen.json.gz" | cmp - "$out/frozen.json"
cmp "$out/score.json" "$report/score.json"
cmp "$out/profile.json" data/profiles/b200/v41_decode_resource.json
```
