# DeepSeek-V3 MLA 在本机 vLLM worker 中的执行路径

这条路径预测 B200 上 vLLM 0.32.0 默认编译后的 MLA 层 GPU 耗时。采集用真实 V1 worker、DeepSeek-V3 的 128 个头和完整 MLA 维度、单层合成权重。每次先预热同一形状，再用实际请求复测三次。批内请求在恢复调度前一起入队，逐条核对 scheduler 所执行的 batch 与 token 数。每条数据保留 kernel 时间线、后端、页大小和 CUDA Graph 启动次数。

计时从输入 GEMM 开始，到输出投影结束。模型其余部分的 CUDA kernel 保留在原始 worker 执行中，计时区间覆盖 attention 层 GPU 活动。居于输入 GEMM 之前的量化融合进 embedding 或上游归一化时，归上游。用 GPU 活动区间的并集计时，避免重复计算重叠 kernel，也避免把 profiler 下的设备空隙算作算子工作。报告同时记录首尾时间跨度。该测量适合推理仿真中的 MLA 算子，服务请求时延还包含批调度、通信及其他层。[采集入口](../harness/collect/mla_worker_module.py)

## 使用

```python
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict

work = dict(
    shape_spec(4, 128, 512),
    boundary="module",
    execution="vllm_worker",
    kv_dtype="fp8",
    projection_dtype="fp8_block",
)
b200 = predict(work)
dv105 = predict(dict(work, target_spec="dv105"))
```

B200 返回阶段耗时、后端、32-token KV 页和 8192-token graph 捕获上界。支持 TP1、等长私有页、首次 prefill 和单 token decode，最多 32 个请求及 8192 个批内有效 KV token。默认 BF16 query prefill 使用 `FLASH_ATTN`。显式 FP8 query prefill 使用 `TRTLLM_RAGGED`。两种 KV 精度的 decode 使用 `FLASHINFER_MLA`。B300、DV100P、DV105 使用相同软件分派假设，目标资源缩放用于同架构情景估计。现有独立层的调用方式见[独立层验收](mla_acceptance.md)。

## 参数从哪里来

- **融合前处理。** 执行图把 Q/KV RMSNorm 降为一个 Triton 归约 kernel。RoPE 索引、旋转和相邻复制按融合边界核算。独立编译原语和 prefill 输出复制分别使用固定启动成本及每元素成本。
- **32-token decode 页。** worker 捕获 FULL graph 时依据服务的 `max_model_len` 选择 kernel，实际序列长度仍约束重放时需处理的 token。原语采用相同的 8192 上界，用实际页访问规模解释不同 batch 和长度。测量包含主 attention 与实际触发的归约 kernel。早期模型合并主 kernel 与归约，本页的 decode 校准将两段独立建模。
- **投影。** 权重工作集相对 L2 的大小区分驻留与片外流量。BF16、NVFP4 的随 token 变化部分来自 GEMM-Sim。FP8 block 的本机 DeepGEMM 原语上，按 FLOP 数建模的留一 P50/P90 为 13.1%/30.1%，优于复用通用 GEMM-Sim 曲线的 18.0%/41.2%，因此使用相同参数个数的 FLOP 模型。校准只读取 305 个独立原语配置。[固定参数](../data/profiles/b200/mla_worker_module.json) · [原语测量](../data/raw/b200/mla/worker_module_primitives.json)

## Decode 的输出投影和归约

输出投影分为激活量化与 GEMM 两段。激活来自真实 V-up 输出。FP8 block 用 DeepGEMM 的输入量化和预量化 GEMM，NVFP4 用 FlashInfer CuTe-DSL 对应的 FP4 量化与 GEMM。校准分别计时单权重热重放、两倍 L2 工作集驱逐和执行输入投影、Q 投影、V-up 后的输出投影。采用第三种条件拟合服务时间。例如在 B=2，FP8 block 的 GEMM 约为 24.83 µs，驱逐对照约为 31.49 µs；NVFP4 对应为 14.02 µs 和 18.56 µs。量化与 GEMM 独立入账，原有整段输出投影估计在量化 decode 路径由这两项替换。

对 32-token 页和 8192-token graph 捕获上界，单独核对 FlashInfer kernel 名。在当前 H=128 路径，batch 1–2 使用内部归约，batch 3 起使用带独立归约的 kernel。主 kernel 使用按页取整的有效 KV 字节数，独立归约按 partial 输出及最终输出字节数计时。独立原语覆盖 KV=31/32/33、长 KV 和分派边界，共 204 组主核与归约几何，各做一次热和条件化测量，另有 24 个投影原语配置。B300 和 DV 系列按相同分派缩放工作量，用目标 L2 和显存带宽处理额外片外访问。[原语计时](../data/raw/b200/mla/worker_decode_primitives.json) · [decode 固定参数](../data/profiles/b200/mla_worker_decode.json)

## B200 独立验收

### BF16 absorbed decode 资源模型

资源路径使用本机 vLLM 0.32.0 的 `FLASHINFER_MLA`，固定 B200、TP1、128 个 Q 头、BF16 Q/KV、32-token 私有页及 8192-token 捕获上界。每个请求单 token decode，批内长度相等，`B × KV ≤ 8192`。原生 worker 用 scheduler 的实际页表和最终 decode graph 做匹配。诊断中实际 B=3 补到 graph B=4，归并也随 B=4 的 kernel 分派。已验收的资源接口覆盖 B=1、2、4、8、16、32。[本机分派与页表](../data/raw/b200/resource/worker_mla/native_dispatch.json)

| Graph batch | 主核分派 | Q/KV tile | KV 分片预留数 |
| ---: | --- | --- | ---: |
| 1 | 256 维 V 分块，归并在主核内 | 16 / 256 | 9 |
| 2 | 512 维 V，归并在主核内 | 16 / 256 | 9 |
| 4、8、16、32 | 2 CTA 合作，独立归并 | 64 / 128 | 18、9、4、2 |

一个 BF16 latent 行由 512 维内容和 64 维 RoPE 组成，页占 36 KiB。QK 使用 576 维，PV 使用 512 维，两段共享 latent KV。模型分别报告逻辑 FLOPs 和已发射的 Tensor FLOPs，按实际启用分片计中间结果工作量。以 B=1、KV 从 2304 增至 2305 为例，预留和启用分片仍为 9，主核跨过一轮 KV tile 后，发射 tile 从 9 增至 18。B=2 的同一边界也由硬件计数器确认。[Tensor 与缓存计数器](../data/raw/b200/resource/worker_mla/counters.json) · [跨轮发射对照](../data/raw/b200/resource/worker_mla/issued_tail_probe.json)

资源图依次计入首 tile 复合开销、页表与首读就绪，随后重叠 HBM、L2 和 Tensor/在线归一化的稳态服务。短 KV 下，内部归并的冷态复合就绪开销约为 10–13 µs，独立归并路线约为 1 µs。这些差值由同一 CUDA Graph 内的只读驱逐对照校准。独立归并作为后继 kernel，按启用分片读取 BF16 partial O 与两项 FP32 softmax 统计量，再写出 512 维 BF16 latent 输出。归并阶段也使用单独测得的执行前序差值。[独立回放与数值验证](../data/raw/b200/resource/worker_mla/cache_probe.json.gz) · [资源实现](../attention_sim/paths/mla/worker_bf16.py)

```python
from attention_sim import Options, predict

options = Options(model="resource", trace=True)
spec = {
    "family": "mla",
    "execution": "vllm_worker",
    "requests": [{"id": "r0", "query_tokens": 1, "past_tokens": 1023}],
}
core = predict(spec, options=options)
writer = predict({**spec, "boundary": "kv_update"}, options=options)
```

`main_us` 和 `merge_us` 分别对应主核与可见归并。`kv_update` 单独估计 `concat_and_cache_mla`，每请求写一个 latent 行即 1152 B。Q absorb、V-up 和输出投影使用本页既有的整层计时模型。默认 `after_kv_write` 对应本机 worker。`warm` 和 `cold` 对应独立缓存对照。提供 `requests[].pages` 时须给出请求的完整私有页表。共用页、FP8 和跨设备预测仍属于后续资源验证范围。

确认轮按 `ops_simu` 的形状分布冻结了 24 个新 shape，每个 shape 在本机 worker 上测三次。72 次都匹配原生页表、启动网格和 kernel。用同一批 GPU 活动时间比较新资源模型和旧 worker 模型的对应阶段。[逐例评分](../reports/b200/resource/worker_mla/score.json)

| 边界 | Shape 数 | 资源模型 P50 / P90 | 旧 worker 模型 P50 / P90 |
| --- | ---: | ---: | ---: |
| 主核 | 24 | 2.97% / 7.72% | 4.95% / 31.77% |
| Core，含可见归并 | 24 | 4.19% / 7.77% | 13.56% / 31.77% |
| 可见归并 | 16 | 6.52% / 17.61% | 12.29% / 45.93% |
| KV 写入 | 24 | 25.87% / 29.36% | 独立诊断 |

确认轮的缓存方向为 **23/23**，分派方向为 **6/6**。例如 KV=483 时，B=2→4 改用独立归并，core 实测从 24.64 µs 降到 13.25 µs，模型预测从 26.02 µs 降到 13.76 µs。31/32/33 和 63/64/65 的页边界对照核对了页数变化，耗时差落在测量噪声内。KV 写入的 P50 仍高于 15%，返回 `detached_writer_diagnostic`。[页边界独立对照](../data/raw/b200/resource/worker_mla/page_boundary_probe.json) · [固定参数](../data/profiles/b200/worker_mla_decode.json)

在源码目录复算确认轮的预测、评分和发布参数。GPU 重采用同一验证模块的 `native` 和 `controls` 子命令。

```bash
raw=data/raw/b200/resource/worker_mla
out=$(mktemp -d)
python -m harness.calibration.worker_mla build \
  "$raw/cache_probe.json" "$raw/counters.json" "$raw/native_dispatch.json" "$out/candidate.json"
python -m harness.validation.worker_mla freeze \
  "$out/candidate.json" "$raw/cache_probe.json" "$raw/native_dispatch.json" "$out/frozen.json" --confirmation
python -m harness.validation.worker_mla score \
  "$out/frozen.json" "$raw/native.json" "$raw/controls.json" "$out/score.json"
python -m harness.validation.worker_mla publish \
  "$out/frozen.json" "$out/score.json" "$out/worker_mla_decode.json"
```

### 既有整层验收

此前的 prefill 面板有 216 条计时。新一轮先锁定 24 个 decode 几何，再冻结模型预测并采集六组共 144 条本机实测。新形状从 `ops_simu` 的长度档选取相邻整数，与此前 worker 面板和本轮校准几何分离。decode 六组均达到 P50 < 15%、P90 < 30%，144 条实测的归约分派都与预测匹配。[新 decode 冻结预测](../reports/b200/mla/worker_decode_frozen.json) · [逐组评分](../reports/b200/mla/worker_decode_score.json) · [GPU 时间线](../data/raw/b200/mla/worker_decode_holdout.json.gz)

| 本机 worker 阶段 | 实测配置数 | GPU 活动耗时误差 P50 / P90 | 达标分组 |
|---|---:|---:|---:|
| 首次 prefill，含 FP8 query | 216 | 5.15% / 14.60% | 9/9 |
| 旧 decode 验收，修正前 | 144 | 17.16% / 23.87% | 2/6 |
| 旧 decode 验收，修正后回放 | 144 | 6.72% / 12.12% | 6/6 |
| 新 decode 独立验收 | 144 | 7.07% / 12.53% | 6/6 |

以 BF16 投影为对照，对实际耗时差至少 10% 的配对，decode 切换 FP8 block 判对 35/41（85.37%），切换 NVFP4 判对 48/48。新面板的残差中位方向仍是低估。各组最差形状的 kernel 归因保留在报告中。旧面板案例 B=2、可见 KV=1024、BF16 KV 加 FP8 block 投影，实测 99.58 µs，预测从 71.52 µs 提高到 89.01 µs。[新 decode 评分](../reports/b200/mla/worker_decode_score.json) · [旧面板回放](../reports/b200/mla/worker_decode_regression_score.json)

prefill 的首尾时间跨度中位数约为 GPU 活动耗时的 2.01 倍，旧 decode 面板约为 1.004 倍。带 profiler 的首尾跨度保留在评分中。GPU 活动验收用于算子分项计时，生产服务的 TTFT、TPOT 由实际请求与调度测量验证。

同架构情景示例采用 B=4、H=128、可见 KV=512、FP8 KV 和 FP8 block 投影。B200 点估计 81.52 µs，B300 同软件路径点估计 81.39 µs，DV100P 区间 94.75–220.22 µs，DV105 区间 144.94–541.53 µs。B300 暂无同口径 worker 实测，旧版归档仅作参考。

## 复现

本机有 vLLM 0.32.0 和 B200 时，从工程根目录采集任一个精度组合。三种投影是 `bf16`、`fp8_block`、`nvfp4`。两种缓存是 `bf16` 和 `fp8`。用 prefill 旧验收面板时，加 `--compute fp8` 并选 FP8 KV 可采 FP8 query prefill。

```bash
CUDA_VISIBLE_DEVICES=0 python -m harness.collect.mla_worker_module \
  reports/b200/mla/worker_decode_frozen.json outputs/mla-worker/bf16-fp8 \
  --gemm bf16 --cache fp8 --cache-bytes 536870912
python -m harness.reproduce profiles outputs/mla-worker-profiles
python -m harness.reproduce scores outputs/mla-worker-scores
```
