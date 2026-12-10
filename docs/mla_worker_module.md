# DeepSeek-V3 MLA 在本机 vLLM worker 中的执行路径

这条路径预测 B200 上 vLLM 0.32.0 默认编译后的 MLA 层 GPU 耗时。采集用真实 V1 worker、DeepSeek-V3 的 128 个头和完整 MLA 维度、单层合成权重。每次先预热同一形状，再用实际请求复测三次。批内请求在恢复调度前一起入队，逐条核对 scheduler 所执行的 batch 与 token 数。每条数据保留 kernel 时间线、后端、页大小和 CUDA Graph 启动次数。

计时从输入 GEMM 开始，到输出投影结束。模型其余部分的 CUDA kernel 保留在原始 worker 执行中，计时区间覆盖 attention 层 GPU 活动。居于输入 GEMM 之前的量化融合进 embedding 或上游归一化时，归上游。用 GPU 活动区间的并集计时，避免重复计算重叠 kernel，也避免把 profiler 下的设备空隙算作算子工作。报告同时记录首尾时间跨度。该测量适合推理仿真中的 MLA 算子，服务请求时延还包含批调度、通信及其他层。[采集入口](../harness/collect/mla_worker_module.py)

## 使用

```python
from attention_sim.paths.mla import shape_spec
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
