# B200 MLA 带历史 prefill 的 FP8 计算与 KV cache

同一批 48 个 B200 形状上，BF16 计算配 E4M3 cache 的完整 `forward_mha` 实测中位加速比为 1.00×。计算也改用 E4M3 后，中位加速比为 0.675×，48 个形状的完整 forward 均耗时更长。加速比按每个形状的 BF16 耗时除以相应 FP8 耗时计算。采样范围为单卡、均匀 batch、私有分页历史、BF16 投影权重及热 CUDA Graph。[逐形状计时、预测和加速比](../reports/b200/mla/chunk_precision_score.json)

## 选择精度与计时边界

`kv_dtype` 决定历史 cache 的存储精度，`prefill_compute_dtype` 决定 attention 计算精度。两者默认 BF16；FP8 可写为 `fp8` 或 `fp8_e4m3`。每步仍传入实际 `past_tokens` 和 `query_tokens`。一个 E4M3 latent cache 行占 576 字节，BF16 行占 1152 字节。

| 计算 / cache | 本机 vLLM 的历史处理 |
|---|---|
| BF16 / BF16 | gather 到 BF16 workspace，BF16 K/V 投影与拼接，FA4 attention |
| BF16 / E4M3 | 分页 gather 时按 cache scale 反量化到 BF16 workspace。后续展开、FA4 和归并复用 BF16 路径 |
| E4M3 / E4M3 | 显式启用 prefill query 量化并选择 TRTLLM_RAGGED。历史原始字节复制到 E4M3 workspace，512 维 latent 转 BF16 后进入投影，再把展开结果转回 E4M3 并拼接 K。新增部分做因果 attention，历史分段做非因果 attention；两者都产生 LSE，用于归并成 BF16 输出 |

`kv_scale` 默认 1。BF16 计算 + E4M3 cache 使用 0.25 通过了跨段参考验证。本机 vLLM 0.32.0 的 FP8 计算历史分支原样复制量化 cache，后续 BF16 投影输入转换未乘回 cache scale。在 B=1、H=4、P=193、Q=17 的双分段案例中，scale=1 通过数值对照；scale=0.25 时历史 gather 的输出逐字节等于存储值，首个抽检向量的 128 个元素有 125 个超差。因此这一组合对显式非单位 scale 返回 `status=unsupported`。这个限制针对带历史的本机计算路径。[数值诊断与连续追加结果](../data/raw/b200/mla/chunk_precision_holdout.json)

`core` 从已准备好各段 Q/K/V 开始，含 LSE 与归并。`forward_mha` 计入 gather、实际 K/V 投影、拼接与转换。`total` 再加当步 cache 写入。使用 CPU 接口的示例：

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/mla_fp8_chunk.json
```

## 校准和本地 B200 对照

固定原 BF16 的 48 个 (B,H,P,Q)，另取 112 个独立几何测量新增阶段，用 89 个校准、23 个留出验证。模型根据历史分段、Q256/K128 矩形 tile、SM 工作波数、访存量计算 FP8 历史 attention；因果部分复用首次 prefill 的模型并加 LSE 开销。投影复用 BF16 模型。7 项新增部件在留出集上分别达到 P50 ≤10%、P90 ≤20%，其中 FP8 历史非因果 attention 为 2.60% / 7.84%；原 BF16 历史 attention 为 11.86% / 21.38%。运行时加载固定参数。[微基准](../data/raw/b200/mla/chunk_precision_primitives.json) · [固定参数](../data/profiles/b200/mla_chunk_precision.json)

冻结全部预测后，在 GPU 2 上逐个形状轮换三种模式，同一形状复用随机种子。每个边界直接计时，7 组热 CUDA Graph 取中位数。三种配置各自的 48 个 shape 都通过数值抽检、历史分段与关键 kernel 顺序和 attention grid 核对。连续追加另用 Q=17、384、137 三轮验证 cache 内容及历史归并。[冻结预测](../reports/b200/mla/chunk_precision_frozen.json) · [本机实测和 trace](../data/raw/b200/mla/chunk_precision_holdout.json)

| 计算 / cache | core 误差 P50 / P90 | forward 误差 P50 / P90 | total 误差 P50 / P90 | forward 实测 / 预测中位加速比 |
|---|---:|---:|---:|---:|
| BF16 / BF16，同轮重测 | 4.24% / 16.42% | 9.42% / 17.88% | 9.29% / 17.36% | 1.00× / 1.00× |
| BF16 / E4M3 | 3.47% / 16.07% | 8.98% / 16.39% | 9.11% / 15.85% | 0.999× / 0.989× |
| E4M3 / E4M3 | 3.42% / 11.09% | 8.67% / 15.68% | 8.44% / 14.64% | 0.675× / 0.720× |

6 个多历史分段样本单列时，两种 FP8 配置的 forward P50/P90 分别为 **15.79% / 16.42%** 和 **9.45% / 11.86%**。仅压缩 cache 的子组中位误差仍高于 15%。FP8 计算时，4/48 个形状的 prepared core 比 BF16 快，计入输入准备和历史展开后，0/48 个形状的完整 forward 更快。[分组评分](../reports/b200/mla/chunk_precision_score.json)

## 时间花在哪里

下表取 B=1、H=4、P=8192、Q=512 的补充分阶段测量，单位为 µs。历史展开包含投影、拼接及该模式需要的类型转换。各阶段独立重放，完整 forward 另行直接计时。

| 阶段 | BF16 / BF16 | BF16 / E4M3 | E4M3 / E4M3 |
|---|---:|---:|---:|
| 历史 gather | 7.06 | 7.95 | 3.92 |
| 历史展开 | 22.41 | 22.34 | 41.04 |
| 历史 attention，含 LSE | 36.78 | 36.73 | 100.25 |
| 新增 attention，含 LSE | 13.70 | 13.63 | 15.28 |
| 完整 forward | 97.88 | 96.26 | 174.47 |

在这个小 batch、长历史的形状上，FP8 计算路径的原始 cache gather 节省约 3 µs，历史展开增加约 19 µs，历史 attention 增加约 63 µs。BF16 的 FA4 支持在 KV 维切分；当前 FP8 非因果 ragged kernel 的 grid 为 [2,4,1]，8 个 CTA 需要各自扫描长历史。这个样例说明两条后端路径的并行度和准备开销都会影响最终延迟。[分阶段样例](../data/raw/b200/mla/chunk_precision_example.json) · [全量 kernel 轨迹](../data/raw/b200/mla/chunk_precision_holdout.json)

## 复现

在工程根目录运行。前两条只需 CPU；重新采集需要与文中相同的 B200 后端环境。

```bash
python -m harness.reproduce profiles outputs/chunk-precision-profiles
python -m harness.reproduce scores outputs/chunk-precision-scores
python -m harness.validation.mla_chunk_precision freeze outputs/chunk-precision-lock.json
python -m harness.collect.mla_chunk_precision outputs/chunk-precision-lock.json outputs/chunk-precision-raw.json outputs/chunk-precision-checkpoints
python -m harness.validation.mla_chunk_precision score outputs/chunk-precision-score.json --lock outputs/chunk-precision-lock.json --raw outputs/chunk-precision-raw.json
```
