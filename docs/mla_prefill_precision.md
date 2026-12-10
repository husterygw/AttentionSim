# B200 MLA 首次 prefill 的计算精度和 cache 精度

每条请求从零历史开始，一次输入多个 token。attention 读取当前 prompt 的 expanded Q/K/V；写入的 576 维 latent cache 供后续 decode 使用。因此，首次 prefill 中把 cache 从 BF16 改为 E4M3，可以将写入的 latent 数据量减半，而当前 prompt 的 attention core 仍可使用 BF16。这与 absorbed decode 反复读取历史 cache 的情况不同。

## 从输入到耗时

| 输入选择 | 本机 vLLM 路径 | CPU 模型 |
|---|---|---|
| BF16 计算，BF16 cache | 默认 FA4；使用 BF16 写入 cache | 已校准的 BF16 core，加 BF16 写入 |
| BF16 计算，E4M3 cache | 默认 FA4；当前 token 的 latent 按静态 scale 量化写入 | 同一 BF16 core，加 E4M3 写入 |
| E4M3 计算，E4M3 cache | 显式启用 prefill query 量化并选 TRTLLM_RAGGED；将 expanded Q、K、V 分别转换为 E4M3，再调用 FlashInfer ragged attention，输出 BF16 | FP8 ragged core，加 Q/K/V 转换和 E4M3 写入 |

`prefill_compute_dtype` 和 `kv_dtype` 默认均为 `bf16`，E4M3 可写作 `fp8` 或 `fp8_e4m3`。在 vLLM 中仅设置 cache 精度即可使用第二条路径，第三条路径还依赖支持量化的 prefill backend。三条路径从相同的 expanded Q/K/V 和待写入 latent 开始。Q/K 宽 192，BF16 的 V 是 head stride 256 的 128 维 view；转换后的 V 连续。Q/K/V 遵循本机算子的直接类型转换，latent 写入单独使用 cache scale。

对长度 Q、每请求 H 个头的 B 条请求，实测 ragged kernel 的 grid 为 `[ceil(Q/256), H, B]`。每个 CTA 处理一块 query，以 128 个 key 为单位扫描该块可见的因果前缀，在同一个 kernel 内计算 QK、在线 softmax 和 PV。这条路径每次调用观察到一次 kernel launch。CPU 计算实际发出的 KV tile 总数、工作波数和最后一波的剩余工作，并用操作数字节数描述访存量。单个和多个 Q 块分别校准，SM 分配为近似。服务系数来自 212 个 Q、K 长度不相等的独立矩形探针。31 个独立准备阶段探针分别测三次类型转换的合计时间和两种 cache 写入时间。运行时从固定 profile 读取参数。[固定参数](../data/profiles/b200/mla_ragged.json) · [微基准样本](../data/raw/b200/mla/ragged_primitives.json)

`boundary=core` 从所选精度的 Q/K/V 已准备好开始；`prepare_core` 加上所需类型转换；`total` 再计入当步所有新 token 的 cache 写入。三组边界均返回在 `boundary_us` 中。投影 GEMM、RoPE 和服务调度位于这些边界之外。示例为 B=1、H=8、Q=1024，FP8 计算与 FP8 cache 的预测 core 为 18.35 µs，total 为 30.37 µs。[示例](../configs/cases/mla_fp8_prefill.json)

## 同卡配对结果

从 ops_simu 的 B200 DeepSeek-V3 context 表中按配置和 shape 筛选，每种配置均有 2,712 行、904 个不同首次 prefill 形状。另有 72 个单 token 形状走 decode。校准前锁定此前 BF16 确认集的 48 个共同形状；全部预测冻结后，在本机 B200 GPU2 上按形状轮换三种模式的测量顺序。实测使用 vLLM 0.32.0、FlashInfer 0.7.0.post1、热 CUDA Graph，每个边界直接计时七组并取中位数。每个加速比先对同一形状、同一边界取 BF16 实测耗时除以被比较配置耗时，再跨形状取中位数。[形状清单](../configs/suites/mla/prefill_precision.json) · [冻结预测](../reports/b200/mla/prefill_precision_frozen.json) · [原始 GPU 采样与轨迹](../data/raw/b200/mla/prefill_precision_holdout.json)

| 计算 / cache | core 误差 P50 / P90 | 转换加 core 误差 P50 / P90 | total 误差 P50 / P90 | 实测 core / total 加速比 |
|---|---:|---:|---:|---:|
| BF16 / BF16 | 4.92% / 13.88% | 6.23% / 14.25% | 5.35% / 18.35% | 1.00× / 1.00× |
| BF16 / E4M3 | 6.72% / 15.45% | 7.00% / 15.07% | 6.50% / 19.77% | 1.00× / 0.99× |
| E4M3 / E4M3 | 5.24% / 11.17% | 4.61% / 12.06% | 4.81% / 13.01% | 1.03× / 0.69× |

以 B=1、H=8、Q=4096 为例，FP8 core 实测 55.26 µs，BF16 为 58.30 µs。加入 Q/K/V 转换后，FP8 为 72.75 µs；再加入 cache 写入为 84.63 µs，BF16 同边界为 68.50 µs。48 个形状中有 30 个在 FP8 core 上更快，包含全部准备操作后有 4 个更快。模型对 FP8 total 加速比的预测中位数为 0.75×，逐形状加速比误差 P50/P90 为 7.16%/11.36%。

| Prompt 长度 | 数量 | E4M3 core 误差 P50 / P90 | E4M3 total 误差 P50 / P90 | 实测 total 加速比中位数 |
|---|---:|---:|---:|---:|
| 2–256 | 23 | 5.99% / 12.65% | 7.96% / 16.87% | 0.62× |
| 257–4096 | 15 | 2.48% / 6.41% | 3.89% / 8.79% | 0.73× |
| 4097 及以上 | 10 | 6.07% / 10.06% | 3.23% / 5.23% | 0.97× |

48 个 FP8 计算实例的 kernel 与预测 grid 全部匹配。三种配置各抽检了 44,544 个输出元素，与按 **实际输入精度** 计算的 FP64 参考值比较，全部通过预设容差。FP8 total 的最大误差出现在 B=256、H=1、Q=128，预测 100.85 µs，实测 144.05 µs，低估约 30%。验证范围为 B200 上均匀、无历史的首次 prefill。[逐形状评分](../reports/b200/mla/prefill_precision_score.json)

## 复现

工程根目录下运行。前两条复算命令只使用 CPU 和仓库中保存的原始样本。

```bash
python -m harness.reproduce profiles outputs/rebuilt
python -m harness.reproduce scores outputs/replayed
attention-sim predict --backend vllm --problem configs/cases/mla_fp8_prefill.json
```

重新校准与实测时，使用独占 B200 及新输出目录。

```bash
export CUDA_VISIBLE_DEVICES=2
d=$(mktemp -d)
python -m harness.collect.mla_prefill_precision_routes "$d/routes.json"
python -m microbench.mla_ragged "$d/primitives.json"
python -m harness.calibration.mla_ragged "$d/primitives.json" "$d/profile.json"
python -m harness.validation.mla_prefill_precision freeze "$d/frozen.json" --profile "$d/profile.json"
python -m harness.collect.mla_prefill_precision "$d/frozen.json" "$d/raw.json" "$d/checkpoints"
python -m harness.validation.mla_prefill_precision score "$d/frozen.json" "$d/raw.json" "$d/score.json"
```
