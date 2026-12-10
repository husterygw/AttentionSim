# B200 上的 FP8 MLA decode

从已完成 RoPE 的 Q 到每头 128 维输出的仿真见[含两次投影的 decode](mla_projected_decode.md)。

这条路径模拟 DeepSeek-V3 维度的单卡 absorbed MLA decode。每个请求生成一个 token，使用独占的 64-token 物理页。每个可见 token 在 cache 中存放 512 个 latent 元素和 64 个 RoPE 元素。BF16 每个 token 占 1,152 字节，E4M3 占 576 字节。score 计算和加权求和共用这份 cache。每个 head 的 latent 输出在两种路径中都是 512 个 BF16 元素。

| 调用边界 | FP8 | 同边界 BF16 对照 |
|---|---|---|
| `core` | 已拼接、量化的 Q 和 FP8 cache → `FlashInferMLAImpl.forward_mqa` | 已拼接的 BF16 Q 和 BF16 cache → 同一入口 |
| `q_core` | `_DecodeConcatQuantFP8` 拼接 512 维 absorbed Q 和 64 维 RoPE Q、按静态 scale 量化，再执行 core | 拼接这两段 BF16 Q，再执行 core |
| `total` | `do_kv_cache_update` 量化并写入每个请求的新 latent 和位置向量，再执行 `q_core` | 写入本步 BF16 cache，再执行 `q_core` |

Q 和 cache 各使用一个静态 per-tensor scale。计算 logits 时的因子为 `q_scale × k_scale / sqrt(192)`，加权求和时 V 使用 `k_scale`。实测使用两个不同的非单位 scale，通过参考计算检查当前写入的 token、Q 量化和 latent 输出。计时从 absorbed Q 分段与待写入的 latent 已准备好开始。投影 BMM、RoPE 计算、V-up 投影及服务调度属于上游或下游。

## 耗时如何得到

1. 由 batch、head 数、可见 KV 长度和 SM 数推导 tile、CTA 数、每个 CTA 的 KV 深度以及是否需要归并。校准直接固定 E4M3 输入、BF16 输出的 FlashInfer cubin，单独测首 tile、连续 tile、尾 tile 和多个工作组竞争时的服务时间。
2. 用共享物理页与每请求独占物理页的对照估计主循环暴露出来的额外读页耗时。独立探针以每页 36,864 字节读取 L2 或 HBM；主循环耗时还要满足读页带宽下限。发生 split 时，另计 BF16 部分输出与归一化统计量的发布和归并。
3. 独立测实际 vLLM 的 Q 准备、当步 KV 写入。前者按 head 数和 batch 插值，后者按 batch 插值。运行时将所选边界覆盖的串行阶段相加。组合边界的验证使用一张包含所有对应操作的 CUDA Graph 直接计时。
4. 两种精度共用请求、页表、BF16 源数据、热重放协议和物理 GPU。每种精度每个边界采七组时间，每组重放八次调用，取七组的中位数。每形状的加速比为同边界 BF16 耗时除以 FP8 耗时。

## 与本机 B200 的比较

从 `ops_simu` 的 B200、vLLM、DeepSeek-V3、FLASHINFER_MLA 归档中按几何与路由列筛出 4,416 行、1,472 种 FP8 形状。与此前 BF16 验证集配对后得到 48 个形状，每个 head 数在短、中、长 KV 段各有两个不同 batch。每个 FP8 core 和 BF16 对照都在本机 GPU2 重新测量。固定 worker 的 350 个观测、页与部分结果的 82 个观测、准备阶段的 108 个观测用于校准。48 个形状的延迟预测在配对实测前已冻结。[形状清单](../configs/suites/mla/fp8_decode.json) · [冻结预测](../reports/b200/mla/fp8_decode_frozen.json) · [原始采样及 kernel 轨迹](../data/raw/b200/mla/fp8_decode.json)

| 边界 | FP8 耗时误差 P50 / P90 | BF16 耗时误差 P50 / P90 | 实测加速比中位数 | 预测加速比中位数 |
|---|---:|---:|---:|---:|
| core | 6.11% / 22.80% | 5.61% / 15.41% | 1.31× | 1.32× |
| Q 准备 + core | 6.42% / 18.14% | 3.93% / 12.05% | 1.48× | 1.50× |
| KV 写入 + Q 准备 + core | 5.79% / 15.63% | 3.16% / 12.09% | 1.43× | 1.43× |

三种边界各有 47/48 个形状的加速方向判对。完整边界下，逐形状加速比的相对误差 P50/P90 为 4.94%/11.25%。测量首例的 FP8 Q 准备使用一个融合拼接与量化的 Triton kernel，BF16 路径使用 PyTorch 的拼接 kernel。单独考察 FP8 准备阶段，Q 准备误差为 24.97%/29.95%，本步 KV 写入误差为 23.23%/30.32%。[逐项结果](../reports/b200/mla/fp8_decode_score.json)

所有 48 个 FP8 core 的 tile、grid、split 及归并形式都与 profiler 一致。最大耗时偏差出现在 `B=32, H=128, KV=8192`，预测 73.60 µs、实测 46.73 µs，高估 57.5%。这个形状使用两路 split 和单独的归并 kernel，模型估计归并占 23.32 µs；实测仅提供 core 总时长，尚不能将全部偏差归因于归并。中等上下文（65–4,096 token）的 16 个形状，core 的 P90 为 33.13%。

数值抽检对每个形状的首末请求/head 组合分别计算 512 维 FP64 参考输出，显式还原 Q、K、V 的 scale。BF16 的 49,152 个抽检元素全部通过。FP8 的 49,152 个抽检元素中，`B=128, H=32, KV=8` 有 1 个元素超过预设的绝对加相对容差（0.045、0.07），绝对差 0.05865。统计耗时时保留全部 48 个形状；单计数值检查通过的 47 个形状，FP8 core 的 P50/P90 为 6.06%/22.93%。

## 运行与复现

```bash
attention-sim predict --backend vllm --problem configs/cases/mla_fp8_decode.json
python -m harness.reproduce profiles outputs/rebuilt
python -m harness.reproduce scores outputs/replayed
```

`latency_us` 对应输入所选边界，`boundary_us` 返回三种边界和两个准备阶段的估计。示例选择 `total`。验证覆盖 1、2、4、8、16、32、64、128 个 query head 的均匀单 token decode。首次 prefill、混合长短请求、跨卡执行和动态 scale 需要各自的验证。

在 B200 上重新采集时，为每次实验使用新输出路径，并使每个 GPU 计时任务独占该卡。以下命令从工程根目录运行。

```bash
export CUDA_VISIBLE_DEVICES=2
d=$(mktemp -d)
python -m microbench.mla_workers --fp8 "$d/fp8_workers.json"
python -m microbench.mla_io --fp8 "$d/fp8_io.json"
python -m microbench.mla_fp8_prepare "$d/fp8_prepare.json"
python -m harness.calibration.mla_workers --workers "$d/fp8_workers.json" --io "$d/fp8_io.json" --prepare "$d/fp8_prepare.json" --out "$d/mla_fp8_worker.json"
python -m harness.validation.mla_fp8 freeze --profile "$d/mla_fp8_worker.json" --out "$d/frozen.json"
python -m harness.collect.mla_fp8 --lock "$d/frozen.json" --out "$d/paired.json" --work "$d/checkpoints"
python -m harness.validation.mla_fp8 score --lock "$d/frozen.json" --raw "$d/paired.json" --out "$d/score.json"
```
