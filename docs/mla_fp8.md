# B200 上的 FP8 MLA decode

**当前范围**　吸收式 FP8 Decode 的缓存方向复测为 9/12，资源入口暂未开放。已发布的展开式 FP8 Prefill 和 Chunk 使用不同的计算过程，详见[补测与适用范围](resource_closure.md)。

## 本机 worker 的 P32 资源模型

这组实验使用本机 B200、vLLM 0.32.0 的 `FLASHINFER_MLA`。测试范围为 TP1、128 个 Q 头、BF16 投影权重、单 token decode 和 32-token 私有页。每批请求等长，B 取 1、2、4、8、16、32，单请求可见 KV 小于 8192，批内可见 token 总数不超过 8192。B=1、2 在主核内部归并，B=4 起使用独立归并。分派探针中，B=3 由原生 CUDA Graph 补到 B=4。[本机分派与物理页表](../data/raw/b200/resource/worker_mla_fp8/native_dispatch.json.gz)

Q 在 absorb 后由一个 Triton kernel 融合拼接 512 维内容和 64 维 RoPE 分量，并按静态 scale 转成 E4M3。cache 每 token 写入 576 B，每页 18 KiB。模型按实际 split 网格和每个 CTA 的 tile 数计算 E4M3 Tensor 发射工作量，用物理页容量计算 HBM 流量。latent 输出与独立归并的 partial O 使用 BF16，softmax 统计量使用 FP32，因此这部分流量沿用 BF16 字节数。数值探针使用两个不同的非单位 scale 检查 Q 转换、KV 写回和 latent 输出。19 组独立硬件计数器核对了主核的 Tensor 指令和网格。[独立数值与缓存探针](../data/raw/b200/resource/worker_mla_fp8/cache_probe.json.gz) · [Tensor 计数器](../data/raw/b200/resource/worker_mla_fp8/counters.json)

`core` 计主核及可见归并，`q_core` 再计 Q 拼接量化，`kv_update` 单独计 latent 写入。`warm` 和 `cold` 是独立缓存对照，`after_kv_write` 对应本机 worker 的计时条件。Q absorb BMM、V-up 和输出投影属于现有整层模型。[资源实现](../attention_sim/paths/mla/worker_fp8.py)

两轮各使用 24 个不同的留出形状，在本机 worker 的 CUDA Graph 中以 BF16 和 FP8 各测 3 次。形状以 `ops_simu` 的 128-head MLA 分布为起点，排除校准、分派和此前验证使用的组合。延迟预测在各轮采集前冻结。发布要求 P50 < 15%、P90 < 30%，同时缓存和精度切换的可判别方向各达到 85%。缓存对照的预测还要超过该用例的测量噪声阈值。[确认轮冻结预测](../reports/b200/resource/worker_mla_fp8/frozen.json)

| 确认轮边界 | 形状数 | FP8 P50 / P90 | BF16 P50 / P90 |
|---|---:|---:|---:|
| 主核 | 24 | 4.89% / 7.13% | 2.70% / 6.07% |
| 外部归并 | 16 | 7.03% / 12.82% | 6.80% / 15.76% |
| `core` | 24 | 3.32% / 6.12% | 4.18% / 7.78% |
| `q_core` | 24 | 3.63% / 6.70% | 4.59% / 6.85% |
| `kv_update` | 24 | 22.48% / 30.81% | 24.53% / 31.94% |

确认轮 `core` 与 `q_core` 的 BF16→FP8 精度切换方向均为 24/24。旧 P32 估算器在同批 FP8 `core` 的 P50 / P90 为 9.07% / 20.05%。独立 KV 写入仍用于诊断。[确认轮报告](../reports/b200/resource/worker_mla_fp8/score.json) · [FP8 原生采样](../data/raw/b200/resource/worker_mla_fp8/native_fp8.json.gz) · [BF16 原生采样](../data/raw/b200/resource/worker_mla_fp8/native_bf16.json.gz)

首轮有两个缓存对照的预测幅度低于噪声阈值，得到 11/13。随后增加 20 组互不重叠的独立探针，用原有参数重新估计外部归并的缓存等待和主核首读。确认轮 14 个可判别对照的符号均正确，其中 9 个预测差值超过测量噪声阈值。B=8 的归并在相同形状、相同网格、同一缓存状态的重复中可落在约 4.4 µs 或 5.4–5.7 µs。两轮未达到缓存门槛，P32 FP8 资源模型保留为实验结果，公开接口暂不启用该路径。[补充探针](../data/raw/b200/resource/worker_mla_fp8/cache_readiness.json) · [确认轮缓存对照](../data/raw/b200/resource/worker_mla_fp8/controls.json)

### 复现确认轮

```bash
raw=data/raw/b200/resource/worker_mla_fp8
out=$(mktemp -d)
python -m harness.calibration.worker_mla build --fp8 --readiness "$raw/cache_readiness.json" \
  "$raw/cache_probe.json" "$raw/counters.json" "$raw/native_dispatch.json" "$out/candidate.json"
python -m harness.validation.worker_mla_fp8 freeze --confirmation --readiness "$raw/cache_readiness.json" \
  "$out/candidate.json" "$raw/cache_probe.json" "$raw/native_dispatch.json" "$raw/bf16_query.json" "$out/frozen.json"
python -m harness.validation.worker_mla_fp8 score "$out/frozen.json" \
  "$raw/native_fp8.json" "$raw/native_bf16.json" "$raw/controls.json" "$out/score.json"
```

### 追加与归并诊断

使用确认轮的七个锚点复测，B=1、2 提供核内归并对照。每个 shape 的固定 CUDA Graph 覆盖暖态、只读驱逐后的冷态和追加态的全部六种排列。真实追加和写入独立缓冲区使用相同 KV 写入 kernel、slot 和数据。两种写入目的地均执行全部排列，每个位置回放五次。以两个各自平衡的排列组来核验差值，另外保留两核耗时之和与 GPU 活动区间并集，便于与确认轮的两种计时口径核对。

七个形状的暖态→冷态主核增量都在两个排列组中超过噪声阈值。以 B=8、KV=595 为例，主核 DRAM 读量从 0 增至 2.82 MB，主核耗时增加 0.80 µs。真实追加和写入独立缓冲区的主核 DRAM 读量只差约 3 KiB，归并时长中位数只差 0.03 µs。全部七个形状的追加目的地对照均未提供超阈值的主核或完整 core 差异。[逐形状诊断报告](../reports/b200/resource/worker_mla_fp8/cache_trace/report.json) · [硬件计数器](../data/raw/b200/resource/worker_mla_fp8/cache_trace/counters.json)

默认 PDL 下，900 次外部归并均在主核结束前启动，两核重叠中位数为 0.83 µs。关闭 PDL 后，核间偏移的中位数变为主核结束后 0.13 µs。两个 B=8 形状中，默认 PDL 有 125/360 次归并超过 5.15 µs，关闭 PDL 后为 0/360，最大归并耗时为 4.64 µs。关闭 PDL 仅用于诊断，缓存收益仍按原生路径验收。由于追加目的地没有形成稳定的缓存效应，沿用原参数和发布状态，这一轮无需再采 24 组配对验收。[默认 PDL 轨迹](../data/raw/b200/resource/worker_mla_fp8/cache_trace/timing.json) · [关闭 PDL 轨迹](../data/raw/b200/resource/worker_mla_fp8/cache_trace/no_pdl.json)

```bash
out=$(mktemp -d)
frozen=reports/b200/resource/worker_mla_fp8/frozen.json
python -m microbench.worker_mla_cache_trace "$out/timing.json"
python -m microbench.worker_mla_cache_trace --no-pdl "$out/no_pdl.json"
metrics=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum,launch__cluster_size
ncu --profile-from-start off --replay-mode application --cache-control none --clock-control none \
  --kernel-name-base demangled --kernel-name 'regex:(PagedKvDenseP32.*ForGen|fmhaReduction)' \
  --metrics "$metrics" --csv --page raw --print-units base --log-file "$out/counters.csv" \
  python -m microbench.worker_mla_cache_trace --counters > "$out/counters.log"
python -m harness.validation.worker_mla_cache_trace --no-pdl-timings "$out/no_pdl.json" \
  "$out/timing.json" "$out/counters.csv" "$out/counters.log" "$frozen" "$out/counters.json" "$out/report.json"
```

## P64 独立回放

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
