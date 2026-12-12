# B200 上的 Kimi K3 Gated MLA decode

`family="mla", boundary="gated_module"` 从 BF16 hidden states 和已有分页 latent cache 开始，返回这一层到 7168 维 hidden 输出的 GPU 执行时间。支持单卡、均匀 batch、每个请求一个新 token、64-token 私有页、BF16 cache 和 NoPE。模型使用 96 个头，另测 48、24、12 个本地头的单卡分片算子。分片结果供估算各 rank 上的算子耗时，多卡集合通信须另行建模。

## 执行路径

可见 KV 长度包含当前 token。输入的 Q 低秩分量有 1536 维，KV 低秩分量有 512 维，另有直接进入 score 的 64 维。NoPE 跳过旋转，保留这 64 维及其 cache 存储。以下路径对应本机 vLLM NVIDIA 的 Kimi K3 `MultiHeadLatentAttention.forward`。

1. 从 hidden 生成 Q/KV 输入和每个输出通道的 gate logits。在标准 CUDA Graph 和辅助流可用时，B < 512 将权重拆成两次投影，gate 与主流并行。B ≥ 512 使用一次宽度为 2112 + 128H 的融合输入投影。H 是本地头数。
2. 主流将 Q/KV 的 RMSNorm 合并执行，通过 Q 上投影生成每头 192 维 Q。Q absorb 把前 128 维乘到 latent 空间。一个融合 kernel 把剩下 64 维拼回 Q，同时更新当前 token 的 576 维 cache。
3. 分页 core 完成 QK、online softmax、PV 以及实际需要的 split 归并。12/48 头在本轮 trace 中走 TRT-LLM generation kernel，24/96 头走 FlashInfer CuTe DSL。V-up 将归并后的每头输出从 512 维投影到 128 维。
4. 等待 gate 分支完成，在每个输出通道上执行融合的 sigmoid 和乘法，再做跨头输出投影 `o_proj`，得到本 rank 的 7168 维结果。

`service_us` 列出各组件的服务时间，并行分支的数值不可直接相加。`boundary_us.projected_body` 覆盖 Q absorb、拼接和 cache 写入、core、V-up。`latency_us` 是整个模块。之前的普通 MLA `projected_decode` 有自己独立的拼接和 cache 写入路径，K3 内部分段使用 K3 的融合实现。[CPU 预测器](../attention_sim/paths/mla/gated.py) · [原生模块测量入口](../benchmarks/flashinfer/mla_gated.py)

## 固定参数和分支估计

- 各大投影复用 gemm-sim 的 B200 BF16 库模型。双流会合时间取两条分支的较大值；当分支权重超过 L2 容量，同时施加共享 HBM 的带宽下界。vLLM 对一些小 M、特定 N/K 使用专门的低时延 GEMM，gemm-sim 对这些调用仍给出通用库估计。
- 新微基准测量原生输入 stride 上的两次 BMM、融合 RMSNorm、Q 拼接/cache 写入、gate 乘法。每个几何记录七组热 CUDA Graph 计时。前后两种 gate 布局分开插值。64 个算子几何中有 20 个只用于留出验证，五个原语的 P50 为 0.99%–2.51%，P90 为 5.44%–16.61%。独立的 sigmoid 和乘法微基准还提供 unfused 对照。例如 B=1、H=96 时独立执行两步实测 3.64 µs，融合为 2.09 µs；B=64、H=96 时分别为 4.36 和 4.78 µs。[原语数据](../data/raw/b200/mla/gated_primitives.json) · [融合与独立执行对照](../data/raw/b200/mla/gated_epilogue.json)
- TRT-LLM core 复用已有 worker 模型估算；它对这些新增头数的具体 tile 选择仍是近似。CuTe DSL core 使用 76 个独立 core 微基准，先沿可见 KV 长度、再沿 batch 插值。当前支持 B≤1024、KV≤8193，CuTe 在大 batch 时进一步受实测 KV 上界约束，超出会返回 `unsupported`。这是 B200 的固定测量参数，其中 CuTe 曲线只提供当前后端的时延估计。[冻结参数](../data/profiles/b200/mla_gated.json)

## 实测与误差

36 个形状取自 ops_simu 的 B200 BF16 generation 目录，逐项 source ID 在预测锁中。上游的 K3 数据按普通 attention 采集，仅使用其 batch、头数和 KV 长度。预测冻结后，在本地 B200 用合成权重直接执行 vLLM 0.32.0 的 K3 attention 模块，使用真实 NoPE 分支、分页 cache、辅助 CUDA 流和相同的低时延 GEMM 安装逻辑。每个形状在同一单卡上采集完整 forward、各独立阶段和三个完整 graph replay 时间线。各头分片均在一个 rank 上执行。独立 FP64 参考从同一 hidden states 显式展开 K/V 并计算输出 gate；逐例验证当前 cache 写入，以及首尾请求的全部输出通道，共 458,752 个输出元素，最大绝对差 0.00418。[预测锁](../reports/b200/mla/gated_frozen.json) · [GPU 原始采样](../data/raw/b200/mla/gated_holdout.json)

| B200 BF16 单 token decode | 形状数 | 完整模块耗时误差 P50 | P90 |
|---|---:|---:|---:|
| 全体 | 36 | 14.52% | 27.39% |
| 双流投影，B < 512 | 28 | 15.89% | 27.67% |
| 融合输入投影，留出集中 B = 512 | 8 | 6.19% | 11.17% |

在 KV≤64 的 12 个双流样本中，gate 投影占整段 GPU 时间的中位数为 27.52%，gate 与主流重叠的区间占 20.00%，输出投影占 23.73%，融合 sigmoid 和乘法占 3.56%。同批样本中，Q absorb 到 V-up 的主体仅占 32.30%。另外 8 个短 KV 融合样本中，融合输入投影占 25.65%，输出投影占 19.48%。同一融合 GEMM 中无法直接拆出 gate 的独占时长。各占比取实际 kernel 占用区间并集除以首个 GPU 操作至最后一个结束的跨度，再按形状取中位数；有重叠的阶段占比之和可以超过 100%。

最大误差出现在 B=1、H=12、KV=16，预测 36.76 µs，实测 25.87 µs（高估 42.10%）。其中输入投影实测 4.05 µs，本次通用 GEMM 预测为 8.61 µs。96 头双流也存在系统性低估，例如 B=1、KV=16 预测 72.62 µs，实测 100.97 µs；该点独立 core 误差 5.62%。完整模块达到设计初期 P50≤20%、P90≤35% 的目标，各组件仍需分别判断。以同一批模块输入单独重测阶段，`o_proj` 的 P90 误差为 68.7%，这表明通用六权重 GEMM 预测与 K3 单层热重放之间仍有明显差异。[逐形状与分阶段评分](../reports/b200/mla/gated_score.json)

## 预测与复现

在 attention-sim 源码根目录安装同工作区的 gemm-sim 并运行示例。CPU 预测直接读取固定 profile。

```bash
python -m pip install ../gemm-sim '.[gated-mla]'
attention-sim predict --backend vllm --problem configs/cases/mla_gated_decode.json
python -m harness.reproduce profiles outputs/rebuilt
python -m harness.reproduce scores outputs/scored
```

重新采集使用与原始记录匹配的 B200/vLLM 环境。预测锁和校准文件的生成命令使用工程内发布位置；在独立工程副本中按下列顺序生成。采集和生成命令要求输出文件尚未存在。

```bash
python -m microbench.mla_gated data/raw/b200/mla/gated_primitives.json
python -m microbench.mla_gated --epilogue data/raw/b200/mla/gated_epilogue.json
python -m harness.validation.mla_gated profile data/profiles/b200/mla_gated.json
python -m harness.validation.mla_gated freeze reports/b200/mla/gated_frozen.json
python -m harness.collect.mla_gated reports/b200/mla/gated_frozen.json data/raw/b200/mla/gated_holdout.json outputs/k3-checkpoints
python -m harness.validation.mla_gated score reports/b200/mla/gated_score.json
```
