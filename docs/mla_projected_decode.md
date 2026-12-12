# B200 MLA decode 的 Q absorb 与 V-up

`boundary="projected_decode"` 从已施加 RoPE 的 Q、已归一化的本步 latent 和位置分量开始，返回每头 128 维输出的耗时。沿用 B200 单卡、每请求一步生成一个 token、均匀 batch 和私有分页 cache 的输入约定。输入 hidden states 的投影、归一化、RoPE 和最后的跨头输出投影 `o_proj` 属于模块的其他阶段。

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/mla_projected_decode.json
```

将示例的 `kv_dtype` 改为 `fp8_e4m3` 即使用量化 decode。两种模式下 Q absorb 和 V-up 的权重、乘法输入和输出都是 BF16。预测在 CPU 上读取固定参数，`service_us` 给出五个串行阶段，`latency_us` 是它们的总和。已有 `total` 是覆盖 KV 更新、Q 准备和 core 的内部边界。

| 顺序 | vLLM 实际执行 |
|---|---|
| KV 更新 | 将本步 512 维 latent 和 64 维位置分量写入页表指定的 slot，FP8 路径量化写入 |
| Q absorb | 每头以 `[B,128] × [128,512]` 将 content Q 投影到 latent 空间。写入 token-major 输出的转置 view |
| Q 准备 | 拼上已施加 RoPE 的 64 维 Q。BF16 使用拼接，FP8 使用融合拼接和量化 |
| Absorbed core | `forward_mqa` 查分页 cache，完成 QK、softmax、PV 及实际需要的分片归并，返回每头 512 维 latent |
| V-up | 每头执行 `[B,512] × [512,128]`，将结果直接写到输出 view |

两个 BMM 的逻辑 FLOP 均为 2×B×H×128×512。其工作量由本轮的新 token 数和头数决定；历史 KV 长度改变的是 core 工作量。[预测入口](../attention_sim/paths/mla/projected.py) · [vLLM 测量入口](../benchmarks/flashinfer/mla_projected.py)

## 部件校准

使用同一 BF16 K/V 投影权重，调用 vLLM 的 `split_kv_b_proj`，保留原权重视图与实际 stride。输入 Q 从每头 192 维中切出前 128 维。两次 `torch.bmm(..., out=...)` 的 264 个几何都观测到一次设备 kernel 启动，输出转置没有新增独立 copy kernel。记录覆盖 1–128 个头的八种配置和每请求 1、2、4、16、64、128 个新 token。多 token 只用于测量 BMM，每头矩阵行数为 batch×新增长度；对外 decode 边界仅接受每请求一个新 token。[逐例 stride、kernel、grid 和原始计时](../data/raw/b200/mla/projected_primitives.json)

按实际 BMM 行数和头数划分，160 个训练几何、104 个独立留出几何。对每种头数和投影保留行数轴上能将训练插值误差控制在 6% 内的测量点，共 104 个耗时值。每次预测对每个 BMM 最多读取相邻两个点。此次验证的行数上限为 1024；更大 batch 按最大锚点线性外推。旧 core、Q 准备及 KV 更新的参数均复用。[固定参数](../data/profiles/b200/mla_projected.json)

| 独立部件 | P50 误差 | P90 误差 |
|---|---:|---:|
| Q absorb | 2.69% | 7.20% |
| V-up | 2.55% | 7.44% |

## 48 个形状的投影后 decode

形状来自已发布的 ops_simu BF16/FP8 decode 共同集合。先冻结新增边界预测，再在 GPU 2 上按形状交替测量 BF16、FP8。测量直接串联 vLLM cache 更新与 `MLAAttention.forward_impl`，每个边界取 7 组热 CUDA Graph 时间的中位数。独立测量五个阶段用于诊断。两次投影的训练仅使用 BMM 微基准。[预测锁](../reports/b200/mla/projected_frozen.json) · [B200 原始采样](../data/raw/b200/mla/projected_holdout.json)

| 范围 | BF16 整段 P50 / P90 | FP8 整段 P50 / P90 | BF16 两个投影占比 | FP8 两个投影占比 |
|---|---:|---:|---:|---:|
| 全体 48 个 | 6.81% / 13.45% | 6.66% / 12.66% | 18.63% | 26.93% |
| 可见 KV ≤64，16 个 | 6.57% / 10.22% | 4.74% / 9.05% | 28.70% | 38.56% |
| 64 < KV ≤4096，16 个 | 8.50% / 13.62% | 7.50% / 23.44% | 26.17% | 33.20% |
| KV >4096，16 个 | 4.71% / 13.08% | 6.36% / 12.08% | 13.97% | 19.40% |
| B ≤8，23 个 | 7.02% / 13.13% | 6.13% / 13.62% | 28.44% | 32.18% |
| 8 < B ≤128，16 个 | 5.86% / 13.89% | 7.26% / 16.66% | 17.51% | 26.41% |
| B >128，9 个 | 4.18% / 13.33% | 2.85% / 8.72% | 11.67% | 21.16% |

占比来自完整 graph replay 的 GPU 时间线，取两个实际 BMM kernel 的持续时间之和除以本轮首个 GPU 操作开始至末个结束的时间，重复 5 次取中位数，再按形状分组取中位数。trace 同时核对了两种精度各 48 个 core 的执行调度。固定 B=4、H=4 时，KV 从 2 增至 8192，BF16 投影占比从 38.8% 降至 24.0%，core 从 41.3% 升至 62.8%；FP8 投影从 42.0% 降至 28.8%。core 同时包含计算和访存，这些占比能定位耗时阶段，区分 HBM 带宽与其他微架构瓶颈还需要独立干预。[分组评分及逐形状比较](../reports/b200/mla/projected_score.json)

数值检查使用同一份权重显式展开每头 K/V，并独立计算 FP64 attention。FP8 使用 Q scale=0.125、KV scale=0.25，参考值在 Q absorb 之后按实际尺度舍入 Q。两种精度各抽检 12,288 个最终输出元素，均通过预设容差。最大整段相对误差出现在 B=32、H=128、KV=8192，BF16 预测 134.03 µs、实测 104.88 µs，FP8 预测 91.75 µs、实测 67.66 µs；该点两次投影的独立误差都小于 5%，主要高估来自已有 core 模型。

## 复现

在工程根目录运行。前两条从发布数据在 CPU 重建固定参数和分数。重新采集使用空输出路径和兼容的 B200 vLLM 环境。

```bash
python -m harness.reproduce profiles outputs/projected-profiles
python -m harness.reproduce scores outputs/projected-scores
python -m harness.validation.mla_projected freeze outputs/projected-lock.json
python -m harness.collect.mla_projected outputs/projected-lock.json outputs/projected-raw.json outputs/projected-checkpoints
python -m harness.validation.mla_projected score outputs/projected-score.json --lock outputs/projected-lock.json --raw outputs/projected-raw.json
```
