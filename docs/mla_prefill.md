# B200 BF16 MLA 首次 prefill

在一个均匀 batch 中，每条请求有 Q 个新 token、零个历史 token。单卡 DeepSeek-V3 维度下，本机 vLLM 的 MLA 层选择 FLASHINFER_MLA。Q 等于 1 时，它执行已建模的 absorbed decode。Q 大于 1 时，它选 FLASH_ATTN，通过 FlashAttnPrefillBackend.run_prefill_new_tokens 调用 FlashAttention 4 的 SM100 forward。两条路径都可用 CPU 接口 attention_sim.runtime.predict 调用。[输入示例](../configs/cases/mla_prefill.json)

## 计时从哪里开始

Q 和 K 已拼接为 192 维（128 维内容和 64 维 RoPE），V 取自每头 256 维上投影输出的后 128 项，head stride 为 256。kernel 原生读取这个 view，无需把 V 补到 192。每个请求内，第 i 行 query 可见前 i+1 个 key。kernel 按块计算 QK，做带因果掩码的在线 softmax，再累加 PV 得到每头 128 维输出。多分片时还要归并 FP32 部分输出。上游投影、RoPE、KV cache 写入、输出投影及 vLLM 服务调度均在计时边界之外。本次测量直接运行本机 vLLM 所选 core，使用预构造的均匀 metadata，覆盖归档中较大 batch，不代表服务调度器一定会把它们放在同一个 iteration。

## CPU 如何估算

- **计算和因果边界。** 每个头的有效 QK 对数为 Q(Q+1)/2，每对分别产生 384 个 QK FLOP 和 256 个 PV FLOP。一个 Q stage 处理 128 行，Q 大于 128 时用两个 stage。每个 Q 工作块只遍历到最后一行可见的 KV 块。逻辑对数和按 tile 取整的工作量分别报告，所以非整块尾部也有定义。
- **并发和调度。** 单个 Q 工作块使用静态常驻 CTA，实际 grid 最多占满 B200 的 148 个 SM。多个 Q 工作块通常走 varlen 调度器，launch 时给出覆盖 batch 的 grid 上界。长 prompt 且独立工作块较少时，FA4 把 KV tile 从 128 缩到 64 并切分 KV。该分支顺序执行调度 metadata 准备、动态常驻 forward 和输出归并。CPU 输出三次 launch 各自的 grid。[调度实现](../attention_sim/schedules/mla_prefill.py)
- **静态常驻 CTA。** 工作块数是 B×H。先算首波占用，再将剩余工作分为完整的 148 块和最后的部分波。149 块即使仅多 1 块，也要由一个 SM 再工作一轮。单 stage 采用首波、整波、尾波和操作数字节数等 6 个系数；双 stage 用 5 个系数。各系数均来自矩形 Q/K 探针。
- **多个 Q 块。** 计算每个 Q 块的可见 KV tile 数。按 FA4 的请求和 head 分组顺序，将较长因果前缀优先派给最早空闲的模拟 SM。每个 CTA 以 KV tile 数加一个固定工作单位衡量。将最后一个 SM 的完成量拆为全体 SM 平均工作量和额外排空工作量，用 4 个系数估计总耗时。这是 CTA 服务时间近似；QK、softmax、PV 作为一个 forward 计时。输出中的 `geometry.wave_work` 给出本次调度量。[CPU 求解](../attention_sim/microarch/mla_nonsplit.py) · [固定参数](../data/profiles/b200/mla_nonsplit.json)

## 默认非 split 路径的 B200 盲测

先用同一组设备张量交替运行 vLLM 与直接 FA4 入口，各比较预分配和自动分配输出。10 个入口对照分别保存两轮 Event 样本及设备 kernel trace。随后运行 399 个矩形探针，其中 243 个私有 KV 样本用于校准、127 个矩形用于局部误差检查、29 个共享 KV 样本用于对照。共享与私有访问耗时比随工作量变化，当前模型未引入按 head 数修正的系数。[原始微基准](../data/raw/b200/mla/nonsplit_primitives.json)

校准前从归档锁定 48 个此前未实测的新形状，每档 head 数、每个 prompt 长度区间各取两个，优先覆盖不同 batch 及 148 块边界两侧。候选和基线预测在计时前同时冻结；误差分母是同一形状本机 vLLM core 的热 CUDA Graph 中位时间。[形状](../configs/suites/mla/prefill_nonsplit.json) · [冻结预测](../reports/b200/mla/nonsplit_frozen.json)

| 新盲测组 | 数量 | 旧模型 P50 / P90 | 默认模型 P50 / P90 | 默认模型低估数 |
|---|---:|---:|---:|---:|
| 全部 | 48 | 14.49% / 29.48% | 7.19% / 19.96% | 26 |
| 静态常驻 | 23 | 17.93% / 29.69% | 5.72% / 26.18% | 16 |
| 多 Q 块 varlen | 25 | 12.09% / 20.72% | 7.47% / 16.39% | 10 |
| 工作块超过 148 个 | 28 | 15.90% / 26.93% | 7.19% / 19.08% | 15 |
| 128 头 | 6 | 20.71% / 29.96% | 9.58% / 26.91% | 6 |

48 个 launch 的 kernel 类型和 grid 全部匹配。最大的耗时偏差出现在 B=64、H=32、Q=32，预测 54.53 µs，实测 76.97 µs。已知的原 48 例另行回放，新模型 P50/P90 为 6.47% / 16.01%。14 个 split 和 72 个单 token 样本逐项核对原冻结预测。当前证据适用于单卡、均匀首次 prompt、BF16 和已准备好的 Q/K/V。[本机实测](../data/raw/b200/mla/nonsplit_holdout.json) · [分组评分与入口对照](../reports/b200/mla/nonsplit_score.json)

## 首轮验证记录

从 ops_simu 的 B200 MLA context 归档读取 2,928 行 BF16 配置，去重得到 976 个形状。仅读取几何和后端标签。976 个形状均可在 CPU 上预测；本机 selector 对 904 个多 token 和 72 个单 token 形状的路由均与归档标签一致。主留出集在 8 个 head 数、3 个 prompt 长度区间各选两个不同 batch 和长度。为控制显存与运行时间，主集选择限定了 B×H×Q 和 B×H×Q²，32K 和 split 边界另行验证。[目录与抽样](../configs/suites/mla/prefill_suite.json)

冻结预测后，在本机 B200 上逐例用 FP64 参考核对首尾请求、首尾头及因果边界采样位置。计时使用热 CUDA Graph，每组 8 次调用，共 7 组取中位数。误差是每形状预测相对该中位数的绝对百分比。

| 组别 | 数量 | P50 | P90 |
|---|---:|---:|---:|
| 首次 prefill 主留出集 | 48 | 16.02% | 25.08% |
| 其中 prompt 2–128 | 16 | 16.61% | 30.98% |
| 其中 prompt 129–2048 | 16 | 18.91% | 28.52% |
| 其中 prompt 2049–32768 | 16 | 11.64% | 22.18% |
| 首轮预测的 split 与 32K 补充样本 | 4 | 50.01% | 55.81% |
| 单 token，经 absorbed decode | 72 | 4.07% | 8.81% |

首轮主集 P90 达到 30% 目标，P50 高于 15% 目标。首轮预测对三个 split 样本都低估，B=1、H=1、Q=8192 预测 45.43 µs，实测 102.84 µs。作为对照，同一 batch、heads 的 Q=32768 已有足够的 Q 工作块，走单 kernel，预测 423.39 µs，实测 396.13 µs。[首轮锁](../reports/b200/mla/prefill_frozen.json) · [本机原始记录](../data/raw/b200/mla/prefill_holdout.json) · [分组评分](../reports/b200/mla/prefill_score.json)

首轮主集 37/48 的调度预测与 trace 一致。根据本机 FA4 源码补全常驻 CTA 和调度准备分支后，52 个已测 prefill 的 kernel 顺序与 grid 均可回放；另外预先锁定 3 个新形状，每种调度各 1 个，实测 3/3 一致。该次调度核对使用首轮冻结的耗时模型。[调度与局部流水核对](../reports/b200/mla/prefill_diagnostics.json)

## 长 prompt 的 split-KV

FA4 先按可并发的 Q 工作块数为 KV 分片预留空间。准备 kernel 再根据每个请求的有效 Q/K 块数、头数和 148 个 SM 的预算，写出实际启用数。以 B=1、H=1、Q=8192 为例，预留 4 片，实际启用 2 片。末端 Q 块能看到 128 个 KV tile，每个活跃分片最长要遍历 64 个 tile。首轮模型按预留数计算为 32 个 tile，低估了主计算的串行深度。该历史案例的原预测为 45.43 µs，新预测为 105.46 µs，原实测为 102.84 µs。

默认 CPU 预测有三项串行开销，单位均为 µs。调度准备用独立重放计时。forward 依据最长分片深度、总 tile 数与物理 grid 的比值取较大者，再计入 FP32 部分结果写出。combine 读取活跃分片的 128 维 FP32 部分输出及一个 FP32 LSE，写出 128 维 BF16 结果。返回值中的 `reserved_splits` 和 `active_splits` 分别是每请求预留与启用数；`geometry.partial_bytes` 是预留容量，`partial_write_bytes` 和 `partial_read_bytes` 是启用分片对应的逻辑流量。三段服务各自含启动成本。七个耗时参数来自 45 个矩形 Q/K 微基准；记录包含同输入单分片对照、真实 metadata 和 kernel trace。字节项的系数表示该 kernel 的有效服务成本。[固定参数](../data/profiles/b200/mla_prefill_split.json) · [原始微基准](../data/raw/b200/mla/prefill_split_primitives.json)

归档中 904 个多 token 形状有 6 个触发 split。4 个已测形状单独作为历史诊断。其余 2 个归档形状和 12 个归档外形状在校准前选定，预测在整段 vLLM core 计时前冻结。12 个归档外形状按预留 2、3、4 片各取 4 个，含非整 tile 尾部。下表中新旧预测使用同一批本机 B200 热 CUDA Graph 实测。

| 独立验证组 | 旧预测 | 新预测 | 实测与误差 |
|---|---:|---:|---|
| B=1、H=1、Q=16384 | 145.59 µs | 343.16 µs | 338.10 µs，误差 1.50% |
| B=2、H=1、Q=8192 | 80.89 µs | 186.68 µs | 183.79 µs，误差 1.57% |
| 12 个归档外形状的 P50 / P90 | 49.90% / 55.46% | 3.27% / 4.08% | 最大误差 6.76% |

14 例的 kernel 顺序、三个 grid 和每请求实际分片数均与设备一致。这批样本的预测全部略高。独立准备重放的校准值为 2.53 µs，整段执行的准备 kernel trace 中位数为 1.50 µs。该 split 专项使用的原 48 例单 kernel 基线误差为 16.02% / 25.08%。[冻结预测](../reports/b200/mla/prefill_split_frozen.json) · [本机盲测](../data/raw/b200/mla/prefill_split_holdout.json) · [逐例评分及三阶段耗时](../reports/b200/mla/prefill_split_score.json)

## 复现

在源码工程内执行。后两个 CPU 命令会校验发布文件。

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/mla_prefill.json
python -m harness.reproduce profiles outputs/prefill-profiles
python -m harness.reproduce scores outputs/prefill-scores
```

重新采集时使用独立输出目录。在同版本 B200 环境和已初始化的 Python 环境中运行下列命令。首轮历史评分使用其原始预测锁，当前代码生成的锁包含修正后的 grid。

```bash
python -m microbench.mla_prefill outputs/new-primitives.json
python -m harness.calibration.mla_prefill outputs/new-primitives.json outputs/new-profile.json
python -m harness.validation.mla_prefill freeze --profile outputs/new-profile.json --lock outputs/new-lock.json
python -m harness.collect.mla_prefill --lock outputs/new-lock.json --out outputs/new-observations.json --work outputs/checkpoints
python -m harness.validation.mla_prefill score --lock outputs/new-lock.json --raw outputs/new-observations.json --out outputs/new-score.json
```

默认 freeze 使用随包发布的参数。单次 CPU 预测可用 CLI 的 `--runtime-profile` 传入独立重建的 prefill 参数。


重新采集 split 专项可按以下顺序执行，输出目录可自选。固定套件已经公开，重新采集用于复现。

```bash
python -m microbench.mla_split outputs/split-probes.json
python -m harness.calibration.mla_prefill_split outputs/split-probes.json outputs/split-profile.json
python -m harness.validation.mla_prefill_split freeze --profile outputs/split-profile.json --lock outputs/split-lock.json
python -m harness.collect.mla_prefill_split --lock outputs/split-lock.json --out outputs/split-obs.json
python -m harness.validation.mla_prefill_split score --profile outputs/split-profile.json --lock outputs/split-lock.json --raw outputs/split-obs.json --out outputs/split-score.json
```


重新采集单 kernel 候选时，比较同一份冻结预测绑定的原始测量。以下命令在 B200 源码环境中运行。

```bash
python -m microbench.mla_nonsplit outputs/nonsplit-probes.json
python -m harness.calibration.mla_nonsplit outputs/nonsplit-probes.json outputs/nonsplit-profile.json
python -m harness.validation.mla_nonsplit freeze --profile outputs/nonsplit-profile.json --lock outputs/nonsplit-lock.json
python -m harness.collect.mla_prefill --lock outputs/nonsplit-lock.json --out outputs/nonsplit-obs.json --work outputs/nonsplit-checkpoints
python -m harness.validation.mla_nonsplit score --profile outputs/nonsplit-profile.json --lock outputs/nonsplit-lock.json --raw outputs/nonsplit-obs.json --out outputs/nonsplit-score.json
```
