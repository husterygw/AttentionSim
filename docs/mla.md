# B200 上的 BF16 MLA decode core

从已完成 RoPE 的 Q 到每头 128 维输出的仿真见[含两次投影的 decode](mla_projected_decode.md)。

多 token 首次 prefill 的数据布局、调度和本机实测见[expanded MLA prefill](mla_prefill.md)。

本路径预测 DeepSeek-V3 维度下，每个请求生成一个 token 时的 absorbed MLA core。服务仿真可在 CPU 上调用 `attention_sim.runtime.predict`，传入 `family="mla"`、`q_heads` 和请求列表。每个请求的可见 KV 长度为 `past_tokens + 1`。本次验证使用单卡、均匀 batch、64-token 私有页、已写入当前 token 的 BF16 cache 和热 CUDA Graph 重放。

## 一个 token 怎样经过 core

每个历史 token 存储一份所有查询头共用的向量，前 512 维是 latent，后 64 维是已应用 RoPE 的 key。两段共 1,152 字节。Q 的前 512 维来自普通 128 维 content query 和每头 key 上投影权重的乘积，后 64 维是已应用 RoPE 的 query。

```text
已准备的 Q [B,H,576]                      分页 cache [pages,64,576]
  content 512   RoPE 64                   latent 512     RoPE 64
       │          │                          │              │
       └──────────┴── 对可见 token 做 QK 点积 ─┴──────────────┘
                              │                          latent 512
                       缩放 1/√192                         │
                              ▼                            ▼
                    行最大值、指数和 ────────► 加权累加 512 维 latent
                                                       │
                 若沿 KV 分片，以各片的归一化统计量合并 partial
                                                       ▼
                                            core 输出 [B,H,512]
```

对一个头和一个可见 token，QK 需要 576 次乘加，PV 需要 512 次乘加。head 数增加会增加计算量，同一条序列的唯一 latent 存储量仍只由 KV 长度决定。core 的输入已经完成 Q absorb 和 KV 写入。将输出再乘每头的 V-up 矩阵，得到 128 维的普通 attention 输出，这个乘法属于上层。expanded 参考实现显式展开每头 K/V，再求 attention，用于核对数学边界。

## 从执行几何得到延迟

CPU 路径根据本机 FlashInfer 的 BF16 MLA launcher 规则，先选择主循环，再估算每个工作组要走多深。B200 测试配置有 148 个 SM。64 是物理页的 token 数，一个 KV 步长覆盖 2 或 4 页。小 head 数通常选择 Q8/KV256 或 Q16/KV256。较大 head 数还要根据 batch 和每个分片剩余的长度选择 Q64/KV128；在 128 heads 的该分支上，两个 CTA 协作。调度器按可用 SM、V 通道切分及 KV 分片重新计算 grid，区分 persistent、单 kernel 内归并与单独启动 reduction 的三种情形。

`schedule` 给出主 grid、归并 grid、每 CTA 的 V 宽度、协作 CTA 数、分片数与最长分片的 tile 数。例如 `B=8,H=128,KV=131072` 时，主 grid 为 `[18,1,8]`，X 方向对应 9 个 KV 分片、每片 2 个 CTA。归并 grid 为 `[8,2,8]`。两个 grid 均可用实测 trace 核对。

| 服务 | B200 校准方式 | 预测时的用法 |
|---|---|---|
| 驻留工作集上的主循环 | 用 CUDA driver 直接启动指定的 BF16 persistent cubin，构造合成页表，固定单 KV 分片及 grid。测量 3 种 Q/KV 几何、不同 V 宽度和 1/2 CTA，共 10 种组合。每种均核对输出；双 CTA cubin 的反汇编包含 `UTCHMMA.2CTA`。 | 对每种并行度分别记录首 tile 和稳态每增加一个 tile 的耗时；结合最长分片、尾部有效 token 和工作组波数估计临界主循环。固定 cubin 使参数绑定到实现及软件栈。 |
| 分页读取及重叠 | 批量异步搬运探针按随机页表读完整的 576 维记录，扫描 1 至 592 个 CTA，以及 L2 驻留和超过 L2 的工作集。另在同一主循环、同一并行度下测量共享物理页与私有物理页之差。 | 页带宽估计搬运服务，配对探针给出不能与驻留主循环重叠的增量，总体再受饱和带宽下界约束。结果分别提供唯一缓存字节和工作组复用前的逻辑操作数字节。硬件计数另行采集。 |
| 分片归并 | 独立探针发布、读取 BF16 partial 和 FP32 max/sum，按分片、head tile 与行数测量。 | 只对有分片的路径计费；独立 reduction 再计一次启动。单 kernel 内归并借用独立局部服务的成本，锁、唤醒与 PDL 重叠仍为近似。 |

`resident_mainloop` 包含驻留数据的访问、MMA、softmax 和局部同步；`exposed_page_io` 仅计额外显露出来的传输时间。因此服务分解可用于选择诊断案例，不能直接作为计算/访存瓶颈的硬件标签。

下表为固定一个工作组、共享页热重放时的设备时间，含启动，单位为 µs。完整数据包含其他 V 切分和并行度。深度 3 单独用于检查插值，40 个检查点的 P50 / P90 为 1.24% / 4.78%。

| Q/KV，V 宽度，CTA 数 | 1 tile | 2 tiles | 4 tiles | 8 tiles | 16 tiles |
|---|---:|---:|---:|---:|---:|
| 8/256，512，1 | 7.26 | 10.31 | 16.69 | 29.00 | 54.10 |
| 16/256，512，1 | 8.00 | 10.85 | 17.12 | 29.70 | 54.61 |
| 64/128，256，2 | 8.72 | 9.80 | 12.18 | 16.90 | 26.36 |

![B200 局部工作组对 1 至 16 个连续 KV tile 的实测耗时](../reports/b200/mla/worker_curves.svg)

[冻结参数](../data/profiles/b200/mla_worker.json) · [完整曲线与 48 例逐项调度对照](../reports/b200/mla/worker_diagnostics.json)

## 本地 vLLM 验证

`ops_simu` 的 4,416 条 B200 BF16 MLA 记录提供 1,472 个唯一几何。校准使用独立微基准。计时使用本机 vLLM 0.32.0 / FlashInfer 0.7.0.post1 的 `FlashInferMLAImpl.forward_mqa`，每例先核对 FP64 参考，再取 7 组 CUDA Graph 时间的中位数。另有 5 个双请求算例比较 V-up 后输出与 expanded 参考，最大绝对差 0.00198。[数值和选路](../data/raw/b200/mla/parity.json)

旧 48 例用于诊断与逐项替换。新 48 例在实验前选定，从目录中排除旧样本与干预样本，每种 head 数在短、中、长上下文各取两个不同 batch，物理 token 槽上限为 1,048,576。保存两套预测后开始计时。下表给出等权 shape 绝对百分比误差。

| 比较 | P50 | P90 |
|---|---:|---:|
| 旧 48 例，原模型 | 54.33% | 195.41% |
| 旧 48 例，替换调度 | 63.63% | 189.58% |
| 旧 48 例，再替换主循环 | 10.06% | 49.75% |
| 旧 48 例，再替换页服务和归并 | 6.60% | 21.06% |
| 新 48 例，原模型 | 45.90% | 155.32% |
| **新 48 例，当前模型** | **5.32%** | **16.89%** |

两套样本的主 grid、归并 grid、Q/KV tile、V 宽度、CTA 协作和归并模式均与 trace 一致。新集合中 persistent 有 27 例，P90 为 14.20%；单 kernel 内归并有 17 例，P90 为 15.81%；独立归并有 4 例，P90 为 32.92%。最大误差出现在 `B=32,H=128,KV=8192`，预测 106.53 µs，实测 74.03 µs。旧诊断案例 `B=8,H=128,KV=131072` 的预测由 1,438.44 µs 降至 295.77 µs，实测 246.32 µs。

独立干预将 launch SM 预算从 148 改为 32。6 对中的 5 对保持相同 kernel 与其他 grid 维度，仅改变 KV 分片，全部判对方向。耗时增量的绝对百分比误差 P50 / P90 为 7.24% / 35.24%。例如 `B=4,H=8,KV=24576` 的旧预测增量为 111.90 µs，当前预测为 18.09 µs，本轮实测为 33.22 µs。这项干预的幅度仍有明显误差。

[新 shape 定义](../configs/suites/mla/confirmation.json) · [计时前的预测](../reports/b200/mla/confirmation_frozen.json) · [本机实测与 trace](../data/raw/b200/mla/confirmation.json) · [分组精度](../reports/b200/mla/confirmation_score.json) · [干预对照](../reports/b200/mla/worker_intervention_score.json)

用 Nsight Compute 另外测了 3 个诊断形状。保持缓存控制为 `none`，用相同输入预热 8 次后统计一次 eager core 的全部 kernel；计数与 CUDA Graph 延迟分开采集。下表以 MiB 计量，L2 读取按每个 sector 32 字节换算。

| B / H / KV | 唯一 latent | DRAM 读 | L2 读 |
|---|---:|---:|---:|
| 1 / 32 / 131072 | 144 | 143.7 | 947.3 |
| 8 / 128 / 131072 | 1152 | 1153.5 | 2881.9 |
| 32 / 128 / 8192 | 288 | 292.6 | 738.6 |

这些案例的 DRAM 读取接近唯一 latent 容量，而 L2 读取显著更高，说明估算外存服务时需要区分工作组重复访问和实际读取层级。计数器给出总流量，对计算/访存瓶颈的归因仍需配合干预。[原始硬件计数](../data/raw/b200/mla/traffic.json)

## 运行和复现

日常预测使用随包发布的固定参数。源码工程可在 CPU 上逐字节重建 profile 并复算评分。

```bash
attention-sim predict --backend vllm --problem configs/cases/mla_decode.json
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores
```

重新校准时，在 B200 环境执行下面的命令。固定 worker 的 CUDA shim 在临时目录编译，使用本机 FlashInfer 头文件、指定修订的元数据与匹配摘要的 cubin。发布的 CPU 路径不加载 CUDA。采集输出应使用新目录。

```bash
python -m microbench.mla_workers outputs/mla/workers.json
python -m microbench.mla_io outputs/mla/worker_io.json
python -m harness.calibration.mla_workers --workers outputs/mla/workers.json --io outputs/mla/worker_io.json --out outputs/mla/profile.json
python -m harness.validation.mla_eval freeze --suite configs/suites/mla/confirmation.json --profile outputs/mla/profile.json --out outputs/mla/lock.json
python -m harness.collect.mla_measure --lock outputs/mla/lock.json --out outputs/mla/holdout.json
python -m harness.validation.mla_eval score --lock outputs/mla/lock.json --raw outputs/mla/holdout.json --out outputs/mla/score.json
```
