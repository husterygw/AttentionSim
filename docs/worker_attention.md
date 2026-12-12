# vLLM worker 的 attention 路径与验收

本轮使用本机 B200、vLLM 0.32.0 的 V1 worker，由实际的 scheduler、模型层和默认编译配置执行。模型加载 dummy 权重，保留影响 dispatch 的层结构、头数、精度和 KV 配置。Decode 在最终生成步取 CUDA Graph 内的 kernel，prefill 则按真实调度步取 kernel。测试范围包括单卡核心算子及双卡路由诊断。[采集入口](../harness/collect/worker_attention.py)

## BF16 GQA 分页 decode 资源模型

本机 B200 的 vLLM 0.32.0 使用 V1 engine 和 V2 model runner。实测固定 32 个 Q 头、8 个 KV 头、头维度 128，Q 和 KV 均为 BF16。每个请求只有一个 query token，批内可见 KV 长度相同，HND 页有 16 个 token。CUDA Graph 的配置上限为 8192，接口覆盖可见长度 2–8191。采集器把 worker 的实际 block table 与最终 decode 步的 GPU kernel 对齐。[采集器](../harness/collect/worker_attention.py) · [原始 worker 样本](../data/raw/b200/resource/worker_paged/confirmation_native.json.gz)

| Batch | FlashInfer `trtllm-gen` 分派 | Grid | Cluster 大小 |
| ---: | --- | --- | ---: |
| 1 | 全局 split | `16 × 8 × 1` | 1 |
| 4 | CTA cluster split | `4 × 8 × 4` | 4 |
| 8 | CTA cluster split | `2 × 8 × 8` | 2 |
| 16 | persistent | `1 × 8 × 16` | 1 |

`core` 计 FlashInfer attention 主核的 GPU 活动时间。三个启动方式均使用 Q8 × KV256 tile，两种 split 的归并都在主核内完成。接口分别返回实际发射的 Tensor FLOPs 和逻辑 FLOPs。`kv_update` 计 `reshape_and_cache_flash` 写入 K/V 的 GPU 活动时间。每个请求追加一个 token，写入 `2 × 8 × 128 × 2 = 4096 B`，新写入的数据可影响后续首读。[计数器](../data/raw/b200/resource/worker_paged/probe_counters.json) · [资源实现](../attention_sim/paths/dense/paged.py)

模型依次计入启动及融合开销、页表读取和首次 TMA 就绪，再重叠 HBM、L2 与 Tensor/在线归一化服务，最后处理 cluster 的分片尾部等待。每个 HND 页占 64 KiB，页表按 4 B/条计。多个请求引用同一物理页时，HBM 流量按唯一页估算，L2 服务计入每个请求的访问。新增 core 校准标量共六个，分别是三种启动方式的固定开销、有效 L2 驻留容量、每个未命中字节产生的额外 L2 请求比例，以及追加后约 0.752 µs 的首读就绪差。带宽、首读、稳态计算和 cluster 尾部复用现有 B200 探针。KV 写入按每个已发布 batch 独立校准一项。[固定参数](../data/profiles/b200/worker_paged_decode.json) · [独立首读对照](../data/raw/b200/resource/worker_paged/readiness_probe.json)

输入省略 `requests[].pages` 时，模型假定各请求的页互相独立。提供页号时须覆盖整个可见 KV。请求可共享历史前缀页，执行追加的末页须由该请求独占。`cache` 默认为 `after_kv_write`，可选 `warm` 和 `cold`。`trace` 返回仿真时间区间。接口用 `isolated_cache_control` 标记 `warm` 和 `cold` 的独立算子对照范围，用 `shared_pages_scenario` 标记尚待实测的物理页共享情景。

```python
from attention_sim import Options, predict

spec = {
    "family": "dense",
    "execution": "vllm_worker",
    "kv_heads": 8,
    "requests": [{"id": "r0", "query_tokens": 1, "past_tokens": 2047}],
    "cache": "after_kv_write",
}
options = Options(model="resource", trace=True)
core = predict(spec, options=options)
writer = predict({**spec, "boundary": "kv_update"}, options=options)
```

从 `ops_simu` 的 B200 GQA 目录取 batch 和 KV 长度分布，首轮和确认轮分别冻结 24 个互异的 shape。校准使用独立原生算子和微基准，评分使用本机 worker。确认轮 72 次测量全部匹配预测的页表流量、kernel 和启动网格。

| 确认轮，24 个新 worker 形状 | P50 / P90 绝对百分比误差 | 可区分 shape 方向 |
| --- | --- | --- |
| 资源模型 core | 8.75% / 17.48% | 32/34 |
| 原 worker core 模型 | 6.44% / 18.04% | 31/34 |
| KV 写入独立估计 | 31.54% / 36.75% | 单独报告 |

确认轮在同一 CUDA Graph 中轮换各状态的测量顺序，以控制顺序效应。14 对可区分干预全部来自缓存状态，方向均判对。4 个页边界变化都落在判定噪声内。缓存状态的耗时差仍存在偏差，例如 B=8、KV=2752 的 warm→cold 实测约增加 6.11 µs，预测增加 2.40 µs。`core` 通过耗时和方向门槛，`kv_update` 返回 `validation_scope="detached_writer_diagnostic"`。本次发布范围是表中的 B200 BF16 路径。[确认轮逐例评分](../reports/b200/resource/worker_paged/confirmation_score.json)

以下命令在源码目录从归档证据重建确认轮 profile 和评分。GPU 重采使用验证模块的 `native` 和 `controls --read-eviction --balanced` 子命令。

```bash
raw=data/raw/b200/resource/worker_paged
out=$(mktemp -d)
python -m harness.calibration.worker_paged_decode build \
  "$raw/dispatch_probe.json" "$raw/cache_probe.json" "$raw/probe_counters.json" "$out/base.json"
python -m harness.calibration.worker_paged_decode extend \
  "$out/base.json" "$raw/readiness_probe.json" "$out/candidate.json"
python -m harness.validation.worker_paged_decode freeze \
  "$out/candidate.json" "$raw/dispatch_probe.json" "$out/frozen.json" --confirmation
python -m harness.validation.worker_paged_decode score \
  "$out/frozen.json" "$raw/confirmation_native.json" "$raw/confirmation_controlled.json" "$out/score.json"
python -m harness.validation.worker_paged_decode publish \
  "$out/frozen.json" "$out/score.json" "$out/worker_paged_decode.json"
```

## FP8 GQA 分页 decode 资源模型

当前资源入口直接使用共用带宽，流式倍率固定为 1。24 个新 worker 样本的 core 误差 P50 / P90 为 **5.01% / 18.24%**，同一批样本用旧倍率为 9.14% / 23.21%。BF16→FP8 方向判对 24/24，形状变化判对 30/32。见[当前评分](resource_closure.md)。

### 执行边界与冻结基线

同一条 vLLM 0.32.0 路径在 B200 上使用 BF16 投影输出、E4M3 Q/K/V 与 BF16 attention 输出。32 个 Q 头、8 个 KV 头、128 头维度、HND16 页和单 token decode 沿用 BF16 的范围。确认的 batch 为 1、4、8、16，分别保留 BF16 章节对应的启动网格。实际 FP8 主核使用 Q8 × KV256，计数器记录的低精度 Tensor 工作量与发射 tile 数相符，BF16 Tensor 运算为零。[启动与计数器证据](../data/raw/b200/resource/worker_paged_fp8/probe_counters.json)

| 边界 | 本机执行 | 仿真处理 |
| --- | --- | --- |
| Q 准备 | 上游编译图计算 RoPE、静态 scale、截断和 E4M3 转换 | 记录融合边界，独立 Q 量化耗时作为诊断 |
| KV 写入 | `reshape_and_cache_flash` 将 BF16 的 K/V 转为 E4M3 后直接写入物理页 | `kv_update` 单独计时，每请求写 2048 B |
| Attention 主核 | FlashInfer `trtllm-gen` 从页表读取 E4M3 K/V，执行 Tensor 运算、在线归一化和归并 | `core` 计主核 GPU 活动时间，split 归并计入主核 |

FP8 每页占 32 KiB，页表仍为每项 4 B。三个启动开销来自单页暖态探针，流式服务比例来自独立冷态回放中同分派不同 KV 长度的耗时差。L2 有效驻留量与未命中请求比例来自 Nsight Compute application replay 下的暖冷流量差。追加后的首读差由同一 CUDA Graph 中的配对对照测得。冻结基线包含七个主核校准项，其中流式倍率只供旧实验重放。稳态 Tensor 与在线归一化的融合耗时继续使用 B200 BF16 探针代理，发射工作量按 FP8 计数器核对。[缓存与首读探针](../data/raw/b200/resource/worker_paged_fp8/cache_probe.json) · [计算计数器](../data/raw/b200/resource/worker_paged_fp8/probe_counters.json)

Q、K、V 各使用静态量化尺度。主核的 `bmm1_scale` 合并 attention 的归一化系数与 Q、K 的尺度，`bmm2_scale` 使用 V 的尺度。独立回放用非单位 Q/K/V scale 核对了 attention 输出和 KV 写回后的数值。[编译图和 worker 轨迹](../data/raw/b200/resource/worker_paged_fp8/compiled_worker.json) · [写入探针](../data/raw/b200/resource/worker_paged_fp8/writer_probe.json)

资源入口在 BF16 示例上增加 `kv_dtype="fp8_e4m3"`。`input_dtype`、`kv_dtype`、`fmha_q_dtype`、`tensor_dtype` 和 `output_dtype` 分开返回。`query_prepare_reference_us` 表示独立静态 Q 量化核的微基准，实际 worker 的 Q 准备随上游融合核计量。[FP8 资源实现](../attention_sim/paths/dense/paged_fp8.py)

从 `ops_simu` 的 FP8 GQA 目录取 batch 和 KV 长度分布。预测冻结后，在同一块 B200 上对 24 个新 shape 分别采 FP8 和 BF16，每个精度重复三次，144 次测量均匹配页表、kernel 和启动网格。

| 冻结基线留出集 | P50 / P90 绝对百分比误差 | P50 / P90 绝对时间误差 |
| --- | ---: | ---: |
| FP8 资源模型 core | 8.22% / 21.38% | 0.77 / 3.28 µs |
| FP8 原 worker core 模型 | 4.98% / 16.78% | 0.46 / 2.37 µs |
| FP8 KV 写入独立估计 | 26.12% / 28.54% | 1.12 / 1.27 µs |

主核判对 30/32 个可区分的 shape 变化、24/24 个 BF16→FP8 精度切换和 19/19 个缓存状态对照。4 个独立页边界变化均落在测量噪声内。在 B=16、KV=8137 上，主核从 BF16 的 80.32 µs 降到 FP8 的 45.73 µs。B=1、KV=4123 的 FP8 主核实测 10.85 µs，模型预测 7.52 µs，是本组最大的相对误差。[逐例评分](../reports/b200/resource/worker_paged_fp8/score.json)

KV 写入对照将 V 保持为 QKV 输出的跨行视图，并在同图中加入生产 K/V 的前序 kernel。BF16 新探针对同一组 worker 的 P50/P90 达到 1.23% / 5.84%。FP8 对应估计约 3.01–3.20 µs，实际 worker 的各 batch 中位数约 4.08–4.32 µs。输入布局和前序生产解释了部分差距，FP8 写入仍保留 `detached_writer_diagnostic` 标记。[写入分项评分](../reports/b200/resource/worker_paged_fp8/score.json) · [已发布 FP8 参数](../data/profiles/b200/worker_paged_decode_fp8.json)

在源码目录用归档证据复算 FP8 profile、冻结预测和评分。重新采集时用 `native --precision fp8`、`native --precision bf16` 和 `controls` 子命令。

```bash
raw=data/raw/b200/resource/worker_paged_fp8
out=$(mktemp -d)
python -m harness.calibration.worker_paged_fp8 build \
  "$raw/dispatch_probe.json" "$raw/cache_probe.json" "$raw/probe_counters.json" \
  "$raw/writer_probe.json" "$out/candidate.json"
python -m harness.validation.worker_paged_fp8 freeze \
  "$out/candidate.json" "$raw/dispatch_probe.json" "$raw/cache_probe.json" "$out/frozen.json"
python -m harness.validation.worker_paged_fp8 score \
  "$out/frozen.json" "$raw/native_fp8.json" "$raw/native_bf16.json" "$raw/controls.json" \
  "$raw/writer_probe.json" "$out/score.json"
python -m harness.validation.worker_paged_fp8 publish \
  "$out/frozen.json" "$out/score.json" "$out/worker_paged_decode_fp8.json"
```

## 计时与建模

单卡数值验收以 **core 的 GPU 活动时间**为准。采集器按 scheduler 的 CPU step 和 CUDA correlation ID 找到 GPU kernel，并对其时间区间求并集。独立算子回放提供校准数据，worker 只提供验收和路径诊断。三个 worker 重复取中位数。误差按每例的 `abs(预测 / 实测 − 1)` 计算。每组有 24 个冻结用例，阈值为 P50 < 15%、P90 < 30%。方向统计采用只变动一项的相邻形状，三次实测时间区间互不重叠时才计入，要求至少 85% 命中。Dense 首次 prefill 和 decode 使用 ops_simu 的 shape 目录，MHA decode 沿用 GQA 的 batch 和长度分布，历史 chunk 补充了显式的当前段和前缀组合。[冻结形状](../configs/suites/worker_attention.json) · [完整分数](../reports/b200/worker_attention/score.json)

| 路径 | 用于估时的工作量与校准边界 |
|---|---|
| Dense 首次 prefill | vLLM FlashInfer 的 TRTLLM Context kernel，16-token KV 页。用 causal Q–K 配对计算量、KV 字节和 query tile 波次估时，直接回放同一 kernel 采系数 |
| Dense decode | TRTLLM generation kernel，16-token 页，按 KV 页字节、L2 容量外流量、KV 分段数和固定开销估时。独立回放前用两倍 L2 容量的缓冲区扰动历史 KV 的驻留 |
| Dense 历史 chunk | FlashInfer Context kernel 用当前 Q 访问历史和当步 KV。用 causal 配对、CTA 波次与最长 KV tile 链估时，独立采集覆盖短 Q 与长历史的组合 |
| GDN | Qwen3.5 的 16 K 头和 32 V 头，维度 128，FP32 recurrent state。单请求 prefill 走 FlashInfer CP segmented，多请求走 chunked kernel，按 state 字节、并行波次、token 数估时；packed decode 复用既有的两项 state 服务 |
| GDN 历史 chunk | prefix 缓存开启后，vLLM 按 16-token 对齐点写 checkpoint。一次逻辑 chunk 可以有两次 scheduler step，分别估时后相加。无 prefix 缓存的首次 prefill 和 decode 观测到的 Mamba state block 为 8192 |
| KDA decode | Kimi K3 的 96 头 FP32 state。独立采集将实际 QKV/门控投影放在 fused decode 前运行，计时只取 fused kernel。模型保留启动与 state 读写两项 |

校准文件只包含最终模型服务、独立算子的 kernel 签名和通过验收的分组。历史 KV 的缓存处理和 GDN 小批量补采来自初始对照中的诊断，系数全部根据独立算子数据求得。下列分数使用这轮固定验证形状。[采集算子](../harness/collect/worker_attention_primitives.py) · [固定参数](../data/profiles/b200/worker_attention.json)

## 首轮本机结果

每格是 P50 / P90，单位为百分比。括号列出未通过项的方向命中数。

| 分组 | 首次 prefill | 历史 chunk | 单 token decode |
|---|---:|---:|---:|
| MHA BF16 KV | 8.08 / 16.42 | 8.22 / 27.19 | 14.40 / 26.35 |
| MHA FP8 KV | 10.52 / 13.18 | 6.29 / 28.17 | 13.68 / 20.51 |
| GQA BF16 KV | 9.33 / 16.03 | 7.99 / 26.28 | 6.41 / 17.51 |
| GQA FP8 KV | 10.46 / 13.54 | 7.06 / 27.77 | 4.07 / 15.78 |
| MQA BF16 KV | 8.29 / 15.52 | 9.29 / 23.12 | **20.37 / 31.19（14/27）** |
| MQA FP8 KV | 10.10 / 13.15 | 7.59 / 27.76 | **6.49 / 16.30（17/22）** |
| GDN BF16 | 5.03 / 10.70 | 4.05 / 9.44 | 7.03 / 9.81 |
| KDA BF16 | — | — | 10.31 / 17.02 |

528 个形状的 1,584 次 worker 采样均命中对应的核心 kernel 路径，20/22 组通过验收。MQA BF16 decode 仍有系统性低估，MQA FP8 decode 的误差通过但方向一致性不足。[分数与最差用例](../reports/b200/worker_attention/score.json)

## 已确认的其他实际推理路径

| 路径 | 本机 worker 观测 |
|---|---|
| DeepSeek-V3 MLA 带历史 prefill | 32-token cache，当前段的 FlashAttention 和历史段的 cache gather、FlashAttention 均进入真实 worker。既有首次 prefill 和 decode 模块验收仍可复算 |
| DeepSeek-V3.2 DSA | FP8 block 配置下可见融合 Q、DeepGEMM 的 indexer 打分、Top-K 和主注意力。128 头 BF16 是 FlashMLA sparse 核心，16 头 BF16 是 FlashInfer sparse，128 头 FP8 是 FlashInfer sparse 并有单独的 FMHA reduction。三组实测的层 cache spec 都报告 block size 64 |
| Kimi K3 Gated MLA | 混合 KDA 模型中，gated 层通过融合 RoPE/Q 拼接与 KV 写入进入 FlashInfer CuTe DSL split-KV，再做归并。混合模型报告的 MLA cache spec block size 为 5760，KDA state block 为 8192 |
| Kimi K3 KDA prefill | trace 出现 FlashKDA prepare 和 recurrence。带历史时还会触发 state checkpoint |
| GDN、KDA speculative | 本机 worker 中执行到 3 draft token，加上当前 token 后一共 4 个 query token。GDN 执行 `gdn_decode_post_conv_mtp_kernel`，KDA 执行 `fused_recurrent_kda_fwd_kernel` |
| DeepSeek V4.0 SWA | 原生 SM100 FlashMLA sparse decode。独立 C4 fixture 的 compressor 报张量对齐错误，独立 C128 fixture 在 KV spec 合并时报告页大小不兼容 |
| DeepSeek V4.1 SWA、C2、C1 | 三层混合 worker 实际执行了三次 SM100 `fused_norm_rope_attn_rope_cast_fwd`，融合 Q 处理、attention、反向 RoPE 和输出类型转换。C1 和 C2 也独立跑通了首次 prefill、历史 chunk 和 decode。诊断启动跳过预热和 autotuning |
| 两卡 DCP | 复制 MQA KV head 的 Llama fixture 上，两侧都看到 NCCL AllGather、本地 TRTLLM FMHA、后续 AllGather 和 ReduceScatter |
| 两卡 PCP | 在 MLA fixture 两侧确认 NCCL AllGather、FlashAttention 和 cache gather。相同版本的 dense backend selector 拒绝 PCP |

这张表记录实际 dispatch，尚未给这些边界签发数值验收。DSA、Gated MLA、V4 和 CP 等完整模块仍需各自的独立服务与匹配形状验收。双卡 trace 为同机 NVLink。已有 B300 和 DV 报告沿用原有路径。[压缩 trace 记录](../data/raw/b200/worker_attention/dispatch.json.gz) · [既有 MLA 模块验收](mla_worker_module.md)

## 调用与复算

`execution="vllm_worker"` 选择通过验证的 B200 路径，未验证的精度、模块边界或目标芯片返回 `unsupported`。以下示例的输入是 BF16 GQA、单请求首次 prefill，输出单位为微秒。

```python
from attention_sim.runtime import predict

predict({
    "family": "dense",
    "execution": "vllm_worker",
    "boundary": "core",
    "q_heads": 32,
    "kv_heads": 8,
    "kv_dtype": "bf16",
    "requests": [{"id": "r0", "query_tokens": 128, "past_tokens": 0}],
})
```

```bash
python -m harness.suites.worker_attention outputs/worker_panels
python -m harness.reproduce profiles outputs/rebuild
python -m harness.reproduce scores outputs/scores
```

在 B200 上重采时，`harness.collect.worker_attention` 按 cohort 运行完整 worker，`harness.collect.worker_attention_primitives` 单独运行校准算子。Dense 只在 decode 和历史 chunk 采集时设置 `--cache-state cold`。使用 `harness.collect.worker_attention_archive` 按冻结面板归档两侧样本。dispatch 面板使用 `--diagnostic`，归档时可用 `--incomplete` 保留已成功的诊断用例。[面板生成](../harness/suites/worker_attention.py) · [评分和验收代码](../harness/validation/worker_attention.py)

## 续轮数值验收

续轮的每组仍独立冻结 24 个形状，44 个待验收边界中有 17 个通过。校准使用准备好输入的原生算子，完整 worker 提供 GPU trace 和验收时间。MLA 历史模块复用原来的 worker 投影与 glue 服务，K3 Gated 模块复用 GEMM 与双流模型并替换成新校准的 CuTe attention。K3 模块计时从输入投影到输出投影结束，包含两条流的依赖等待。[固定参数](../data/profiles/b200/worker_attention_services.json) · [逐组结果](../reports/b200/worker_attention/followup_score.json)

| 本轮已通过的路径 | 计时边界 | P50 / P90 |
|---|---|---:|
| MQA FP8 KV decode | core | 1.65% / 3.90% |
| DeepSeek-V3 MLA 历史 prefill | core、module | 14.81% / 24.19%、6.57% / 18.41% |
| Kimi K3 Gated MLA decode | core、module | 4.46% / 10.92%、4.10% / 8.22% |
| Kimi K3 KDA 首次 prefill | core | 11.08% / 18.98% |
| DSA 128 头 BF16 | 历史 chunk core、decode core | 10.69% / 13.79%、13.95% / 17.03% |
| DSA 128 头 FP8 | 历史 chunk core | 5.20% / 6.17% |
| V4.0 SWA | 首次 prefill、历史 chunk core | 3.05% / 13.37%、4.82% / 8.08% |
| V4.0 C4 | 首次 prefill、历史 chunk core | 2.89% / 10.01%、4.52% / 16.81% |
| V4.0 C128 | 首次 prefill core | 2.39% / 11.55% |
| V4.1 SWA、C1、C2 | 首次 prefill 融合 core | 2.96% / 13.78%、3.42% / 11.95%、3.46% / 10.99% |

MQA 将 CGA 与普通 split-KV 分开建模，用独立原语测了 KV 驻留、驱逐和写入当步 KV 三种条件。短历史下可见 tile 增加时，CGA kernel 的耗时会先下降。BF16 新形状的误差为 11.84% / 17.42%，方向 18/26，仍未发布。FP8 新形状为 15/16。DSA 的完整层边界已从 trace 提取，indexer 与完整层尚待验收。V4.1 decode 同名 kernel 在冷缓存和离散索引下仍低估，历史 chunk 的实际新 token 数比预定多 128 个，两类分组均保留诊断结果。

V4.0 C4 通过配置 256-token block 跑通。C128 的单层 fixture 仍会在 KV 页分组处失败，采用 C128/C4/SWA 混合层后可进入真实 worker。压缩路径的 worker 调度分组报告 block size 4，SWA 页为 64。C128 在部分长历史 chunk 和 decode 的初始 prefill 出现 CUDA 非法内存访问，KDA 历史 chunk 的一个形状重试后也触发相同类型的错误。失败记录包含当次调度的 prompt 长度。

GDN/KDA speculative 各采到 24 个形状。按独立原语的接受前缀范围比较，GDN 的核心 P50/P90 为 11.44% / 16.22%，KDA 为 13.78% / 31.04%。双卡 DCP 和 PCP 分别采到 24 和 48 个形状。独立 NCCL 已测 AllGather 和 ReduceScatter，按消息字节直接相加低估了真实 worker 的通信区间，DCP 的通信子边界 P90 为 73.39%，PCP 的 P90 为 86.95%–96.24%。这些组仍保留在诊断状态。[完整逐组报告](../reports/b200/worker_attention/followup_score.json)

新增路径沿用 `execution="vllm_worker"`。Kimi K3 使用 `family="mla"` 和 `gated_core` 或 `gated_module`，V4.0 使用 `family="deepseek_v4"` 及 `variant="swa"`、`"csa"` 或 `"hca"`，V4.1 使用 `family="deepseek_v41"` 及 `compress_ratio=0/1/2`。只有报告标记为通过的 B200 边界可用，已验证范围外返回 `unsupported`。原有路径继续按原验收文件复算。[续轮形状生成](../harness/suites/worker_attention_followup.py)

## 参数精简与资源验收

V4.0 SWA 和 C4 首次 prefill 的逻辑 KV 访问数同时决定了原先的 FLOPs 与 KV 字节特征。合并两项后，每组由 4 个系数减到 3 个，点预测在浮点舍入范围内等价。单请求 GDN prefill 的 FP32 state 大小固定，原来的 state 项并入每步固定耗时，3 个系数减到 2 个。使用多个调度步时重复计每步耗时。两个 worker profile 的系数库存分别由 75 降到 74、63 降到 61。库存包含各已发布路由的独立系数，后者含 MQA 的低占用阈值。完整模块另复用 GEMM 和辅助阶段。[固定参数](../data/profiles/b200) · [逐服务库存](../reports/b200/worker_attention/resource_score.json)

V4.1 首次 prefill 的解包 gather 从 MXFP8 或 NVFP4 分页缓存读取唯一记录，写出 1024 B 的 BF16 工作区行。后续融合 core 按逻辑访问次数读取工作区，每条路由仍用 3 个系数。逻辑访问量包括重复读，可以用于 B200 耗时校准。估算跨芯片的片外流量还需要工作集和缓存复用证据。独立 gather 探针校验了解包输出，并在三个真实 worker 分组中各匹配了 24 个形状的独立 gather 时间线。[原生边界提取](../harness/collect/worker_attention_boundaries.py) · [解包探针](../harness/collect/worker_attention_followup.py)

| B200 vLLM 0.32 worker | 新形状 | P50 / P90 | 可区分方向 |
|---|---:|---:|---:|
| V4.0 SWA 首次 prefill core | 24 | 2.44% / 5.61% | 35/36 |
| V4.0 C4 首次 prefill core | 24 | 2.03% / 6.97% | 35/35 |
| V4.1 SWA 首次 prefill 融合 core | 24 | 2.41% / 6.17% | 35/35 |
| V4.1 C1 首次 prefill 融合 core | 24 | 7.87% / 17.08% | 37/37 |
| V4.1 C2 首次 prefill 融合 core | 24 | 3.74% / 18.79% | 35/35 |
| V4.1 SWA 历史 chunk 融合 core | 24 | 6.42% / 13.34% | 18/18 |

V4.1 的历史 chunk 以 worker 实际执行步为准。72 个测试形状都比请求计划多执行 128 个新 token，评分使用实际新 token 数和由此得到的历史长度，保持总可见长度一致。SWA 历史 chunk 复用首次 prefill 的同一组 3 个系数。C1、C2 复用后的 P90 为 62.10%、57.64%，仍保留诊断。上述 worker 评分中的 decode 三条路由方向均低于 85%。独立的 MegaAttention prepared decode 资源入口已通过本机固定边界验收，按缓存驻留与 tile 干预验证。 [V4.1 worker 分组评分](../reports/b200/worker_attention/resource_score.json) · [prepared decode 验收](v41_decode.md)

- **Dense MQA** 在原已发布长度范围内，FP8 KV 复测的 P50/P90 为 2.00% / 3.29%，方向 8/8。扩到可见长度 126 后，24 个形状的方向为 14/17，继续沿用已发布范围。BF16 KV 的 TRT-LLM 重试在整组 24 个形状上为 16.44% / 21.34%，方向 13/18，仍保留诊断。第一次 BF16 采集在本机 cubin 仓库探测超时后切到了 FlashInfer native，报告单列这次分派变动。
- **MLA** 固定几何，分别用 1024、4096、65536 token 工作区运行，24 次历史分块数全部与时间线一致。Gated MLA 重跑了冻结的并行/融合样本。保留已有争用项后，并行整层 P90 从 25.34% 降到 19.22%。
- **DSA** 固定逻辑工作量重新置换物理页。保留显式复用后，私有页 P50/P90 为 8.46% / 12.28%，22 对可区分干预全部判对。移除额外的片外读取项后，私有页误差为 28.19% / 36.50%。拆分 gather、logits、Top-K 的新 indexer 候选在 B200 worker 上方向为 19/19，但 P50/P90 为 20.87% / 42.39%，仍保留诊断。三段 P90 分别为 48.14%、15.08%、77.20%，尾部主要待核对 gather 和 Top-K。
- **GDN / KDA** 重新测试热态与轮换状态池。轮换状态分别为 7.08% / 11.43%、10.10% / 19.47%，可区分方向为 13/13、15/15。草稿探针分别记录接受前缀、所选源状态和候选 checkpoint 写入字节。
- **DCP / PCP** 在 NV18 双 B200 人为推迟其中一个 rank 的 GPU 提交。用独立 NCCL 服务时间和两 rank 的就绪时间计算 rendezvous，AllGather 和 ReduceScatter 的每 rank 区间 P90 为 15.52% 和 14.53%。36 对中先到的 rank 的通信区间都更长。正式 worker 的通信和计算依赖仍需逐条确认，双卡 worker 路径保留诊断。

## 同架构预测

已通过源端验收且能推导工作量的 worker core 可以传入 `target_spec="b300"`、`"dv100p"` 或 `"dv105"`，返回 `status="scenario"`。输出带 B200 参考时间、分资源耗时下界和假设。Tensor 下界用数学 FLOPs 和目标峰值计算。片外下界扣除可由目标 L2 容纳的已知输入，DSA 等无法由 shape 唯一确定物理选区的路径只报告有依据的资源项。GDN/KDA decode 还按目标 SM 重算状态头波次，在固定启动时间下计算每 SM 服务不变和标量吞吐限制两种情景。现有 DeepSeek-V3 MLA worker 整层沿用原有目标接口。目标侧缺少分派、缓存命中与阶段重叠证据时，瓶颈保持未判定。[资源实现](../attention_sim/hardware/migration/worker.py) · [逐设备算例](../reports/b200/worker_attention/resource_score.json)

B300 的 vLLM 0.24 dense 归档复算得到相同的 48,978 条配对。目标绝对误差为 10.08% / 25.78%，直接沿用 B200 归档实测的基线为 9.69% / 22.02%。加速比误差为 8.85% / 18.07%，预测加速中位数为 1.000×，实测为 1.096×。vLLM 0.32 worker 及两个 DV 目标缺少同口径目标实测。[归档范围](../reports/migration/b200_to_b300/dense/README.md)

```bash
python -m harness.suites.worker_attention_followup outputs/resource_panels --resource-audit
python -m harness.validation.worker_resources data/raw/b200/worker_attention/resources.json.gz reports/migration/b200_to_b300/dense/paired.csv.gz outputs/resource_score.json
python -m harness.reproduce scores outputs/scores
```
