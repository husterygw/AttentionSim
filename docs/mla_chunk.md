# B200 BF16 MLA 带历史 prefill

每条请求传入已有的历史长度 `past_tokens=P` 和本轮新增的 `query_tokens=Q`。已有 8192 个 token 时，本轮可以送入 384 个，下一轮从 8576 开始再送入 137 个。单卡、均匀 batch、私有分页 cache、DeepSeek-V3 维度下，CPU 模拟 vLLM 的 `FLASHINFER_MLA → forward_mha → FLASH_ATTN (FA4)`。Q=1 使用已有 decode；P=0 且 Q>1 使用首次 prefill。本页记录 BF16 输入、计算、输出和 cache 的验证。其他精度见[FP8 带历史 prefill 的建模与对照](mla_chunk_precision.md)。

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/mla_chunk.json
```

## 一个服务 iteration 在 GPU 上做了什么

| 顺序 | 工作与规模 |
|---|---|
| 新 token 投影与 attention | 将新 latent 投影为每头的 K 内容与 V；拼接 K 的位置分量。Q 个 query 做因果 attention，每头有 Q(Q+1)/2 个有效对，输出部分结果与 LSE |
| 读取历史 | 按页表收集每条请求的历史 latent 和位置分量。BF16 每个历史 token 的逻辑 cache 读取量是 (512+64)×2=1152 字节，各头共享 |
| 历史展开与 attention | 每个历史分段用一次 GEMM 展开 latent。M 为该段总 token 数，N 为 256×head 数，K 为 512。拼接后，各 query 对同请求的全部历史作非因果 attention，每头合计 Q×P 个有效对 |
| 归并 | 依据 LSE 合并同一请求跨分段的部分结果，再与新增部分归并。只占一个历史分段时直接使用该段输出。对新的请求范围，vLLM 将 partial 和 LSE 写到对应切片 |

Q 由调用方决定。后端历史工作区默认取本次 B200 配置实际使用的 65536 行，`workspace_tokens` 可传入其他按 64 行页大小对齐的容量。规划器依次装入各请求的历史，跨段时保持起点页对齐。返回的 `schedule.chunks` 给出起始请求、每个请求的历史起点和实际长度。例如 B=8、P=8192 时一个工作区恰好装满；相同 Q 下把 P 改为 8200，就需要第二个分段。FA4 自身对 KV 的 split 是另一层调度，返回在 `schedule.history`。

## 哪一段时间用于服务仿真

| boundary | 输入与输出 |
|---|---|
| `core` | 各段 Q/K/V 已展开。包含新增和历史 attention、分段 partial 处理和最终归并 |
| `forward_mha` | Q、新增 latent 和位置分量已准备好，历史来自 cache。另含新增与历史的 K/V 投影、拼接及历史 gather |
| `total` | 在同一步 cache 中写入新增 token，然后执行完整 forward_mha |

`latency_us` 对应所选边界，`boundary_us` 同时给出三者。服务模拟器若已单独计入 cache 更新，可选 `forward_mha`；若将本步 cache 更新一起交给 attention-sim，可选 `total`。这些时间均从上游 Q、latent 和位置分量就绪开始。metadata 在计时前准备；测试没有运行模型权重加载、服务调度器或外部输出投影。

CPU 复用首次 prefill 的因果 FA4 服务和 BF16 cache 写入曲线。非因果历史 attention 根据每段长度、有效工作块数、KV tile 深度以及 split 并行度估时。GEMM-Sim 的 B200 预测在校准时导出为 M 轴网格，并以固定单权重、实际 576 行跨度的 BF16 视图做独立微基准校正。常规预测只读取随包提供的固定 profile。gather、拼接及最终归并各自使用独立部件计时。新增与历史都需投影和拼接，每次只计一次。[CPU 实现](../attention_sim/paths/mla/chunk.py) · [固定参数](../data/profiles/b200/mla_chunk.json)

## 本机验证

### 本机 worker 的 expanded MLA 资源模型

资源路径使用 B200 的 vLLM 0.32.0、TP1、128 个 Q 头与 BF16 latent KV。首次 prefill 和历史 chunk 均调用 `FLASH_ATTN` 的 SM100 FA4。两条路径的 QK 维度为 192，PV 维度为 128。每个请求的 `query_tokens` 指定当步新增长度，`past_tokens` 指定历史长度。当前 worker 发布范围为 B=1、2、4、8 的均匀私有缓存，`B × Q ≤ 8192` 且 `P + Q ≤ 16384`。[原生分派、页表和历史 metadata](../data/raw/b200/resource/worker_mla_expanded/native_dispatch.json)

资源模型按实际 Q/K tile 和因果边界生成发射工作量。当前段每头有 `Q(Q+1)/2` 个有效对，历史段每头有 `QP` 个有效对。FA4 复用 B200 的 L2/HBM 服务，主核的 Tensor 与在线归一化使用同后端独立探针校准。12 次硬件计数器测量均匹配推导的启动网格和 Tensor FLOPs。在验收范围内，历史分段由 vLLM 的 65,536 行工作区和 32-token 页对齐决定。[FA4 计数器](../data/raw/b200/resource/worker_mla_expanded/counters.json) · [资源实现](../attention_sim/paths/mla/worker_expanded.py)

`core` 计当前 FA4、历史 FA4、跨段 partial 处理与最终 LSE 归并。`forward_mha` 还计出现在真实时间线中的历史 gather、K/V 展开、K 拼接和首次 prefill 输出拷贝。投影每次使用一项 GEMM-Sim 导出的服务，并加上独立的 576 元素输入行跨度对照所测得的差值。`kv_update` 独立估计 `concat_and_cache_mla`。这些边界共用同一份冻结预测。[独立首轮 prefill 探针](../data/raw/b200/resource/worker_mla_expanded/first_probe.json) · [独立历史探针](../data/raw/b200/resource/worker_mla_expanded/history_probe.json.gz)

```python
from attention_sim import Options, predict

spec = {
    "family": "mla",
    "execution": "vllm_worker",
    "boundary": "forward_mha",
    "requests": [{"id": "r0", "query_tokens": 129, "past_tokens": 1536}],
}
result = predict(spec, options=Options(model="resource", trace=True))
```

从 `ops_simu` 的 MLA 分布各选 24 个新 shape。首次 prefill 覆盖 128、256 的 Q tile 边界，历史组有 6 个形状跨默认工作区。每个 shape 在本机 worker 测三次，逐次核对 Q/P、物理页表、历史分段、阶段顺序和 FA4 网格。

| 路径和计时边界 | 资源模型 P50 / P90 | 旧模型 P50 / P90 |
| --- | ---: | ---: |
| 首次 prefill `core` | 5.77% / 14.35% | 4.86% / 13.98% |
| 首次 prefill `forward_mha` | 5.13% / 9.03% | 5.14% / 9.34% |
| 历史 chunk `core` | 5.74% / 20.14% | 15.43% / 23.87% |
| 历史 chunk `forward_mha` | 4.37% / 17.88% | 9.81% / 14.57% |

固定 Q/P 改变历史工作区时，可区分方向为 `core` **12/12**、`forward_mha` **11/12**。对于 B=8、Q=53、P=5120，缩小工作区后整个 `forward_mha` 实测增加 91.69 µs，预测增加 56.06 µs，低于该对照的判定阈值。历史 FA4 的阶段 P50/P90 为 7.82% / 22.44%，跨段 copy 为 24.94% / 35.08%。KV 写入仍标记为诊断，首次与历史 prefill 的 P90 分别为 39.72% 和 52.26%。[阶段与工作区逐例评分](../reports/b200/resource/worker_mla_expanded/score.json) · [发布参数](../data/profiles/b200/worker_mla_expanded.json)

在源码目录使用归档证据复现已发布 profile。GPU 重采使用 `native --phase prefill`、`native --phase chunk` 和 `controls` 子命令。

```bash
raw=data/raw/b200/resource/worker_mla_expanded
out=$(mktemp -d)
python -m harness.calibration.worker_mla_expanded build \
  "$raw/first_probe.json" "$raw/history_probe.json" "$raw/counters.json" "$raw/native_dispatch.json" "$out/candidate.json"
python -m harness.validation.worker_mla_expanded freeze \
  "$out/candidate.json" "$raw/first_probe.json" "$raw/history_probe.json" "$raw/native_dispatch.json" "$out/frozen.json"
python -m harness.validation.worker_mla_expanded score \
  "$out/frozen.json" "$raw/native_first.json" "$raw/native_history.json" "$raw/controls.json" "$out/score.json"
python -m harness.validation.worker_mla_expanded publish \
  "$out/frozen.json" "$out/score.json" "$out/worker_mla_expanded.json"
```

### 独立 forward 回放

48 个 (B,H,P,Q) 在校准前锁定。39 个样本的 (B,H,Q) 命中 ops_simu context 目录，41 个的 (B,H,P) 长度组合命中 decode KV 长度目录。四维组合均作为本轮带历史的工作负载构造。误差分母为本机 B200 GPU 2、vLLM 0.32.0 的热 CUDA Graph 计时，每形状每边界取 7 组，每组 8 次。预测在整段计时前冻结。真实 forward 调用使用 vLLM BF16 无量化 linear、同一份权重和随机排列的私有物理页。

| 组别 | 数量 | core P50 / P90 | forward_mha P50 / P90 | total P50 / P90 |
|---|---:|---:|---:|---:|
| 全集 | 48 | 4.92% / 15.82% | 9.15% / 17.11% | 9.36% / 16.63% |
| 单个历史分段 | 42 | 5.58% / 18.02% | 8.32% / 15.15% | 7.83% / 15.28% |
| 多个历史分段 | 6 | 2.21% / 5.50% | 17.16% / 17.49% | 16.68% / 17.53% |

48/48 的历史分段与后端 metadata 一致，attention/gather/prepare/combine/merge 的顺序及 FA4 主 kernel 的 grid 均与 trace 匹配。归档外长度含 17、127、129、384、511、513 等。数值检查覆盖每形状的首尾请求/头和新增序列的首、中、末位置；与 FP64 参考比较最大绝对误差 0.00374。另在同一份 cache 上连续追加 17、384、137 个 token，逐轮验证历史保持和当步写入；最后一轮在 256 行测试工作区中触发单请求跨段。48 个计时样本均使用默认工作区。[冻结形状](../configs/suites/mla/chunk.json) · [预测锁](../reports/b200/mla/chunk_frozen.json) · [本机原始数据](../data/raw/b200/mla/chunk_holdout.json) · [评分](../reports/b200/mla/chunk_score.json)

## 调试案例的预测与实测

B=1、H=8、P=8192、Q=512，单位为 µs；该例单列于 48 个盲测样本之外。阶段列来自独立重放，三个完整边界各自整体计时。数据在 producer 与 consumer 之间的 cache 状态以及 kernel 间隙会影响完整边界，不能将独立阶段的实测简单相加当作完整 forward 实测。

| 阶段 | 预测 | B200 实测 |
|---|---:|---:|
| 新增 K/V 投影 | 3.76 | 3.75 |
| 新增 K 拼接 | 5.38 | 5.12 |
| 新增因果 attention | 14.67 | 13.82 |
| 历史 gather | 7.17 | 6.93 |
| 历史 K/V 投影 | 14.95 | 14.32 |
| 历史 K 拼接 | 21.23 | 21.76 |
| 历史非因果 attention | 67.14 | 56.64 |
| 最终归并 | 2.66 | 2.78 |
| cache 更新 | 3.31 | 3.11 |
| **core** | **84.47** | **73.00** |
| **forward_mha** | **136.96** | **137.86** |
| **total** | **140.27** | **140.76** |

历史非因果 attention 是该 shape 最大的单段成本，也有最大的单段预测偏差。112 个部件几何中，89 个用于校准，23 个用于部件留出检查。gather、投影、拼接、归并的 P50/P90 分别为 2.49/9.92%、4.17/10.09%、6.02/10.16%、3.74/8.76%；历史 attention 为 11.86/21.38%，超过部件目标 10/20%。另一个误差集中点是多分段 forward，6 个形状的中位绝对偏差为 35.47 µs。整体时延精度与部件精度应分别使用。[案例实测](../data/raw/b200/mla/chunk_example.json) · [部件微基准](../data/raw/b200/mla/chunk_primitives.json)

## 复现

在 attention-sim 工程根目录运行。CPU 端用发布的微基准和 GEMM 网格重新生成 profile，并回放已有预测锁。重新采集文件使用新输出路径。

```bash
python -m harness.reproduce profiles outputs/chunk-profiles
python -m harness.reproduce scores outputs/chunk-scores
python -m harness.validation.mla_chunk freeze outputs/chunk-lock.json
python -m harness.collect.mla_chunk outputs/chunk-lock.json outputs/chunk-observations.json outputs/chunk-checkpoints
python -m harness.validation.mla_chunk score outputs/chunk-score.json --lock outputs/chunk-lock.json --raw outputs/chunk-observations.json
```
