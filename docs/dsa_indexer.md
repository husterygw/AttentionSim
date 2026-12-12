# DeepSeek-V3.2 单 token 解码的稀疏索引选择

`family="dsa", boundary="indexer"` 在 CPU 上预测 B200 从准备好的 index Q、每个 index head 的权重、已插入本步 K 的分页缓存，到输出每请求 2048 个逻辑 token ID 所需的 GPU 时间。每个请求生成一个 token，可见候选长度等于历史长度加一。支持均匀 batch 1–128、可见长度 1–65536、64-token 私有页、64 个 index head 和 128 维输入。服务使用冻结参数。产生 Q/K 的投影、RoPE、量化写入、主 sparse MLA 和后续输出投影属于其他边界。

```bash
attention-sim predict --backend vllm --problem configs/cases/dsa_indexer.json
```

例如 B=1、可见长度 8192 时，当前资源模型预测打分 3.99 µs、Top-K 5.06 µs、整段 9.05 µs，本机实测整段 8.37 µs。[算例](../configs/cases/dsa_indexer.json) · [CPU 建模](../attention_sim/paths/dsa/decode_indexer.py)

## B200 decode 资源模型

通过 `predict` 选择 `Options(model="resource")`，输入沿用 `family="dsa"`、`boundary="indexer"` 和单 token 请求，可显式指定 `phase="decode"`、`cache="warm"` 或 `cache="cold"`。默认暖态表示原生算子 CUDA Graph 稳定重放。入口覆盖当前已准备好的 E4M3 index Q、私有 64-token index K 页和已构造的调度元数据。主 sparse attention、投影、cache 写入、worker 调度和 eager 计时属于其他边界。

```python
from attention_sim import Options, predict

result = predict(
    {"family": "dsa", "phase": "decode", "boundary": "indexer",
     "requests": [{"id": "request-0", "query_tokens": 1, "past_tokens": 8191}]},
    options=Options(model="resource", trace=True),
)
```

- **打分。** DeepGEMM 把每个请求分成 256-token split，均衡分给 148 个 CTA。尾部仍发射完整 Tensor tile，只有可见位置提供有效分数。模型分别统计有效 K、物理页、补齐页请求、Q/权重与 FP32 logits 写入。首读和稳态分开计量。Tensor 加权归约仍作为一个融合服务，与 L2 和 HBM 流量服务并行取最大值。热工作集跨过测得的 L2 驻留区间时，模型逐步将读量转入 HBM。可用 `scan_critical_service` 查看占用扫描关键路径的服务。[原语硬件计数器](../data/raw/b200/resource/dsa_indexer/counter_evidence.json) · [首读冷热探针](../data/raw/b200/resource/dsa_indexer/readiness.json)
- **Top-K。** 选择依赖打分产生的 logits。`B≤64` 使用 cooperative，按实际行数选择每行 16、8、4 或 2 个 CTA。`B>64` 在长度小于 65536 时使用 filtered，在长度等于 65536 时使用 sampled。候选不超过 2048 时仍执行填充和选择 kernel。模型根据选择分支计入候选读取、独立测得的选择服务、工作区和输出写入。所有候选都输出固定的 2048 个 int32 槽位。[选择器分派](../data/raw/b200/resource/dsa_indexer/dispatch.json) · [cooperative CTA 边界](../data/raw/b200/resource/dsa_indexer/geometry.json)
- **原生 worker 对照。** 本机 vLLM 0.32.0 的 V3.2 worker 先构造 metadata，再调用相同角色的 SM100 paged MQA 打分及对应的原生 Top-K。实际 CUDA Graph 中，63 个请求补到 64 行，65 个请求补到 72 行。该输入合同描述算子的准备边界，worker 的有效行数应从实际调度取得。[真实 worker 轨迹核对](../data/raw/b200/resource/dsa_indexer/worker.json)

### 资源模型的本机验收

确认轮用 `ops_simu` 的批量和上下文分布选出 32 个新形状，与校准、此前曲线验证及首轮资源验证均无重叠。每个形状先冻结预测，在同一张 B200 上取七组 CUDA Event 样本，再单独抓原生轨迹校验 kernel 和网格。26 组 Nsight 计数均符合打分发射量。七组并列分数案例覆盖三种选择路径，其中 sampled 的案例包含 65536 个候选。 [冻结预测](../reports/b200/resource/dsa_indexer/frozen.json) · [原生样本](../data/raw/b200/resource/dsa_indexer/native.json)

| 确认轮边界或分派 | 形状数 | 资源模型 P50 / P90 | 同批曲线模型 P50 / P90 |
|---|---:|---:|---:|
| Indexer 整段 | 32 | 3.56% / 9.76% | 5.76% / 12.24% |
| 打分 | 32 | 2.03% / 4.90% | 2.48% / 6.99% |
| Top-K | 32 | 2.83% / 7.89% | 3.17% / 51.83% |
| Cooperative 整段 | 20 | 4.29% / 9.87% | 5.69% / 11.96% |
| Filtered 整段 | 8 | 3.18% / 7.08% | 3.81% / 13.23% |
| Sampled 整段 | 4 | 0.44% / 0.70% | 6.36% / 8.22% |

冷缓存打分方向和上下文增长方向各判对 7/7。一个 B=96、N=13211 的对照中，两种初始缓存状态的差值落在实测噪声内。B=83、N=65536 的 sampled Top-K 实测 21.04 µs，资源模型预测 21.17 µs，同批曲线模型预测 34.14 µs。三种路径均通过发布门槛。档案共 29 个标量，打分共用 9 个，选择按分派只查对应的一组。验收范围为本机 B200 和准备好的 decode indexer。 [逐项验收](../reports/b200/resource/dsa_indexer/score.json) · [固定档案](../data/profiles/b200/dsa_indexer_resource.json)

### 从固定数据复现

```bash
raw=data/raw/b200/resource/dsa_indexer
out=$(mktemp -d)
python -m harness.calibration.dsa_indexer_resource counters \
  "$raw/counters.csv" "$raw/counter_markers.txt" "$raw/dispatch_counters.csv" \
  "$raw/dispatch_counter_markers.txt" "$out/counters.json"
python -m harness.calibration.dsa_indexer_resource build \
  --readiness "$raw/readiness.json" --geometry "$raw/geometry.json" \
  "$raw/probe.json" "$raw/dispatch.json" "$out/counters.json" "$raw/worker.json" "$out/candidate.json"
python -m harness.validation.dsa_indexer_resource freeze --confirmation \
  "$out/candidate.json" "$raw/probe.json" "$raw/dispatch.json" "$out/frozen.json"
python -m harness.validation.dsa_indexer_resource score \
  "$out/frozen.json" "$raw/native.json" "$raw/controls.json" "$out/score.json"
python -m harness.validation.dsa_indexer_resource publish \
  "$out/frozen.json" "$out/score.json" "$out/profile.json"
```

## 打分与选择怎样执行

1. **AB16 候选扫描。** 本机 vLLM NVIDIA V3.2 在先行的融合操作中完成 index K 写入，并将索引缓冲区预填为 -1。进入本边界时使用 E4M3 Q/K，每个 token 的 128 个 K 字节另带一个 FP32 scale，Q 的尺度已折入 FP32 head 权重。DeepGEMM 通过页表定位 K，计算每头的 Q·K，对各头结果做 ReLU、加权求和，产出每个有效候选一个 FP32 分数。B 个请求、N 个候选的有效点积工作为 2×B×N×64×128 FLOP，逻辑 K 流量为 B×N×132 字节。这是工作量统计，实际 HBM 流量还取决于缓存。
2. **AB17 Top-K。** 使用有效行长度屏蔽越界位置，在每个请求内选取最多 2048 个不同 ID。输出保留 2048 个槽位，多余位置为 -1。真实 decode 在 N≤2048 时仍启动打分和选择 kernel。此次本机 auto 分派在 B≤64 时用 cooperative，B>64 时用 persistent。persistent 内部还会按长度选 kernel，例如 B=128、N=64 观察到 filtered Top-K，N=65536 观察到 sampled Top-K。
3. **校准与组合。** AB16 单测原生 paged logits。AB17 在提前生成且保持原始 stride 的 logits 上单测选择。两段串行执行，预测整段时间取两段之和。在 176 个独立原语几何上采 7 组热 CUDA Graph 时间，根据 batch、可见页数以及 Top-K 后端和长度分别保留插值锚点。每条训练曲线按 6% 插值误差容限精简，参数随包固定。本轮覆盖单卡标准 CUDA Graph，logits 容量固定为 65536，页表、调度元数据在计时前准备。[原始微基准](../data/raw/b200/dsa/primitives.json) · [固定参数](../data/profiles/b200/dsa_indexer.json)

## 本机验证

在 vLLM 0.32.0 上直接调用 NVIDIA V3.2 forward 使用的 `sparse_attn_indexer` 函数，保留其单 rank 的 cache insert 和 buffer clear 标志。使用合成输入、随机物理页映射，数值验证从独立 FP64 计算得出逻辑分数。先冻结预测，再在同一张 B200 计时。[原生算子入口](../benchmarks/vllm/dsa_indexer.py) · [预测锁和归档形状来源](../reports/b200/dsa/frozen.json)

| 49 个留出形状 | P50 耗时误差 | P90 | 绝对误差中位数 |
|---|---:|---:|---:|
| 候选打分 | 2.64% | 6.36% | 0.17 µs |
| Top-K | 4.35% | 17.60% | 0.19 µs |
| indexer 整段 | 6.35% | 11.45% | 0.56 µs |

40 个形状的 batch 和可见长度来自 ops_simu B200 generation 目录。另加 9 个插值和分派边界样本，整段 P50/P90 为 6.35%/10.99%。验证与校准的完整 (B,N) 均无交集；部分归档长度与相邻训练长度占用相同页数。这些数据验证当前曲线覆盖范围内的预测，跨芯片需另行验证。逐例检查首尾请求，共对照 90 行，FP64 参考分数最大绝对差小于 0.000001。两种后端另测 6 个并列分数和越界高分用例，检查合法集合、唯一性、优先取严格高于门限的候选和 -1 填充。[原始计时、数值和 kernel 时间线](../data/raw/b200/dsa/holdout.json)

首轮逐形状交替计时与抓 trace，发现微秒级读数受 profiler 开启影响。保持相同预测锁，最终采集先完成所有 CUDA Event 测量，再单独回放 trace。B=1、N=1024 控制样本在抓取前后分别测得 Top-K 1.85 和 2.64 µs。表中误差统一采用抓取前的时间。每形状在三个完整 replay 上核对实际 kernel 序列与两个独立阶段的序列。

## 上下文从 8K 增到 64K

固定每请求选择 2048 个 token。整段增量由 CUDA Event 测得，扫描和选择增量由完整 graph 时间线以首个 Top-K kernel 开始为界求得。事件计时和 profiler 是两套独立采样。

| Batch | 实测整段增量 µs | 预测增量 µs | 时间线扫描增量 µs | 时间线 Top-K 增量 µs |
|---:|---:|---:|---:|---:|
| 1 | 7.70 | 7.02 | 0.64 | 7.17 |
| 4 | 9.39 | 8.81 | 2.50 | 7.07 |
| 16 | 31.05 | 29.14 | 21.44 | 9.70 |
| 64 | 94.91 | 93.00 | 81.28 | 15.45 |
| 128 | 165.05 | 174.70 | 146.46 | 17.98 |

小 batch 的主要增量来自选择，较大 batch 的主要增量来自候选打分。这一分解能定位耗时阶段；区分 HBM、L2 与计算限制仍需要硬件计数器或受控干预。Top-K 最大偏差出现在 B=128、N=65536，预测 32.50 µs、实测 21.10 µs，高估 54.04%。完整 indexer 的最大误差出现在 B=1、N=16384，为 20.84%。[逐形状分数和成对增量](../reports/b200/dsa/score.json)

## 复现

CPU 可从发布材料校验配置和评分。独立重采依次运行原语采集、profile、freeze、collect、score，发布位置的输出文件须为空缺，使用新的工作副本。GPU 采集使用上述 B200 软件栈。

```bash
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores

python -m microbench.dsa_indexer data/raw/b200/dsa/primitives.json
python -m harness.validation.dsa_indexer profile data/profiles/b200/dsa_indexer.json
python -m harness.validation.dsa_indexer freeze reports/b200/dsa/frozen.json
OPENBLAS_NUM_THREADS=1 python -m harness.collect.dsa_indexer reports/b200/dsa/frozen.json data/raw/b200/dsa/holdout.json outputs/dsa-checkpoints
python -m harness.validation.dsa_indexer score reports/b200/dsa/score.json
```
