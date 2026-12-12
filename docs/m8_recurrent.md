# M8.1 · RM19 单 token 递归 Decode

[CPU 预测实现](../attention_sim/paths/delta/recurrent.py) · [实测数据](../data/raw/b200/resource/recurrent) · [逐例对照、干预与消融](../reports/b200/resource/recurrent/score.json)

## 本机 B200 验收

TP1，vLLM 0.32.0，V2 Model Runner，BF16 输入和卷积状态，FP32 递归状态。用保留真实层结构的 dummy 权重模型调用 scheduler 和原生层。每个配置先预热，再取五次 CUDA Graph 最后一个 decode 步中目标 kernel 的 GPU 耗时中位数。误差为预测与实测之差的绝对值除以实测。旧模型和新模型使用同一批实测。

| Worker core | 确认配置数 | 旧 P50 / P90 | 资源模型 P50 / P90 | 最大误差 | batch 翻倍方向 |
|---|---:|---:|---:|---:|---:|
| Kimi K3 KDA，96 头 | 42 | 23.23% / 25.19% | 6.64% / 9.27% | 20.28% | 14/14 |
| Qwen3.5 GDN，16 K 头、32 V 头 | 42 | 1.43% / 7.82% | 2.35% / 4.13% | 13.15% | 14/14 |

两条路径均通过 P50 < 15%、P90 < 30%、显著干预方向正确率 ≥ 85% 的标准。GDN 的中位误差较旧模型增加 0.92 个百分点。每条路径先检查 B=1～64 中的 29 个配置，past=32。确认轮 past=96，使用 35 个此前未测的 batch 和 7 个二次幂对照。模型只把历史长度用于状态版本。确认前对形状、预测、流量、launch 和旧模型耗时计算摘要，复算必须完全匹配。

每对干预的噪声阈值取较小中位数的 3% 和两组较大 MAD 的三倍中的较大值。实测变化超过阈值才计入分母，预测必须同向且超过阈值。Worker 只验收 batch 翻倍，无法据此保证相邻 batch 或任意调度变化的方向。

### 独立算子对照

KDA 使用 12、24、48、96 头，GDN 固定 16 个 K 头，V 头使用 16、32、48、64。每组含 4 种头数 × 12 个 batch。与首轮原生探测相比，KDA 有 45 个新形状和 3 个在波次边界重复测量的形状，GDN 有 48 个新形状。测量只包含已准备输入的原生核心。hot 代表重复访问相同槽位，工作集过大仍可能缺失。cold 在同一张图中先读两倍 L2 容量的独立缓冲，rotating 在多个槽位间轮换。准备动作都在计时区间外。

| 确认组 | hot P50 / P90 | cold P50 / P90 | rotating P50 / P90 | 头数翻倍、驱逐、轮换方向合计 |
|---|---:|---:|---:|---:|
| KDA | 8.22% / 14.01% | 12.58% / 17.22% | 7.79% / 12.22% | 180/184 |
| GDN | 8.06% / 14.86% | 12.45% / 14.81% | 9.04% / 12.72% | 152/153 |

GDN 首轮独立确认中，hot 为 16.95% / 30.15%，cold 为 24.32% / 27.66%。增加独立单 warp 投影探针，重新冻结后换 12 个 batch 验证，表中为新结果。KDA 与 GDN 的确认集分别见[冻结配置](../harness/validation/recurrent_panel.py)。

另外从 ops_simu 的 B200 归档按 generation 和单 token 筛选，只导入几何字段。KDA 和 GDN 各 44 个去重形状均已在本机实测，最大 batch 1024。相同形状的旧后端记录合并到本机对应的原生路径。扩展测试不代表 Worker 支持超过 64 个请求。独立算子的启动参数与旧权重在 batch 超过 64 时不做对照。

## 一个状态头的计算

每个请求的每个 V 头保存一块 V×K 的 FP32 矩阵。矩阵有 128×128 个元素，占 64 KiB。每步逻辑读取和写入各一次。下一个 token 需要上一版本，独立请求和头可以并行。

```text
Q, K, V, gate ──► 卷积与激活 ──► Q/K 归一化
                                      │
HBM ⇄ L2 ⇄ 状态块 S(t−1) ──► 衰减 D ──► Dk ──► r = β(v−Dk)
                               │                    │
                               └────► S(t) = D + rkᵀ ◄┘
                                         ├──► S(t)q ──► 输出处理
                                         └──► 写回，并发布新版本
```

- KDA 的通道衰减沿 K 维广播。原生 `kda_decode_fusion_many_heads_kernel` 含宽度 4 的短卷积、激活、归一化、递归、输出归一化和门控。每头一个 256 线程 CTA，寄存器 63 个/线程，36,356 B 共享内存。按 32 行分块，16 KiB 一次，双缓冲。
- GDN 的衰减为每个 V 头一个标量。`fused_recurrent_gated_delta_rule_packed_decode_kernel` 从卷积输出开始，到递归读出结束。每头 4 个单 warp CTA，各负责 32 行，寄存器 211 个/线程。卷积和输出归一化、门控在边界外。两条路径都不含输入和输出 GEMM。
- Worker 批量按 1、2、4、8、16、24、32、40、48、56、64 捕获。KDA 在补齐行上执行并访问保留槽 0，GDN 遇到空槽提前返回。逻辑状态只计真实请求，KDA 物理读写另计重复槽的访问。分别在 3→4、5→8、17→24 上使用 Worker 实际页跨度重放两步，6 组有效输出、状态和卷积历史均与私有填充槽逐位一致，未选槽未改变。8 组头数配置各做两次 FP64 参考检查，KDA、GDN 最大绝对输出误差分别为 0.00418 以内和 0.000038 以内。

## 如何得到耗时

`T = fill + max(compute, L2, HBM, warp_issue)`，其中 warp_issue 仅用于 GDN。参考求解器在首块准备后让不同 CTA 的稳态资源需求重叠，全部结束后发布状态。子项不能直接相加。

1. [独立矩阵块探针](../microbench/recurrent_resource.py) 测量衰减、点积、外积和组合操作。外积向量由外部提供，归约结果不用于更新。小网格测首块开销，多次寄存器内迭代取差测每 SM 计算服务。冷、热差值估计间接索引和状态读取的共同开销，索引已热时按两级依赖中的一级估计。
2. 计算项按每块的 FP32 工作量及驻留波次估算。向量运算按工作量分摊，非线性算子给出次数，SFU 开销包含在融合近似中。没有独立校准每次门控或每个子步骤的耗时。GDN 用[单 warp 探针](../microbench/recurrent_warp.py)测每 SM 的持续发射间隔。探针使用 255 个寄存器，原生为 211，两者在四个寄存器分区下均可驻留 8 个单 warp CTA。
3. 两条路径复用 16 KiB 传输曲线。GDN 采用相同字节粒度的带宽代理，另以单 warp 服务约束吞吐。L2 字节表示算子发出的有效读写，硬件计数器还会包含填充等内部流量。HBM 只估计主要的状态流量。Worker 按前置投影和层间访问使状态流式读写处理。
4. [独立缓存探针](../microbench/recurrent_cache.py)用 FP32 原位缩放扫描 16～384 MiB。热重放的读缺失率跨过 50% 的区间为 88～96 MiB，取中点 92 MiB。冷态下取大工作集写入量与计时区间显存写量之差的中位数，约 57.82 MiB。这部分写回延后，不能从整个服务的总流量中永久扣除。目标设备按 L2 比例推算，临界区域仍是近似。
5. [原生计数器对照](../data/raw/b200/resource/recurrent/counters.json)只做诊断。KDA B=16 时，重复状态的 DRAM 读写合计约 184 MiB，清空后约 143 MiB。独立驱逐可能让单个 kernel 更快，不能据此推断整个推理任务更快。

新增校准值库存共 **8 个**，两种块各有首块时间和 SM 计算服务，共享间接访问开销与两个缓存比例，GDN 另有一个发射间隔。单次 Worker 预测连同共享带宽采样点通常使用 KDA **5** 个、GDN **6** 个，小网格插值时分别为 **7**、**8** 个。硬件规格和 kernel 静态几何单列。移除计算下界没有改变本组 P90，表明它没有成为这些样本的主限制。移除 HBM 下界后 Worker P90 升至 KDA 35.46%、GDN 11.69%。移除单 warp 下界后 GDN hot P90 升至 30.09%。这些消融解释模型对资源的敏感度，尚未通过改变硬件频率独立验证瓶颈分类。

## 使用与迁移

```python
from attention_sim import Options, predict

problem = dict(family="kda", route="native_fused", execution="vllm_worker",
               phase="decode", boundary="core", heads=96,
               requests=[dict(id=str(i), past_tokens=96, query_tokens=1)
                         for i in range(32)])
result = predict(problem, options=Options(model="resource", trace=True))
print(result["latency_us"], result["service_us"], result["active_parameters"])
```

GDN 改用 `family="gdn", route="packed_decode", heads=32`。独立算子使用 `execution="prepared"`，可指定 `cache="hot"`、`"cold"` 或 `"rotating"`。状态版本以每个请求的 past_tokens 为起点，调用方将返回的 state_versions 用于下一步。该接口只模拟状态工作量和顺序。多 token、投机路径和整层不在本次资源模型内。

同一 B=32 Worker 配置的单位为 µs。B300、DV100P、DV105 使用 `target_spec`，返回 `status="scenario"`。按目标 SM 数重算并发和波次，标量项按每 SM 吞吐比迁移，L2 吞吐按 SM 数缩放，显存按规格带宽比缩放。假定相同的 kernel、每 SM 发射间隔、首块延迟和缓存容量占比。目标侧没有匹配的实测精度结论。

| 算子 | B200 实测 | B200 预测 | B300 推算 | DV100P 推算 | DV105 推算 |
|---|---:|---:|---:|---:|---:|
| KDA | 73.76 | 71.35 | 70.93 | 280.28 | 820.37 |
| GDN | 25.06 | 25.53 | 25.40 | 92.81 | 266.73 |

## 复现

在仓库根目录执行 `python -m harness.validation.recurrent` 即可离线复算。重新测量需要 B200、vLLM 0.32.0、PyTorch、Triton、PyArrow 和 Nsight Compute。下列命令在临时工作副本中校准并复测，原工程中的数据保持不变。请在可见的单张空闲 B200 上运行。

```bash
set -e
export VLLM_USE_V2_MODEL_RUNNER=1
work=$(mktemp -d)
mkdir -p "$work/data"
cp -r attention_sim harness microbench benchmarks configs "$work/"
cp -r data/profiles "$work/data/"
ln -s "$(realpath ../ops_simu)" "$work/archive"
export PYTHONPATH="$work:$(realpath ../gemm-sim):${PYTHONPATH:-}"
cd "$work"
out=data/raw/b200/resource/recurrent
profiles=data/profiles/b200
mkdir -p "$out"
python -m microbench.recurrent_resource "$out/probes.json" "$work/recurrent_resource.json"
cp "$work/recurrent_resource.json" "$profiles/"
python -m microbench.recurrent_warp "$out/warp.json" "$work/recurrent_warp.json"
for probe in cache counters; do
  ncu --profile-from-start off --cache-control none --clock-control none \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
      --page raw --csv --print-units base --log-file "$out/$probe.csv" \
      python -m "microbench.recurrent_$probe"
done
python -m microbench.recurrent_cache --csv "$out/cache.csv" --out "$out/cache.json" --profile "$work/recurrent_cache.json"
cp "$work/recurrent_cache.json" "$work/recurrent_warp.json" "$profiles/"
python -m microbench.recurrent_counters --csv "$out/counters.csv" --out "$out/counters.json"
for family in kda gdn; do
  for route in worker native; do
    extra=()
    if [[ "$route" == native ]]; then extra=(--archive "$work/archive"); fi
    python -m "microbench.recurrent_$route" "$family" "$out/${family}_$route.json" "${extra[@]}"
    python -m "microbench.recurrent_$route" "$family" "$out/${family}_${route}_confirm.json" --confirm "${extra[@]}"
  done
done
python -m microbench.recurrent_padding "$out/padding.json"
python -m harness.validation.recurrent --out "$work/score.json"
```
