# B200 上的 DeepSeek V4.0 SWA 与 HCA decode core

从每个请求本步的 64 头 BF16 Q、已写好的分页 KV、有效索引和已准备好的调度信息开始，预测单 token decode 到 BF16 attention 输出的设备耗时。采用 V4-Flash 配置、单卡 TP=1、热缓存和同一层类型复用调度信息的场景。模型可直接在 CPU 上运行。输入投影、当前 token 写入、压缩器更新与提交、metadata 构建、输出投影及主机提交属于此边界之外的工作。

```bash
attention-sim predict --backend vllm --problem configs/cases/v4_decode.json
```

## 资源模型

`predict` 在 B200 上支持 SWA、HCA direct 和 HCA split-KV 的单 token、64 头、私有分页 decode。以本地 vLLM 0.32.0 的默认 FlashMLA 后端核对入口。测量从已经准备好的 BF16 Q、两类 KV 页、有效索引及分片信息开始，结束于 BF16 attention 输出。默认是热 CUDA Graph 重放，`cache="cold"` 对应预先驱逐缓存的原语诊断。压缩写入、索引构建、调度器初始化和投影位于该模型的边界之外。 [worker 采集](../data/raw/b200/resource/v4_decode/worker_hca.json)

```python
import json
from pathlib import Path
from attention_sim import Options, predict

spec = json.loads(Path("configs/cases/v4_decode.json").read_text())
result = predict(spec, options=Options(model="resource", trace=True))
print(result["latency_us"], result["service_us"], result["geometry"]["splits"])
```

```mermaid
flowchart LR
    W["SWA 私有页<br/>最后 min(P+1,128) 条"]
    C["HCA 私有页<br/>floor((P+1)/128) 条已提交"]
    Q["BF16 Q / 有效索引"]
    K["分页加载与解包<br/>E4M3 + BF16 RoPE + scale"]
    M["64 条记录一 tile<br/>BF16 QK → online softmax → BF16 PV"]
    D["每头加入一次 sink<br/>写 BF16 输出"]
    P["每个分片写 FP32 O 与 LSE"]
    A["combine 提前启动<br/>等待主 kernel 写完"]
    W --> K
    C --> K
    Q --> M
    K --> M
    M -->|整行| D
    M -->|跨分片| P
    P --> A --> D
```

1. **计算可见集合和页布局。** 本步可见 P+1 个 token，HCA 在 P=127 首次读到一条压缩记录。窗口和压缩池共同参与同一归一化。每条共享 K=V 记录占 584 B。worker 的 SWA 页含 64 条，HCA 的 256-token 逻辑页含 2 条物理记录。独立 SWA 的实际 stride 为 37,440 B，混合 dummy 模型中 HCA 层的两种页绑定 stride 均为 47,808 B。原语使用对应 stride，模型区分页有效字节和绑定 stride。 [SWA worker](../data/raw/b200/resource/v4_decode/worker_swa.json) · [HCA worker](../data/raw/b200/resource/v4_decode/worker_hca.json)
2. **还原主 kernel 工作量。** 两个池各自向上取整成 64-entry tile，每个 tile 发射 8,388,608 个 BF16 Tensor Core FLOPs。窗口索引容量为 128，HCA 容量由压缩条数和缓存分配决定。总索引容量超过 640 时启用 split-KV。调度按整批 tile、每个请求片段的 5 个调度权重和设备 SM 数划分。P=65662→65663 的准备态试验用原生 metadata builder 得到 512→513 条记录，主网格由 `[1,1,1]` 变为 `[1,148,1]`，分片数由 1 变为 11。 [边界试验](../data/raw/b200/resource/v4_decode/edges.json) · [vLLM 固定的 FlashMLA 版本](https://github.com/vllm-project/vllm/blob/v0.32.0/cmake/external_projects/flashmla.cmake)
3. **从依赖链和访存估计时间。** 主 kernel 使用启动、最长分区的串行 tile 服务，以及按 active CTA 从共用 B200 硬件档案取得的 L2 服务。冷缓存额外计算首次数据就绪和 HBM 回填。只有被拆分的请求写 FP32 部分输出，每分片每头为 512 个 FP32 value 加 1 个 FP32 LSE。combine 启动可与主 kernel 尾段重叠，读取部分结果必须等上一阶段结束。总时间按活动区间计算，`service_us` 同时保留两个 kernel 的估计时间和 PDL 重叠。 [FlashMLA combine 实现](https://github.com/vllm-project/FlashMLA/blob/0eee43b12f034b657133cf2afca6a72ebb6efccf/csrc/kernels/smxx/decode/combine/combine.cu)

固定档案共 11 个专用标量，由 55 个分项探针提取，共用 B200 的 L2/HBM 档案。22 次 Nsight 样本核对了发射 FLOPs 及 split 中间量。主 kernel 的 tile 服务包含解包、QK、online softmax 和 PV 的串行依赖，返回值可解释如何随工作量和访存变化。B200 的服务系数是该设备的校准结果。 [固定档案](../data/profiles/b200/v4_decode_resource.json) · [分项探针](../data/raw/b200/resource/v4_decode/probe.json.gz) · [计数器](../data/raw/b200/resource/v4_decode/counter_evidence.json)

### 独立 B200 验收

从 ops_simu 指向的归档只取 shape、路由字段和行号，再添加窗口、提交、split 阈值附近及混合长度样本。三组各 12 个不同形状，先冻结预测，再在本机以 vLLM 0.32.0 原生入口进行 CUDA Graph 实测。逐请求分片数、主 kernel 与 combine 的网格及线程块均匹配。分别检查窗口索引和压缩索引，FP64 参考中将窗口和压缩池合并后归一化。 [形状来源](../configs/suites/v4/resource_decode_catalog.json) · [冻结结果](../reports/b200/resource/v4_decode/frozen.json) · [实测](../data/raw/b200/resource/v4_decode/holdout.json)

| 路径 | 样本数 | 资源模型 P50 / P90 | 同批旧模型 P50 / P90 |
|---|---:|---:|---:|
| SWA core | 12 | 5.20% / 6.54% | 7.60% / 10.46% |
| HCA direct core | 12 | 5.29% / 7.18% | 6.35% / 8.32% |
| HCA split-KV core | 12 | 2.31% / 5.12% | 6.50% / 15.66% |
| HCA split-KV 的 combine | 12 | 4.18% / 13.25% | 10.21% / 33.19% |

驱逐缓存的 9 对中有 8 对达到变化阈值，方向全部一致。固定内容与有效条数、只改变索引容量来切换 split 的 8 对全部判对。全部 70 个准备态配置的 FP64 参考抽查最大绝对差为 0.00124。最大总时间误差出现在 7 个请求混合长度的 HCA split-KV，用时预测 18.67 µs、实测 24.06 µs，其中 combine 预测 10.86 µs、实测 16.48 µs。短 worker 实验覆盖 P≤1025。长 dummy 模型在进入 decode 前触发 CUDA 非法访存，约 65K 的切换证据来自已准备 KV 的原生 metadata 与 decode 实验。 [逐例评分](../reports/b200/resource/v4_decode/score.json)

在源码根目录从随库数据重新生成档案和评分。

```bash
raw=data/raw/b200/resource/v4_decode
out=$(mktemp -d)
python -m harness.calibration.v4_decode_resource counters \
  "$raw/counters.csv" "$raw/counter_markers.txt" "$out/counters.json"
python -m harness.calibration.v4_decode_resource build \
  "$raw/probe.json" "$out/counters.json" "$out/candidate.json"
python -m harness.validation.v4_decode_resource freeze \
  "$out/candidate.json" "$raw/probe.json" configs/suites/v4/resource_decode_catalog.json "$out/frozen.json"
python -m harness.validation.v4_decode_resource score \
  "$out/frozen.json" "$raw/holdout.json" "$raw/worker_swa.json" "$raw/worker_hca.json" "$raw/edges.json" "$out/score.json"
python -m harness.validation.v4_decode_resource publish "$out/frozen.json" "$out/score.json" "$out/profile.json"
```

## CSA decode 资源模型

CSA 从已准备的 BF16 Q、窗口与压缩 KV 页、每请求的局部 Top-K 索引开始。V4-Flash 的 Top-K 容量为 512。在本机 vLLM 0.32.0 的默认 worker 中，CSA 层先用 Triton 将局部 ID 转换为物理槽并计数，再启动 head64 FlashMLA。窗口索引宽度 128 与 Top-K 容量之和为 640，因此这一配置走 direct kernel。worker 观察到已有历史 `P=2→3` 时首次有压缩条目可读，`P=2046→2047` 时有效 ID 增至 512。 [官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json) · [本机 worker 证据](../data/raw/b200/resource/v4_csa/worker.json)

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v4",
    "variant": "csa",
    "boundary": "core",
    "requests": [{"id": "r0", "past_tokens": 8192, "query_tokens": 1}],
}, options=Options(model="resource", trace=True))
print(result["latency_us"], result["service_us"])
```

每个请求可传入 `selected_indices`，包含它的局部压缩条目 ID。ID 唯一且在本步已提交范围内，最多 512 个。只给形状时，以 `min(512, floor((P+1)/4))` 个选中条目生成可复现的私有随机分页情景。结果返回索引来源、已提交条数、选中条数、独立触页数及阶段耗时，默认使用热 CUDA Graph。生产 Top-K 搜索、压缩器写入和投影在此边界之外。

一个压缩页覆盖 256 个逻辑 token，存放 64 条 584 B 的缓存记录，页有效存储为 37,440 B。混合 dummy worker 中窗口与 CSA 页的绑定 stride 均为 47,808 B。主 kernel 沿用 SWA/HCA 的分 tile、BF16 Tensor Core、L2/HBM 和联合 softmax 模型。13 次 Nsight Compute 主 kernel 样本的 BF16 发射量均与推导一致。新增档案唯一生效的参数是单轮索引映射的固定时间 **1.312 µs**，由 23 组本机分项探针取得。9 对校准探针的索引布局变化均在噪声内。 [固定档案](../data/profiles/b200/v4_csa_resource.json) · [计数器](../data/raw/b200/resource/v4_csa/counter_evidence.json)

### 独立实测与复现

先冻结 32 个新形状，其中 25 个直接来自 ops_simu 指向的 B200 CSA 归档，其余覆盖边界和混合长度。用本机 vLLM 0.32.0 原生入口的 CUDA Graph 测总时间，并抓取索引映射和主 kernel 的 GPU 活动。所有测试的映射、分片、网格和线程块匹配。64 个准备态运行配置的 FP64 参考抽查最大绝对差为 0.00256。 [形状目录](../configs/suites/v4/csa_resource_catalog.json) · [冻结预测](../reports/b200/resource/v4_csa/frozen.json) · [实测](../data/raw/b200/resource/v4_csa/holdout.json.gz)

| 用时 | Top-K 未满 P50 / P90 | Top-K 已满 P50 / P90 |
|---|---:|---:|
| CSA core 总时间 | **2.88% / 8.42%** | **0.85% / 3.08%** |
| 索引映射 | 10.81% / 13.89% | 10.81% / 13.84% |
| FlashMLA 主 kernel | 2.61% / 7.49% | 1.41% / 2.68% |
| 同批旧模型总时间 | 4.63% / 7.86% | 3.67% / 5.36% |

冷热控制的 8 对全部判对方向。大 batch 的冷缓存惩罚幅度仍偏高，例如 B=128、P=1361，预测增加 4.74 µs，实测增加 1.79 µs。索引聚集与打散的 8 对实测差异均低于测量阈值，档案只记录对应触页与 sector 需求。 [逐案例与干预评分](../reports/b200/resource/v4_csa/score.json)

```bash
raw=data/raw/b200/resource/v4_csa
out=$(mktemp -d)
python -m harness.calibration.v4_csa_resource counters \
  "$raw/counters.csv" "$raw/counter_markers.txt" "$out/counters.json"
python -m harness.calibration.v4_csa_resource build \
  "$raw/probe.json" "$raw/worker.json" "$out/counters.json" "$out/candidate.json"
python -m harness.validation.v4_csa_resource freeze \
  "$out/candidate.json" "$raw/probe.json" "$raw/worker.json" configs/suites/v4/csa_resource_catalog.json "$out/frozen.json"
python -m harness.validation.v4_csa_resource score \
  "$out/frozen.json" "$raw/holdout.json" "$raw/worker.json" "$out/score.json"
python -m harness.validation.v4_csa_resource publish "$out/frozen.json" "$out/score.json" "$out/profile.json"
```

## CSA decode indexer

这个入口从已准备的 FP8 index Q、每头打分权重、已提交的私有 index K 页和调度信息开始，到每请求输出 512 个 int32 局部 ID 结束。B200 档案覆盖 vLLM 0.32.0、TP1、单 token decode、1–128 行、原始可见长度最多 262,144。默认预测热 CUDA Graph，`cache="cold"` 对应缓存驱逐探针。 [本机 worker 证据](../data/raw/b200/resource/v4_csa_indexer/worker.json)

```python
from attention_sim import Options, predict

out = predict({
    "family": "deepseek_v4", "variant": "csa",
    "boundary": "indexer", "phase": "decode",
    "requests": [{"id": "r0", "past_tokens": 8192, "query_tokens": 1}],
}, options=Options(model="resource", trace=True))
print(out["latency_us"], out["service_us"], out["geometry"]["topk_kernel"])
```

- **输入与输出。** 历史长度为 P 时有 `floor((P+1)/4)` 条已提交候选。索引 K 每条含 128 B E4M3 和 4 B FP32 scale，每个 256-token 逻辑页有 64 条物理记录。有效 ID 有 `min(512, floor((P+1)/4))` 个，其余槽填 `-1`。worker 在空池和短池仍启动打分和选择，选择 kernel 可直接填写短行的 ID。
- **打分。** 复用 DSA 的 DeepGEMM FP8 scan 服务和 B200 L2/HBM 曲线。按各请求实际候选数计算 256-entry split、尾块发射量、FP32 logits 写入和读写服务。19 次 Nsight Compute 样本的 Tensor 发射量全部匹配。 [计数器证据](../data/raw/b200/resource/v4_csa_indexer/counter_evidence.json) · [DSA scan 模型](dsa_indexer.md#b200-decode-资源模型)
- **选择。** 按实际执行行数选择 cooperative 或 persistent。worker 的 63 个请求补到 64 行，65 个请求走 persistent。persistent 在原始可见长度达到 98,304 时启动名为 sampled 的 kernel。本档案内压缩行长最多 65,536，因此该 kernel 在设备侧执行 filtered 分支。档案共 11 个新增标量，其中两个是输出缓冲区清空和空池仍有的 scan 启动耗时，其余按 cooperative 或 persistent 选择服务应用。 [vLLM host 分派](https://github.com/vllm-project/vllm/blob/v0.32.0/csrc/topk.cu) · [设备侧选择](https://github.com/vllm-project/vllm/blob/v0.32.0/csrc/sampled_topk.cuh) · [固定档案](../data/profiles/b200/v4_csa_indexer_resource.json)

从 89 个本地分项探针固化参数后，冻结 32 个独立形状。形状来自 ops_simu 指向的 CSA 归档及提交、分派、混合长度和长历史补点，其中 13 个直接采用归档形状。逐例核对 kernel、网格、有效 ID 数量及填充，抽样行的打分与 FP64 参考最大绝对差为 8.91×10⁻⁷。另在其中 8 个形状上，将原生 indexer 的局部 ID 直接交给 CSA core，在同一张 CUDA Graph 测整段。 [冻结预测](../reports/b200/resource/v4_csa_indexer/frozen.json) · [原始实测](../data/raw/b200/resource/v4_csa_indexer/holdout.json.gz)

| 边界 | 个数 | P50 / P90 |
|---|---:|---:|
| Indexer · cooperative | 16 | **9.20% / 13.91%** |
| Indexer · persistent | 16 | **1.22% / 4.71%** |
| Indexer + CSA core 同图 | 8 | **2.29% / 4.10%** |

缓存驱逐和候选长度增长的显著方向分别判对 **9/9** 和 **8/8**。冷缓存增加量仍偏低，例如 B=64、P=11713 的 indexer 预测增加 2.41 µs，实测增加 3.49 µs。本次组合覆盖打分、选择、索引映射和 FlashMLA。索引 Q 的投影与量化、两类压缩缓存的写入属于上游边界。 [逐例评分及干预结果](../reports/b200/resource/v4_csa_indexer/score.json)

```bash
raw=data/raw/b200/resource/v4_csa_indexer
out=$(mktemp -d)
python -m harness.calibration.v4_csa_indexer_resource counters \
  "$raw/counters.csv" "$raw/counter_markers.txt" "$out/counters.json"
python -m harness.calibration.v4_csa_indexer_resource build \
  "$raw/probe.json" "$raw/worker.json" "$out/counters.json" "$out/candidate.json"
python -m harness.validation.v4_csa_indexer_resource freeze \
  "$out/candidate.json" "$raw/probe.json" "$raw/worker.json" "$out/frozen.json"
python -m harness.validation.v4_csa_indexer_resource score "$out/frozen.json" "$raw/holdout.json" "$out/score.json"
python -m harness.validation.v4_csa_indexer_resource publish "$out/frozen.json" "$out/score.json" "$out/profile.json"
```

## CSA 与 HCA decode 压缩器

`boundary="compressor"` 从准备好的 FP32 KV 和 gate 投影开始，结束于状态更新与本步压缩记录写入。入口覆盖 B200、单卡、batch 1–128、每请求单 token 和热 CUDA Graph 重放。传入 `variant="csa"` 时默认预测 main cache，设 `cache_kind="index"` 可预测独立的 index K 写入。HCA 只有 main 路径。调用时只读取固定档案。

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v4",
    "variant": "csa",
    "boundary": "compressor",
    "cache_kind": "main",
    "requests": [
        {"id": "a", "past_tokens": 3},
        {"id": "b", "past_tokens": 7},
        {"id": "c", "past_tokens": 8},
    ],
}, options=Options(model="resource", trace=True))
```

每个请求先将当前 token 的 FP32 KV 和加过位置偏置的 gate 写入状态页。设历史长度为 P，压缩比为 r，本步完成后共有 `(P+1)//r` 条可见压缩记录。只有 `(P+1)%r==0` 时才发布一条，写入局部 ID 为 `(P+1)//r-1` 的记录。算例发布 ID 为 0、1 和空，提交分支分别读取 4、8 和 0 行状态。

| 路径 | 状态页的有效形状 | 提交处理 | 缓存记录 |
| --- | --- | --- | --- |
| CSA main | FP32 `[4, 2048]` | CuTe DSL 融合带权归约、RMSNorm、RoPE 和写入 | 584 B，E4M3 值、BF16 RoPE 分量与 UE8M0 scale 区 |
| CSA index | FP32 `[4, 512]` | Triton 融合带权归约、RMSNorm、RoPE 和写入 | 132 B，128 个 E4M3 值与一个 FP32 scale |
| HCA main | FP32 `[8, 1024]` | CuTe DSL 先归约 128 行，再读取 FP32 中间结果并完成 RMSNorm、RoPE 和写入 | 584 B，与 CSA main 的记录格式相同 |

CSA 首次提交归约 4 行，后续提交从前后两个 4-token 窗口各读对应的半行。HCA 以 8 个 CTA 处理一条输出，下一 kernel 读取每条 2,048 B 中间结果。在准备态图里，即使整批零提交，提交 kernel 仍启动，设备端条件跳过有效负载读写。结果返回各段耗时、逐请求可见及新提交记录、状态和中间量有效字节、缓存格式及实际绑定 stride。字节字段按算法访问量计算，用于解释差异及重算共享 L2 服务。

专用档案包含 15 个分段系数和 1 个共享图边界开销。分段系数来自 69 个独立微基准的原生 kernel 时间，覆盖零提交、首次提交、后续提交和半批提交。CSA 的首次与重叠窗口各有一个融合处理代价，HCA 大读量由 8-CTA 归约网格、共享 L2 速率及归约读取效率共同决定。模型按已驻留数据计算 L2 服务。 [固定档案](../data/profiles/b200/v4_compressor_resource.json) · [分项微基准](../data/raw/b200/resource/v4_compressor/probe.json.gz)

三层混合 dummy worker 的默认 vLLM 0.32.0 CUDA Graph 重放观察到 CSA main 与 index 两条分支在独立 stream 执行。HCA 在 P=127、255 两个应提交的步上均观察到状态写入，CPU metadata 同时标记 `c128_boundary=True`，GPU trace 缺少 C128 pool 和 store。关闭 breakable CUDA Graph 后复查仍有相同现象。HCA 压缩器和后续 core 的数值及耗时结论适用于准备态原生图。 [默认 worker 证据](../data/raw/b200/resource/v4_compressor/worker.json.gz) · [带 CPU metadata 的复测](../data/raw/b200/resource/v4_compressor/worker_metadata.json.gz)

### 本机 B200 验证

验证只从 ops_simu 归档读取 shape 锚点，根据压缩周期构造相邻的零提交与提交样本。三条路径各 16 个新形状，每条含 8 对独立对照。单段验证逐字节核对未选中的缓存区域，使用 FP64 参考核对实际提交的压缩向量。

同图验证包含 4 个 CSA 和 4 个 HCA 形状。CSA 两条压缩写入分支结束后，indexer 从刚写入的 K 页打分并选择，随后 core 读取选中的 main 页。HCA 写入的页由同图 FlashMLA 读取，覆盖 direct 与 split。验证在重放前清空本步的发布槽，重放后复核缓存、选择结果和 core 输出。

| 验证路径 | 样本 | P50 误差 | P90 误差 | 提交耗时变化方向 |
| --- | ---: | ---: | ---: | ---: |
| CSA main 压缩器 | 16 | 5.06% | 7.70% | 8/8 |
| CSA index 压缩器 | 16 | 5.31% | 8.79% | 8/8 |
| HCA main 压缩器 | 16 | 5.85% | 11.25% | 8/8 |
| 压缩写入与下游同图 | 8 | 4.27% | 6.33% | |

最大单段误差为 17.65%，来自 B=1、P=131071 的 HCA 提交，预测 7.16 µs、实测 6.08 µs。 [冻结预测](../reports/b200/resource/v4_compressor/frozen.json) · [本机实测](../data/raw/b200/resource/v4_compressor/holdout.json) · [逐例评分](../reports/b200/resource/v4_compressor/score.json)

```bash
raw=data/raw/b200/resource/v4_compressor
out=$(mktemp -d)
python -m harness.calibration.v4_compressor_resource \
  "$raw/worker.json" "$raw/probe.json" "$out/candidate.json"
python -m harness.validation.v4_compressor_resource freeze \
  "$raw/worker.json" "$raw/probe.json" "$out/candidate.json" "$out/frozen.json"
python -m harness.validation.v4_compressor_resource score \
  "$out/frozen.json" "$raw/holdout.json" "$out/score.json"
python -m harness.validation.v4_compressor_resource publish \
  "$out/frozen.json" "$out/score.json" "$out/profile.json"
```

## Worker decode 整层

`boundary="module"`、`execution="vllm_worker"` 从 BF16 hidden states 开始，到 attention 输出投影完成。档案覆盖 B200 TP1、DeepSeek V4.0 Flash 的 64 头 FP8 block 配置、单 token、热 CUDA Graph。它使用本机 vLLM 0.32 V2 worker 的图批量、页表和绑定缓存。测量边界到单个 attention 层输出，外层 mHC、MoE、调度与跨层权重置换在边界之外。

```python
from attention_sim import Options, predict

result = predict({
    "family": "deepseek_v4",
    "variant": "csa",
    "boundary": "module",
    "execution": "vllm_worker",
    "requests": [
        {"id": "a", "past_tokens": 2051},
        {"id": "b", "past_tokens": 511},
        {"id": "c", "past_tokens": 192},
    ],
}, options=Options(model="resource", trace=True))
```

1. **输入投影。** fused Q-lora/KV、CSA 两个 compressor 的 gate/KV 投影，以及 index 权重投影按 worker 观察到的 stream 依赖汇合。普通 FP8 block 投影使用 DeepGEMM，读取 GemmSim 的驻留 GEMM 服务，并按本机实际融合的 activation quant 与 scale packing 计算准备成本。CSA 的两路 compressor 投影为 cuBLAS BF16 输入、FP32 输出。index 权重投影为 BF16 输出。按完整图发射行数计算 GEMM，区分真正有 KV 槽的活动请求。
2. **注意力准备。** Q/KV RMSNorm 后，Q 投影及窗口 KV 写入、CSA 两路缓存发布和 index Q 准备按 stream 并行执行，再进入 indexer 和 FlashMLA。并流计算会争用 CTA 与数据服务。对零提交与提交的分项配对探针显示，在 B=16、P=150→151 时，准备阶段从约 19.1 µs 增至 32.3 µs，孤立压缩器的耗时差无法解释整个增量。模型复用独立原语，并对发布分支与并流 GEMM 的等待单独计费。 [分项时间线](../data/raw/b200/resource/v4_worker_module/stages.json)
3. **输出投影。** 反向 RoPE 和激活量化后，`wo_a` 发射一次 8 组 DeepGEMM `fp8_einsum`，每组 N=1024、K=4096，随后执行 `wo_b`。查询和输出权重的上下文服务通过共享 B200 带宽和分项探针估计。返回的 `service_us` 按关键路径分段，`stages_us` 和 `trace` 给出可重叠的子阶段及资源等待。档案含 19 个整层新增标量。

### HCA 默认 FULL 图的缓存发布

[长序列复测](m7.md#hca-仍存在原生-full-图发布缺口)将测试模型的 RoPE 表扩至 73,728 个位置。P=65,663 时，第 513 条压缩记录的索引已经指向待写槽位，但 FULL 图仍未发布该记录。

在混合 worker 的实际重放前，先向 P=127 和 P=255 对应的 5 个待写槽填入已知字节。CPU metadata 标记提交、且写入槽有效。默认 FULL 重放后 5 个槽均未改变。直接以同一步 metadata 调用同一原生 compressor，5 个槽均被发布。P=126 和 P=254 的零提交对照也保持了目标内容。

本机 V2 runner 捕获 FULL 图时将 forward context 设为 `NONE`。单 token dummy metadata 没有跨过 C128 提交边界，compressor 的主机条件在捕获时跳过了 pool 和 store。实际请求的提交标记在重放时无法改变图中已录制的 kernel。单 HCA 层 dummy worker 还遇到 MLA 页大小分配初始化失败。HCA 默认 worker 整层返回 `unsupported`，其准备态压缩器和 core 可按各自边界查询。 [槽位前后字节及 worker trace](../data/raw/b200/resource/v4_worker_module/hca_publication.json.gz)

### 整层留出验证

首轮 SWA P50 为 11.92%，CSA P50 为 15.73%，CSA 显著变化方向判对 5/8。随后增加 33 个 CUDA Graph 分项时间线探针，分别核对投影汇合、准备并流、压缩提交和输出侧的服务。整层耗时仅用于评分。最终重新冻结两组各 24 个新形状，以本机 vLLM 0.32 的原生层测量，使用来自实际 worker 的绑定页和 metadata。每条路径还有 9 个形状对照真实混合 worker 的 kernel 网格与依赖。重放前清空本步写入槽，重放后检查了缓存内容与层输出。 [最终冻结预测](../reports/b200/resource/v4_worker_module/frozen.json) · [实测](../data/raw/b200/resource/v4_worker_module/holdout.json.gz)

| 路径 | 形状数 | P50 APE | P90 APE | 显著变化方向 |
| --- | ---: | ---: | ---: | ---: |
| SWA | 24 | 1.63% | 2.30% | 6/6 |
| CSA | 24 | 1.65% | 4.18% | 12/13 |

CSA 在 P=767 时从 B=32 到 33，会从 32 行补齐为 40 行。实测增加 5.72 µs，预测增加 1.09 µs，未跨过实验的变化阈值。 [逐例评分](../reports/b200/resource/v4_worker_module/score.json) · [固定档案](../data/profiles/b200/v4_worker_module.json)

```bash
raw=data/raw/b200/resource/v4_worker_module
report=reports/b200/resource/v4_worker_module
out=$(mktemp -d)
python -m harness.calibration.v4_worker_module \
  "$raw/probe.json" "$raw/stages.json" "$raw/hca_publication.json" "$out/candidate.json"
python -m harness.validation.v4_worker_module freeze \
  "$out/candidate.json" "$raw/probe.json" "$raw/stages.json" "$raw/pilot.json" \
  "$raw/hca_publication.json" "$report/first_panel.json" "$out/frozen.json"
python -m harness.validation.v4_worker_module score \
  "$out/frozen.json" "$raw/holdout.json" "$out/score.json"
python -m harness.validation.v4_worker_module publish \
  "$out/frozen.json" "$out/score.json" "$out/profile.json"
```

## 当前调用示例与历史对照

算例有两个请求，过去长度分别为 127、131071。设 `variant="hca"`，两者分别读取 128、128 条窗口记录，加上 1、1024 条已提交的压缩记录。内核分成 3、18 个分片，当前预测 core 为 16.92 µs，主核 10.65 µs，归并 10.09 µs，两者重叠 3.81 µs。改为 `"swa"` 即可只走窗口路径。[可运行算例](../configs/cases/v4_decode.json)

### 归档实验如何计算时间

以下数据是原始独立实验的基线。当前资源入口使用上文的流水与重叠模型。

1. **先数可见条目。** 已有 P 个 token，本步完成追加后可见总长为 P+1。SWA 保留最后 min(P+1, 128) 个原始 token，HCA 还读取 floor((P+1)/128) 个压缩条目。位置 127 首次看到压缩条目，位置 128 开始滑窗淘汰。窗口与压缩池使用不同表示，即使覆盖了相同历史也都参加同一个 softmax。每头有一个零 value 的 sink，只在分母出现一次。
2. **从条目算工作量。** 每个条目是共享的 K=V，含 448 个 E4M3 值、64 个 BF16 RoPE 值和 8 字节 scale 区（7 个 UE8M0、1 个填充字节），逻辑存储为 584 B。QK 和 PV 各执行一次。64 个头访问 N 条时，有效 FLOPs 为 4×512×64×N。私有 SWA 页有 64 条，HCA 的 256-token 逻辑块容纳 2 条压缩记录；页首按 576 B 对齐。输出分别给出有效索引、逻辑 KV 字节和所触页的存储量。实际 DRAM 与 L2 传输取决于缓存及 kernel 读写，可用下文计数器核对。
3. **还原实际分派。** 本机 vLLM 0.32 默认选择 `DeepseekV4FlashMLAAttention._forward_decode → flash_mla_with_kvcache`，backend 为 `FLASHMLA_SPARSE_DSV4`。对 head64，每个计算 tile 覆盖 64 条记录，各池独立向上取整。原始索引宽 128，HCA 的压缩索引容量至少 128，再按 2 的幂增长。两者相加超过 640 时启用 split-KV，按整批 tile 数、148 个 SM 和原生每段 5 个 tile 的调度权重分配分片，另调 combine 合并。以单请求为例，P=65662 时已有 512 条压缩记录，仍走直接路径；P=65663 时变成 513 条，触发分片。所有 134 次对照均逐请求核对了原生分片数和 GPU trace。[CPU 模型](../attention_sim/paths/deepseek_v4/prepared_decode.py) · [本机调用与参考计算](../benchmarks/vllm/v4_decode.py)
4. **用微基准估计各段耗时。** 8 个独立 gather 探针读取两种实际页格式，在 4 个工作集大小上得到有效读速率。48 个受控算例独立改变有效窗口、压缩条数、索引容量和并发，分别记录主 kernel 与 combine 的时间，每个算例取 3 条时间线。主 kernel 由启动、最长分区的 tile 数、全卡平均 tile 数、两池读取需求和 batch 解释；combine 由最大分片数、需要归并的分片总数和 batch 解释。仅用这些分项时间做非负拟合，再冻结参数预测整段。tile 系数包含融合的解包、QK、softmax 与 PV，不能由单个系数证明计算或访存瓶颈。该模型的验收范围是 B200。[原始探针](../data/raw/b200/v4/decode_primitives.json) · [固定参数](../data/profiles/b200/v4_decode.json)

### 本地 B200 验证

从 ops_simu 指向的 1,959 行 HCA 归档中只读 shape 与路由字段。TP=1、64 头、单 token 共 207 行；在 batch≤128 及采集工作量上限内选 56 组，另加 8 组边界和 3 组混合长度，两种路径使用相同请求。batch 为 1–128，可见长度为 1–1,048,576；覆盖的是抽取的组合。先冻结逐例预测，再在 GPU 2 上用 Torch 2.13.0+cu130、vLLM 0.32.0 测量。每次用事件包住重放 8 个 forward 的热 CUDA Graph，七组取中位数。每组形状另采 kernel trace，并抽查首、中、末请求和三个 head 的全部 512 个输出通道，FP64 参考最大绝对差为 0.00233 以内。[形状与归档摘要](../configs/suites/v4/decode.json) · [冻结预测](../reports/b200/v4/decode_frozen.json) · [原始实测与 kernel](../data/raw/b200/v4/decode_holdout.json)

| 路径 | 个数 | P50 绝对百分比误差 | P90 | 最大 |
|---|---:|---:|---:|---:|
| SWA | 67 | 4.67% | 6.71% | 8.36% |
| HCA 全部 | 67 | 3.66% | 7.46% | 31.95% |
| 其中 HCA 直接执行 | 61 | 3.63% | 7.04% | 8.36% |
| 其中 HCA split-KV | 6 | 7.77% | 21.56% | 31.95% |

两条路径达到固定 schedule core 的 P50≤15%、P90≤30% 初始目标。SWA 的 batch=1、P=0 与单有效条目探针具有相同工作量，剔除它后 66 例 P50/P90 为 4.61%/6.67%。HCA 长尾出现在 batch=1、P=1,048,575，130 个分片全部判对，预测 62.30 µs，实测 47.22 µs；单独的 trace 显示 combine 用 39.23 µs，模型给 51.70 µs。该点表明大量分片归并的耗时仍可能高估。[逐例评分](../reports/b200/v4/decode_score.json)

固定 batch=16 增长历史时，窗口饱和后 SWA 的实测变化很小，HCA 则随压缩池增长出现台阶。

| 过去 token | SWA 预测 / 实测（µs） | HCA 预测 / 实测（µs） |
|---:|---:|---:|
| 128 | 9.3 / 9.6 | 10.9 / 11.3 |
| 10240 | 9.3 / 9.6 | 12.6 / 12.8 |
| 32768 | 9.3 / 9.6 | 15.8 / 16.4 |

另在 4 个算例上用 vLLM 原生 SWA metadata kernel 核对每个物理索引和有效长度，再连续预热 8 次采 Nsight Compute。batch=8、P=8192 的 SWA 和 HCA 样本中，DRAM 读取计数均为 0，L2 读请求分别为 50,841 和 45,424 个 32 B sector。P=131072 的 HCA 中，主 kernel 读取 DRAM 1,799,424 B，combine 产生 365,841 个 L2 读 sector。这些是单次计数，覆盖 kernel 中的 Q、KV、索引及适用的中间状态；缓存初态与并发改变时，读数也可能改变。[原始访存计数器](../data/raw/b200/v4/decode_traffic.csv)

### 复现

在源码根目录运行。工程的 `harness.reproduce profiles` 和 `scores` 分别在 CPU 上重建参数和评分。下面列出单独复核和 GPU 重采命令；新采集使用空输出位置，冻结命令使用当前发布的参数与 suite。要验证重新校准的模型，在工作副本先更新对应的固定参数，再冻结。

```bash
python -m harness.validation.v4_decode profile outputs/v4_profile.json
python -m harness.validation.v4_decode freeze outputs/v4_frozen.json
python -m harness.validation.v4_decode score outputs/v4_score.json
CUDA_VISIBLE_DEVICES=2 python -m microbench.v4_decode outputs/v4_primitives.json
CUDA_VISIBLE_DEVICES=2 python -m harness.collect.v4_decode --lock outputs/v4_frozen.json outputs/v4_holdout.json
python -m harness.validation.v4_decode score outputs/v4_rescore.json --lock outputs/v4_frozen.json --observations outputs/v4_holdout.json
CUDA_VISIBLE_DEVICES=2 ncu --csv --page raw --print-units base --clock-control none --cache-control none --metrics dram__bytes_read.sum,lts__t_sectors_op_read.sum --nvtx --print-nvtx-rename kernel --nvtx-include 'regex:v4_.*/' python -m harness.collect.v4_decode --traffic
```
