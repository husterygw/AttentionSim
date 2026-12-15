# 选择执行边界

[调用示例](../configs/cases/)包含输入规格。[预测路由](../attention_sim/routing.py)按模型家族、运行环境、边界和精度选取实现。使用 CLI 时应明确指定后端。服务仿真记录每次调用的 `status`、`boundary` 和 `validation_scope`，只对已计时的区间累加。

## Dense

[连续 BF16](resource_dense.md)按工作块、KV 流水和片上存储容量推进时间。[分页 GQA](../attention_sim/paths/dense/paged.py)按原生网格计算活跃 CTA 和每个 CTA 的 tile 数。首个 tile 的启动和数据就绪独立计费，后续块中在线归一化和复合流水取较慢者。BF16 与 FP8 使用同一份[稳态参数](../data/profiles/b200/paged_pipeline.json)，按物理存储精度计算搬运量。

针对每个请求，用 `past_tokens` 表示计算前的历史，用 `query_tokens` 表示本次新增位置。预先写好的 KV 已包含当前 token。只测 core 时，上游写入与索引准备需单独处理。显式计入更新时要考虑刚写入 KV 的缓存状态，不能再叠加一次写入。

## MLA

吸收式 Decode 让查询直接访问共享 latent 向量和位置向量。展开式 Prefill 与 Chunk 根据历史读取、解量化、投影、分块 attention 与输出合并计时。输入精度、KV 存储和投影精度是三个独立选项。

每条请求传入已有的历史长度 `past_tokens=P` 和本轮新增的 `query_tokens=Q`。已有 8192 个 token 时，本轮可以送入 384 个，下一轮从 8576 开始再送入 137 个。单卡、均匀 batch、私有分页 cache、DeepSeek-V3 维度下，CPU 模拟 vLLM 的 `FLASHINFER_MLA → forward_mha → FLASH_ATTN (FA4)`。Q=1 使用已有 decode。P=0 且 Q>1 使用首次 prefill。本页记录 BF16 输入、计算、输出和 cache 的验证。FP8 输入示例见[带历史的请求](../configs/cases/mla_fp8_chunk.json)。

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/mla_chunk.json
```

### 一个服务 iteration 在 GPU 上做了什么

| 顺序 | 工作与规模 |
|---|---|
| 新 token 投影与 attention | 将新 latent 投影为每头的 K 内容与 V。拼接 K 的位置分量。Q 个 query 做因果 attention，每头有 Q(Q+1)/2 个有效对，输出部分结果与 LSE |
| 读取历史 | 按页表收集每条请求的历史 latent 和位置分量。BF16 每个历史 token 的逻辑 cache 读取量是 (512+64)×2=1152 字节，各头共享 |
| 历史展开与 attention | 每个历史分段用一次 GEMM 展开 latent。M 为该段总 token 数，N 为 256×head 数，K 为 512。拼接后，各 query 对同请求的全部历史作非因果 attention，每头合计 Q×P 个有效对 |
| 归并 | 依据 LSE 合并同一请求跨分段的部分结果，再与新增部分归并。只占一个历史分段时直接使用该段输出。对新的请求范围，vLLM 将 partial 和 LSE 写到对应切片 |

Q 由调用方决定。后端历史工作区默认取本次 B200 配置实际使用的 65536 行，`workspace_tokens` 可传入其他按 64 行页大小对齐的容量。规划器依次装入各请求的历史，跨段时保持起点页对齐。返回的 `schedule.chunks` 给出起始请求、每个请求的历史起点和实际长度。例如 B=8、P=8192 时一个工作区恰好装满。相同 Q 下把 P 改为 8200，就需要第二个分段。FA4 自身对 KV 的 split 是另一层调度，返回在 `schedule.history`。

### 编译后的整层

这条路径预测 B200 上 vLLM 0.32.0 默认编译后的 MLA 层 GPU 耗时。采集用真实 V1 worker、DeepSeek-V3 的 128 个头和完整 MLA 维度、单层合成权重。每次先预热同一形状，再用实际请求复测三次。批内请求在恢复调度前一起入队，逐条核对 scheduler 所执行的 batch 与 token 数。每条数据保留 kernel 时间线、后端、页大小和 CUDA Graph 启动次数。

计时从输入 GEMM 开始，到输出投影结束。模型其余部分的 CUDA kernel 保留在原始 worker 执行中，计时区间覆盖 attention 层 GPU 活动。居于输入 GEMM 之前的量化融合进 embedding 或上游归一化时，归上游。用 GPU 活动区间的并集计时，避免重复计算重叠 kernel，也避免把 profiler 下的设备空隙算作算子工作。报告同时记录首尾时间跨度。该测量适合推理仿真中的 MLA 算子，服务请求时延还包含批调度、通信及其他层。[采集入口](../harness/collect/mla_worker_module.py)

### 使用

```python
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict

work = dict(
    shape_spec(4, 128, 512),
    boundary="module",
    execution="vllm_worker",
    kv_dtype="fp8",
    projection_dtype="fp8_block",
)
b200 = predict(work)
dv105 = predict(dict(work, target_spec="dv105"))
```

B200 返回阶段耗时、后端、32-token KV 页和 8192-token graph 捕获上界。支持 TP1、等长私有页、首次 prefill 和单 token decode，最多 32 个请求及 8192 个批内有效 KV token。默认 BF16 query prefill 使用 `FLASH_ATTN`。显式 FP8 query prefill 使用 `TRTLLM_RAGGED`。两种 KV 精度的 decode 使用 `FLASHINFER_MLA`。B300、DV100P、DV105 使用相同软件分派假设，目标资源缩放用于同架构情景估计。各组精度见[整层验收](projection_release.md)。

## DSA

[稀疏 core](resource_dsa.md)的入口假定选择已经完成。[整层](dsa_services.md)根据稠密、掩码和稀疏路径计入索引计算、映射、融合 attention 与投影。提供显式索引时，逻辑 ID 与页表决定物理访存。只给形状时使用输入协议约定的分布，无法恢复具体请求中的局部性。

## DeepSeek

V4.0 的滑窗、压缩、CSA 索引和 core 由独立阶段组成。V4.1 还区分滑窗、重新索引、复用和压缩发布。一次 [V4.1 整层调用](v41_worker_module.md)会按实际多流依赖计算关键路径。已准备状态的单独算子与整层有重叠。

### 状态一致性与适用边界

[原生 worker 记录](../data/raw/b200/resource/m7/sharing.json.gz) 覆盖三次独立请求，每次 prefill 后连续执行三步 FULL decode。逐步对照 C1/C2 两组的主缓存、Index K、候选块和 Top-K，18 次检查全部通过。一个物理位置由分配身份、页号、页内偏移共同确定。C1 每页 128 条，C2 每页 64 条，同一页号可以属于不同分配。

- 4,096-token 请求分别从头执行和命中 2,048 个前缀 token 后继续执行。命中时从位置 1,920 恢复，前 128 行重建滑窗，保留已命中物理页。两个请求首次 decode 的可见长度都为 4,097。C1 切分层重复写入末 128 行只算一次逻辑追加。
- 16,382-token 请求分成 8,192 和 8,190 两段。随后三步的可见长度为 16,383、16,384、16,385。每块含 8 个位置，最多选 2,048 块，第三步第一次排除一个块，保留最新块。只验证长上下文 Indexer 与状态，整层和 core 耗时上限仍为 8,192 个可见位置。
- Full 独占压缩写入。C2 每步更新环形状态，每两步发布一条记录。C1 Reindex 共用主 KV 与 Index K，在 Full 的候选块内更新 Top-K。Reuse 读取最新版本。对照实际槽位和写前标记，并用 StateStore 检查提交、候选可见性和回滚。事务 epoch 表示逻辑视图，物理追加另由发布计数确定。回滚是 CPU 事务测试，未测试 GPU 投机解码。
- 默认 dummy 专家权重的单步对照中，C1 有 16,385 个非有限 logits，最新块丢失。控制组在测试模型内将专家权重清零并设置有限 scale，沿用原生 vLLM attention 和调度。该对照用于检查执行路径，无法代表实际权重的选区分布。
- 混合长度 80、96、127、128、129、160、192、256 使用实际 prefill 元数据和独立的六层 attention 图。对照清零、继承、有限字节、全 0xff、再次清零五种初态，逐层检查有效行的有限性及逐值相等。此前非有限现象在本次条件下未复现，保留原计时协议的预热前清零。

#### HCA 仍存在原生 FULL 图发布缺口

[复测证据](../data/raw/b200/resource/m7/hca.json) 来自混合 worker。三个层的 RoPE 表和最大上下文都设为 73,728。历史长度 P 为 127、255、65,663 时，最新索引指向本步目标槽位，但 FULL 图重放后该槽位的标记字节全部保留。同一元数据下直接运行压缩器，分别改变 581、580、581 字节。P 为 126、254、65,662 时两个路径都保持不写。

P 从 65,662 增至 65,663 时，可见压缩记录从 512 增至 513。该 worker 的索引缓冲区最多容纳 640 项，即把 73,728 / 128 向上对齐到 128 的倍数。运行时元数据宽度从 512 变为 640。准备态 core 使用独立分配，后一项宽度为 1,024。二者均越过 512 项的分派边界。元数据检查只证明索引形成，无法证明缓存内容正确。

## Delta

KDA 与 GDN 使用递归状态。连续的请求必须带上正确的状态版本，推测解码还需根据接受的 token 数提交状态。

### 一个状态头的计算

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

### 如何得到耗时

`T = fill + max(compute, L2, HBM, warp_issue)`，其中 warp_issue 仅用于 GDN。参考求解器在首块准备后让不同 CTA 的稳态资源需求重叠，全部结束后发布状态。子项不能直接相加。

1. [独立矩阵块探针](../microbench/recurrent_resource.py) 测量衰减、点积、外积和组合操作。外积向量由外部提供，归约结果不用于更新。小网格测首块开销，多次寄存器内迭代取差测每 SM 计算服务。冷、热差值估计间接索引和状态读取的共同开销，索引已热时按两级依赖中的一级估计。
2. 计算项按每块的 FP32 工作量及驻留波次估算。向量运算按工作量分摊，非线性算子给出次数，SFU 开销包含在融合近似中。没有独立校准每次门控或每个子步骤的耗时。GDN 用[单 warp 探针](../microbench/recurrent_warp.py)测每 SM 的持续发射间隔。探针使用 255 个寄存器，原生为 211，两者在四个寄存器分区下均可驻留 8 个单 warp CTA。
3. 两条路径复用 16 KiB 传输曲线。GDN 采用相同字节粒度的带宽代理，另以单 warp 服务约束吞吐。L2 字节表示算子发出的有效读写，硬件计数器还会包含填充等内部流量。HBM 只估计主要的状态流量。Worker 按前置投影和层间访问使状态流式读写处理。
4. [独立缓存探针](../microbench/recurrent_cache.py)用 FP32 原位缩放扫描 16～384 MiB。热重放的读缺失率跨过 50% 的区间为 88～96 MiB，取中点 92 MiB。冷态下取大工作集写入量与计时区间显存写量之差的中位数，约 57.82 MiB。这部分写回延后，不能从整个服务的总流量中永久扣除。目标设备按 L2 比例推算，临界区域仍是近似。
5. [原生计数器对照](../data/raw/b200/resource/recurrent/counters.json)只做诊断。KDA B=16 时，重复状态的 DRAM 读写合计约 184 MiB，清空后约 143 MiB。独立驱逐可能让单个 kernel 更快，不能据此推断整个推理任务更快。

新增校准值库存共 **8 个**，两种块各有首块时间和 SM 计算服务，共享间接访问开销与两个缓存比例，GDN 另有一个发射间隔。单次 Worker 预测连同共享带宽采样点通常使用 KDA **5** 个、GDN **6** 个，小网格插值时分别为 **7**、**8** 个。硬件规格和 kernel 静态几何单列。移除计算下界没有改变本组 P90，表明它没有成为这些样本的主限制。移除 HBM 下界后 Worker P90 升至 KDA 35.46%、GDN 11.69%。移除单 warp 下界后 GDN hot P90 升至 30.09%。这些消融解释模型对资源的敏感度，尚未通过改变硬件频率独立验证瓶颈分类。

### 带历史的分块计算

### 如何调用

```python
from attention_sim import Options, predict

result = predict(
    dict(family="gdn", phase="chunk", execution="vllm_worker",
         route="native_prefill", boundary="core", target_spec="b200",
         requests=[dict(id="request-0", past_tokens=512, query_tokens=65)]),
    options=Options(model="resource", trace=True),
)
print(result["latency_us"], result["state_versions"])
for step in result["steps"]:
    print(step["backend"], step["lengths"], step["stages"])
```

这里 prefix cache 已经保留第 512 个 token 后的状态。GDN 先处理 64 个 token，得到版本 576，再调用 递归 core 的 packed decode 处理 1 个 token，得到版本 577。改成 KDA 时，FlashKDA 一次处理 65 个 token，在偏移 64 处保存 checkpoint，最终版本同样为 577。历史长度只决定状态版本与调度，无需重读前 512 个 token。

- 普通首次输入使用 `phase="prefill"`，历史长度为零。`chunk` 要求正历史长度。每个请求提供唯一字符串 ID 和正整数的 query 长度。输入 BF16，状态 FP32，K、V 维度都为 128。
- `execution="vllm_worker"` 覆盖本机 vLLM 0.32.0 的 V2 runner，TP1。Kimi K3 使用 96 头，Qwen3.5 使用 16 个 K 头与 32 个 V 头。支持 1～8 条等长请求，历史一致且按 16 对齐，单条总长和批次新增总量均不超过 8192。新增至少 2 个 token。单 token 入口见 递归 core。
- 默认 `execution="prepared"` 直接运行已备好输入和初态的原生算子，可变长，1～64 条请求，每条 1～32768 个新 token。KDA 头数可选 12、24、48、96，GDN 固定 16 个 K 头，可选 16、32、48、64 个 V 头。此模式的单 token 强制走 context。历史初态由调用者提供，没有 Worker 的前缀缓存切分或导出。数值验证覆盖续算，prepared 的批量耗时对照使用零初态。
- `latency_us` 仅含各步核心 kernel 的 GPU 时间。卷积、输出门控和 checkpoint 导出在 `auxiliary_us` 单列。投影 GEMM、调度、权重、prefix 预热、输入变换及其它模块时间均不计入。只提供单次调用的逻辑版本，跨调用的真实缓存管理与 speculative rollback 留给后续工作。

### 一次计算怎样拆开

每个请求、每个 V 头各有一个 128×128 的 FP32 状态，布局为 value × key。对归一化的 Q、K，先衰减旧状态，再算残差并更新状态。KDA 对 key 维逐通道衰减，GDN 每个头使用一个衰减值。令 D 为衰减后的状态，则残差为 β(v − Dk)，更新为 S = D + 残差 × kᵀ，输出为 Sq / √128。分块计算把块内依赖写成下三角关系，便于并行准备。依赖上个块输出状态的部分仍有顺序约束。

```mermaid
flowchart TD
  I[逐请求长度、头数与初始状态] --> A{原生分派}
  A -->|FlashKDA| K[16 行 prepare 并行准备下三角信息]
  K --> S[全局 scratch]
  S --> R[每个头顺序传播状态并读出]
  R --> C[可选中间状态与最终状态]
  A -->|GDN 少量并行流| T[64 行 UT 预计算]
  T --> M[并行计算分段仿射变换]
  M --> F[fixup 传递段间状态]
  F --> O[各段并行 readout]
  A -->|GDN 多流| B[chunked 融合块内计算与逐块递推]
  A -->|GDN 单 token 后缀| P[packed decode]
  C --> V[发布新版本]
  O --> V
  B --> V
  P --> V
```

**KDA** 按请求统计 64 行逻辑块，实际计时粒度为 16 行。prepare 的 x 维网格为 ceil(总 token / 16) + B，分配每个 head tile 13,824 B。按请求向上取整求有效 tile，区分预留容量和实际工作量。传播按 B×H 条流执行。小批量将 V 分成两块，每块 64 行。其余情况按每 SM 同驻一个或两个 CTA 的波次计算首块和后续块时间。尾部用隔离的残行斜率。历史请求在严格早于末尾的最后一个 16 对齐位置保留快照，传播内的快照开销与后续独立导出各计一次。

**GDN** 依据本机 FlashInfer 的 SM100 分派，4×B×H 小于 SM 数时采用单卡分段并行 CP。UT 计算块内三角变换。transfer 为各段生成变换，fixup 顺序传递状态，readout 使用修正后的初态并行输出。CP 长度随总长、头数和 SM 数变化，短序列按平方根平衡，长序列按 512 的倍数选段。多波次用最早空闲的 SM 接收新 CTA，短尾段可以先释放资源。其它情况使用融合的 chunked kernel，按每 SM 一条流及每条流的 64 行迭代数估计。独立 CP readout 的并发差值描述同波次内共享资源的增量，未用完整 chunked kernel 耗时反推系数。

**资源和状态** 每个原生 kernel 在参考求解器中比较复合流水线、L2 与显存字节服务时间，取最大值。不同 kernel 按真实启动顺序串行。逻辑状态在每个调度步只计一次读写。trace 中的 tile 版本边和三角元素数用于解释依赖，已融合的操作不会再计时。scratch 访问量是算法估计，未用硬件计数器确认 DRAM 事务。不同长度共享一个波次时，KDA 与融合 GDN 采用最长序列近似，极不均衡场景的精度尚未验证。

### 整层投影与辅助工作

本模型估算一个 TP1 Attention 模块从第一个输入投影开始到输出投影完成的 **GPU 执行时间**。计入投影、状态搬运、卷积、递归、门控和需要的归并。分多步时累加每步的设备时间。CPU 提交停顿、步间调度、前缀预热、MLP 和跨卡通信均在边界外。在本机 B200 上，设备时间达到目标，计入主机提交空档的 Worker 跨度误差仍然很大。

### 调用示例

在工程根目录运行 `python -m pip install ../gemm-sim '.[delta-module]'`。使用源码时也可按[复现指南](reproduce.md)设置 PYTHONPATH。离线预测无需 GPU。

```python
from attention_sim import Options, predict

result = predict(
    dict(family="gdn", phase="chunk", execution="vllm_worker",
         boundary="module", target_spec="b200",
         requests=[dict(id=str(i), past_tokens=512, query_tokens=65)
                   for i in range(4)]),
    options=Options(model="resource", trace=True),
)
print(result["latency_us"], result["core_us"], result["state_versions"])
for step in result["steps"]:
    print(step["backend"], step["tokens"], step["m"], step["service_us"])
print(result["parameters"])
```

本例预测 **164.43 µs**。4 条请求各新增 65 个 token，分两次执行。第一步每条做 64 个，第二步走单 token packed decode。状态版本从 512 推进到 576，再到 577。每一步都需要重新投影。换为 KDA 时，单步执行 65 个 token，并在偏移 64 处导出 checkpoint。

| 阶段 | 请求条件 | 本机验证范围 |
|---|---|---|
| decode | 每条新增 1，历史 1～8190 | B=1～64，历史 96 |
| prefill | 历史为零 | B=1～8，每条新增 2～6144，含 63、64、65 |
| chunk | 复用已缓存的正历史，按 16 对齐 | 同上，历史 512 |

Prefill 和 chunk 要求等长、等历史，单条总长和批次新增总量均不超过 8192。仅覆盖 BF16 输入、FP32 递归状态、128 维 K/V、TP1、非投机的本机 vLLM V2 路径。跨调用缓存管理、回滚和多 rank 投影重叠未验收。核心入口和数值验证见 递归 core 和 分块 core。

### 一次仿真怎样计费

```mermaid
flowchart TD
  M[有效 token 和图补齐行数] --> P[输入投影 1 → 输入投影 2]
  P --> K{执行路径}
  K -->|KDA 单 token| F[融合卷积、递归与输出门控]
  K -->|GDN 单 token| D[BA 布局及清零 → 卷积更新 → packed 递归]
  K -->|多 token| A[卷积、布局、初态准备]
  A --> C[FlashKDA 或 FlashInfer CP / chunked]
  C --> S[可选 checkpoint → 发布终态及必要拷贝]
  S --> G[输出归一化与门控]
  D --> G
  G --> O[输出投影及必要的 split-K 归并]
  F --> O
```

- **投影和权重**。KDA 的三组权重按 N×K 为 49376×7168、12288×128、7168×12288，GDN 为 12288×4096、64×4096、4096×4096。M 取图补齐后的总行数。GemmSim 按矩阵几何、图补齐和切分策略确定 BF16 调度，估计计算、L2、HBM、启动和 split-K 归并。大于 L2 的矩阵按一次流式权重读取估算下限，取 GemmSim 时间和该下限的较大值，避免权重重复计费。按 TP1 模块的不同权重顺序流式读取。实测 GDN 首个投影 M=1 时单权重约 18.5 µs，轮换约 23.2 µs。未逐缓存行追踪驻留。
- **状态和辅助操作**。每条请求的逻辑状态为 H×128×128×4 字节，KDA 的 H=96，GDN 的 H=32。首次初始化与历史读取分开处理。独立探针比较热读、驱逐后读取、实际输入投影后的读取，辅助服务采用固定开销加每批或每行增量。物理读写量会受到融合、补齐、缓存和 checkpoint 影响，逻辑字节不能直接当作 HBM 事务数。
- **调度和融合**。TP1 实测各步均为单流，参考求解器串行连接各服务。KDA 源码的投影重叠条件要求 TP8，此处没有重叠折扣。Decode 使用 FULL 图，补齐至 1、2、4、8 或后续 8 的倍数。多 token 步总行数不超过 16 时走 PIECEWISE，更大时按本机默认调度走 NONE。没有强制 eager。有效长度决定状态推进，图补齐决定投影和输出门控行数。已由融合核心执行的操作不会再次计时。
- **输出**。`latency_us` 包含 `core_us`。每步的 `core_covers` 说明融合范围，`service_us` 给出可加的服务时间，`projections` 给出投影调度。开启 trace 后可以检查关键路径、状态、权重和内部核心，不能再把内部核心耗时加到模块总和上。

### 推测解码

### 一轮验证的时间与状态

目标模型收到一个当前位置和 D 个草稿，一次验证 Q = D + 1 个位置。同一请求的递归计算按位置顺序执行，每一步把 FP32 状态写到一个独立的 checkpoint 槽。不同的请求和头可并行。验证之后才知道本轮接受几个位置，因此拒绝后缀不会减少这一轮的工作量。

```mermaid
flowchart LR
    P[上一轮接受 2 个位置] --> S[选槽 1 和卷积偏移 1]
    S --> C[连续计算 4 个位置]
    C --> A[槽 0 / 版本 129]
    A --> B[槽 1 / 版本 130]
    B --> D[槽 2 / 版本 131]
    D --> E[槽 3 / 版本 132]
    D --> F[本轮接受 3 个位置]
    F --> G[下一轮从槽 2 和卷积偏移 2 恢复]
    E -.-> H[拒绝后缀不可见]
```

槽号从 0 开始，接受数从 1 开始。接受 1 表示全部草稿被拒，当前位置仍推进 1。卷积宽度为 4，因而每次需要 3 行历史。缓存保留 Q+2 行，下一轮从接受数减一处读取 3 行。这里的回滚依靠选择已保存的状态，无需额外拷贝或重新计算。模型以请求 ID 和槽号标识存储，真实 Worker 页号在采集与审计中核对。

```python
from attention_sim import Options, commit_speculative, predict

spec = dict(
    family="kda", phase="speculative", execution="vllm_worker",
    boundary="module", draft_tokens=3, target_spec="b200",
    requests=[dict(id="r", past_tokens=128, query_tokens=4,
                   previous_accepted_tokens=2)],
)
opts = Options(model="resource", trace=True)
result = predict(spec, options=opts)
print(result["latency_us"], result["core_us"], result["pending"])
print(result["traffic"], result["parameters"])
requests = commit_speculative(result, {"r": 3})
next_step = predict(dict(spec, requests=requests), options=opts)
assert next_step["state_events"][0]["read_version"] == 131
assert next_step["state_events"][0]["read_slot"] == 2
```

- `past_tokens` 已包含上一轮接受的位置。`previous_accepted_tokens` 默认为 1，仅用于选槽。若本轮已知结果，可直接传每个请求的 `accepted_tokens`。缺省时旧版本仍可见，`pending` 列出尚未提交的请求。`commit_speculative` 接收全部待定 ID 的决定，返回下一轮请求列表，保留已决定的行，不修改原始预测。
- 运行中保持同一家族和验证宽度。支持 1～64 个请求，Q 为 2～8，单条历史加 Q 不超过 8192。每条请求都验证相同数量的位置，允许接受数不同。Worker 确认覆盖 Q 为 2、3、4、5、8。Q 为 6、7 只有独立原语校准，未验证 Worker。
- 模型对应本机 vLLM 0.32.0 V2、TP1、BF16 输入、FP32 状态，KDA 为 96 个头，GDN 为 16 个 K 头和 32 个 V 头。仅支持默认多槽路径。RecoverSSM、混合 Prefill、变长验证、跨卡通信、草稿生成与采样器耗时均在范围外。没有强制 eager。
- 完整模块依赖 GemmSim。独立算子使用 `execution="prepared", boundary="core"`，可选 `cache="hot"`、`"cold"` 或 `"rotating"`。Worker 自动采用投影和卷积后的流式场景。API 只保存逻辑版本，调用者负责真实缓存的生命周期。

### 资源分解

**核心**。KDA 的 `fused_recurrent_kda_fwd_kernel` 在一条 warp 中处理状态的 8 行，图补齐后为两个请求时处理 16 行。GDN 的 `gdn_decode_post_conv_mtp_kernel` 每个请求、每个 V 头分配一个 256 线程 CTA，包含输出归一化和门控。按每线程 71 个寄存器向上对齐到 72、每 CTA 45120 B 共享内存估计，B200 每 SM 最多同驻 3 个 CTA。空槽不推进版本。

每个 V 头持有 128×128 个 FP32 数，共 65536 字节。对于 B 个请求、H 个 V 头，令 S = B × H × 65536。核心逻辑读取 S 字节，写入 Q × S 字节，checkpoint 容量为 Q × S。KDA 的 B=16、Q=4 需要 384 MiB，GDN 同样配置为 128 MiB。HBM 服务按热驻留、轮换或冷写回估算，复用 递归 core 的 L2 有效容量和延迟写回比例。

核心时间取启动及间接寻址开销，加上 SM、L2、HBM 三项服务时间的最大值。SM 服务依据最小网格首轮成本、逐位置增量、饱和时每 SM 的头吞吐估算。KDA 两种分块共享单位头服务率，GDN 按并发容量和尾波估算。SM 项来自独立融合原语，含内部访存影响。瓶颈标签是服务时间比较，不能单凭它证明指令级瓶颈。

**模块**。从第一项输入投影开始，到输出投影和可能的 split-K 归并结束。三次投影沿用 [整层计算](#整层投影与辅助工作) 的 GemmSim BF16 搜索与权重读取下限。投影和 KDA 外部门控使用图补齐行数，状态使用真实请求数。GDN 单列清零和卷积，融合核心已包含输出门控。KDA 单列卷积和输出门控。各服务按单流依赖串行连接。延迟不含跨步的主机调度。

## 多卡

[CP 示例](../configs/cases/cp_prefill.json)展示显式分片输入。通信与合并按各自路径的边界计费。跨 rank 的时延、全模型的调度、排队和端到端吞吐需要上层框架单独处理。
