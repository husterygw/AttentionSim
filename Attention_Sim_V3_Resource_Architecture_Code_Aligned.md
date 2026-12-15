# Attention-Sim V3 — 资源驱动的 Attention 微架构仿真系统：源码对齐版

> Microbenchmark-driven, state- and precision-aware attention microarchitecture simulation

<div class="meta-strip"><span>V3 · 实现说明与后续演进</span>　<span>2026-12-15</span>　<span>B200 / SM100 · 单 GPU 资源预测</span></div>

**依据与口径**：本版以 `AttentionSim(1).rar` 的实际源码、固化 profile、原始测量与报告为准，重写原《Attention-Sim V3 — 统一资源驱动的 Attention 微架构仿真系统升级方案》。包版本仍是 `0.1.0`；V3 是建模文档版本。路径均相对于 `AttentionSim/`。本次解包检查实现、路由与参数，执行了部分 CPU 回归；没有修改源码，没有重新采集 GPU 数据。归档实测与本次 CPU 测试分开报告，缺少同级 GemmSim 依赖造成全量测试收集失败，见第 4 章。

**核心结论**：本版本已具备公开的 `attention_sim.predict` 资源入口，而非拟实施的 `predict_v3`；`ir/resource.py`、`solvers/resource.py`、`solvers/events.py` 已落地。固定 Dense 与 DSA prepared sparse 是最接近机制级资源化的两条路径，但实际使用两类求解器：Dense 使用 CTA cohort 的物理 DAG 和共享速率求解，DSA 使用逐 row 的 lazy event execution。其他家族已大量覆盖真实 worker 与状态边界，仍以独立物理工作量/阶段服务/有限资源 DAG 的组合为主，并非所有家族生成同一个 KernelPlan。V4.1 单层、Delta recurrence/chunk/module/speculative 已有实际实现和独立验证，不能再写成“待从零开发”。同架构迁移已有代码，但没有目标 GPU 实测精度。

**阅读导引**：第 1 章概述真实架构、路由与研究定位；第 2 章解释状态、IR、profile、event 求解及 fast；第 3 章详细推导 Dense、DSA、MLA、V4/V4.1、KDA/GDN；第 4 章整理实测、采集、参数与回归限制；第 5 章说明跨芯片重算和未来统一工作。文中“已实现”针对本归档，“建议”是后续设计而非已经实现的功能。

# 1. 实现现状、研究定位与系统架构

## 1.1 原 V3 升级设计与当前实现的对应关系

| 原方案 | 本次源码 | 实际状态 |
|---|---|---|
| 新建 `resource_v3/`、`predict_v3` | `attention_sim/api.py::predict`、`Options`、`routing.py` | 资源模型已成为默认公开入口，实际目录不是 `resource_v3` |
| 统一 `ResourceDemand/AccessDemand/KernelPlan` | `ir/resource.py` | 已有精简 dataclass、DAG/claim/state version 验证；非原草案完整的跨算子 IR |
| Reference 事件引擎 | `solvers/resource.py::solve` | 固定时长服务与共享恒定 rate；动态 remaining work、claim、依赖 |
| Lazy event 及动态带宽 | `solvers/events.py`、`paths/dsa/execute.py` | 独立 event clock、每请求限速、row admission、in-flight fill |
| Fixed Dense native | `paths/dense/fixed.py` | TMA Prefill/async Decode、独立 QK/PV、online/TMEM/statistics；仍有 compound 和 cohort 近似 |
| DSA 第二闭环 | `paths/dsa/{geometry,execute}.py` | 物理 ID、K/V gather、双 CTA、动态 L2/HBM，准备态 core |
| worker/MLA/V4/Delta 后续 | `paths/{dense,mla,dsa,deepseek_v4,deepseek_v41,delta}/` | 已有多个资源入口及真实执行边界；部分仍为聚合服务、独立 runtime path |
| Fast / 目标映射 | `paths/dense/fixed.py`、`hardware/migration/`、`paths/delta/` | fixed dense exact_fast/approx_fast；其他路径受限；B300/DV scenario 已实现 |
| 统一跨算子、跨设备、通信 | `paths/parallel/` 独立实现；外部 GemmSim 投影接口 | 尚无 GEMM/Attention/MoE/Comm 共享的全系统执行引擎 |

资源化的含义不应只由文件名或是否有 `max()` 决定。可以依据物理 work 与 measured rate 计算某一受限服务，再用明确依赖求解；但若对整个 kernel 只计算几个独立时间并取 max，就不能给出逐资源竞争与逐 CTA 因果。当前模型两者兼有。预测准确率、干预正确性和机制可解释性是三条独立评价轴。

## 1.2 输入、计时边界与真实路径选择

`api.predict(spec, *, hardware=None, options=None, state=None)` 只运行资源模型；`runtime.predict` 在没有 `profile_path/runtime_path/sm_budget/decode_io_profile` 覆盖时先调用 `routing.resource_request`，命中才进入资源模型，若资源入口返回拒绝，直接返回而不再偷偷换另一套公式。没有匹配 route 才走现有专用模型。CLI `--backend resource`、`--backend vllm`、`fixed` 的含义不同。默认 fixed 对适用连续 BF16 走资源路径，其他专用路径仍存在。

| 家族 | 已发布资源入口/计时边界 | 其他保留路径与限制 |
|---|---|---|
| Dense MHA/GQA/MQA | 连续 BF16 prepared core；HND16 分页 GQA BF16/E4M3 worker 单 token | 异长、不同 page/head 等可能由专用 runtime path 支持；不是任意 resource recipe |
| MLA | BF16 absorbed worker decode；expanded prefill/chunk BF16 或 FP8 历史存储 | FP8 absorbed 资源入口未开放；projection/module、不同执行路径使用专用实现 |
| DSA | `boundary=indexer`（Decode、Prefill），prepared sparse MQA Prefill `core` | 显式 Decode、整层 dense/masked/sparse 分派由 runtime；不能混用 standalone/整层计时 |
| DeepSeek V4.0 | SWA/HCA Decode core、CSA core/indexer、compressor、受限 worker module | HCA FULL module 有原生发布缺口；其他 Prefill/Chunk 边界分开处理 |
| DeepSeek V4.1 | Top-K 512 Decode core、indexer/compressor、SWA replay、单层 module | Full/Reindex/Reuse、C1/C2、状态发布有约束；长上下文状态检查不等于长上下文整层时延验证 |
| KDA/GDN | recurrent、chunk、module、speculative 资源入口 | 实际头数、state layout、Graph padding、phase、历史等受 recipe 限制 |
| Context parallel | `paths/parallel/{cp,cp_attention,dcp,dcp_exchange}.py` 独立路径 | 不等于资源入口已统一建模跨卡通信；LLMInferSim 网络和 endpoint 仍属外部 |

`core` 的 Q/K/V 或 latent、索引等准备状态与 `module` 的投影/写入/压缩边界不能混淆。自回归历史 p、新增 q 的因果可见包含当前 token（p+j）；q=1 并不自动意味着所有 backend 使用相同 decode kernel。不同 kernel 路由及验证 scope 应先核查再使用 `latency_us`。对 GPU device time 不应另加 CPU JIT/launch 提交空隙、服务端 batch 排队或网络通信（除非明确请求的模型边界已包含）。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="当前在线架构：资源入口与专用路径" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>当前在线架构：资源入口与专用路径</title><defs><marker id="att1a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">当前在线架构：资源入口与专用路径</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">公开 predict / Options</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">api.py，resource only</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">runtime / CLI / Session</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">routing.resource_request</text><rect x="24.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="248.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">资源 recipe 分派</text><text x="248.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">Dense、DSA、MLA、V4/V4.1、Delta</text><rect x="487.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="711.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">独立专用 path</text><text x="711.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">仅未匹配 route；分页/整层/CP 等</text><path d="M248.5 117 V133 H248.5 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att1a)"/><path d="M711.5 117 V133 H711.5 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att1a)"/><rect x="24.0" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="171.3" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Dense DAG</text><text x="171.3" y="292" text-anchor="middle" font-size="12" fill="#43586a">ir.resource + solvers.resource</text><rect x="332.7" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">DSA lazy events</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">SharedBytes + SparseRow</text><rect x="641.3" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="788.7" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">其他 family services</text><text x="788.7" y="292" text-anchor="middle" font-size="12" fill="#43586a">真实几何、状态、阶段/依赖</text><path d="M248.5 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H171.3 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att1a)"/><path d="M480 233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att1a)"/><path d="M480 233 H788.7 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att1a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">统一入口结果（字段依路径）</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">status / boundary / latency_us / work / traffic / scope</text><path d="M171.3 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att1a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">资源入口拒绝时不静默尝试另一套耗时公式；solver 粒度依 recipe 不同。</text></svg>
<figcaption>图 1　当前在线架构：资源入口与专用路径</figcaption>
</figure>

## 1.3 工程目录与设计职责

| 实际位置 | 职责 |
|---|---|
| `api.py`、`routing.py`、`runtime.py`、`session.py`、`cli.py` | 输入选择、公开 API、结果兼容、缓存、命令行 |
| `problem.py`、`semantics/`、`geometry/`、`schedules/` | dense 请求与因果语义、有效/发射工作量、tile/split/调度 |
| `ir/physical.py`、`ir/lowering.py`、`ir/resource.py` | 旧 dense Tile/降低、资源 DAG/访问/claim/state 校验 |
| `solvers/{event_sim,fast,resource,events}.py` | 原固定复合递推及 max-plus、新 DAG、lazy event engine |
| `memory/cache.py`、`state/{snapshot,transaction,replay,window_replay}.py` | 物理 region cache 与版本/事务/窗口语义 |
| `paths/{dense,mla,dsa,deepseek_v4,deepseek_v41,delta,parallel,sm100}/` | 家族和后端专属执行配方；旧文扁平 `paths/v41*.py` 等路径已重组 |
| `microarch/`、`hardware/{loader,resource,migration}/` | 冻结服务、计数器口径、L2/HBM、迁移；`hardware/loader.py` 为文件，migration 是目录 |
| `diagnostics/`、`harness/`、`microbench/`、`benchmarks/` | 诊断、参数生产、采集、独立验收、审计 |
| `configs/`、`data/profiles/`、`data/raw/`、`reports/`、`tests/` | 真实样例、设备规格、profile、raw evidence、验证 |

注意 `hardware/resource.py` 的基础 schema=2 仅是 B200 共用服务档案；许多 family-specific 档案继续使用 schema=1 或自己绑定的 digest，并未完成原提案中“一切 profile 改 schema=2”。没有 `HardwareResourceRuntime` 这一全家族唯一对象；不同路径有自己的 lowerer/service/geometry 和求解逻辑。

## 1.4 研究对照与潜在技术贡献

沿用原文的研究脉络：FlashAttention 1–4（IO-aware tiling、online softmax、异步 MMA）、FlashInfer（paged/ragged 与 state merge）、DeepSeek MLA/DSA/V4（latent、索引选择、压缩与状态复用）、Kimi Linear/FlashKDA（chunkwise recurrence）；TileSight、GPU-Tile-Sim、Sim-FA、MLA hardware-centric study 及原专利线索为后续正式对照。当前未联网更新这些论文/专利，不作新颖性结论。研究主线：将真实物理地址/版本、有效和发射 work、有限容量、独立及复合原语服务组合起来，并在硬件失配时重新执行。现有 Dense/DSA 的两类事件路径为共享底座提供证据；其他家族的阶段模型是重要对照，而非错误地当作已统一的逐 tile 资源实现。

# 2. 物理执行契约、资源模型及求解器

## 2.1 真实 API、Options 与状态限制

```python
from attention_sim import Options, predict
spec = dict(family="dense", execution="vllm_worker", boundary="core",
            q_heads=32, kv_heads=8, head_dim=128, kv_dtype="bf16",
            requests=[dict(id=str(i), query_tokens=1, past_tokens=4096) for i in range(4)])
result = predict(spec, options=Options(trace=True))
print(result["status"], result.get("latency_us"), result.get("validation_scope"))
```

实际 `Options` 为 frozen dataclass：`trace=False, service_scale=None, model="resource", solver="reference"`。支持的 solver 字符串为 `reference/exact_fast/approx_fast`，但 fast 只对 fixed dense 有验证；多数 worker、V4、V4.1、Delta、DSA indexer 要求 reference，不能随意传 `state` 或 `service_scale`。固定 Dense 的 service_scale 仅允许 `setup/copy_mma_handoff/online_softmax/memory_tier` 的非负倍率，不能假设所有 primitive 都能单独干预。`target_spec` 为 `b200/b300/dv100p/dv105`，非 B200 首先生成源 baseline，再由目标映射重算（Delta 自己处理目标）。返回 `invalid`、`unsupported`、`estimated`、`scenario` 等状态；不能把缺失 latency 当零。

`PredictionSession` 仍是 `runtime.predict` 的 LRU：默认 maxsize=512，key 为 canonical spec JSON，结果序列化后重新解析以防调用者改变缓存对象。没有独立 profile hash、外部动态 state fingerprint 和 solver 组成的新键（旧提案未落实）；因此只在固定 release 环境与完整 request key 下复用，未来跨 state/目标 profile 的 session 需扩展。

## 2.2 语义、工作量与物理资源的区别

第 i 个请求历史长度 $p_i$、新增 $q_i$、当前 1-based 位置 $t=p_i+j$。有效 pair（含 query head）

$$C=\sum_i\sum_{j=1}^{q_i}\sum_h |A_{i,h}(p_i+j)|.$$

普通 causal 为 $C=H_q\sum_i[q_i p_i+q_i(q_i+1)/2]$，SWA 为 $C=H_q\sum_i\sum_j\min(p_i+j,W)$，有效 QK+PV FLOP 为 $2C(d_{qk}+d_v)$。发射 work 依真实 tile、mask、padding、pack 和 MMA atom；压缩/稀疏不能由 Top-K 唯一推得物理 bytes。`ir/lowering.py` 的原 `Tile` 与新 `ir/resource.py::WorkAmount` 分别提供几何/计数，不能将有效 FLOP 当实际 MMA issue。

| 统计口径 | 解释 |
|---|---|
| logical / valid | 实际数值语义的 pair、FLOPs |
| issued | 真实 tile/atom 向上取整发射 work（包含 mask/padding） |
| allocated / retained | 页容量、KV 或 recurrent state 持久存储；scratch 独立 |
| unique reference | 物理 allocation/row/range 去重，不能按 seq length 去重 |
| requested | 每 CTA 或 tile 的访问，含重复、page/scale/index |
| served | L2 request、HBM fill/writeback；profile 与 trace 各有覆盖范围 |

## 2.3 当前 `ir/resource.py` 契约

以下为真实字段（摘录，省略类型导入）；不是原 V3 草案的多 resource demand per op：

```python
@dataclass(frozen=True)
class StateRef:
    tensor: str
    allocation: str
    version: int = 0

@dataclass(frozen=True)
class Resource:
    id: str
    unit: str
    capacity: int = 1
    rate_per_us: float | None = None

@dataclass(frozen=True)
class ResourceDemand:
    resource: str
    quantity: float
    unit: str

@dataclass(frozen=True)
class Claim:
    id: str
    resource: str
    slots: int = 1

@dataclass(frozen=True)
class PhysicalOp:
    id: str
    label: str
    workgroup: str
    demand: ResourceDemand
    deps: tuple[str, ...] = ()
    earliest_us: float = 0.0
    acquire: tuple[Claim, ...] = ()
    release: tuple[str, ...] = ()
    accesses: tuple[AccessDemand, ...] = ()
    commits: tuple[StateRef, ...] = ()
    rollbacks: tuple[StateRef, ...] = ()

@dataclass(frozen=True)
class KernelPlan:
    recipe: str
    resources: tuple[Resource, ...]
    workgroups: tuple[Workgroup, ...]
    ops: tuple[PhysicalOp, ...]
    prepared_state: tuple[StateRef, ...] = ()
```

`AccessDemand(ref, mode, start_row, stop_row, bytes)` 表达 row 范围，而非任意 byte 地址路径；`Workgroup(id, kind, admission)` 管理工作组静态占用。`WorkAmount` 包含 valid/issued pair、logical/issued FLOPs、KV requested/unique bytes；未作为 `KernelPlan` 的字段，而由各路径单独输出。`Resource` 有容量与单位，使用 `unit="us"` 的固定耗时 service 和 `rate_per_us` 的共享资源两类；slot 专供 claim。当前只有单 resource demand per op，多资源路径通过多个 op 和 deps 形成链；模型内单位是 µs，不是原提案统一 ns。没有自动把任意 AccessDemand 路由为 HBM/L2 transaction，Dense 与 DSA 仍分别生成交通和依赖。

`validate(plan)` 拒绝重复 ID、非法容量、量纲不一致、非法工作组/依赖、循环 DAG、重复 release、未配对 claim、未准备 state。写出的版本必须有且只有一个 commit/rollback；读取新版本必须在 commit 的依赖链后且在已提交行范围内，禁止读 rollback 状态。它验证的是模型内契约，不是完整 CUDA/ISA 合法性或真实数值计算。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="实际 IR：单 resource demand 的操作 DAG" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>实际 IR：单 resource demand 的操作 DAG</title><defs><marker id="att2a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">实际 IR：单 resource demand 的操作 DAG</text><rect x="24.0" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="171.3" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Workgroup</text><text x="171.3" y="92" text-anchor="middle" font-size="12" fill="#43586a">admission Claim[]</text><rect x="332.7" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Resource</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">id / unit / capacity / rate</text><rect x="641.3" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="788.7" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">StateRef</text><text x="788.7" y="92" text-anchor="middle" font-size="12" fill="#43586a">tensor / allocation / version</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">PhysicalOp</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">demand + deps + earliest + acquire/release + access + state decisions</text><path d="M171.3 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att2a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">KernelPlan</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">resources / workgroups / ops / prepared_state</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att2a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">validate(plan)</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">ID、单位、容量、DAG、生命周期与状态版本</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att2a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">solve(plan)</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">Interval / RateSlice / peak_slots / committed / rolled_back</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att2a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">WorkAmount 与流量由路径另行返回；尚无跨所有家族的统一多资源 PlanExport。</text></svg>
<figcaption>图 2　实际 IR：单 resource demand 的操作 DAG</figcaption>
</figure>

## 2.4 ResourceProfile 与服务/容量

`hardware.resource.load_resource` 读取 `data/profiles/b200/resource_profile.json`，校验 `(schema,device,architecture)=(2,b200,sm100)` 和 canonical content digest；`dense_profile` 在默认 profile 上绑定 `dense_steady.json`、`dense_prefill.json`（源 ID 一致）。`service` 对 geometry 和 active CTA 两轴插值，并对已验证域检查；最小采样尺寸以下用对应物理 subtile 服务。`phase` 与 `stream_rate` 读取各阶段曲线或 worker 单 CTA/saturation rate。family-specific `read_profile` 及 digest 检查继续保留。profile 不能把归档的 B200 名义硬件规格当成本次新测量。

| 层次 | 已实现的粒度 | 当前限制 |
|---|---|---|
| 容量 | DAG claim/slots；fixed resident 1 CTA/SM；DSA 2-SM cluster；family 几何 | 不存在完整通用 RF/SMEM/TMEM allocator/GPC placement |
| 计算 | QK/PV、online、TMEM 等 detached service；各 family scalar/Tensor work | 多个复合参数，未逐条 SASS issue；非全部独立辨识 |
| 带宽 | L2/HBM shared rate、不同 packet/CTA 测量曲线、gather issue limit | 聚合 scope，不声称真实 cache slices/NoC 仲裁 |
| 状态/访问 | region/latent physical row、版本、pending fill、dirty eviction | 多数 worker 用公式或 cache proxy，而非全局 state runtime |

`memory.cache.RegionCache` 为 byte-capacity approximate LRU，支持同步 `read`，异步 `request/complete`，pending fill 合并、dirty eviction 与 writeback 计数。超容量对象不保留。fixed dense 的 `packets` 实际使用同步 `read` 对 cohort 的物理访问顺序估计填充；DSA 用专用 `LatentCache` 在真实事件时序维护 fill。不要因为 RegionCache 类有 dirty 和 merge 能力，就认为所有路径实际启用了这些机制。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="资源层次与数据供给路径（模型抽象）" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>资源层次与数据供给路径（模型抽象）</title><defs><marker id="att3a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">资源层次与数据供给路径（模型抽象）</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">设备共享 HBM</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">aggregate service / capacity</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">设备共享 L2</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">region / latent cache；fill 与带宽</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">CTA / cluster placement</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">已验证一 CTA / SM 或 DSA 双 SM</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att3a)"/><rect x="24.0" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="171.3" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Copy / gather</text><text x="171.3" y="292" text-anchor="middle" font-size="12" fill="#43586a">TMA、cp.async 或 indexed gather</text><rect x="332.7" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Tensor / MMA</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">QK、PV、chunk compute</text><rect x="641.3" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="788.7" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Online / scalar / TMEM</text><text x="788.7" y="292" text-anchor="middle" font-size="12" fill="#43586a">复合统计、handoff、状态更新</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H171.3 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att3a)"/><path d="M480 233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att3a)"/><path d="M480 233 H788.7 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att3a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">slot / claim / dependency</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">实际生命周期由各 recipe 决定</text><path d="M171.3 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att3a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">资源图表达模型作用域而非 NVIDIA 未公开的物理 NoC 拓扑。</text></svg>
<figcaption>图 3　资源层次与数据供给路径（模型抽象）</figcaption>
</figure>

## 2.5 DAG Reference Solver：固定服务与共享 rate 的推进

`solvers.resource.solve(plan,trace=False)` 首先 validate；用 `unresolved`、successors、future heap、pending 集合表示依赖，按 `ops` 声明顺序做稳定准入。首次 workgroup admission 与 op claims 同时检查容量；固定服务无 `rate_per_us` 时占一个该资源的 slot 并以 `quantity`（µs）确定完成时刻；共享 rate op 保存 remaining work。每次 active set 变化，`shared_rate(C,n)=C/n`，并重算 completion。

$$v_j(t)=C_r/n_r(t),\quad W_j(t+\Delta t)=\max(0,W_j(t)-v_j(t)\Delta t).$$

最早事件来自固定服务 end、共享服务预计完成或 future arrival。先积分旧 rate，再完成/释放 claim，降低 successor 的 unresolved；工作组全部 op 完成时释放 admission。若无未来事件且仍有阻塞，`NoProgressError(wait_graph)` 包含 blocked ops、held claims、pending deps；没有静默降级为整体延迟。结果 `Execution(makespan_us,intervals,rate_slices,peak_slots,committed,rolled_back)` 中 waited_for 表示容量等待原因；不直接提供真实硬件 critical path 或每个 stall 周期。

人工算例：A=4 KiB、B=12 KiB 同时访问共享 L2，C=2 KiB/µs。前 4 µs 各 1 KiB/µs，A 完成；B 剩 8 KiB 后独占 2 KiB/µs，t=8 完成。固定初始 rate 会错误得到 B=12；各自按整峰值则超用资源。该例与本工程共享 rate 算法一致（未加入其他 service），但不是 B200 实测。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 239" role="img" aria-label="动态公平分享示例（人工参数）" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>动态公平分享示例（人工参数）</title><rect x="1" y="1" width="958" height="237" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="28" font-size="19" font-weight="700" fill="#18384a">动态公平分享示例（人工参数）</text><path d="M186.0 49 V197" stroke="#e1e8ee"/><text x="186.0" y="43" text-anchor="middle" font-size="11" fill="#526879">0</text><path d="M278.5 49 V197" stroke="#e1e8ee"/><text x="278.5" y="43" text-anchor="middle" font-size="11" fill="#526879">1</text><path d="M371.0 49 V197" stroke="#e1e8ee"/><text x="371.0" y="43" text-anchor="middle" font-size="11" fill="#526879">2</text><path d="M463.5 49 V197" stroke="#e1e8ee"/><text x="463.5" y="43" text-anchor="middle" font-size="11" fill="#526879">3</text><path d="M556.0 49 V197" stroke="#e1e8ee"/><text x="556.0" y="43" text-anchor="middle" font-size="11" fill="#526879">4</text><path d="M648.5 49 V197" stroke="#e1e8ee"/><text x="648.5" y="43" text-anchor="middle" font-size="11" fill="#526879">5</text><path d="M741.0 49 V197" stroke="#e1e8ee"/><text x="741.0" y="43" text-anchor="middle" font-size="11" fill="#526879">6</text><path d="M833.5 49 V197" stroke="#e1e8ee"/><text x="833.5" y="43" text-anchor="middle" font-size="11" fill="#526879">7</text><path d="M926.0 49 V197" stroke="#e1e8ee"/><text x="926.0" y="43" text-anchor="middle" font-size="11" fill="#526879">8</text><text x="18" y="79" font-size="14" font-weight="650" fill="#18384a">A：4 KiB</text><rect x="186.0" y="58" width="370.0" height="30" rx="4" fill="#a9c8ea" stroke="#667b90"/><text x="371.0" y="77" text-anchor="middle" font-size="12" fill="#18384a">1 KiB/µs</text><text x="18" y="126" font-size="14" font-weight="650" fill="#18384a">B：12 KiB</text><rect x="186.0" y="105" width="370.0" height="30" rx="4" fill="#f0cf9f" stroke="#667b90"/><text x="371.0" y="124" text-anchor="middle" font-size="12" fill="#18384a">1 KiB/µs</text><rect x="556.0" y="105" width="370.0" height="30" rx="4" fill="#9ed5d3" stroke="#667b90"/><text x="741.0" y="124" text-anchor="middle" font-size="12" fill="#18384a">2 KiB/µs</text><text x="18" y="173" font-size="14" font-weight="650" fill="#18384a">L2 aggregate</text><rect x="186.0" y="152" width="740.0" height="30" rx="4" fill="#d7c5e7" stroke="#667b90"/><text x="556.0" y="171" text-anchor="middle" font-size="12" fill="#18384a">2 KiB/µs</text><text x="480" y="224" text-anchor="middle" font-size="12" fill="#526879">A 完成后 B 的剩余 work 重新计算；Attention 共享策略不同于 MoE 的动态 FIFO。</text></svg>
<figcaption>图 4　动态公平分享示例（人工参数）</figcaption>
</figure>

## 2.6 DSA Lazy EventClock：不同粒度、同样动态服务原则

`solvers.events.EventClock` 使用 heap(time, order, callback)；`SharedBytes` 使用虚拟累计服务量 `_served`、request heap 与 generation。所有 active request 采用 `min(capacity/n,per_request)`，既共享设备带宽又受单请求 issue ceiling 限制。每次 submit/finish 先 `_advance()`，`_arm()` 更新 generation，旧 completion 自动失效；同目标服务量的完成在同时间处理。`admit_rows` 先接纳 slots 个 row，row epilogue 完成后调用回调接纳下一 row。它解决了 DSA 长序列百万 op 全展开和 per-row 不齐的问题，但没有直接复用 `KernelPlan/solve`。

这两个 solver 都显式处理动态并发，但 `solve` 的共享域 rate 是 plan 中固定 aggregate rate，DSA 的 `SharedBytes` 另有限制；fixed Dense 的不同 cohort 并不全部在同一个共享域同时执行。下一步统一时，应提取已经存在的 remaining-work/arbitration/claim/clock 语义，不能假定当前两个引擎已共享硬件实例。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="两个已实现事件求解器" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>两个已实现事件求解器</title><defs><marker id="att5a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">两个已实现事件求解器</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">KernelPlan / DAG</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">固定 Dense 等有限图</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Lazy row descriptors</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">DSA prepared sparse</text><rect x="24.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="248.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">validate / claim admission</text><text x="248.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">固定服务 + active shared demands</text><rect x="487.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="711.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">EventClock / admit_rows</text><text x="711.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">row/cluster 状态机与 callback</text><path d="M248.5 117 V133 H248.5 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att5a)"/><path d="M711.5 117 V133 H711.5 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att5a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">solvers.resource.solve</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">剩余 work + equal sharing</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">SharedBytes</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">virtual service + issue cap + generation</text><path d="M248.5 217 V233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att5a)"/><path d="M711.5 217 V233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att5a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">完成与释放 → 下一事件</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">动态 rate、时间线、峰值并发；不同 solver 的 scope 需保留</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att5a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">不是任意 family 的一个统一引擎；两条路径是后续抽取的实际起点。</text></svg>
<figcaption>图 5　两个已实现事件求解器</figcaption>
</figure>

# 3. 各 Attention 家族的资源建模实现

## 3.1 Fixed Dense：真实 FlashAttention tile、copy 与在线统计

集合型 attention 的 online softmax 对每个 query row 保留 $(m,l,u)$：

$$m'=\max(m,\max s),\quad a=e^{m-m'},\quad P=e^{s-m'},\quad l'=al+\sum P,\quad u'=au+PV.$$

最终归一化 $O=u/l$。QK/PV 必须共享 TC 发射资源，不能用两个 standalone GEMM 延迟相加；K/V、score/P 与 u 保留在实际片上布局，不默认将全 score 矩阵写 HBM。实际 fixed CUTLASS 两条路径为 BF16 contiguous：Prefill TMA、KV tile width 128、3 KV slots；Decode cp.async、tile width 64、8 KV slots；两条经 inventory/SASS 确认每 SM 一个 CTA。`ir/lowering.py` 生成 tiles/accounting，`paths/dense/fixed.py::packets` 按真实 copy 顺序统计 cohort 所有 tile 的 L2/HBM，`_wave_plan` 构造 DAG。

`_wave_plan` 中资源包括 `cta_slots`, `kv_buffers`, `score_0/score_1`, `setup`, transport, `tensor`, `online`, `tmem`, `stats`, `first_k_ready`, L2/HBM。一个 Workgroup 表示 identical-residency cohort 并申请 ctas 个 slot。KV copy packet 获取 slot，按依赖生成 L2/HBM 及 ready 服务；QK、PV 使用同一 `tensor` fixed service；online 与 TMEM/statistics 分开，score ping-pong claim 按真实路径释放。首冷 K 相对 hot K 的 ready floor 与持续搬运率分别建模，脱离的 pipe/stats/common 探针保留组合下界；online-to-P 含 mask、reduce、exp、convert、TMEM 写入，不能再逐项重复计费。固定核不是完整 SASS 的周期仿真。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="固定 Dense 的片上数据流与依赖" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>固定 Dense 的片上数据流与依赖</title><defs><marker id="att6a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">固定 Dense 的片上数据流与依赖</text><rect x="24.0" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="171.3" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Q resident</text><text x="171.3" y="92" text-anchor="middle" font-size="12" fill="#43586a">已准备 query</text><rect x="332.7" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">K load</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">Prefill TMA / Decode cp.async</text><rect x="641.3" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="788.7" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">V load</text><text x="788.7" y="92" text-anchor="middle" font-size="12" fill="#43586a">KV slot / L2 / HBM</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">QK MMA</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">同一 Tensor resource；score → TMEM</text><path d="M171.3 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att6a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Online update</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">max / exp / sum / rescale / P convert</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att6a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">PV MMA</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">等待 P、V 与累加器；同一 TC</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att6a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Final stats / output</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">归一化、释放 slot、按 recipe merge</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att6a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">图表达主要依赖；下一 tile 的 copy 与在线统计可按 slot/deps 与计算重叠。</text></svg>
<figcaption>图 6　固定 Dense 的片上数据流与依赖</figcaption>
</figure>

### Cohort、cache 与尾波

`predict_dense` 按 request/head/q0 排序，waves 按 SM count 切分；同 wave 用最长 `(nsteps,qrows)` 的 CTA 表示时间，访存仍使用该 wave 所有实际 tile。warm cache 先回放访问序列；cold 不预热。若有 steady profile，Prefill 根据前 wave 各 tile 的 PV 结束及 final duration 估计释放时刻，下一尾 wave 在足够位置释放后开始；不是所有 CTA 同步 barrier，但仍近似，未将跨 cohort 的 L2/HBM 竞争联合重算。最终 makespan 为各 wave offset+execution span 的最大值。输出 `trace_scope="resident CTA cohorts, region cache and detached measured phases"`，`dominant` 是重叠前累计 modeled service 最长项，非经过硬件因果验证的瓶颈。

### Fast Solver 的真实实现

`exact_fast` 使用 per-call `lru_cache(maxsize=8)`，key 包含 geometry、ctas、nsteps、真实 cache 转换后的 packet_items、first_wave；profile/scale 在本次调用固定，先执行实际 cache 状态更新才查等价 wave。不是从任意 IR 自动提取 Max-plus。`approx_fast` 仅在不 trace、Decode、nsteps>128 且内部 packet 重复时，用 48/80 steps 的差值外推长序列，记录 `extrapolated_steps`；不满足条件走 exact cached wave。旧 `solvers/fast.py::_span` 的 Max-plus 仍在原固定复合递推路径中，不应与当前资源 fast 混淆。

归档 `reports/b200/resource/dense_exact_fast.json`：48 holdout shape × cold/hot 共 96 项，包括延迟、流量、work、完整 trace 与 reference 逐值一致；改变 service 倍率也通过。6 项 host 测试中单 wave ≈1.00×、重复 Decode 1.14–1.32×、Prefill 1.88–2.18×。未重新执行这些 benchmark；approx_fast 不能据 exact_fast 等价证据宣称完全等价。

## 3.2 分页 GQA Worker：真实分派、page bytes 与稳态服务

`paths/dense/paged.py` 和 `paged_fp8.py` 匹配本机 vLLM 0.32 / FlashInfer TRTLLM-gen：单 token、32 Q heads/8 KV heads、D=128、HND16，B=1/4/8/16；各分派的合法输入由 `spec_shape` 和 profile 决定。按实际 global_split/cluster/persistent 网格确定 split、活跃 CTA、max tiles；BF16/E4M3 KV 使用共享 `paged_pipeline.json` 稳态参数，但存储 payload、scale/写入路径不同；准备好的 KV 包含当前 token，core 不重复计入 append。非匹配 layout/batch 不应静默换另一模板。

以 README 的 B=4、p=4096、q=1 为例（归档模型预测，非本次 GPU 测量）：

| 量 | 推导/值 |
|---|---|
| 可见长度 | 4097；grid [4,8,4]，128 CTA |
| 有效 FLOPs | 2×4×4097×32×(128+128)=268,500,992 |
| 实发 FLOPs | 17 个 KV256 tile，Q8 发射宽度 → 570,425,344 |
| page payload | K/V×16 token×8 head×128 dim×2 B=65,536 B |
| KV 请求 | 4×ceil(4097/16)×65,536=67,371,008 B |
| page table | 4×257×4=4,112 B |
| 预计 HBM read | 独立页 payload 减去刚写 4 个 token=67,354,624 B |

`paged.steady_us` 对每 CTA 额外 tile，online 与复合 pipeline 取较慢者，先计首块/launch，再计 metadata/first packet/steady/merge。归档例：

$$6.90682+0.00048+0+\max(11.87836,11.84659,0.63126)+0.65887\approx19.44\ \mu s.$$

其中 per CTA 至多 5 个 tile，额外四个，online=4×0.157815=0.63126，复合 pipe=4×0.214372−0.255014；HBM 与 L2 仅相差约 0.032 µs，所以单提高 HBM 未必带来等比例速度。该公式对应固定分派的一次调用；其他 recipe 有不同的 cache、merge、page policy。它是由工作量驱动的组合服务，不等价于 per-CTA 动态共享事件。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="分页 worker：物理页与稳态服务" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>分页 worker：物理页与稳态服务</title><defs><marker id="att7a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">分页 worker：物理页与稳态服务</text><rect x="24.0" y="49" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Request p/q + page layout</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">可见位置、KV dtype、page table</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">实际 dispatch</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">grid / split / tile / cluster / persistent</text><path d="M480.0 117 V133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att7a)"/><rect x="24.0" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="171.3" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">HBM service</text><text x="171.3" y="292" text-anchor="middle" font-size="12" fill="#43586a">唯一物理页与近期写入</text><rect x="332.7" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">L2 service</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">请求页、重复访问及填充</text><rect x="641.3" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="788.7" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Tensor / online</text><text x="788.7" y="292" text-anchor="middle" font-size="12" fill="#43586a">实发 tiles 与复合 pipeline</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H171.3 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att7a)"/><path d="M480 233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att7a)"/><path d="M480 233 H788.7 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att7a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">首块 / 尾部 / merge</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">按依赖合成已计时的 core</text><path d="M171.3 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att7a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">三个稳态项可重叠；page sharing 不等于所有请求都 L2 hit。</text></svg>
<figcaption>图 7　分页 worker：物理页与稳态服务</figcaption>
</figure>

## 3.3 DSA Prepared Sparse：双 CTA、真实物理行及动态 gather

当前 `paths/dsa/geometry.py` + `execute.py` 是第二条最关键 native 资源路径，支持本地 FlashMLA BF16 sparse MQA 首次 prefill，Hq=128、Dqk=576、Dv=512、page_size=64、capacity top_k=2048。等长首次 prefill 协议下可给 `selected_ids`/`page_table`；显式选区由实际逻辑 ID 映射物理行。只提供形状时 `selection=ordered_causal_suffix`，每 query 选择最近 min(i,2048) 个位置，各请求分配独立，不能恢复真实模型路由。资源入口与 runtime 的 dense/masked 分派不同。

每 row 的 valid k、tile width=128，$k_{issued}=128\lceil k/128\rceil$；在该正可见 causal 协议至少一 tile。$F_{QK}=2\cdot128\cdot k_{issued}\cdot576$，$F_{PV}=2\cdot128\cdot k_{issued}\cdot512$。k 从128→129 时发射 slots 128→256，有效仅增加1。最后 tile 只对 valid ids 产生请求；计算仍按完整 tile。K 的每物理 row payload=1152 B，V 是同 latent 的前1024 B。L2 两次请求分别计，未命中 latent 只填充一次 HBM；若同 row pending，follower 等其 fill。`geometry.work.unique_kv_bytes` 表示物理引用，不是总 DRAM 字节。

`SparseExecution` 用 `EventClock` 与 `SharedBytes`，每 row 对应双 CTA cluster，B200 148 SM → 74 slots（该机制的放置代理，不表示通用 GPC topology）。row 退役时接纳下一 row，ragged row 的完成时刻改变 active 请求与服务率。`SparseRow` 管理 K/V 两个缓冲位置、Q setup、QK/PV/online 与 epilogue。K gather 完成可启动 QK；QK 部分完成信号允许 K producer 复用分区；V 有独立发射/ready，Tensor warp 优先 QK(i+1) 再 PV(i)，PV 完成释放对应位置。QK 与 PV 的计算服务比例按 issued 工作量分配，而非固定 50/50。

`LatentCache` 热态优先保护重复引用物理 row；仅引用一次的行按剩余容量的均匀比例估计 miss（不是确定的真实 cache set）。`SparseExecution.gather` 等路径将 HBM 缺失分为 prefix/tail，prefix ready 后允许 L2 K gather；tail fill completion 和 V readiness 联动。乱序 locality 可产生 L2 exposed service 和 K-layout ready 额外依赖，取自独立 gather/layout 观测。`k_layout_ready_service_sum_us` 是累计等待而非 wall time。`SharedBytes` 的 per-request 限速来自独立 gather4 probe，设备 rate 来自共用 B200 profile。14 项稀疏专用标量按启动/首尾、Tensor/softmax、remap、gather/cache 归类；未辨识的片上控制仍是 compound。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="DSA 物理数据流：独立 K/V 路径与共享 latent" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>DSA 物理数据流：独立 K/V 路径与共享 latent</title><defs><marker id="att8a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">DSA 物理数据流：独立 K/V 路径与共享 latent</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Selected IDs / page table</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">remap → physical row list</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Q prologue / TMEM</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">每 query row 一个双 CTA cluster</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">LatentCache + HBM prefix/tail</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">unique physical fill；followers 等在途事件</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att8a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">K gather4 → SMEM</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">1152 B/row + index</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">V gather4 → SMEM</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">1024 B/row + index</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att8a)"/><path d="M480 233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att8a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">QK / online softmax</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">K 部分完成允许 producer 继续；统计与下一 QK overlap</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att8a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">PV / epilogue</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">V/P ready；release slot，row 完成释放 cluster</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att8a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">K/V 两次 L2 请求共享同一 latent HBM fill；实际数据和控制时序由 SparseRow 实现。</text></svg>
<figcaption>图 8　DSA 物理数据流：独立 K/V 路径与共享 latent</figcaption>
</figure>

### Indexer 与 core / module 边界

`predict_sparse` 返回 `mapping + attention`，`mapping=map_one_us+(B*n-1)/map_rows_per_us`；已选 Top-K 的索引器不在 core 内。`paths/dsa/decode_indexer.py` 按 scan_geometry、FP8 key/page/workspace 和 cooperative/filtered/sampled selection 估计；`prefill_indexer_resource.py` 按 logits 工作区/chunk、gather、scan、Top-K 的实际分派。Indexer 并不是主 softmax；selection 与 gather 分开计数。独立 gather 诊断若已由融合 kernel 覆盖，不能再加一次。

`runtime` 另支持显式 Decode ID、整层 DSA（`paths/dsa/{module,decode_services,prefill_module,prefill_core,prefill_selection,projections,reuse}.py`），其中 FlashInfer/FlashMLA 依头数和 KV split、page locality 选已验证服务。DSA 整层使用 GemmSim 投影、auxiliary、索引和融合 core，部分路径仍保留原聚合模型，不自动调用 standalone sparse `execute`。归档 56 个 sparse Prefill 形状：整层内部 core P50/P90=4.43/10.34%，独立 resource `boundary=core` 的总耗时=12.75/22.36%，mapping=21.76/28.08%、attention=13.95/26.41%。这是边界/模型差异的重要证据，不应合并为一个精度。

## 3.4 MLA：吸收式、展开式、历史分段与精度解耦

典型 DeepSeek MLA latent r=512、RoPE dim=64、NoPE=dv=128。expanded 路径 QK 192/PV 128，每 pair/head 640 FLOP；absorbed 路径 QK 576/PV 512，每 pair/head 2176 FLOP。前者需展开 latent K/V，后者降低 retained KV 但计算量增加。KV storage dtype、输入 query dtype、MMA/投影 dtype 必须分别记录。BF16 latent 每历史 token 1152 B，FP8 历史 payload 576 B 后按实际路径解量化/展开为 BF16 1152 B；低精度 storage 不自动意味着 FP8/FP4 MMA。

`paths/mla/worker_bf16.py` 是 absorbed BF16 Decode resource；`worker_expanded.py` 通过 `recipe` 生成当前 causal、历史 segment gather/expand、history noncausal、merge 等 stage，`execute` 以实测 feature/service 计算；`expanded_fp8.py` 提供 FP8 历史 prefill/chunk。`core` 只计 core stages，`forward_mha` 还包含历史读取与展开/准备；`module` 还可能含 Q/KV/output GEMM，调用 runtime 的 `worker_module` / `module` 等。独立外部 GEMM `predict_projection` 需要匹配 GemmSim；不是同一 TC 资源引擎上的 fused QK/PV 执行。

历史分段：workspace 默认 65536 rows（B200 worker 证据），按64-token page 对齐，按请求顺序装入。新 q 个 token 计算 causal pairs q(q+1)/2；历史每段对同请求 q×p_segment 的 noncausal pairs；跨段 partial O/LSE 按稳定指数权重 merge。B=8、p=8192 刚好 65536 行；改为 p=8200 需要第二历史分段。FA4 自身 split 属于另一层调度。`schedule.chunks` 与 `schedule.history` 要分别解释。吸收式 FP8 MLA resource 未开放，不能由 expanded FP8 精度外推。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="MLA 的两类执行配方" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>MLA 的两类执行配方</title><defs><marker id="att9a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">MLA 的两类执行配方</text><rect x="24.0" y="49" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Latent + RoPE cache</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">r=512 / rope=64；physical identity</text><rect x="24.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="248.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Absorbed Decode</text><text x="248.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">QK576 / PV512；latent 不展开</text><rect x="487.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="711.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Expanded Prefill / Chunk</text><text x="711.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">QK192 / PV128；历史读取、dequant、GEMM</text><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H248.5 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att9a)"/><path d="M480 133 H711.5 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att9a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">原生 worker core</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">split/merge 与实测服务</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Current causal + history noncausal</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">按 workspace 分段；partial O/LSE</text><path d="M248.5 217 V233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att9a)"/><path d="M711.5 217 V233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att9a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Output / V-up / projection</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">根据 boundary 和真实融合只计一次</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att9a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">core、forward_mha、module 边界不同；FP8 历史存储 ≠ FP8 absorbed core。</text></svg>
<figcaption>图 9　MLA 的两类执行配方</figcaption>
</figure>

## 3.5 DeepSeek V4.0：SWA、CSA、HCA 与压缩/索引

真实模块位于 `paths/deepseek_v4/`。`decode.py` 为 SWA/HCA 核心，`csa.py` 为 compressed sparse core，`csa_indexer.py` 独立选区，`compressor.py` 独立压缩，`worker_module.py` 组合受限整层；历史 `prepared_decode/prepared_csa/prepared_compressor`、`prefill`、`module_interval` 等保留。SWA raw window 与压缩 entries 具有各自物理布局；共享 K/V 时去重 retained payload。压缩 ratio r 在无额外初始规则时新完成 entries 的逻辑参考为 $\lfloor(p+q)/r\rfloor-\lfloor p/r\rfloor$，真实发布必须按实现/commit。CSA scan candidates 后选 Top-K；HCA 访问全部可见压缩条目；两者与 SWA 共享同一 softmax 归一化，sink 不能双计。核心资源服务按实际 tile/split、活跃度、page/pack、L2/HBM 及 measured 首尾服务估计，不假设所有 variant 都走逐 tile DSA 引擎。

**原生 HCA FULL 的已知缺口**：归档 `data/raw/b200/resource/m7/hca.json`，P=127/255/65663 时元数据最新 index 指向本步应发布槽，但 FULL replay 后目标标记未变；相同 metadata 直接 compressor 改变 581/580/581 字节；P=126/254/65662 两路径均不写。在 65662→65663，压缩记录从512→513，worker metadata width 512→640（prepared core 独立分配为1024），已过分派边界。元数据形成不等于实际 KV 内容发布正确。因此不能用 standalone core 或 compressor 准确率证明 HCA FULL module 的完整数值与性能已验收。

## 3.6 DeepSeek V4.1：C1/C2、StateStore 与单层模块

`paths/deepseek_v41/{decode,indexer,compressor,replay,worker_module,resources,candidates,swa}.py` 具有实际资源入口；V4.1 与 V4.0 的 compression/index/state 规则不能合并。V4.1 使用 `compress_ratio/mode` 区分 SWA、C1 Full/Reindex/Reuse、C2 Full/Reuse，C2 每步更新 ring、每两步发布（真实发布由位置决定）。SWA/MXFP8、compressed/NVFP4 的物理 data/scale 路径独立。资源 decode 的支持 envelope 由 `decode.py` 检查（Top-K512、heads/window、batch/visible/page 等）；旧 prepared/runtime 的 hot cache 与参数约束不等于新资源入口只能 hot。`resources.py` 的 V4.1 module 经 `worker_module.parse` 明确要求 hot residency；独立 decode core 有 hot/cold 路径。`worker_module.schedule` 使用三个 stream 对应的 `Resource(x, "us")` 并调用 `solvers.resource.solve` 求多流依赖关键路径（这是 stream 级服务 DAG，而非完整 GPU 物理资源竞争）；资源入口不能泛化到任意长上下文。

`state.transaction.View(request,group,token,epoch,pool_size,selected,index_epoch)` 分离主 KV 与 index epoch；`StateStore.begin` 创建 request-local transaction。`full` 要求 pool 不缩小，产生新 main/index epoch；`publish_candidates` 仅 pending Full；`reindex` 必须来自可见同源视图，候选是 parent subset 或已发布 block 内的合法 indices，只更新 index_epoch；`reuse` 检查已知、可见且同 request/group 的版本；`commit(accepted)` 发布接受前缀及相关候选，`rollback` 丢弃 pending。物理追加量另外由真实发布条件统计，epoch 增加不代表每步写一个 compressed row。该状态机是已实现 CPU 契约，不能称为 GPU 投机 rollback 性能验证。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="V4.1 状态与层共享（真实语义）" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>V4.1 状态与层共享（真实语义）</title><defs><marker id="att10a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">V4.1 状态与层共享（真实语义）</text><rect x="24.0" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="171.3" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">SWA raw window</text><text x="171.3" y="92" text-anchor="middle" font-size="12" fill="#43586a">bounded replay / physical pages</text><rect x="332.7" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Main compressed state</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">Full 唯一 producer / main epoch</text><rect x="641.3" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="788.7" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Index / candidate blocks</text><text x="788.7" y="92" text-anchor="middle" font-size="12" fill="#43586a">index epoch 与可见候选</text><rect x="24.0" y="149" width="294.7" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="171.3" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Full</text><text x="171.3" y="192" text-anchor="middle" font-size="12" fill="#43586a">更新主/index；按 ratio 发布</text><rect x="332.7" y="149" width="294.7" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Reindex</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">主 KV 不变；限制 parent candidates</text><rect x="641.3" y="149" width="294.7" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="788.7" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Reuse</text><text x="788.7" y="192" text-anchor="middle" font-size="12" fill="#43586a">引用当前可见版本；不重复 scan</text><path d="M171.3 117 V133 H171.3 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att10a)"/><path d="M480.0 117 V133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att10a)"/><path d="M788.7 117 V133 H788.7 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att10a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Core attention</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">SWA + selected compressed entries；同一 normalization</text><path d="M171.3 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att10a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">commit / rollback / replay</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">CPU transaction 与真实 GPU timing 边界分别核查</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att10a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">C2 Full 的 ring update 与真正发布记录是两件事；不能把层共享等同于 L2 命中。</text></svg>
<figcaption>图 10　V4.1 状态与层共享（真实语义）</figcaption>
</figure>

### 当前 V4.1 单层资源模型

归档 `docs/v41_worker_module.md`：`boundary="module"` 从 BF16 hidden states 到 wo_b，B200 vLLM 0.32 TP1 FULL CUDA Graph、B=1–32、q=1、可见≤8192；V4.1 Flash hidden=5120、Q LoRA rank=1280、64 heads、8 组 rank1024 输出投影，真实 worker 页表与测试权重。`resources.py::geometry/services/estimate` 使用 19 项 profile 参数（7 rates、2 graph、1 projection、1 aux、5 core、3 index）。投影按实际发射块/scale/work/bytes，资源上限 min(active CTA×one, peak)，工作集超 L2 比例估计 HBM；aux 根据逻辑流量、标量 work 与服务下限；index 按扫描分片/候选与选择；core 按实际 tile、跨页和 HBM exposure（冷热探针比率0.815）。`estimate` 按真实多流依赖求关键路径，而非将各 `service_us` 相加；仍未逐 CTA 释放带宽。

155 个新形状、730 次调用 P50/P90=3.96/8.71%，各角色分桶均见第4章。**不能据此选择 batch**：新样本跨 graph 方向0/108、同 graph 0/59；角色变化408/408、上下文198/215。独立 input projection/preparation/index-to-core handoff 的 P90≈38/39/47%，各分项误差可抵消。即使总时间很准，优化诊断仍有限。这是区分绝对 latency、机制和决策准确率的典型案例。

## 3.7 KDA / GDN：递归状态、Chunk、投机解码与模块

当前实现为 V-major FP32 state，典型 D=128，每 `(request,V-head)` 的 state 为 128×128×4=64 KiB。采用实际布局 $S_t\in\mathbb R^{V\times K}$，对于归一化 Q/K，KDA channel-wise decay $D_t=S_{t-1}\mathrm{diag}(\alpha_t)$，GDN 每 V-head 一个 scalar decay；

$$r_t=\beta_t(v_t-D_tk_t),\quad S_t=D_t+r_tk_t^T,\quad o_t=S_tq_t/\sqrt{128}.$$

一次逻辑读和写分别64 KiB，实际 HBM 由驻留、写回和访问模式决定；跨 token 强依赖 state version，独立 request/head 可并行。不要使用普通 Attention 的 softmax/LSE merge。原生 KDA fused kernel 含 width=4 conv、activation、normalization、recurrence、output norm/gate；每 head 256 threads、63 registers/thread、36356 B SMEM，32-row block、16KiB 双缓冲。GDN packed recurrent 从 conv 输出到递归读出，每 head 4 个单 warp CTA，各32行、211 registers/thread，conv 和 output gate 在边界外。

`paths/delta/recurrent.py::parse/geometry/demand/estimate/pipeline` 根据 family/route 计算 padding、resident wave、state payload、L2/HBM、FP32 service；`T=fill+max(compute,L2,HBM,warp_issue)`（warp_issue 仅 GDN），由参考求解器表达资源 overlap。8 个新增校准值库存（两类首块/计算、间接访问与 cache 比例、GDN warp issue）；状态热工作集的 50% miss 转折近似92 MiB、冷写回延后约57.82 MiB。不是逐次 SFU/gate issue 的精确模拟；消融能说明模型敏感，但没有独立改变硬件频率验证瓶颈。Graph capture batches 为1,2,4,8,16,24,32,40,48,56,64；KDA 补齐行访问保留槽0，GDN 空槽早返回，逻辑真实请求和物理 padded 流量分开。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="KDA / GDN 状态递归" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>KDA / GDN 状态递归</title><defs><marker id="att11a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">KDA / GDN 状态递归</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Q / K / V / gate</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">按实际边界包含 conv 或 prepared 输入</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">FP32 state S(t−1)</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">V-major，64 KiB / head</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Decay / matvec / residual</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">KDA channelwise；GDN per-head scalar</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att11a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Rank-1 update</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">S(t)=D+r kᵀ</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att11a)"/><rect x="24.0" y="349" width="449.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="248.5" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Readout / norm / gate</text><text x="248.5" y="392" text-anchor="middle" font-size="12" fill="#43586a">按融合边界计一次</text><rect x="487.0" y="349" width="449.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="711.5" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">State store / publish</text><text x="711.5" y="392" text-anchor="middle" font-size="12" fill="#43586a">下一个 token 依赖该版本</text><path d="M480.0 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H248.5 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att11a)"/><path d="M480 333 H711.5 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att11a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">独立 request/head 并行；同一 state 的递归依赖与 KV softmax 不同。</text></svg>
<figcaption>图 11　KDA / GDN 状态递归</figcaption>
</figure>

### Chunk 资源与状态链

`paths/delta/chunk.py` 已实现 KDA/GDN 原生分块，`state_chain` 输出版本/步骤。KDA 64-token 逻辑 chunk，实际 prepare 按16行 tile，prepare 网格 ceil(total/16)+B，head tile scratch 13824 B；有效 tile 按各请求向上取整，scratch 容量与实际 work 分开。propagate 按 B×H streams，小 batch 的 V 分块两组64行；其余按1或2 resident CTA 的 wave，尾部残行用测量斜率。历史时在严格早于末尾的最后16对齐位置 checkpoint，传播内快照和独立导出分别收取实际边界。

GDN 若 4×B×H<SM count，实际 SM100 分派走单卡分段 CP（这里 CP 是该 kernel 内分段，不是跨卡 Context Parallel）：64行 UT prepare → transfer 生成分段变换 → fixup 传递初态 → readout；多波次 earliest-free SM 接纳。CP 段长随总长、heads、SM 数；长序列按512倍数。否则 fused chunked kernel，按每 SM 一 stream 及64行 iterations。单 token suffix 可走 packed recurrent。每个 kernel 以复合 pipeline/L2/HBM 最大服务、真实顺序编排；KDA 和 fused GDN 的 ragged wave 仍取最长序列，极端不均衡未验证。scratch bytes 为算法估计，不能当实测 DRAM transaction。

`execution="prepared"` 支持归档定义的变长1–64请求、每条1–32768新增等范围；worker 受 vLLM V2 runner、TP1、1–8等长、history 16 对齐、批内预算等限制（以 `parse` 为准）。模块路径 `delta/module.py` 与 `projection.py` 将实际投影、conv、门控和 state service 组合；外部 GEMM 需匹配 sibling repo。`speculative.py::predict` 处理 draft/verify 的 padded 执行，`commit_speculative(result, accepted)` 根据接受长度发布状态，拒绝不合法 accepted，不等同于 KV 长度回退。GPU 状态一致性、CPU transaction 与 device time 必须分别验证。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="Delta chunk：实际两类执行分派" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>Delta chunk：实际两类执行分派</title><defs><marker id="att12a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">Delta chunk：实际两类执行分派</text><rect x="24.0" y="49" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">输入长度、初态、heads</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">原生分派 / state chain</text><rect x="24.0" y="149" width="294.7" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="171.3" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">FlashKDA</text><text x="171.3" y="192" text-anchor="middle" font-size="12" fill="#43586a">16-row prepare + scratch</text><rect x="332.7" y="149" width="294.7" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">GDN 少量 streams</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">64-row UT / transfer / fixup</text><rect x="641.3" y="149" width="294.7" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="788.7" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">GDN 多 streams</text><text x="788.7" y="192" text-anchor="middle" font-size="12" fill="#43586a">fused chunked</text><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H171.3 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att12a)"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att12a)"/><path d="M480 133 H788.7 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att12a)"/><rect x="24.0" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="171.3" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">propagate / readout</text><text x="171.3" y="292" text-anchor="middle" font-size="12" fill="#43586a">顺序 state 传播</text><rect x="332.7" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">parallel readout</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">用 fixup 后初态</text><rect x="641.3" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="788.7" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">64-row recurrence</text><text x="788.7" y="292" text-anchor="middle" font-size="12" fill="#43586a">可接 packed suffix</text><path d="M171.3 217 V233 H171.3 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att12a)"/><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att12a)"/><path d="M788.7 217 V233 H788.7 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att12a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">checkpoint / state versions / output</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">core、auxiliary 与 module 边界分开</text><path d="M171.3 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att12a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">不把 kernel 内单卡分段 CP 当成跨 GPU 通信。</text></svg>
<figcaption>图 12　Delta chunk：实际两类执行分派</figcaption>
</figure>

## 3.8 诊断、状态及整层投影的共同限制

`ir.resource` 的状态验证、`state.transaction` 的 request-local 事务、各 family-specific state/candidate/cache 输出是不同层次，尚没有贯穿所有路径的全局 `StateDelta` runtime。模型不主动修改外部 KV manager 的全局页分配。结果信封由 path 返回，常见字段 `engine,status,boundary,latency_us,geometry,work/traffic,service_us,validation_scope,trace`；不是原方案定义的统一 PredictionEnvelope 所有字段均已落实。`runtime_result` 补充某些原有字段以保持兼容。部分 path 只有聚合阶段时间；对 `dominant`、`resource_bounds_us` 或局部消融不得宣传成唯一真实关键路径。

真实整层的投影复用 `microarch/projections.py`、`paths/*/projections.py` 等与外部 GemmSim；可有 `predict_projection` 的匹配同级工程是依赖，不是当前上传的 AttentionSim 已包含 GEMM 源码。模块计时以归档定义的 device GPU 活动/实际依赖为准，不能直接推断 host wall span、TPOT 或全模型 serving。

# 4. Microbenchmark、冻结参数与验证

## 4.1 已实现的数据生产流程

`data/raw/b200/resource/` 保存独立 probes、counter evidence、native worker、dispatch、stages、closure 等；`data/profiles/b200/` 保存 B200 frozen profiles；`harness/{calibration,collect,validation}/`、`harness/resource_profile.py`、`harness/reproduce.py` 用于重建/核验。wheel 含预测代码和冻结档案，raw/report 在源码工程。当前不用完整 kernel 延迟为每次 workload 在线反拟合；部分复合服务来自独立阶段、matched probes 或拟合，必须标注边界。原 V3 的 RM01–22 是研发跟踪设计，不应写成所有编号均拥有一个同名 probe 或所有参数独立辨识。

| 领域 | 实际代表证据与采集 | 已实现 / 待完善 |
|---|---|---|
| Dense 固定 | `data/raw/b200/resource/inventory.json`、probes、`microbench/cuda/sm100/`、`resource_dense_fast.py` | QK/PV detached、copy/ready、online compound、cache；仍需异质 CTA overlap |
| DSA core | `microbench/dsa_resource.py`、`dsa_prefill_resource.py`、raw `resource/dsa/gather4/`、`dsa_resource.json` | gather4 cap、K/V pipeline、alias；仍需更广真实索引与跨目标验证 |
| DSA indexer | `microbench/dsa_indexer_resource.py`、`dsa_prefill_indexer_resource.py`、对应 calibration/validation | scan/gather/selection；分项误差尚有缺口 |
| Paged/MLA | raw `resource/worker_paged*`,`worker_mla*`、`paged_pipeline.json`、`worker_expanded.py` | 原生 dispatch 与 storage/step；其他精度/shape/边界需独立验证 |
| V4/V4.1 | `microbench/v4_*`,`v41_*`、`v41_resources.json`、`harness/validation/v41_resources.py` | core/compress/index/module、状态；HCA FULL、batch 方向、分项待补 |
| Delta | `microbench/recurrent_resource.py`、`recurrent_cache.py`、`recurrent_warp.py`、raw `resource/rm20,rm21,speculative` | recurrent/chunk/module/speculative 证据；混合资源、极异质状态、目标验证待补 |

离线固定/记录 clock/power、软件栈、编译资源、实际 backend/Graph、物理 layout、cache 初态和计时边界；GPU events 与 profiler replay 分开，数值正确性和 timing 分开。建议独立原语/联合干预/完整 holdout 三层数据不可混用；若多个服务无法独立辨识保留 compound，不把整 kernel 拟合项当硬件常数。报告 raw、profile、recipe hash，目标外推前冻结映射假设。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="当前校准、冻结与验证链路" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>当前校准、冻结与验证链路</title><defs><marker id="att13a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">当前校准、冻结与验证链路</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">独立 CUDA probes</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">MMA / online / gather / copy / cache</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">真实 worker captures</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">dispatch / graph / state / stages</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">data/raw + inventory + hash</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">工作量、实际时间、counter 与协议</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att13a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">harness.calibration / resource_profile</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">source-bound profile 与复合服务</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att13a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">data/profiles/b200</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">CPU 预测，只读取冻结档案</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att13a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">harness.validation / reports</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">独立绝对误差、方向、状态及 parity</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att13a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">全模型 / 整层数据不能替代对应 kernel 的机制和分项验证。</text></svg>
<figcaption>图 13　当前校准、冻结与验证链路</figcaption>
</figure>

## 4.2 参数规模与口径

`docs/resource_parameters.md`、`reports/b200/resource/audit/current_parameters.json` 以逐项非零校准值提高0.01% 的扰动统计生效值，同来源/字段去重；曲线只统计有影响采样点。区分“读取字段”“影响任意 stage”“影响总时间”“库存”以及 GemmSim 参数。选取代表调用如下：

| 路径/样例 | 读取 | 影响阶段 | 影响最终 |
|---|---:|---:|---:|
| Fixed prefill [1,32,1,209,0] |16|11|5|
| Fixed long Decode [1,32,1,1,25086] |109|17|9|
| DSA k=129 |30|8|7|
| DSA shuffled layout |30|15|14|
| Paged BF16 global_split [1,2069] |27|9|7|
| Paged FP8 persistent [16,2075] |27|11|8|
| MLA BF16 core |27|8|8|
| MLA expanded chunk core / forward_mha |31|14|6 / 12|
| DSA Decode cooperative |32|11|11|
| V4 worker CSA module |20|16|13|
| KDA recurrent core |20|5|3|
| GDN recurrent core |21|6|3|

参数数不等于运行时事件数量，也不能将各行相加得到通用模型参数总数。V4.1 module 19 项库存，3834 个调用（3080回归、24仅状态对照、730新样本）中16项曾改变阶段；单次影响阶段7–15项、最终7–14项。三项饱和/计算 rate 在 B200 样本未成为限制，迁移仍使用。DSA 显式整层最多18项生效，超过16软目标；诊断 gather 额外参数不计入融合耗时。不要只以参数少判断资源化成熟度。

## 4.3 归档 B200 实测精度与边界

`docs/projection_release.md`、`reports/b200/resource/audit/{projection_release,dsa_release,v41_resources}.json` 记录不同数据组的 P50/P90 APE。对同一形状重复测量先取中位数，再计算 `100*abs(pred/actual−1)`。发布总耗时目标 P50<15%、P90<30%；独立阶段与方向有另行门槛。下表含不同执行边界和复用样本，不能相加为独立 shape 数，也不能合成一个“全项目准确率”。

| 路径/边界 | 调用数 | P50/P90 |
|---|---:|---|
| Dense Decode / Prefill | 各24 | 7.97/12.44%；7.58/12.95% |
| MLA absorbed Decode |144|12.00/22.28%|
| MLA expanded |96|7.50/18.05%|
| MLA FP8 expanded Prefill / Chunk |各48|8.02/16.74%；5.24/12.20%|
| DSA Decode 整层（均匀 / 实测 IDs） |各44|2.84/11.54%；4.14/10.15%|
| DSA FULL sparse Prefill 整层 |56|3.91/8.37%|
| DSA FULL dense / masked Prefill 整层 |9 / 2|2.08/2.38%；0.92/1.47%|
| DSA 显式 Decode core fresh / sparse / 大容量 |50 / 73 / 35|3.52/10.39%；2.91/10.22%；3.77/17.52%|
| V4 additional / primary |各48|12.97/21.79%；13.01/18.99%|
| V4.1 Replay primary / fresh |74 / 56|7.13/12.34%；5.05/12.36%|
| V4.1 单层 independent |730|3.96/8.71%|
| Delta module |856|8.96/15.75%|
| Delta 补测 / speculative |48 / 240|10.36/16.15%；7.04/9.34%|

V4.1 独立七个角色分组（原 `docs/v41_worker_module.md`）：

| 角色 | 新样本 | P50/P90 |
|---|---:|---|
| SWA |115|2.82/8.91%|
| C1 Full |115|3.65/6.36%|
| C1 Reindex |115|5.56/8.04%|
| C1 Reuse |115|1.69/8.12%|
| C2 Full 仅 ring update |102|4.71/9.09%|
| C2 Full publish |53|7.23/10.38%|
| C2 Reuse |115|1.68/8.04%|

以上归档报告与源码文档为依据，未重新执行 GPU 测量。模型 latency 达标不等于资源归因准确，也不能保证未验证 shape/backend/target。

## 4.4 当前明确的验收缺口

| 项目 | 归档结论 | 后续处理 |
|---|---|---|
| fixed Dense | 单次冷热 Decode 方向证据不足 | 同 issued work，cache 初态/CTA admission 干预，不把 warm replay 当完整 serving |
| DSA | Prefill gather/Top-K 分项高于总误差；124 对显式 Decode 干预均未超显著阈值 | 同物理行、layout、working set，独立 indexer 与 core 验收 |
| DSA 原始矩阵 | 32组物理索引矩阵仅保存测量、摘要及计算记录 | 重执行需另提供原始 fixture；不可称本次已完整复现 |
| V4 HCA FULL | 原生 compressed slot 发布缺口 | 先验证真实发布、分派512→640/1024，再做时延 |
| V4.1 | module 绝对误差低，batch 方向0/108及0/59，分项误差较大 | 真实 Graph/前序投影与交接、独立 stage 对照 |
| V4.1 state | 18次 Full/share native 对照通过；长上下文候选验证至16385 | 不将状态验证等同于>8192 的 core/module 性能验收 |
| MLA | absorbed FP8 resource 未开放 | 独立 recipe/precision/真实布局，不沿用 expanded 预测 |
| Delta | 极不均衡 ragged、state reuse 及资源归因仍有近似 | 真实 kernel/warp/throughput/cache 干预与 state 版本 |

V4.1 的控制组使用清零专家权重和有限 scale 避免非有限 logits；这是原生执行路径/状态证据，不能代表实际权重下所有索引分布。当前 source 也保留 warm/cold/rotating、graph 与 state 的不同计时协议。必须固定 protocol 做 paired 对照。

## 4.5 本次 CPU 复核及复现方法

本次在原样解包源码运行 `PYTHONPATH=. python -m pytest -q`，全量测试在收集阶段失败：`tests/solver/test_dsa_release.py` → `harness.validation.projection_release` → `from gemm_sim.io import score, sha`，缺少 `gemm_sim`（1 collection error、2 skipped）。没有上传同级 GemmSim 源码，不能宣称全量通过或将该错误认定为 Attention 模型 bug。

选取不依赖 GemmSim 的资源核心测试：

```bash
PYTHONPATH=. python -m pytest -q \
    tests/solver/test_resource.py \
    tests/solver/test_dense_resources.py \
    tests/solver/test_dsa_resource.py \
    tests/regression/test_resource_dispatch.py
```

**38 passed（0.84s）**。仅代表该子集的当前 CPU 结果；不代表所有 family、外部 projection、所有 archive hash 或目标 GPU 验收。

真实工程复现命令（本次未全量执行）：

```bash
# 工程根目录，安装匹配 sibling GemmSim（含 predict_projection / io）后
export PYTHONPATH="$PWD:$PWD/../gemm-sim${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores
python -m harness.validation.resource_dense_fast outputs/dense_fast.json
python -m harness.validation.dsa_release --check
python -m harness.validation.projection_release --check
python -m harness.validation.v41_resources --check
# 源码自带样例
python -m attention_sim.cli predict --backend resource --problem configs/cases/dsa_indexer.json
python -m attention_sim.cli predict --backend vllm --problem configs/cases/fp8_kv_decode.json
```

输出目录应为空或尚不存在；GPU 重采集另需 vLLM/CUDA/真实 device。原始证据不可重写哈希以通过测试。DSA 32组矩阵若要完整重放，须提供原始矩阵并使用 `harness.validation.closure --check --dsa-fixtures <目录>`。不能承诺本次已经完成所有 archive replay。

# 5. 跨芯片预测、共享资源底座与后续路线

## 5.1 当前迁移机制：同架构条件重算

`hardware/migration/resource.py::project`、`adapt`、`target_services`、`check_target`、`run` 使用 B200 源预测与 target spec 重算，`hardware/migration/blackwell.py` 等提供设备配置；Delta 的 target 在其自身路径处理。当前目标为 B300、DV100P、DV105；SM80/A800 与 SM90/H200 有预留目录但无本项目发布验证档案，SM120 也不能自动套 SM100 tcgen05/TMEM。`hardware/resource.load_resource` 本身只接收 B200 schema2，而非任意目标 native profile。

保持同一 kernel recipe/数值语义：按目标 SM 数重算活跃 CTA/cluster、wave/split；per-SM 计算服务按每 SM 的能力比迁移，device-wide work 按总吞吐，scalar 用于 online/其他标量；L2 使用目标 active CTA 下的源曲线或路径特定 proxy，容量重新计；HBM 有两种 policy：（1）整条 bandwidth curve 按标称带宽比例缩放，保持利用率假设；（2）保留低并发源曲线、限制持续带宽上限。launch/sync/page latency 等未辨识值保留 B200，部分目标 L2/core clock 使用 scalar proxy，MXFP8 比例参考 BF16。未确认的 ISA、SMEM、TMEM、cluster 规格列 `assumed_limits`，不能将结构检查当真实编译认证。

原 V3 设想的每原语 clock-domain 可证明映射、自动 retuned kernel 搜索与完整架构 profile 并未实现。当前 `scenario`/`policies_us` 表示条件敏感性，不是概率/统计置信区间，不应声称目标精度。固定源与映射再在目标真机独立盲验；自研功能 CModel 可校验 work/state/依赖但 host wall time 不是芯片延迟。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="已实现的同架构迁移" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>已实现的同架构迁移</title><defs><marker id="att14a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">已实现的同架构迁移</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">B200 frozen profiles</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">实际 kernel 机制与源服务</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Target spec</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">SM、峰值、L2、HBM、部分 limits</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">check_target / adapt</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">检查已知合法性，记录未知约束</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att14a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">按带宽利用率缩放</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">整条 HBM 曲线</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">按持续带宽封顶</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">保留低并发源曲线</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att14a)"/><path d="M480 233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att14a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">重新执行原 recipe</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">重算 wave / split / cache / compute / state</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att14a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">scenario / policies_us</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">输出假设、条件时间；未完成目标实测验证</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att14a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">不允许把源 kernel 时间按峰值算力直接除，也不假设所有目标支持相同 ISA。</text></svg>
<figcaption>图 14　已实现的同架构迁移</figcaption>
</figure>

## 5.2 归档预测样例：两种策略的差异

分页 GQA B=4、KV=4097（µs，来源 `docs/resource_closure.md`）：

| 假设 | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| 保持带宽利用率 |19.44|19.41|80.78|225.25|
| 只限制持续带宽上限 |19.44|19.44|51.78|139.06|

V4.1 C1 Full，两条历史长度516的 module（µs，来源 `docs/v41_worker_module.md`）：

| 假设 | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| 带宽同比变化 |149.38|149.37|234.66|414.32|
| 只调整总上限 |149.38|149.38|227.69|367.04|

差异说明对片外带宽/并发的假设很敏感，不是准确率或预测置信度。不能对所有 kernel 用同一个 DV105/B200 倍率；目标 legality 不满足应拒绝，未知则明确 conditional。当前 supported 迁移覆盖固定 Dense、paged core、部分 MLA core、DSA core/indexer、V4/V4.1 core 和 V4.1 单层；其余未支持边界按代码拒绝，KDA/GDN 有独立目标路径。

## 5.3 面向统一 GEMM / Attention / MoE 的下一步（建议）

现在可以启动共享资源语义的抽取原型，不必重新执行原 V3 的 M0–M9 计划。两条资源路径已经有真实代码与证据，适合比较 Attention DAG/SharedBytes 与 MoE 的 ring/Link/Cache；注意共享速率策略不同，不能简单替换。未来统一的目标不是让所有算子同一个数学算法，而是让实际物理 work、access、capacity、scope、dependencies、compound coverage、state publication 和 evidence 在同一个资源 runtime 中有一致语义。

| 公共契约建议 | 当前 Attention 基础 | 仍需补齐 |
|---|---|---|
| Tensor/State Identity | `StateRef`、RegionCache、LatentCache、StateStore | byte-range/layout/alias、版本物理写入与跨 kernel 统一初态 |
| Resource/Service | `Resource`, `ResourceDemand`, `SharedBytes` | scope/instance、dynamic rate axis、混合 issue、时钟域/单位、FIFO/公平策略 |
| Capacity/placement | `Claim`、workgroup admission、双 CTA row slots | RF/SMEM/TMEM 配额、真正 cluster 原子放置、跨 CTA 生命周期 |
| Plan/Events | `KernelPlan`, `PhysicalOp`, `EventClock` | lazy tasks 与 DAG 互通、多 stream、实际 AccessDemand 路由、外部 completion |
| Profile/evidence | schema2 base、family schema1、frozen digest | 可组合原语、适用域、compound coverage、目标条件证据统一 |
| Result/diagnostics | path 返回、trace/rate slices、counter evidence | status/scope、资源守恒、真实 critical path/反事实、统一 export |

不应把各家族现有 `latency_us` 包装为独占 `ResourceDemand` 然后进行任意重叠。无机制证据的 worker/aux/module 允许 scoped composite 先接入，明确其覆盖资源及排他约束；逐步用原语和真实 DAG 替换。先共享 profile 和事件 runtime，再逐家族 lowerer。已存在的 GEMM projection 调用要保持兼容，待 GEMM-Sim 可输出真实 plan 后再与 Attention TC/L2/HBM 共用；本次没有 GEMM 源码，不能认证其当前 IR 或已实现接口。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="未来统一计算、访存与通信执行（建议）" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>未来统一计算、访存与通信执行（建议）</title><defs><marker id="att15a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">未来统一计算、访存与通信执行（建议）</text><rect x="24.0" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="171.3" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">GEMM / Attention / MoE</text><text x="171.3" y="92" text-anchor="middle" font-size="12" fill="#43586a">各自 semantic lowering / fused boundaries</text><rect x="332.7" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Memory subsystem</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">物理页、weight、state 与 access</text><rect x="641.3" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="788.7" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Comm subsystem</text><text x="788.7" y="92" text-anchor="middle" font-size="12" fill="#43586a">拓扑、collective、endpoint demand</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Rank / Device execution plan</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">统一 scope / capacity / service / dependency / evidence</text><path d="M171.3 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#att15a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Unified resource engine</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">SM / TC / copy / L2 / memory / NIC / link；真实竞争</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att15a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">LLMInferSim</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">系统级调度、瓶颈、TTFT/TPOT/throughput</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#att15a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">独立 Attention-Sim 当前没有统一全局引擎；跨卡路径不能重复计本地资源。</text></svg>
<figcaption>图 15　未来统一计算、访存与通信执行（建议）</figcaption>
</figure>

## 5.4 研发任务和验收顺序（基于本次已实现的状态）

| 优先级 | 任务 | 验收 |
|---|---|---|
| P0 | 复现当前全量测试，补匹配 GemmSim；冻结现有 route/profile/data/report | 全部支持域和拒绝行为一致；CPU 通过、GPU 证据独立 |
| P0 | 固定 Dense/DSA 导出同语义 adapter，统一 rate/claim/state identity | 相同 profile/recipe 的旧新结果与 traffic 守恒；不同 arbitration 明确可替换 |
| P1 | Dense cohort 改善跨 CTA 动态 admission/cache 及冷热方向 | 同 work 不同长度与 cache 干预，独立 counter、绝对误差与方向 |
| P1 | DSA indexer/gather 分项与真实 IDs | 相同 k/issued work 不同 locality、128/129、73/74/75 rows、cache 容量阈值 |
| P1 | V4 HCA FULL 发布、V4.1 batch/阶段交接 | 先真实状态正确性，后 timing；对可分辨方向单独验收，不能仅看整体 APE |
| P1 | MLA FP8 absorbed、Delta ragged/混合 service | 独立合法 kernel/precision，fused coverage 无重复计费 |
| P1/P2 | 与 GEMM/MoE 共享底座原型 | 同设备不同算子共享 L2/HBM/TC、合法容量、统一 trace，保留专用快路径 |
| P2 | 目标独立实机：B300/自研同构、H200/A800/Pro6000 架构 | 独立 native recipe、目标规格/primitive，冻结源的 zero-target/few-shot 分开报告 |

当前最重要的工程判断：资源化模型已经从提案进入多路径实际实现，下一阶段应集中在统一契约与真实资源干预验证，避免重复建设三套底座；无需先将每个 Attention 家族都改成逐 CTA event 才开始统一。对现有准确路径必须保留 shadow/旧 release；如果新的共享 engine 导致误差退化，首先定位 work、profile、依赖、cache 或 timing scope，而不是添加不可辨识全局效率。

### 源码导航（归档相对路径）

以下行号对应本次解包源码；可按函数名搜索以抵抗后续版本行号漂移。

| 文件 | 核心定义及起始行 |
|---|---|
| `attention_sim/api.py` | `Options` L13；`predict` L20 |
| `attention_sim/routing.py` | `resource_request` L18；`runtime_result` L133 |
| `attention_sim/runtime.py` | `predict` L15 |
| `attention_sim/session.py` | `PredictionSession` L9 |
| `attention_sim/ir/resource.py` | `StateRef` L10；`AccessDemand` L17；`WorkAmount` L26；`Resource` L36；`ResourceDemand` L44；`Claim` L51；`PhysicalOp` L65；`Workgroup` L58；`KernelPlan` L80；`validate` L95 |
| `attention_sim/solvers/resource.py` | `Execution` L33；`solve` L42；`NoProgressError` L11 |
| `attention_sim/solvers/events.py` | `EventClock` L15；`SharedBytes` L31；`shared_rate` L8；`admit_rows` L83 |
| `attention_sim/memory/cache.py` | `RegionCache` L6 |
| `attention_sim/hardware/resource.py` | `load_resource` L10；`service` L20；`stream_rate` L41；`dense_profile` L51 |
| `attention_sim/paths/dense/fixed.py` | `packets` L14；`_wave_plan` L51；`predict_dense` L187 |
| `attention_sim/paths/dense/paged.py` | `spec_shape` L35；`traffic` L84；`steady_us` L109；`_plan` L121；`predict` L174 |
| `attention_sim/paths/dsa/geometry.py` | `inspect_dsa_core` L24 |
| `attention_sim/paths/dsa/execute.py` | `LatentCache` L28；`SparseRow` L110；`SparseExecution` L193；`execute_sparse` L345；`predict_sparse` L398 |
| `attention_sim/paths/dsa/decode_indexer.py` | `scan_geometry` L42；`predict` L102 |
| `attention_sim/paths/dsa/prefill_indexer_resource.py` | `chunk_work` L83；`predict` L135 |
| `attention_sim/paths/mla/worker_expanded.py` | `recipe` L138；`execute` L187；`predict` L233 |
| `attention_sim/paths/deepseek_v4/worker_module.py` | `estimate` L108；`predict` L173 |
| `attention_sim/paths/deepseek_v41/resources.py` | `geometry` L64；`services` L135；`estimate` L214；`scenario` L252 |
| `attention_sim/state/transaction.py` | `View` L8；`StateStore` L19；`Transaction` L38；`full` L59；`reindex` L103；`commit` L132；`rollback` L149 |
| `attention_sim/paths/delta/recurrent.py` | `geometry` L84；`demand` L126；`pipeline` L175；`estimate` L208；`predict` L278 |
| `attention_sim/paths/delta/chunk.py` | `kda` L67；`gdn` L124；`schedule` L202；`state_chain` L245；`predict` L272 |
| `attention_sim/paths/delta/speculative.py` | `commit_speculative` L84；`predict` L102 |
| `attention_sim/hardware/migration/resource.py` | `check_target` L53；`adapt` L72；`run` L137；`project` L207 |

### 参考资料与证据索引

归档源码文档：`README.md`、`docs/{architecture,operators,resource_dense,resource_dsa,resource_closure,resource_parameters,projection_release,dsa_services,v41_worker_module,reproduce}.md`。实测与审计：`reports/b200/resource/{closure,dense_exact_fast}.json`，`reports/b200/resource/audit/{current_parameters,runtime_parameters,projection_release,dsa_release,v41_resources}.json` 及 family-specific raw/score；`data/raw/b200/resource/m7/` 为 V4/V4.1 状态研究。文中列出的数字来自这些归档而非本次新增 GPU 测量。

公开研究入口（沿用原升级方案，仅技术背景，未重新联网核验题录或专利）：

| 方向 | 原参考入口 |
|---|---|
| FlashAttention 1/2/3/4 | arXiv:2205.14135、2307.08691、2407.08608、2603.05451 |
| FlashInfer | arXiv:2501.01005；FlashInfer recursive attention tutorial |
| MLA / DSA | arXiv:2405.04434、2512.02556；DeepSeek FlashMLA repository |
| V4 / V4.1 | DeepSeek 官方模型 reference（原文链接） |
| Kimi Linear / FlashKDA / FLA | arXiv:2510.26692；MoonshotAI/FlashKDA、flash-linear-attention repositories |
| 通用性能预测研究线索 | TileSight、GPU-Tile-Sim、Sim-FA、MLA hardware-centric study（原文 arXiv:2607.22432、2607.11262、2605.00555、2506.02523） |
| 专利线索 | US20250342555A1（原文入口，非 FTO/新颖性结论） |

**结论**：Attention-Sim V3 已有真实 resource API、Dense DAG、DSA dynamic event path 和大量经验证的 worker/family 服务；其价值不在于声称所有 Attention 已统一，而在于已具备足够具体的资源化实现与证据来推进共同底座。下一步优先抽取共享资源语义、改进未达标的因果机制并开展目标盲验，在不破坏已有边界和精度的条件下逐步扩大统一求解范围。

