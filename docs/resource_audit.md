# AttentionSim 资源建模与验收审计

本页保留补测前的冻结基线。当前入口的校准变化、B200 独立留出、冷热干预和同架构推演见 [M0–M8 补测](resource_closure.md)。

**B200 可以在已核对的执行边界内估计耗时。重构仍有缺口，尤其是瓶颈归因、跨芯片证据和统一调度。** 59 个主要分组里，58 个满足 P50 < 15%、P90 < 30%。固定 BF16 Prefill 的 P90 为 30.52%。同一批请求可以有 core、整层和不同角色的多条记录，不能把这些分组拼成全局样本分布。

[分路径验收、参数和迁移表](resource_audit_tables.md) · [评分及证据](../reports/b200/resource/audit/score.json) · [参数明细](../reports/b200/resource/audit/parameters.json) · [独立补测和消融](../reports/b200/resource/audit/ablation.json) · [迁移证据](../reports/migration/resource_audit/transfer.json)

## 如何读结论

- 23 组最终实验由各自的评分器读取原始数据并重放，另核对 M7 汇总。旧候选、历史 eager、已替换的阶段实验和重复控制组不进入主要分组。历史 [68 个分组](../reports/design_acceptance.json) 独立核对，另有 17 项同批旧模型对照在 `legacy` 中。
- 实测基准是本机 B200。Worker 采用 vLLM 0.32.0 默认执行路径。固定 CUTLASS、准备好输入的原生核、独立干预和 worker 分别计量。每个样本按相应协议取实测值，误差为 `100 × |预测 / 实测 − 1|`。原报告给出绝对误差时保留 µs，缺测为 null。
- 阶段或复合微基准使用 P50 ≤ 10%、P90 ≤ 20%。方向只对原采样协议能区分的变化计算，要求 ≥ 85%。没有显著对照时保留未知。分组方向可能只来自其所在实验，例如 MLA 的 workspace、FP8 的 cache 或 DSA 的单独干预。重复标注的对照不能相加。
- 表中“范围内通过”指列出的门槛及原评分器已有的检查通过。“分项受限”说明同一实验至少有一类可区分干预未通过。“诊断”包括未发布候选。额外 106 个子组和辅助计时见 `diagnostics`。这些状态不代表所有子阶段、调度和状态均获独立验证。
- 运行时仍需使用 [资源入口](../attention_sim/api.py) 的 `Options(model="resource")`。代码不会因为本报告通过就切换默认入口或启用候选。

## 从输入到时间的可解释范围

```mermaid
flowchart LR
    A[请求长度、头数、精度、物理页与状态] --> B{匹配执行配方与计时边界}
    B --> C[逻辑工作量与发射 tile、尾块、波次]
    B --> D[唯一物理行、缓存命中、读写字节]
    C --> E[计算与复合阶段服务]
    D --> F[L2 与显存服务、首包就绪]
    H[硬件规格与独立探针] --> E
    H --> F
    E --> G[按依赖、资源容量与并行流推进]
    F --> G
    G --> I[边界耗时、分项、状态提交]
    I --> J[独立实测及干预验证]
```

计算量由实际发射形状决定。以 Dense 为例，每次乘加计两次浮点操作，QK 与 PV 的逻辑工作量为 `2 × 有效注意力对数 × Q头数 × (Dqk + Dv)`。因果遮罩会减少有效对数，边缘 tile 仍可能发射整块。访存按物理对象与请求复用计量。冷读可同时占用 L2 和显存，层级字节分别除以对应有效速率。只有依赖满足且资源可用，操作才能开始。串行段沿依赖累积，独立段可并行，完成时间由最后一个必要操作决定。不同家族采用的近似如下。

| 路径与实现 | 低层依据和计费边界 | 仍需验证 |
|---|---|---|
| [固定 BF16](resource_dense.md) | Prefill TMA 三槽、Decode cp.async 八槽。CTA 组按最长流水推进，流量汇总全组。QK、PV、TMEM、online 到 P 和首包就绪由[探针](../harness/resource_profile.py)约束。online 已含指数和归约 | 固定配方的 MHA/GQA/MQA 各相位各 8 例。Decode MQA P90 31.01%。Decode 干预仅 3/5。组间释放和长序列缓存失效值得优先检查 |
| [分页 GQA](worker_attention.md) | HND16、32/8 头、d128。使用实际 grid 和 split，融合归并不重复加时。BF16 pipe/stats 的增量作为计算代理。FP8 按存储字节、实际计算类型及融合 Q 准备划界 | 只验证 B=1/4/8/16。BF16、FP8 单独写入 P90 36.75% 和 28.54%，后者 P50 26.12%。两者均未通过写入目标 |
| [MLA 吸收式](mla.md) 与 [FP8](mla_fp8.md) | 分页 latent、位置维度和 launch 决定主核、分段和 partial O/LSE 读写。独立归并才额外计时。Q 准备只在 q_core 边界加入 | FP8 core 耗时 3.32% / 6.12%，精度切换 24/24，缓存方向 9/14。重放同写入、调换顺序与禁用 PDL 的[诊断](../reports/b200/resource/worker_mla_fp8/cache_trace/report.json)仍不支持重标定。P32 候选未发布 |
| [MLA 展开式](mla_chunk.md) | BF16 首次输入和历史续算分别生成 current 与 history 计划。工作区决定切分，按投影网格、拼接、gather、注意力和 merge 计费。forward 的阶段不得再叠加一次 core | 带历史 KV 更新 P90 52.26%。FP8 展开、完整投影和 gated module 仍有[旧路径](mla_chunk_precision.md)，不能用 BF16 验收替代 |
| [DSA Decode](dsa_indexer.md) 与 [Prefill 索引](dsa_prefill_indexer.md) | scan 处理候选和 logits，按 cooperative、filtered、sampled 等实际 Top-K 核分派。Prefill 单列 gather 与工作区，4 个跳过索引的请求不计入 28 个执行样本 | Prefill 整体 13.16% / 29.08%，但 gather 和 Top-K 的 P90 分别为 46.68%、52.70% |
| [DSA sparse core](resource_dsa.md) | 输入已选 ID，映射后由两个 CTA 组成 cluster。K 就绪、QK、softmax、V 和 PV 按事件推进。每行只对实际读取的 latent 计流量，不再计 indexer | 当前档案对应 stage_candidate，32 例为 10.64% / 20.04%，方向 31/33。兼容对照 7.20% / 17.27%，方向仅 4/33。组间重排 0/2。完整 [Decode](dsa_module.md) 和 [Prefill](dsa_prefill_module.md) module 仍走旧实现 |
| [V4.0](v4_decode.md) | SWA、CSA 和 HCA 根据窗口和压缩条目形成联合可见集合。CSA 有映射和选择，压缩器按边界更新。整层的并行输入、投影、发布与 join 单列 | 默认 FULL 图 HCA 在历史长度 127、255、65663 上未发布新槽内容，整层仍禁用。准备态 core 通过不能放开此路径 |
| [V4.1](m7.md) | C1/C2、Full、Reindex、Reuse 区分主缓存和索引状态。复用不重复收费，压缩写入须在 epoch 可见后读取。六层 replay 分整段、拆分和命中 | 18 个共享组及 5 种 scratch 初态验证通过。整层 batch 3/15，发布奇偶 0/1。受控有限权重无法验证真实选区分布 |
| [KDA/GDN 递归](m8_recurrent.md) 与[分块](m8_prefill.md) | FP32 状态按请求和头并行，沿 token 串行。分块考虑准备、UT、传播、checkpoint、尾块和实际后端。历史通过状态延续，无需读回全部历史 KV | 去掉计算项在部分 B200 样本上不改预测，只说明该组受其他服务限制。跨芯片仍需保留计算约束 |
| [整层](m8_module.md) 与[推测解码](m8_speculative.md) | TP1 投影复用 GemmSim，权重带宽下界取 max。卷积、gate、状态访问和输出按流依赖组合。草稿逐位置写 checkpoint，接受数只影响提交 | 856 例预排队 GPU 跨度 8.38% / 13.28%，普通 GPU 活动 7.00% / 10.54%，含提交空档 72.57% / 89.21%。小投影 fb、ba 的 P90 可达 60.94%、54.43%。240 例推测解码整层 6.50% / 9.24% |

## 参数是否可以继续减少

[审计代码](../harness/validation/audit_parameters.py)记录 72 个代表调用，按档案和字段路径去重。V4 系列另保留 962 次调用的全量敏感度。芯片规格、调度选择、坐标、计数器、零值和旁路旧预测不属于这组非零校准项。

| 字段 | 解释 |
|---|---|
| inventory | 选定字段域中的全部非零格点。共享 B200 资源档案有 217 项，涵盖多个配方，每个面板引用同一个档案 |
| read | 执行时访问的数值，包括构造插值表时遍历的格点和搜索候选。它只是代码读取量 |
| service | 在私有副本逐项增加 0.01%，改变返回的任一阶段、服务下界或最终耗时的项数。未暴露的内部时间不可观测 |
| critical | 同样扰动下改变最终耗时的项数。局部不敏感不代表其他 shape 或目标芯片可删除该项 |
| by_source、by_category | 拆分公共服务、复合探针、当前路径、复用的子模型、投影参考网格和外部 GemmSim。算子内部可能混合实测速率和经验修正 |
| selected_plan_counts | RM21 和推测解码另保留生产代码按选中 GEMM 计划统计的字段范围。这个口径不遍历淘汰计划，也不要求每项扰动可改变耗时 |

例子见[逐项表](resource_audit_tables.md)。固定 Prefill 样本读取 116 项、22 项影响返回时间、14 项影响最终耗时。V4.0 CSA 整层样本的 60 项中有 28 项来自 GemmSim。V4.1 的三个串行上下文偏移在 192 条预测上合并为一项只改变总时长约 5.7×10⁻¹⁴ µs，直接删除会偏移最多 9.82 µs。合并会损失阶段归因，当前仍保留。MLA FP8 用 BF16 merge 参数替换后原样本 P90 从 6.12% 降至 5.91%，仅作探索。

### 新采分页 FP8 对照

[先冻结四组预测](../data/raw/b200/resource/audit/frozen.json)，再用本机 B200、vLLM 0.32.0 V2 Model Runner、单层 dummy 权重的真实 worker [采集](../data/raw/b200/resource/audit/native.json.gz)。FlashInfer 选择 TRTLLM-gen。每个 batch 取 KV=57、169、553、2089、4137、8105，Q=1。24 个形状与原确认集无交集，但围绕相同目录锚点。预热后重复三次，检查最终 decode 步单次 Graph、kernel、grid、block、页表和流量。计时只含 core。

| 私有副本上的方案 | 减少的 FP8 专属系数 | P50 | P90 | 绝对误差中位数 |
|---|---:|---:|---:|---:|
| 原档案 | 0 | 8.03% | 19.81% | 0.80 µs |
| 共享 BF16 三种启动项 | 3 | 9.19% | 13.80% | 0.78 µs |
| 将访存时间倍率从 0.7963 设为 1 | 1 | 3.52% | 16.15% | 0.38 µs |
| 两者同时实施 | 4 | 10.50% | 14.96% | 0.89 µs |

四组新 shape 方向均为 31/31，复用原独立缓存控制组均为 19/19。页边界仍未超出噪声。**建议先验证去掉访存倍率**，它在两批样本都同时改善中位和尾部误差。共享启动项更适合优先减少专属参数和降低 P90。仍需验证更长序列及其他分派，未修改生产档案。

## 同架构预测

[规格来源](../configs/migration/dsa_sm100_targets.json) · [条件对照](../reports/migration/resource_audit/transfer.json) · [DSA 全量迁移](../reports/migration/b200_to_b300/dsa/resource_core_scenarios.json)

固定配方的前提是目标支持相同指令、精度、共享内存、TMEM 和 cluster。计算服务时间按源与目标的每 SM 有效峰值之比缩放，并按目标 SM 数重算波次。显存服务以实测有效速率乘目标与源标称带宽之比。未独立测到的 SFU、启动、同步和调度开销仍是代理。以下路径没有独立目标精度验收。

| 范围 | 目标变化与不确定性 |
|---|---|
| DSA prepared core | [离线迁移](../harness/validation/dsa_resource_transfer.py)按每 SM BF16、总标量吞吐、L2 容量、目标 CTA 数和双 CTA 并发更新。L2 速率借用源曲线。分别保持效率或限制持续带宽。32 例目标/B200 耗时比中位数为 B300 1.00、DV100P 2.38、DV105 3.78。两种策略在此组一致，未覆盖全部带宽不确定性 |
| RM19 | 状态容量按目标 L2，活跃 SM 比例映射到 B200 曲线，L2 吞吐按 SM 比例，递归按每 SM 标量吞吐。warp issue 与缺失固定项仍借用 B200 |
| RM20 与推测解码 | 按阶段区分标量、Tensor 和显存需求。用总标量吞吐比例代理 L2，和 RM19 不同。RM20 API 返回 estimated 同时设置 conditional_transfer，表中统一标为条件估计 |
| RM21 整层 | 核心沿用相应规则。投影加载 B300 库档案或按 DV 的 SM、L2、Tensor、显存规格迁移。外部 GemmSim 和 attention 对共享资源的联合竞争尚未求解 |
| 其他资源路径 | 固定 Dense、分页、MLA、DSA 索引、V4.0/V4.1 缺少对应的资源迁移合同。旧路径的迁移和下界单列，不能用 B200 直接返回值替代 |

KDA/GDN 的 `attention_dram_rate_90pct_us` 表示只把 attention 有效显存服务速率下调 10% 的敏感性，外部 GEMM 档案不变。这是单因素压力测试，不能解读为置信区间。DV 的标量吞吐为规划假设，LPDDR 的访问时延、并发和缓存结构仍需独立验证。

在同级 ops_simu 找到 7 份 B300 parquet，均为 vLLM 0.24.0。通过内容摘要核对历史 Dense、GDN、MLA module 对照，和当前 worker 版本、计时边界或配方不匹配。历史 Dense 48,978 对 shape 的目标 APE 为 10.08% / 25.78%，只能参考。DSA 归档为整层，无法给 prepared core 评分。本轮没有同口径的 B300 实测。DV100P、DV105 没有实机数据。

## 对照重构方案

“已验证”仅限所列设备、配方与测试边界。“部分”指仍有缺项或反例。“缺失”指资源路径没有相应实现。“无证据”指已有假设但没有独立验收。

| 阶段 | 状态 | 实现、证据和缺口 |
|---|---|---|
| M0 | 已验证 | 历史兼容回放曾核对 20 个 Prefill 和 14 个 Decode。旧适配器已移除，目前直接核对[资源预测和实测](resource_closure.md) |
| M1 | 部分 | [IR](../attention_sim/ir/resource.py)、[固定核求解](../attention_sim/paths/dense/fixed.py)和稀疏物理行已有实现。通用 StateRef 只有 tensor 和 allocation，AccessDemand 只接受准备好的读，未统一表示版本写入与提交 |
| M2 | 部分 | [求解器](../attention_sim/solvers/resource.py)支持依赖、容量、动态速率与无进展等待图。DSA 使用[单独事件循环](../attention_sim/solvers/events.py)，通用跨核 cache 一致性尚缺 |
| M3 | 部分 | 重新构建 schema 2 与原档案一致。102 条冻结预测及流量核对通过。[Dense](resource_dense.md) 的 Prefill、部分探针和 Decode 方向未达标 |
| M4 | 部分 | [稀疏 core](resource_dsa.md) 通过总耗时和总体方向，组间重排有两个反例。迁移在离线脚本内实现 |
| M5 | 部分 | [exact_fast](../reports/b200/resource/dense_exact_fast.json) 重验 96 个冷热配置的完整 trace 与工作量。CPU 成本沿用原报告。approx_fast、跨配方排名和目标芯片验收缺失 |
| M6 | 部分 | 分页 GQA、MLA 和索引器已有 worker 实证。FP8 MLA 缓存方向、独立写入、FP8 展开和部分旧 module 仍是缺口 |
| M7 | 部分 | [10 组实验](m7.md)覆盖主核、索引、压缩、整层与 replay。HCA 发布缺口、C2 干预和真实权重分布仍需验证 |
| M8 | 已验证指定 GPU 边界 | [递归](m8_recurrent.md)、[续算](m8_prefill.md)、[整层](m8_module.md)及[投机](m8_speculative.md)通过主耗时目标。数值检查覆盖 padding、checkpoint、接受和回滚。host 空档、部分辅助投影和超长历史不在支持结论内 |
| M9 | 缺失 | A800/H200 目录仅预留。SM80、SM90、SM120 需各自的 ISA、存储和调度配方。尚无与上层 Memory、Comm 联合仲裁的 ExecutionPlan 或对应设备独立验收 |

### 微基准覆盖

| 编号 | 状态 | 可追溯证据或未辨识项 |
|---|---|---|
| RM01 | 部分 | [设备与驻留](../data/raw/b200/resource/inventory.json)覆盖 B200 固定配方，未推广到全部 CTA/cluster 资源组合 |
| RM02 | 部分 | [QK/PV 阶段](../reports/b200/resource/probes.json)可测，独立 MMA atom、依赖链与并发深度尚未全部拆分 |
| RM03 | 无独立证据 | online、索引和递归中有标量工作，缺通用 SFU、INT、shuffle 吞吐及依赖合同 |
| RM04 | 部分 | [online_to_p 与 final_stats](../harness/resource_profile.py)为复合阶段，未单独扫描 new-max 比例 |
| RM05 | 部分 | [Dense](../attention_sim/paths/dense/fixed.py)有 TMEM 读与缓冲依赖，bank、分配列和通用 RF 容量未独立辨识 |
| RM06 | 部分 | [搬运和就绪](../reports/b200/resource/transport_probes.json)按并发度扫描 TMA、cp.async。kv_wait 的 4 个留出点为 10.04% / 23.61% |
| RM07 | 部分 | 同一报告的首包就绪通过，12 个持续搬运样本 P90 25.00%。需要补 64 CTA 邻域和读写混合 |
| RM08 | 部分 | [固定物理 ID、共享与重排](../harness/validation/dsa_resource.py)可重放。组间重排方向失败 |
| RM09 | 无独立证据 | pipe、stats、common 是复合下界，尚无不同 warp 角色的三资源联合速率可行域 |
| RM10 | 部分 | [驻留计数器](../data/raw/b200/resource/counters_ready.json)及[双 CTA 阶段探针](../microbench/dsa_stage_probe.py)覆盖特定配方 |
| RM11 | 部分 | [分页及写入](worker_attention.md)可区分布局和前序生产，独立写入仍有系统误差 |
| RM12 | 部分 | [低精度 worker](../harness/validation/worker_paged_fp8.py)分离输入、存储、计算和输出。缺通用 FP4、解包和 scale 服务 |
| RM13 | 部分 | [主核与归并](../harness/validation/worker_mla.py)可分离，尚未普遍验证空 split 与全精度组合 |
| RM14 | 部分 | [展开与 workspace](../harness/validation/worker_mla_expanded.py)及吸收式路径已验证。V-up 等完整边界仍依赖旧实现 |
| RM15 | 部分 | [Decode scan](../harness/calibration/dsa_indexer_resource.py)与[Prefill scan](../harness/calibration/dsa_prefill_indexer_resource.py)分开，部分 dot/reduce 为复合服务 |
| RM16 | 部分 | [Top-K 分派](../reports/b200/resource/dsa_indexer/score.json)已核对。Prefill 的 Top-K 尾误差和 ties 分布还需校验 |
| RM17 | 部分 | [V4 压缩](../microbench/v4_compressor_resource.py)区分更新与发布，HCA FULL 图未通过状态检查 |
| RM18 | 部分 | [共享与 replay](../harness/validation/m7_state.py)覆盖 Full/Reindex/Reuse，C2 发布方向证据有限 |
| RM19 | 已验证指定路径 | [tile](../microbench/recurrent_resource.py)、[状态缓存](../microbench/recurrent_cache.py)、[warp](../microbench/recurrent_warp.py)与独立 worker 确认 |
| RM20 | 已验证指定路径 | [分块阶段](../microbench/chunk_stages.py)和[状态比对](../microbench/chunk_check.py)支持非整块尾部，长历史失败域单列 |
| RM21 | 部分 | [前序竞争](../microbench/delta_predecessor.py)和[投影](../attention_sim/paths/delta/projection.py)可追溯，单个小 GEMM 和 gate 仍需单独看 |
| RM22 | 部分 | 有多流、Graph 与[两卡实验](../harness/validation/cp_attention.py)，缺少统一的外部通信、端点和内存争用合同 |

### 首批工程任务

| 编号 | 状态 | 验证与后续 |
|---|---|---|
| A01 | 已验证基础 IR | [校验器测试](../tests/solver/test_resource.py)覆盖非法单位、资源、依赖和释放 |
| A02 | 已验证固定配方 | 同一测试核对 F0 兼容性。更广泛的自定义 Tile adapter 仍可扩展 |
| A03 | 部分 | CTA claim 释放、槽位与驻留可验证，通用 cluster placement 仍缺 |
| A04 | 部分 | 动态到达和释放通过带宽测试，混合读写与跨端点服务未验证 |
| A05 | 部分 | [物理 region 缓存](../tests/solver/test_dense_resources.py)及稀疏复用已实现，pending fill 合并、写回和共享前缀尚未统一 |
| A06 | 部分 | [Profile](../attention_sim/hardware/resource.py)校验摘要和设备。各家族还存在不同的 schema、单位与缺证据返回方式 |
| A07 | 部分 | RM01–10 的独立及混合探针覆盖见上表 |
| A08 | 部分 | 固定 Dense 发射、尾部和阶段已建模，Prefill 仍超过阈值 |
| A09 | 部分 | [稀疏测试](../tests/solver/test_dsa_resource.py)覆盖边界与局部性，反例保留 |
| A10 | 部分 | 本次[入口](../harness/validation/resource_audit.py)统一重放和分项报告。全路径的同样本新旧 work/traffic 与失败原因尚未齐全 |
| A11 | 部分 | exact_fast 限固定 Dense。近似求解及所有路径的目标合法性检测仍缺 |
| A12 | 部分 | 展开式 MLA 和整层已能复用 KernelPlan。并非所有家族都通过同一个 solver 和 primitive 注册表执行 |

## 后续验证

[补测与适用范围](resource_closure.md)记录了这些基线问题的处理结果和保留限制。[当前参数表](resource_parameters.md)按实际发布路径重新统计。

## 复现

在源码根目录运行，环境需有 NumPy、pytest 和匹配的 GemmSim。普通审计只读取既有观测，在内存中重建并核对部分校准结果，不重新拟合留出集。原预测、原始采样和生产 profile 保持不变。

```bash
export PYTHONPATH="$PWD:$PWD/../gemm-sim${PYTHONPATH:+:$PYTHONPATH}"
python -m harness.validation.resource_audit
python -m harness.validation.resource_audit --check
python -m pytest -q
```

首条命令生成六份 JSON 和两份分路径表。第二条核对当前结果与已有报告一致，验收未达到的分项保留在数据中。缺少同级 ops_simu 时新报告会标记外部源不可用，核对带外部摘要的结果需要原目录。运行时不会启动 CUDA 采集。

DSA 默认验证迁移报告的摘要、源参数、目标规格与四项可重建对照。本次另用原始 32 组物理索引文件运行了完整重放。持有相同 `.npz` 文件时可追加 `--dsa-fixtures <目录>`，逐例核对 ID、页表、Tensor 工作量及两套迁移规则。原索引临时目录不随报告分发，生成流程见[稀疏验证](resource_dsa.md)。

独立补测复采可用 `python -m harness.validation.worker_paged_fp8 native data/raw/b200/resource/audit/frozen.json <新工作目录> <新输出.json> --precision fp8`，需同一软件环境和 B200。耗时有自然波动，复采结果须另存。已保存的压缩采样由统一入口直接解压核对。
