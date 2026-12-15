# DSA 整层与显式索引的耗时预测

[验收报告](../reports/b200/resource/audit/dsa_release.json) · [整层逐组参数](../reports/b200/resource/audit/runtime_parameters.json) · [验收脚本](../harness/validation/dsa_release.py)

## 一次调用会用多少参数

以 B200 本机 vLLM 0.32.0 运行的形状为准。逐项扰动已读取的校准值 0.01%，阶段或总时间发生变化就计一项，同一字段只计一次。整层包含 GemmSim 投影和辅助操作。几何、芯片规格、代码中的分派规则单列。表中按最小值、中位数和最大值排列，最后一列是该组所有调用的生效字段并集。

| 调用 | 样本数 | 每次生效 | 每次读取 | 组内并集 |
|---|---:|---:|---:|---:|
| Decode 整层，均匀抽取 | 44 | 11 / 13 / 15 | 23 / 24 / 24 | 21 |
| Decode 整层，实测选择 ID 和页表 | 44 | 13 / 16 / 18 | 27 / 30 / 30 | 24 |
| FULL 稀疏 Prefill 整层 | 56 | 15 / 15 / 16 | 26 / 27 / 27 | 19 |
| FULL 稠密 Prefill 整层 | 9 | 14 / 15 / 15 | 26 / 26 / 26 | 15 |
| FULL 掩码 Prefill 整层 | 2 | 13 / 13.5 / 14 | 28 / 28 / 28 | 16 |
| 显式 Decode core，FlashInfer | 65 | 6 / 7 / 7 | 8 / 10 / 10 | 7 |
| 显式 Decode core，FlashMLA | 93 | 4 / 6 / 7 | 6 / 9 / 10 | 9 |

实测 ID 和仅给形状的两次预测共用同一组整层实测。显式整层最多生效 18 项，超过 16 项软目标。独立 gather 是诊断输出，额外读取最多 3 项，不加到融合 kernel 的时间里。

### 固定参数文件

| 对应服务 | 当前非零校准值 | 组成 |
|---|---:|---|
| [Decode 扫描和选择](../data/profiles/b200/dsa_scan.json) | 13 | 扫描 4，协作选择 5，过滤选择 4 |
| [显式 Decode](../data/profiles/b200/dsa_decode_services.json) | 18 | 映射 1，诊断 gather 3，两个后端 6 和 8 |
| [Prefill 索引](../data/profiles/b200/dsa_index_stages.json) | 8 | gather 2，扫描 2，选择 3，eager 调度间隙 1 |
| [稀疏 Prefill](../data/profiles/b200/dsa_prefill_stages.json) 和 [掩码分支](../data/profiles/b200/dsa_masked.json) | 23 | 映射 2，稀疏 attention 3，掩码时间表 18 |

这五份文件共有 62 个非零校准值。过滤路径和 FULL 调度间隙各有一个固定零值。这里单独统计本地服务，单次调用表还包括共享硬件、投影和实际执行的子模型。

## 如何从输入算出时间

1. **Decode 索引。** 按原生内核计算扫描分片和 SM 数之比，根据页对齐后的 FP8 键与分数工作集选择 L2 或 HBM 服务。Top-K 区分协作和过滤路径，计算候选长度、分段启动和总分数工作量。采样路径沿用独立资源服务。[模型](../attention_sim/paths/dsa/indexer.py)
2. **显式 Decode。** 从真实 ID 和页表得到触及的物理页数、相邻槽比例和有效 KV 数。8/16 头按 FlashInfer 的 KV 分区与 128 槽 tile 估算，32 头补至 64 头，64/128 头按 FlashMLA 的单或双 CTA 波次计算。流量按 latent、V 前缀、页浪费与非连续访问计算，非驻留 KV 给出 HBM 时间下界。core 耗时为映射加融合 attention，整层再扣除映射和 Q 拼接的重叠。仅给形状时沿用均匀选择模型。[计算式](../attention_sim/paths/dsa/decode_services.py)
3. **Prefill 索引。** 根据 logits 工作区逐块计算 gather、每个 CTA 的 tile 数、扫描分片、查询行与参与选择的分数。FULL 图执行索引，eager 的稠密分支跳过索引。[分块模型](../attention_sim/paths/dsa/prefill_indexer.py)
4. **稀疏 Prefill。** 第 i 个查询行从 1 开始，实际发出 `ceil(min(i,2048)/128)` 个 tile。双 SM 集群数取 `floor(SM/2)`。每一波先计首块填充，再将各行后续块的总数除以集群数估计稳态工作。映射计启动及额外行的服务，attention 取计算时间与非驻留数据的 HBM 下界中较大者，再加启动。稠密分支复用 MLA，4096 掩码分支仅覆盖两种实测形状，保留独立测量表。[模型](../attention_sim/paths/dsa/prefill_core.py)

系数由分离的原语探针提取，使用中位数、斜率或非负加权最小二乘。留出组用于复核，未用整层总时间拟合。默认运行只读固定文件。归档评分可从原始探针离线重建旧表。

## B200 实测误差

| 计时边界 | 数量 | 当前 P50 / P90 |
|---|---:|---:|
| Decode 整层，均匀 | 44 | 2.84% / 11.54% |
| Decode 整层，实测 ID | 44 | 4.14% / 10.15% |
| FULL 稀疏 Prefill 整层 | 56 | 3.91% / 8.37% |
| FULL 稠密 Prefill 整层 | 9 | 2.08% / 2.38% |
| FULL 掩码 Prefill 整层 | 2 | 0.92% / 1.47% |
| 显式 Decode core，标准容量 | 73 | 2.91% / 10.22% |
| 显式 Decode core，大容量 | 35 | 3.77% / 17.52% |
| 显式 Decode core，新 shape | 50 | 3.52% / 10.39% |

总时间要求 P50 < 15%、P90 < 30%，单独校准阶段要求 P50 ≤ 10%、P90 ≤ 20%。独立验证先冻结预测，再在 B200 上测 25 个与标准容量和校准集互斥的形状，每个形状各测两种顺序。FlashInfer 的 20 组为 7.99% / 11.56%，FlashMLA 的 30 组为 2.80% / 9.39%。原几何上的 105 组映射复测为 8.55% / 15.91%。三组共 124 对访问干预均未超过显著性门槛，无法验证方向准确率是否达到 85%。

整层内部稀疏 Prefill core 在 56 个形状上为 4.43% / 10.34%。从原始记录中的物理相邻比例重放得到 4.43% / 10.34%，该重放按每请求最多 N 个不同 KV 行估计访存，未恢复完整 ID 矩阵。独立 `boundary="core"` 走原有资源求解器，在同批形状上总耗时为 12.75% / 22.36%，其中映射 21.76% / 28.08%、attention 13.95% / 26.41%，单阶段未通过。独立 Decode indexer 同样保留资源入口。报告中的 `passed` 仅代表本次切换的分支及参数库存目标。

## 同架构推演与复核

报告中 `scenarios` 只比较稀疏 core。Decode 取 B=96、每请求选 2048 个 ID、触及 256 页且相邻比例为零，Prefill 取 B=2、长度 3072。按目标 SM 数重算波次，按每 SM 的 Tensor、标量速率缩放服务，L2 吞吐缺少独立规格时用标量吞吐作代理，容量和 HBM 带宽单独控制。验证 B200 恒等、增加资源时耗时不增及降低带宽后 HBM 下界生效。B300、DV100P 和 DV105 仅做情景推演，未在目标芯片上验证精度。

```bash
python -m harness.validation.dsa_release --check
python -m harness.validation.dsa_release --standalone
python -m harness.validation.projection_release --check
python -m harness.validation.runtime_parameters --check
```

需要重新测量时，在本机 B200 的 vLLM 环境下使用新输出目录，分别执行以下命令。第一步在 CPU 冻结，后续步骤需 GPU。

```bash
mkdir -p outputs/dsa
python -m harness.validation.dsa_followup outputs/dsa/forecast.json
python -m harness.collect.dsa_sparse_core measure outputs/dsa/forecast.json outputs/dsa/measured.json
python -m microbench.dsa_mapping outputs/dsa/mapping.json
```
