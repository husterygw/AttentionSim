# DeepSeek-V3 MLA 的本机验收与跨芯片预测

真实 worker 的编译路径与 GPU 计时见[服务路径验收](mla_worker_module.md)。本页的整层结果对应单独调用 attention 层的热图路径。

B200 主验收使用本机 **vLLM 0.32.0、PyTorch 2.13.0+cu130**。从 ops_simu 的 TP1 形状目录锁定 48 个新几何，每阶段 24 个，避开本轮诊断和独立原语校准几何。冻结新预测后采集 360 条完整模块计时。**15 组中 14 组同时达到 P50 < 15%、P90 < 30%。** 误差定义为逐配置预测相对实测的绝对误差。[形状来源与锁](../configs/suites/mla/local_module.json) · [冻结预测](../reports/b200/mla/local_module_frozen.json) · [本机原始计时](../data/raw/b200/mla/local_module_holdout.json) · [主验收与各组最大误差](../reports/b200/mla/release_score.json)

| 本机完整模块 | 原 360 条，旧预测 P50 / P90 | 原 360 条，校准后回放 | 新 360 条，独立验收 | 独立达标组数 |
|---|---:|---:|---:|---:|
| 首次 prefill（216 条） | 47.45% / 56.35% | 5.57% / 13.26% | 4.19% / 17.81% | 9/9 |
| 单 token generation（144 条） | 43.07% / 48.58% | 5.61% / 20.61% | 8.36% / 23.30% | 5/6 |

未达标的是 **decode、BF16 计算、FP8 KV、NVFP4 投影**，P50 为 10.64%，P90 为 30.24%。该组最大误差在 B=1、H=1、可见 KV=16，预测 87.93 µs，实测 64.51 µs，复测 64.72 µs。同一组输入的独立原语上，Q/KV 两次 RMSNorm 和 RoPE 合计实测 38.08 µs，模型给出 52.85 µs，高估 14.77 µs。整层时间线里输入投影和 Q 投影还分别高估 1.83、1.36 µs。独立原语、profiler 和无探针 CUDA Event 的测量边界不同，三者的差额在报告中单列。15 组均保留了最差形状的时间线。[各组最大误差复测](../reports/b200/mla/local_module_tail_score.json) · [原面板回归](../reports/b200/mla/local_module_regression_score.json)

计时从 BF16 隐藏状态、位置和准备好的页表开始，到单卡 `DeepseekV2MLAAttention.forward` 的输出投影结束。使用合成权重和输入、私有 KV 页及预热 CUDA Graph。每个样本连续执行 8 次 forward 求单次耗时，再取 7 个样本的中位数。这个边界覆盖完整 attention 层，模型加载、调度、图捕获及服务端请求开销在计时区间之外。

每组有 24 个形状，头数覆盖 1、2、4、8、16、32、64、128。prefill 分别测 BF16 计算/BF16 KV、BF16 计算/FP8 KV、FP8 计算/FP8 KV，前两种使用 FLASH_ATTN，第三种显式选择支持 FP8 query 的 TRTLLM_RAGGED。generation 的两种 KV 精度都走 FLASHINFER_MLA。每种组合都运行 BF16、FP8 block、NVFP4 三种投影。FP8 block 在创建 vLLM 配置时即传入权重块大小，由本机运行时启用 `+quant_fp8`。

## 如何定位这次低估

在原面板按 token 数、头数和可见 KV 长度均匀选取每阶段 4 个几何，覆盖 60 个配置。先用 CUDA Event 计整层，再做单次 graph replay 的 GPU trace，用另外一次带阶段标记的同输入 forward 对齐 kernel。原始记录保留 kernel 名、流、起点和持续时间；空隙、并发重叠、未识别 kernel，以及 profiler 图跨度与整层 event 的差值分别入账。下表列出诊断集上 GPU kernel 阶段耗时减旧模型预测的**算术平均差**，单位 µs。[逐形状分解](../reports/b200/mla/local_module_attribution_score.json) · [原始时间线及独立原语](../data/raw/b200/mla/local_module_trace.json.gz)

| 阶段 | Q RMSNorm | KV RMSNorm | RoPE | 整层实测减旧预测 |
|---|---:|---:|---:|---:|
| 首次 prefill | +47.69 | +23.19 | +98.49 | +170.99 |
| 单 token generation | +15.00 | +13.34 | +22.99 | +42.23 |

prefill 中三个阶段合计解释 169.37 µs。decode 中三项合计超过整层差额，其他阶段和计时边界抵消了一部分。用另外 48 个几何截取实际子模块的输入，在相同 stride、dtype 和权重上各测七次独立 CUDA Graph。两次 RMSNorm 共享启动和每元素成本，RoPE 使用另一对；原有四个数值由本机原语替换，**单次预测新增参数为零**。拟合未使用整层耗时。RMSNorm 为 15.198 µs + 每百万元素 8.158 µs，RoPE 为 22.437 µs + 每百万元素 11.984 µs。启动项包含整段原语在小输入下的固定成本。[原语采样](../data/raw/b200/mla/local_module_primitives.json) · [固定参数及单位](../data/profiles/b200/mla_module_local.json)

vLLM 0.24 的历史参考误差为 prefill 5.28% / 14.52%，generation 8.64% / 21.98%。两批采集器的运行路径、输入初始化和计时协议有差异。[0.24 参考评分](../reports/b200/mla/release_reference024_score.json) · [旧模型在本机 0.32 的基线](../reports/b200/mla/release_baseline032_score.json)

## 一次预测如何得到

从 BF16 隐藏状态和位置开始，先执行输入投影，分别归一化 query 与 KV 潜变量，展开 query 并施加 RoPE。generation 将 query 吸收到 512 维潜空间，更新分页缓存，在潜空间执行 QK、softmax 和 PV，再做 value 上投影。首次 prefill 将新 token 的 KV 投影到各个头并拼接位置分量，对展开后的 Q/K/V 做因果 attention。输出投影将结果送回 7168 维隐藏状态。模拟器按实际边界组合这些阶段的微秒数。[模块模型](../attention_sim/paths/mla/module.py)

| 组成 | 固定参数来自哪里 | 固定系数 |
|---|---|---:|
| RMSNorm、RoPE | 本机 48 个几何的独立原生阶段图，用启动时间和每元素时间解释耗时。两条 RMSNorm 共用参数 | 4 |
| 量化投影驻留 | 实际模块权重上的独立投影。用整层权重与激活相对 L2 容量的比例估算可保留的收益 | FP8 block、NVFP4 各 1 |
| FP8 block decode 的原生 DeepGEMM 时间下限 | 同一套独立投影，拟合启动、K 步进、搬运和 Tensor 计算。启动与步进加上搬运、计算两者的较大值 | 4 |
| 其它投影与 attention | 复用目标 SKU 的 GEMM-Sim 库模型及已有 MLA 阶段模型 | 沿用原有校准 |

模型运行时直接读取固定 profile。整层时间只用于验收。投影模型第一次冻结后，发现少头、短输入的 FP8 block 误差较大；第二次冻结前只增加独立投影计时。加入 DeepGEMM 下限后，又用独立的 40 条 generation 计时验证，最后运行 vLLM 0.24 的 360 条联合对照。本机 0.32 基线复用当时的冻结预测，校准后的主验收使用新几何。各轮的失败记录也在工程中。[第一轮完整模块](../reports/b200/mla/native_acceptance_score.json) · [权重驻留结果](../reports/b200/mla/projection_score.json) · [DeepGEMM 下限结果](../reports/b200/mla/deepgemm_score.json)

参数库存和单次生效数分开统计。例如 B=32、H=128、可见 KV=8192，采用 BF16 KV 时，完整模块的 BF16、FP8 block、NVFP4 投影分别有 **48、47、33** 个校准数值改变后会影响本次预测，包含 GEMM-Sim。改用 FP8 KV 后分别是 **47、46、32**。审计逐项扰动固定数值并重新求解，同一项被多个阶段使用只计一次，排除硬件规格、调度轴和坐标。其它形状会得到不同的数目。[逐项清单](../reports/b200/mla/parameter_audit.json)

## 耗时准确度与改动方向

同一几何、计算精度和 KV 精度下，以 BF16 投影为基准，实测耗时比偏离 1 至少 10% 才计入方向评分，目标为至少 85%。独立验收中，prefill 切换至 FP8 block 判对 **18/23（78.3%）**，切换至 NVFP4 判对 49/50。generation 切换至 FP8 block 判对 24/24，切换至 NVFP4 判对 19/20。prefill 的 FP8 block 投影选型仍低于方向目标。[本机配对评分](../reports/b200/mla/release_score.json)

另外三项用 vLLM 0.32 的原生算子独立检验，边界与整层采集器不同。

- **128 头 decode。** 紧凑方案用 BF16 partial 输出和 FP32 统计量的字节数估算写出、归约，每种操作各两个系数，BF16 和 FP8 KV 共用。对另一批 20 个新几何，148 SM 下 BF16 为 9.82% / 27.77%，FP8 为 10.82% / 24.93%。32 与 148 SM 的有效方向配对两种精度均判对 13/14。历史难例 B=32、H=128、KV=8192，紧凑模型估计 93.21 / 59.25 µs，本机私有页测得 73.59 / 46.70 µs。保持逻辑数据相同，仅共享完整历史页，实测降到 56.05 / 44.91 µs。单独的 publish、reduce 原语在保留点上仍有较大尾误差，因此紧凑方案保留显式入口。[原语消融](../reports/b200/mla/compact_score.json) · [新几何与 kernel 时间](../data/raw/b200/mla/compact_confirmation.json)
- **分段 prefill。** 20 个语义几何逐一比较 512 和 2048 token 的 workspace，实际分段数与预测匹配。BF16 和 FP8 KV 的 forward_mha 分组最大 P90 为 11.52%；扩大 workspace 的 forward 方向两种精度均判对 20/20。workspace 是运行时容量，这些数值只代表本实验的两种设置。[前向与分段阶段](../data/raw/b200/mla/confirm_chunk.json)
- **Kimi K3。** 从热权重的单独投影以及同一输入上的双流并发图校准一个争用系数。另一组 20 个并行、20 个融合配置中，共享服务模型的整层误差分别为 3.54% / 18.57%、3.10% / 8.22%。较早的 16 个并行形状中，原方案的整层 P50 为 18.85%，独立输出投影 P90 为 57.29%。当前证据支持整层关键路径修正，对单个输出投影的归因仍需谨慎。[双流原语](../data/raw/b200/mla/gated_hot_projections.json) · [新几何评分](../reports/b200/mla/gated_fork_score.json)

两条逐头 BMM 曲线从合计 104 个采样值缩到 54 个，104 个保留原语上 Q 吸收、V 上投影的 P90 分别为 8.21%、9.95%。上述 128 头例子的紧凑 core 有 14 / 13 个单次生效参数，原 core 为 12 / 11 个，分别对应 BF16 / FP8 KV。曲线库存减少与单点生效参数减少是两个独立指标。[压缩对比](../reports/b200/mla/compact_score.json)

原 FP8 数值异常可复现。B=128、H=32、KV=8，原始种子 9541 的第 127 个请求、第 31 个头、第 487 通道，原生输出为 0.03223，已编码输入的 FP64 参考为 0.09087，绝对差 0.05865 超过原容差 0.05136。Q 和新写入的 KV 通过逐字节校验，FP64 参考单纯舍入为 BF16 后为 0.09082；另外三个种子的抽检均通过。记录将异常定位到已编码输入之后，具体 kernel 内部来源尚未确定。[逐元素证据](../data/raw/b200/mla/fp8_rounding_witness.json)

## 跨芯片证据

按模型、架构、TP、batch、头数、ISL、step 和三种精度逐行匹配 ops_simu 的两套 vLLM 0.24 归档。首次 prefill 匹配 8,784 对，generation 匹配 8,832 对，无排除。generation 的 step 是可见长度，传给模拟器的 past_tokens 等于 step−1；context 的 ISL 是本轮 query 数，step 是历史长度。648 条单 query context 记录在两端都标为 FLASHINFER_MLA，对应单 query 的 absorbed decode 分派。归档源字段 latency 使用毫秒，入表时转换为微秒。[匹配明细与源指纹](../reports/migration/b200_to_b300/mla/module_archive_score.json) · [最终协议跨芯片评分](../reports/migration/b200_to_b300/mla/transfer_score.json) · [17,616 对最终预测与实测](../reports/migration/b200_to_b300/mla/module_transfer_rows.csv.gz)

| 同一批归档 | B200 模型对 B200 | B300 模型对 B300 | 直接用 B200 实测预测 B300 |
|---|---:|---:|---:|
| 首次 prefill | 9.07% / 22.21% | 39.25% / 52.49% | 39.12% / 51.41% |
| generation | 8.47% / 23.71% | 40.80% / 52.08% | 40.67% / 55.67% |

B300 使用目标 SKU 的 GEMM profile，并按目标资源速率迁移 attention 服务。B300 归档没有参与校准。该模型显著低估归档耗时；当前数据无法证明它能准确预测跨卡加速比。

在 30 个精度配对锚点（每阶段各 2 个几何），本机严格复用归档入口与图计时，和 B200 归档的误差分别为 1.28% / 2.97%（context）及 3.36% / 5.43%（generation）。在本机保持 CUDA Graph、shape 和权重初始化种子，切换 RMSNorm provider，30 个锚点的 kernel 集合都发生变化；整层耗时的中位增幅分别为 25.74%、35.55%。将本机同形状测得的额外耗时作为情景加入 B300 点估计，这 30 个锚点上的 P50/P90 分别从 41.93% / 49.43%、41.33% / 45.21% 变为 23.57% / 27.26%、15.64% / 25.12%。B200 归档明确记载 provider，B300 归档缺少该字段。这项实验说明软件路径可以解释部分量级差异，确认 B300 实际走哪条路径仍需要该批采集的 kernel trace。[本机 provider 对照及 B300 锚点](../reports/migration/b200_to_b300/mla/transfer_score.json)

DV100P、DV105 返回相同执行路径的情景区间。启动、SM 数、计算和显存带宽分别考虑，工作集超过目标 L2 时计入额外访存；每个投影和 core 的低端估计还受必要 FLOP 数、片外字节数和目标峰值约束。BF16 decode 示例 B=4、H=64、可见 KV=8192，本机 0.32 软件路径的 B200 点估计 135.28 µs，B300 点估计 135.06 µs，DV100P 区间 139.24–464.90 µs，DV105 区间 193.60–1277.49 µs。对 RMSNorm 与 RoPE，跨卡时保留固定启动项，每元素项按目标标量吞吐和带宽中较慢的相对速率迁移。这里假设目标使用相同软件路径，B300 没有相同版本的实测验证。区间宽度反映了 kernel、缓存命中率和有效带宽未知。FP8/NVFP4 计算峰值按 BF16 的 2 倍/4 倍作规划假设。两款 DV 芯片均无实测验证。[目标规格](../data/profiles/b200/dsa_portable.json) · [各阶段区间及下界](../reports/migration/b200_to_b300/mla/transfer_score.json)

## 使用与复算

安装与本工程配套的 gemm-sim 后可直接调用。默认的 module 路径使用本机 0.32 的四项系数。显式指定 projection_protocol 为 native 可复算旧 0.24 模型。要复现旧库投影或只启用驻留修正，可设置 projection_protocol 为 library 或 resident。

```python
from attention_sim.runtime import predict
from attention_sim.paths.mla.decode import shape_spec

case = dict(shape_spec(4, 64, 8192), boundary="module", projection_dtype="fp8_block")
b200 = predict(case)
b300 = predict(dict(case, target_spec="b300"))
dv105 = predict(dict(case, target_spec="dv105"))

compact_core = predict(dict(shape_spec(32, 128, 8192), service_model="compact"))
k3 = predict(dict(shape_spec(5, 24, 47), boundary="gated_module", fork_model="shared"))
```

源码工程中运行下列命令，目标目录应为空。profiles 重建所有冻结校准文件并逐字节比较；scores 用工程内原始计时重放评分。重读原始 parquet 需要 PyArrow 和同级 ops_simu 工程。

```bash
python -m harness.reproduce profiles outputs/mla_profiles
python -m harness.reproduce scores outputs/mla_scores
python -m harness.validation.mla_archive --out outputs/mla_parquet
python -m pytest -q
```

如需在本机 B200 重测完整模块，在 vLLM 0.32.0 环境下从工程根目录执行以下命令。第一个目录存储 360 份逐配置计时，第二个目录保存汇总与评分。

```bash
CUDA_VISIBLE_DEVICES=0 python -m harness.collect.mla_module_local outputs/mla032_rows --lock reports/b200/mla/local_module_frozen.json
python -m harness.validation.mla_local_module score --work outputs/mla032_rows --out outputs/mla032_report
```
