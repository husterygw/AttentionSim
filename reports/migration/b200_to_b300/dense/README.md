# B200 → B300 普通 attention 的归档验证

以 B200 的冻结微基准参数和 B300 的目标规格预测，在 ops_simu 两卡同版本、同实现标签的 48,978 条记录上比较。B300 层耗时的绝对百分比误差 P50/P90 为 **10.08%/25.78%**，同口径 B200 源模型为 **8.63%/18.62%**。逐条两卡耗时比的预测误差 P50/P90 为 **8.85%/18.07%**。模型预测的加速比中位数为 1.000×，实测为 1.096×。结果属于历史归档上的离线迁移场景。[逐条预测与实测](paired.csv.gz) · [汇总和指纹](summary.json)

| 归档 kernel_source 对应路径 | KV | 配对记录 | B300 层耗时误差 P50/P90 | 实测 B200/B300 耗时比中位数 |
|---|---|---:|---:|---:|
| TRT-LLM prefill | BF16 | 10,428 | 8.66%/27.09% | 1.137× |
| TRT-LLM prefill | FP8 | 10,428 | 10.30%/41.68% | 1.173× |
| TRT-LLM decode | BF16 | 14,061 | 11.59%/25.98% | 1.030× |
| TRT-LLM decode | FP8 | 14,061 | 9.84%/20.33% | 1.041× |

FP8 prefill 的尾部集中在共享 KV 的路径。MHA、GQA、MQA 的 B300 误差 P90 分别为 28.73%、45.00%、45.50%。硬件规格迁移对 prefill 的实际加速解释不足。这批数据只记录后端来源，性能差异究竟来自 kernel 选择、流水线、服务率还是运行条件，仍需独立证据。

## 样本与计时

两卡归档为 vLLM 0.24.0，目标是 NVIDIA B300 SXM6 AC。B300 的 context 表有 49,776 行，generation 表有 60,738 行。限定普通 dense attention、BF16 输入、BF16 或 FP8 KV、D=128、beam=1 后，B300 有 48,978 条，B200 有 50,254 条。所有目标样本均能按阶段、B、Hq、Hkv、query、past、window、KV 精度和 kernel_source 在 B200 上唯一配对。两种精度合计对应 24,489 个几何（计入阶段与 window），每条精度记录等权。表格按 kernel_source 分组，context 表中 query=1、实际进入 decode 路径的记录归入 decode。[B300 数据清单](../../../../../ops_simu/data/attention/configs/b300_vllm_0_24_0.yaml)

根据保存的采集器源码，页大小为 64，历史 KV 和 metadata 在计时前准备，计时覆盖当前 KV 写入及 attention forward，输出 BF16。FP8 Q 在支持量化 Q 输入的路径上预先转换，因此实验使用模型的 combined_us 扣除单列的 quant_q。归档 latency 从 ms 转为 µs。collection_meta 标注 legacy；精确 cubin、驱动、频率和缓存状态未逐样本记录。本机冻结参数来自 vLLM 0.32.0。过去本地实测的 128 个独立 shape 中，与两卡归档都有交集的 126 个 shape、252 个精度配置已复核，实验源端预测与当前 CPU 入口在上述边界下逐条一致。[采集器源码快照](../../../../../ops_simu/reports/attention/model_audit_2026-09-24/source_evidence/collector_collect_attn.py) · [归档元数据](../../../../../ops_simu/data/attention/calibration/b300_sxm/vllm/0.24.0/collection_meta.yaml)

## 迁移假设与复现

按本地 GEMM 工程固定的两卡规格，两者均为 148 SM，L2 均为 132,644,864 字节，dense BF16/FP8 标称峰值相同；HBM 标称带宽从 7.70 增至 7.75 TB/s。将 B200 HBM 服务率曲线按 7.75/7.70 缩放，目标容量取本地 B300 系统清单的 288,400,343,040 字节，重新计算带宽下界与关键路径。启动、页读流水、DSM 归并、KV 写入、FP8 子流水等微基准时间沿用源卡冻结值。映射假设 B200 调度可以迁移，配对约束到相同的 kernel_source 类别。B300 实测耗时只用于评分。每个派生 profile 都有独立内容指纹。此入口用于离线评估，日常预测入口仍以当前发布的 B200 profile 为准。[冻结的迁移规格及来源摘要](../../../../configs/migration/b200_to_b300.json) · [评估代码](../../../../harness/transfer_validation.py)

在 attention-sim 工程根目录使用含 PyArrow 和 PyYAML 的 Python，把结果写入一个新目录。

```bash
python -m harness.transfer_validation /tmp/attention-b300-check --jobs 6
```
