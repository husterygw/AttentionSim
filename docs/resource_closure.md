# B200 验收范围与同架构推演

## 怎样看误差

[按调用分组的结果](projection_release.md)使用 B200 实测。对同一配置先取重复测量的中位数，再计算绝对百分比误差。总耗时的目标是 P50 < 15%、P90 < 30%。同一输入在不同边界可以出现多次，不能按行数加权得到全局准确率。

| 预测边界 | 样本数 | P50 | P90 | 证据 |
|---|---:|---:|---:|---|
| 连续 BF16 Decode | 24 | 7.97% | 12.44% | [固定核](../reports/b200/resource/audit/projection_release.json) |
| 吸收式 MLA Decode | 144 | 12.00% | 22.28% | [投影和整层](../reports/b200/resource/audit/projection_release.json) |
| 显式 ID 的 DSA Decode 整层 | 44 | 4.14% | 10.15% | [索引与页表](../reports/b200/resource/audit/dsa_release.json) |
| V4.1 单层独立验证 | 730 | 3.96% | 8.71% | [分角色结果](v41_worker_module.md) |
| Delta 整层 | 856 | 8.96% | 15.75% | [整层结果](../reports/b200/resource/audit/projection_release.json) |

## 哪些判断仍受限

- [干预和分项验证](../reports/b200/resource/closure.json)单独检查方向、数值状态和测量噪声。两次预测接近时，不能用绝对耗时误差推断能否正确选出更快的配置。
- 固定 Dense 在单次冷热 Decode 上的方向证据不足。DSA Prefill 索引的 gather 和 Top-K 分项误差也高于总时间误差。
- [DeepSeek 验证](../reports/b200/resource/m7/score.json)单独检查压缩状态和发布条件。V4.0 HCA 的 FULL 整层仍有限制。V4.1 单层可以估算耗时，跨批次优化要另看方向验证。
- 展开式 MLA 支持 FP8 历史存储。资源入口未开放吸收式 FP8 MLA。运行时的其他计时边界以各自的返回状态和适用范围为准。
- 原 32 组 DSA 物理索引矩阵只保留测量、摘要和已计算的记录。重新执行这些矩阵需要另提供原始矩阵。可用 `python -m harness.validation.closure --check --dsa-fixtures <目录>` 复核。

## 同架构推演

```python
from attention_sim.problem import from_shape
from attention_sim import Options, predict

spec = from_shape([5, 32, 8, 1, 6446])
for target in ("b200", "b300", "dv100p", "dv105"):
    result = predict(dict(spec, target_spec=target), options=Options(model="resource"))
    print(target, result["status"], result.get("latency_us"), result.get("policies_us"))
```

[迁移实现](../attention_sim/hardware/migration/resource.py)读取同一份目标规格，按目标 SM 数重算活跃度、波次或 split。单 CTA 计算耗时按源和目标每 SM 的吞吐比缩放，整卡工作按总吞吐比缩放，标量吞吐用于在线统计等阶段。L2 采用目标活跃 CTA 数对应的 B200 曲线。启动时间沿用源值。没有目标芯片的首包延迟实测。

两种显存假设分别将整条带宽曲线按标称带宽比缩放，或保留源曲线并以目标持续带宽封顶。以 B=4、KV=4097 的分页 BF16 GQA 为例，单位为 µs。

| 模型假设 | B200 | B300 | DV100P | DV105 |
|---|---:|---:|---:|---:|
| 保持带宽利用率 | 19.44 | 19.41 | 80.78 | 225.25 |
| 只限制持续带宽上限 | 19.44 | 19.44 | 51.78 | 139.06 |

同架构推演路径返回 `scenario`。两种结果之间的差异反映模型对假设的敏感性，不构成统计置信区间。缺失的 ISA、SMEM、TMEM 和 cluster 规格列入 `assumed_limits`，仅对配方已知的约束进行检查。目标 kernel 调度和低精度相对吞吐仍待硬件验证。新增推演覆盖固定 Dense、分页 core、已发布的 MLA core、DSA core 和 indexer、V4/V4.1 core 与 V4.1 单层 Decode。其余未支持的写入与整层边界返回 `unsupported`。KDA/GDN 保留现有迁移入口及状态约定。



当前以 B200 校准和验收。不同软件栈或边界的归档只能用于诊断，不能据此宣称 B300、DV100P 或 DV105 已达到同样精度。
