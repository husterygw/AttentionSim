# 硬件配置与设备数据

设备配置按小写 SKU 建目录。硬件原语的执行代码按 CUDA 架构组织，微基准采样和模型参数按实际设备归档。

| SKU | 架构代码和探针目录 | 状态 |
|---|---|---|
| `b200` | `sm100` | 已发布，设备清单和冻结参数见项目数据目录 |
| `a800` | `sm80` | 预留 A 系列接入位置 |
| `h200` | `sm90` | 预留 H 系列接入位置 |

新增设备时，将配置放在 `configs/hardware/<sku>/`，原始证据放在 `data/raw/<sku>/`，独立验收报告放在 `reports/<sku>/<family>/`，验证通过的 JSON 放在 `data/profiles/<sku>/`。打包包含有冻结 JSON 的设备目录。`read_profile(..., device="<sku>")` 按指定设备加载，默认设备为 `b200`。

B200 的现有硬件来源见 [原始设备清单](../../data/raw/b200/inventory.json) 和 [冻结 profile](../../data/profiles/b200/profile.json)。同架构预测使用 [迁移情景配置](../migration/)。
