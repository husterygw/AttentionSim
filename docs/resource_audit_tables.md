# B200 冻结基线分路径验收

本表用于回归核对。更新后的模型见 [当前校准参数](resource_parameters.md) 和 [独立补测](resource_closure.md)。

[审计说明与限制](resource_audit.md) · [逐项数据](../reports/b200/resource/audit/score.json) · [校准参数](../reports/b200/resource/audit/parameters.json)

耗时列为 APE 百分数。方向只计可区分对照，括号标注对照范围。同一组对照可能服务多个边界，行间不可加总。参数为对阶段或总耗时有影响的标量，V4 系列使用全量范围，其余为代表调用。精简列是候选。状态仅反映表内证据，未改变 API。

| 路径 | 边界或分组 | n | P50 | P90 | 方向 | 参数 | 精简 | 同架构 | 审计状态 |
|---|---|---:|---:|---:|---|---:|---|---|---|
| [固定 BF16](../reports/b200/resource/score_ready.json) | prefill | 24 | 13.32 | 30.52 | 13/13 | 22 | — | 无迁移 | 诊断 |
| [固定 BF16](../reports/b200/resource/score_ready.json) | decode | 24 | 7.57 | 12.95 | 3/5 | 16 | — | 无迁移 | 方向不足 |
| [DSA 稀疏](../reports/b200/resource/dsa/stages/score.json) | prepared_core | 32 | 10.64 | 20.04 | 31/33 (controlled) | 8–15 | — | 离线情景 | 分项受限 |
| [DSA Decode](../reports/b200/resource/dsa_indexer/score.json) | indexer | 32 | 3.56 | 9.76 | 7/7 (length) | 6–11 | — | 无迁移 | 范围内通过 |
| [DSA Prefill](../reports/b200/resource/dsa_prefill_indexer/score.json) | indexer | 28 | 13.16 | 29.08 | 8/8 (length) | 11 | — | 无迁移 | 范围内通过 |
| [分页 BF16](../reports/b200/resource/worker_paged/confirmation_score.json) | core | 24 | 8.75 | 17.48 | 14/14 | 9–21 | — | 无迁移 | 范围内通过 |
| [分页 FP8](../reports/b200/resource/worker_paged_fp8/score.json) | core | 24 | 8.22 | 21.38 | 43/43 | 10–22 | 共享启动项或去掉访存倍率 | 无迁移 | 范围内通过 |
| [MLA BF16](../reports/b200/resource/worker_mla/score.json) | core | 24 | 4.19 | 7.77 | 29/29 | 8 | — | 无迁移 | 范围内通过 |
| [MLA FP8](../reports/b200/resource/worker_mla_fp8/score.json) | core | 24 | 3.32 | 6.12 | 9/14 (cache_core) | 11 | 共享归并项 | 无迁移 | 诊断 |
| [MLA FP8](../reports/b200/resource/worker_mla_fp8/score.json) | q_core | 24 | 3.63 | 6.70 | 9/14 (cache_core) | 12 | 共享归并项 | 无迁移 | 诊断 |
| [MLA 展开](../reports/b200/resource/worker_mla_expanded/score.json) | prefill/core | 24 | 5.77 | 14.35 | 12/12 (workspace) | 14 | — | 无迁移 | 范围内通过 |
| [MLA 展开](../reports/b200/resource/worker_mla_expanded/score.json) | prefill/forward_mha | 24 | 5.13 | 9.03 | 11/12 (workspace) | 14 | — | 无迁移 | 范围内通过 |
| [MLA 展开](../reports/b200/resource/worker_mla_expanded/score.json) | chunk/core | 24 | 5.74 | 20.14 | 12/12 (workspace) | 22 | — | 无迁移 | 范围内通过 |
| [MLA 展开](../reports/b200/resource/worker_mla_expanded/score.json) | chunk/forward_mha | 24 | 4.37 | 17.88 | 11/12 (workspace) | 22 | — | 无迁移 | 范围内通过 |
| [v4_decode](../reports/b200/resource/v4_decode/score.json) | swa | 12 | 5.20 | 6.54 | 16/16 (panel) | 3–8 | — | 无迁移 | 范围内通过 |
| [v4_decode](../reports/b200/resource/v4_decode/score.json) | hca_direct | 12 | 5.29 | 7.18 | 16/16 (panel) | 4–5 | — | 无迁移 | 范围内通过 |
| [v4_decode](../reports/b200/resource/v4_decode/score.json) | hca_split | 12 | 2.31 | 5.12 | 16/16 (panel) | 7–11 | — | 无迁移 | 范围内通过 |
| [v4_csa](../reports/b200/resource/v4_csa/score.json) | below_topk | 16 | 2.88 | 8.42 | 8/8 (panel) | 4–6 | — | 无迁移 | 范围内通过 |
| [v4_csa](../reports/b200/resource/v4_csa/score.json) | full_topk | 16 | 0.85 | 3.08 | 8/8 (panel) | 5–6 | — | 无迁移 | 范围内通过 |
| [v4_csa_indexer](../reports/b200/resource/v4_csa_indexer/score.json) | cooperative | 16 | 9.20 | 13.91 | 17/17 (panel) | 3–11 | — | 无迁移 | 范围内通过 |
| [v4_csa_indexer](../reports/b200/resource/v4_csa_indexer/score.json) | persistent | 16 | 1.22 | 4.71 | 17/17 (panel) | 3–13 | — | 无迁移 | 范围内通过 |
| [v4_compressor](../reports/b200/resource/v4_compressor/score.json) | csa_main | 16 | 5.06 | 7.70 | 8/8 | 4–8 | — | 无迁移 | 范围内通过 |
| [v4_compressor](../reports/b200/resource/v4_compressor/score.json) | csa_index | 16 | 5.31 | 8.79 | 8/8 | 4–6 | — | 无迁移 | 范围内通过 |
| [v4_compressor](../reports/b200/resource/v4_compressor/score.json) | hca_main | 16 | 5.85 | 11.25 | 8/8 | 5–11 | — | 无迁移 | 范围内通过 |
| [v4_worker_module](../reports/b200/resource/v4_worker_module/score.json) | swa | 24 | 1.63 | 2.30 | 6/6 | 23–25 | — | 无迁移 | 范围内通过 |
| [v4_worker_module](../reports/b200/resource/v4_worker_module/score.json) | csa | 24 | 1.65 | 4.18 | 12/13 | 60–68 | — | 无迁移 | 范围内通过 |
| [v41_decode](../reports/b200/resource/v41_decode/score.json) | swa | 24 | 5.02 | 7.02 | 12/12 | 2–7 | — | 无迁移 | 范围内通过 |
| [v41_decode](../reports/b200/resource/v41_decode/score.json) | c1 | 24 | 1.69 | 3.73 | 11/11 | 3–9 | — | 无迁移 | 范围内通过 |
| [v41_decode](../reports/b200/resource/v41_decode/score.json) | c2 | 24 | 2.24 | 3.66 | 12/12 | 3–9 | — | 无迁移 | 范围内通过 |
| [v41_indexer](../reports/b200/resource/v41_indexer/score.json) | c2_full | 24 | 2.87 | 8.20 | 10/10 | 3–6 | — | 无迁移 | 范围内通过 |
| [v41_indexer](../reports/b200/resource/v41_indexer/score.json) | c1_full | 24 | 1.15 | 15.90 | 10/10 | 5–9 | — | 无迁移 | 范围内通过 |
| [v41_indexer](../reports/b200/resource/v41_indexer/score.json) | c1_reindex | 24 | 4.97 | 9.31 | 10/10 | 5–9 | — | 无迁移 | 范围内通过 |
| [v41_compressor](../reports/b200/resource/v41_compressor/score.json) | c1 | 24 | 1.63 | 16.37 | 24/24 | 11–12 | — | 无迁移 | 范围内通过 |
| [v41_compressor](../reports/b200/resource/v41_compressor/score.json) | c2_state | 24 | 1.73 | 8.93 | 31/31 | 8–9 | — | 无迁移 | 范围内通过 |
| [v41_compressor](../reports/b200/resource/v41_compressor/score.json) | c2_publish | 24 | 3.19 | 6.30 | 31/31 | 13–14 | — | 无迁移 | 范围内通过 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | swa | 24 | 2.10 | 4.96 | 25/26 | 20–22 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | c2_full_state | 24 | 1.50 | 3.65 | 29/33 | 40–44 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | c2_reuse | 24 | 3.52 | 5.54 | 79/82 | 22–23 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | c1_full | 24 | 1.33 | 3.16 | 29/31 | 46–50 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | c1_reindex | 24 | 1.56 | 3.13 | 54/55 | 33–36 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | c1_reuse | 24 | 2.80 | 5.25 | 31/33 | 22–23 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_module](../reports/b200/resource/v41_module/score.json) | c2_full_publish | 24 | 1.31 | 2.94 | 29/33 | 46–50 | 合并 3 项偏移 | 无迁移 | 分项受限 |
| [v41_replay](../reports/b200/resource/v41_replay/score.json) | overall | 74 | 7.32 | 12.71 | 58/60 (panel) | 18–25 | — | 无迁移 | 范围内通过 |
| [递归](../reports/b200/resource/recurrent/score.json) | kda_decode/core | 42 | 6.64 | 9.27 | 14/14 | 5 | — | 条件估计 | 范围内通过 |
| [推测解码](../reports/b200/resource/speculative/score.json) | kda_speculative/module | 120 | 8.42 | 9.59 | 139/143 | 32 | — | 条件估计 | 范围内通过 |
| [推测解码](../reports/b200/resource/speculative/score.json) | kda_speculative/core | 120 | 7.42 | 10.72 | 143/143 | 8 | — | 条件估计 | 范围内通过 |
| [递归](../reports/b200/resource/recurrent/score.json) | gdn_decode/core | 42 | 2.35 | 4.13 | 14/14 | 6 | — | 条件估计 | 范围内通过 |
| [推测解码](../reports/b200/resource/speculative/score.json) | gdn_speculative/module | 120 | 3.76 | 6.50 | 135/141 | 34 | — | 条件估计 | 范围内通过 |
| [推测解码](../reports/b200/resource/speculative/score.json) | gdn_speculative/core | 120 | 3.73 | 11.35 | 135/135 | 8 | — | 条件估计 | 范围内通过 |
| [分块](../reports/b200/resource/rm20/score.json) | kda_prefill/core | 84 | 2.88 | 8.06 | 45/45 | 8 | — | 条件估计 | 范围内通过 |
| [分块](../reports/b200/resource/rm20/score.json) | kda_chunk/core | 84 | 3.57 | 10.32 | 45/45 | 9 | — | 条件估计 | 范围内通过 |
| [分块](../reports/b200/resource/rm20/score.json) | gdn_prefill/core | 84 | 3.99 | 10.46 | 44/44 | 6 | — | 条件估计 | 范围内通过 |
| [分块](../reports/b200/resource/rm20/score.json) | gdn_chunk/core | 84 | 2.82 | 7.42 | 44/44 | 6 | — | 条件估计 | 范围内通过 |
| [整层](../reports/b200/resource/rm21/score.json) | kda_decode/module | 64 | 8.97 | 10.22 | 30/31 | 21 | — | 条件估计 | 范围内通过 |
| [整层](../reports/b200/resource/rm21/score.json) | kda_prefill/module | 182 | 7.39 | 12.63 | 162/163 | 29 | — | 条件估计 | 范围内通过 |
| [整层](../reports/b200/resource/rm21/score.json) | kda_chunk/module | 182 | 8.74 | 13.52 | 162/163 | 32 | — | 条件估计 | 范围内通过 |
| [整层](../reports/b200/resource/rm21/score.json) | gdn_decode/module | 64 | 6.73 | 8.89 | 28/28 | 31 | — | 条件估计 | 范围内通过 |
| [整层](../reports/b200/resource/rm21/score.json) | gdn_prefill/module | 182 | 9.36 | 14.80 | 158/160 | 33 | — | 条件估计 | 范围内通过 |
| [整层](../reports/b200/resource/rm21/score.json) | gdn_chunk/module | 182 | 8.80 | 13.55 | 159/161 | 44 | — | 条件估计 | 范围内通过 |

## 干预未通过或证据不足

| 路径与干预 | 正确 / 显著 |
|---|---:|
| dense/decode | 3/5 |
| dsa/order_grouped | 0/2 |
| dsa/order_within | 噪声内 |
| dsa/cache | 噪声内 |
| worker_paged_fp8/page_edge | 噪声内 |
| worker_mla/page_edge | 噪声内 |
| worker_mla_fp8/cache | 9/14 |
| worker_mla_fp8/core | 9/14 |
| worker_mla_fp8/q_core | 9/14 |
| v4_csa/locality | 噪声内 |
| v41_decode/locality | 噪声内 |
| v41_module/batch | 3/15 |
| v41_module/parity | 0/1 |

## 代表调用的参数敏感性

数值按不同字段去重。读取包含扫描插值表时访问的格点。阶段列含最终延迟，括号中的数字为其中来自外部 GemmSim 的敏感项。行号从 0 开始。

| 路径 | 分组 | 样本或形状 | 读取 | 阶段及总耗时 (GemmSim) | 最终延迟 |
|---|---|---|---:|---:|---:|
| 固定 BF16 | prefill | [1, 32, 1, 209, 0] | 116 | 22 (0) | 14 |
| 固定 BF16 | decode | [1, 32, 1, 1, 832] | 116 | 16 (0) | 8 |
| DSA 稀疏 | k-129 | k-129 | 30 | 8 (0) | 7 |
| DSA 稀疏 | layout-73-1456-private-shuffled | layout-73-1456-private-shuffled | 30 | 15 (0) | 14 |
| 分页 BF16 | global_split | worker-b1-k2069 | 267 | 9 (0) | 7 |
| 分页 BF16 | cluster | worker-b8-k37 | 267 | 9 (0) | 7 |
| 分页 BF16 | persistent | worker-b16-k2069 | 267 | 21 (0) | 8 |
| 分页 FP8 | global_split | fp8-b1-k2075 | 265 | 10 (0) | 8 |
| 分页 FP8 | cluster | fp8-b8-k43 | 265 | 10 (0) | 8 |
| 分页 FP8 | persistent | fp8-b16-k2075 | 265 | 22 (0) | 9 |
| MLA BF16 | core | mla-b8-k29 | 27 | 8 (0) | 8 |
| MLA 展开 | prefill/core | prefill-b4-q127-p0 | 45 | 14 (0) | 4 |
| MLA 展开 | prefill/forward_mha | prefill-b4-q127-p0 | 45 | 14 (0) | 12 |
| MLA 展开 | chunk/core | chunk-b4-q157-p2624 | 52 | 22 (0) | 10 |
| MLA 展开 | chunk/forward_mha | chunk-b4-q157-p2624 | 52 | 22 (0) | 20 |
| MLA FP8 | core | fp8-b8-k39 | 27 | 11 (0) | 11 |
| MLA FP8 | q_core | fp8-b8-k39 | 27 | 12 (0) | 12 |
| DSA Decode | cooperative | [16, 8189] | 32 | 11 (0) | 11 |
| DSA Decode | filtered | [128, 129] | 31 | 6 (0) | 6 |
| DSA Decode | sampled | [108, 65536] | 29 | 10 (0) | 10 |
| DSA Prefill | indexer | [8, 495] | 33 | 11 (0) | 11 |
| v4_decode | swa | 0 | 20 | 3 (0) | 3 |
| v4_decode | hca_direct | 12 | 20 | 4 (0) | 4 |
| v4_decode | hca_split | 24 | 24 | 9 (0) | 8 |
| v4_decode | hca | 44 | 20 | 5 (0) | 5 |
| v4_csa | below_topk | 0 | 21 | 4 (0) | 4 |
| v4_csa | full_topk | 16 | 21 | 5 (0) | 5 |
| v4_csa | csa | 32 | 21 | 5 (0) | 5 |
| v4_csa_indexer | cooperative | 0 | 30 | 3 (0) | 3 |
| v4_csa_indexer | persistent | 16 | 29 | 3 (0) | 3 |
| v4_compressor | csa_main | 0 | 13 | 4 (0) | 4 |
| v4_compressor | csa_index | 16 | 13 | 4 (0) | 4 |
| v4_compressor | hca_main | 32 | 16 | 5 (0) | 5 |
| v4_worker_module | swa | 0 | 40 | 23 (8) | 23 |
| v4_worker_module | csa | 1 | 150 | 60 (28) | 60 |
| v41_decode | swa_hot | 0 | 18 | 2 (0) | 2 |
| v41_decode | swa_cold | 25 | 22 | 6 (0) | 6 |
| v41_decode | c1_hot | 48 | 19 | 3 (0) | 3 |
| v41_decode | c1_cold | 73 | 23 | 8 (0) | 8 |
| v41_decode | c2_hot | 120 | 19 | 3 (0) | 3 |
| v41_decode | c2_cold | 145 | 23 | 8 (0) | 8 |
| v41_indexer | c2_full | 0 | 15 | 3 (0) | 3 |
| v41_indexer | c1_full | 40 | 17 | 5 (0) | 5 |
| v41_indexer | c1_reindex | 80 | 17 | 5 (0) | 5 |
| v41_compressor | c1 | 0 | 21 | 11 (0) | 8 |
| v41_compressor | c2_state | 24 | 21 | 8 (0) | 7 |
| v41_compressor | c2_publish | 48 | 21 | 13 (0) | 10 |
| v41_module | swa | 0 | 39 | 20 (0) | 20 |
| v41_module | c2_full_state | 0 | 65 | 40 (0) | 33 |
| v41_module | c2_reuse | 0 | 40 | 22 (0) | 22 |
| v41_module | c1_full | 0 | 68 | 46 (0) | 37 |
| v41_module | c1_reindex | 0 | 52 | 33 (0) | 32 |
| v41_module | c1_reuse | 0 | 40 | 22 (0) | 22 |
| v41_module | c2_full_publish | 1 | 66 | 46 (0) | 36 |
| v41_replay | split | 0 | 25 | 25 (0) | 25 |
| v41_replay | whole | 1 | 18 | 18 (0) | 18 |
| 递归 | kda_decode/core | [16, 96, 1] | 20 | 5 (0) | 3 |
| 递归 | gdn_decode/core | [16, 96, 1] | 21 | 6 (0) | 3 |
| 分块 | kda_prefill/core | [4, 0, 128] | 26 | 8 (0) | 6 |
| 分块 | kda_chunk/core | [4, 512, 128] | 29 | 9 (0) | 7 |
| 分块 | gdn_prefill/core | [4, 0, 128] | 24 | 6 (0) | 4 |
| 分块 | gdn_chunk/core | [4, 512, 128] | 24 | 6 (0) | 4 |
| 整层 | kda_decode/module | [16, 96, 1] | 99 | 21 (18) | 21 |
| 整层 | kda_prefill/module | [4, 0, 128] | 111 | 29 (13) | 29 |
| 整层 | kda_chunk/module | [4, 512, 128] | 114 | 32 (13) | 32 |
| 整层 | gdn_decode/module | [16, 96, 1] | 105 | 31 (23) | 31 |
| 整层 | gdn_prefill/module | [4, 0, 128] | 110 | 33 (17) | 33 |
| 整层 | gdn_chunk/module | [4, 512, 128] | 110 | 44 (28) | 44 |
| 推测解码 | kda_speculative/core | [16, 128, 4] | 22 | 8 (0) | 5 |
| 推测解码 | kda_speculative/module | [16, 128, 4] | 107 | 32 (18) | 30 |
| 推测解码 | gdn_speculative/core | [16, 128, 4] | 22 | 8 (0) | 5 |
| 推测解码 | gdn_speculative/module | [16, 128, 4] | 104 | 34 (23) | 33 |

## 同架构情景

列为 µs，括号为 B200 预测耗时除以目标预测耗时。没有独立的目标芯片验收。DSA 输入为 B、Q，其余为 B、历史长度、新增长度。

| 路径 | 输入 | B200 | B300 | DV100P | DV105 |
|---|---|---:|---:|---:|---:|
| recurrent/kda | [32, 96, 1] | 71.35 | 70.93 (1.006×) | 280.28 (0.255×) | 820.37 (0.087×) |
| rm20/kda | [1, 0, 1024] | 114.38 | 114.38 (1.000×) | 335.34 (0.341×) | 753.85 (0.152×) |
| speculative/kda | [16, 128, 4] | 251.50 | 250.57 (1.004×) | 955.05 (0.263×) | 2795.82 (0.090×) |
| recurrent/gdn | [32, 96, 1] | 25.53 | 25.40 (1.005×) | 92.81 (0.275×) | 266.73 (0.096×) |
| rm20/gdn | [1, 0, 1024] | 69.45 | 69.45 (1.000×) | 84.43 (0.823×) | 164.57 (0.422×) |
| speculative/gdn | [16, 128, 4] | 77.84 | 77.69 (1.002×) | 227.64 (0.342×) | 621.34 (0.125×) |
| rm21/kda_decode | [16, 96, 1] | 184.31 | 183.23 (1.006×) | 726.99 (0.254×) | 2143.08 (0.086×) |
| rm21/kda_prefill | [1, 0, 1024] | 736.59 | 736.07 (1.001×) | 2510.30 (0.293×) | 5342.57 (0.138×) |
| rm21/kda_chunk | [4, 512, 65] | 328.81 | 328.14 (1.002×) | 1072.69 (0.307×) | 2992.72 (0.110×) |
| rm21/gdn_decode | [16, 96, 1] | 56.49 | 56.28 (1.004×) | 160.07 (0.353×) | 420.48 (0.134×) |
| rm21/gdn_prefill | [1, 0, 1024] | 219.88 | 219.61 (1.001×) | 555.99 (0.395×) | 1238.60 (0.178×) |
| rm21/gdn_chunk | [4, 512, 65] | 164.43 | 164.10 (1.002×) | 438.39 (0.375×) | 1081.83 (0.152×) |
| dsa/0 | [1, 52] | 11.51 | 11.51 (1.000×) | 21.76 (0.529×) | 28.63 (0.402×) |
| dsa/-1 | [2, 3601] | 1960.27 | 1960.27 (1.000×) | 6274.59 (0.312×) | 11711.59 (0.167×) |
