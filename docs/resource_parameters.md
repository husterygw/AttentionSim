# 当前资源入口的校准参数

用 B200 的代表调用做单项扰动。将每个非零校准值单独提高 0.01%，观察阶段时间与最终耗时的变化。按来源和字段去重，曲线只统计有影响的采样值。硬件规格、请求形状、分派坐标和兼容模型的对照值不计入。

阶段列包含对最终耗时有影响的项。公共服务、复合探针、本路径、复用子模型、投影网格和外部 GemmSim 六列之和等于阶段列。最终列是阶段列的子集。各行对应独立调用，不能相加。

Dense 样本依次给出 B、Hq、Hkv、Q、历史长度。分页样本给出 B、可见长度。展开式 FP8 MLA 给出 B、Q、历史长度。V4 系列样本号从 0 开始。吸收式 FP8 MLA 仍为诊断候选，未纳入当前入口。

[具体字段和 V4 全量范围](../reports/b200/resource/audit/current_parameters.json) · [实测与限制](resource_closure.md) · [冻结基线](resource_audit_tables.md)

| 路径 | 分组 | 样本 | 读取 | 公共 | 复合 | 本路径 | 复用 | 投影网格 | GemmSim | 阶段 | 最终 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 固定 BF16 | prefill | [1, 32, 1, 209, 0] | 108 | 10 | 12 | 0 | 0 | 0 | 0 | 22 | 14 |
| 固定 BF16 | prefill_multiwave | [1, 32, 8, 2048, 0] | 105 | 19 | 12 | 0 | 0 | 0 | 0 | 31 | 17 |
| 固定 BF16 | decode | [1, 32, 1, 1, 832] | 109 | 10 | 6 | 0 | 0 | 0 | 0 | 16 | 8 |
| 固定 BF16 | decode_long | [1, 32, 1, 1, 25086] | 109 | 10 | 7 | 0 | 0 | 0 | 0 | 17 | 9 |
| DSA 稀疏 | k-129 | k-129 | 30 | 1 | 0 | 7 | 0 | 0 | 0 | 8 | 7 |
| DSA 稀疏 | layout-73-1456-private-shuffled | layout-73-1456-private-shuffled | 30 | 2 | 0 | 13 | 0 | 0 | 0 | 15 | 14 |
| 分页 BF16 | global_split | worker-b1-k2069 | 267 | 6 | 0 | 3 | 0 | 0 | 0 | 9 | 7 |
| 分页 BF16 | cluster | worker-b8-k37 | 267 | 6 | 0 | 3 | 0 | 0 | 0 | 9 | 7 |
| 分页 BF16 | persistent | worker-b16-k2069 | 267 | 6 | 12 | 3 | 0 | 0 | 0 | 21 | 8 |
| 分页 FP8 | global_split/b1 | [1, 2075] | 264 | 6 | 0 | 3 | 0 | 0 | 0 | 9 | 7 |
| 分页 FP8 | cluster/b8 | [8, 43] | 264 | 6 | 0 | 3 | 0 | 0 | 0 | 9 | 7 |
| 分页 FP8 | persistent/b16 | [16, 2075] | 264 | 6 | 12 | 3 | 0 | 0 | 0 | 21 | 8 |
| 分页 FP8 | cluster/b4 | [4, 4096] | 271 | 6 | 8 | 3 | 0 | 0 | 0 | 17 | 8 |
| MLA BF16 | core | mla-b8-k29 | 27 | 4 | 0 | 4 | 0 | 0 | 0 | 8 | 8 |
| MLA 展开 | prefill/core | prefill-b4-q127-p0 | 45 | 0 | 0 | 12 | 0 | 2 | 0 | 14 | 4 |
| MLA 展开 | prefill/forward_mha | prefill-b4-q127-p0 | 45 | 0 | 0 | 12 | 0 | 2 | 0 | 14 | 12 |
| MLA 展开 | chunk/core | chunk-b4-q157-p2624 | 52 | 0 | 0 | 18 | 0 | 4 | 0 | 22 | 10 |
| MLA 展开 | chunk/forward_mha | chunk-b4-q157-p2624 | 52 | 0 | 0 | 18 | 0 | 4 | 0 | 22 | 20 |
| DSA Decode | cooperative | [16, 8189] | 32 | 2 | 0 | 9 | 0 | 0 | 0 | 11 | 11 |
| DSA Decode | filtered | [128, 129] | 31 | 2 | 0 | 4 | 0 | 0 | 0 | 6 | 6 |
| DSA Decode | sampled | [108, 65536] | 29 | 3 | 0 | 7 | 0 | 0 | 0 | 10 | 10 |
| DSA Prefill | indexer | [8, 495] | 33 | 2 | 0 | 9 | 0 | 0 | 0 | 11 | 11 |
| v4_decode | swa | 0 | 20 | 1 | 0 | 2 | 0 | 0 | 0 | 3 | 3 |
| v4_decode | hca_direct | 12 | 20 | 1 | 0 | 3 | 0 | 0 | 0 | 4 | 4 |
| v4_decode | hca_split | 24 | 24 | 3 | 0 | 6 | 0 | 0 | 0 | 9 | 8 |
| v4_decode | hca | 44 | 20 | 2 | 0 | 3 | 0 | 0 | 0 | 5 | 5 |
| v4_csa | below_topk | 0 | 21 | 1 | 0 | 1 | 2 | 0 | 0 | 4 | 4 |
| v4_csa | full_topk | 16 | 21 | 1 | 0 | 1 | 3 | 0 | 0 | 5 | 5 |
| v4_csa | csa | 32 | 21 | 1 | 0 | 1 | 3 | 0 | 0 | 5 | 5 |
| v4_csa_indexer | cooperative | 0 | 30 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 3 |
| v4_csa_indexer | persistent | 16 | 29 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 3 |
| v4_compressor | csa_main | 0 | 13 | 1 | 0 | 3 | 0 | 0 | 0 | 4 | 4 |
| v4_compressor | csa_index | 16 | 13 | 1 | 0 | 3 | 0 | 0 | 0 | 4 | 4 |
| v4_compressor | hca_main | 32 | 16 | 1 | 0 | 4 | 0 | 0 | 0 | 5 | 5 |
| v4_worker_module | swa | 0 | 40 | 2 | 0 | 11 | 2 | 0 | 8 | 23 | 23 |
| v4_worker_module | csa | 1 | 150 | 3 | 0 | 16 | 13 | 0 | 28 | 60 | 60 |
| v41_decode | swa_hot | 0 | 18 | 1 | 0 | 1 | 0 | 0 | 0 | 2 | 2 |
| v41_decode | swa_cold | 25 | 22 | 1 | 0 | 5 | 0 | 0 | 0 | 6 | 6 |
| v41_decode | c1_hot | 48 | 19 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 3 |
| v41_decode | c1_cold | 73 | 23 | 1 | 0 | 7 | 0 | 0 | 0 | 8 | 8 |
| v41_decode | c2_hot | 120 | 19 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 3 |
| v41_decode | c2_cold | 145 | 23 | 1 | 0 | 7 | 0 | 0 | 0 | 8 | 8 |
| v41_indexer | c2_full | 0 | 15 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 3 |
| v41_indexer | c1_full | 40 | 17 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | 5 |
| v41_indexer | c1_reindex | 80 | 17 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | 5 |
| v41_compressor | c1 | 0 | 21 | 1 | 0 | 10 | 0 | 0 | 0 | 11 | 8 |
| v41_compressor | c2_state | 24 | 21 | 1 | 0 | 7 | 0 | 0 | 0 | 8 | 7 |
| v41_compressor | c2_publish | 48 | 21 | 1 | 0 | 12 | 0 | 0 | 0 | 13 | 10 |
| v41_module | swa | 0 | 39 | 2 | 0 | 14 | 4 | 0 | 0 | 20 | 20 |
| v41_module | c2_full_state | 0 | 65 | 2 | 0 | 22 | 16 | 0 | 0 | 40 | 33 |
| v41_module | c2_reuse | 0 | 40 | 1 | 0 | 14 | 7 | 0 | 0 | 22 | 22 |
| v41_module | c1_full | 0 | 68 | 2 | 0 | 23 | 21 | 0 | 0 | 46 | 37 |
| v41_module | c1_reindex | 0 | 52 | 1 | 0 | 20 | 12 | 0 | 0 | 33 | 32 |
| v41_module | c1_reuse | 0 | 40 | 1 | 0 | 14 | 7 | 0 | 0 | 22 | 22 |
| v41_module | c2_full_publish | 1 | 66 | 2 | 0 | 23 | 21 | 0 | 0 | 46 | 36 |
| v41_replay | split | 0 | 25 | 0 | 0 | 25 | 0 | 0 | 0 | 25 | 25 |
| v41_replay | whole | 1 | 18 | 0 | 0 | 18 | 0 | 0 | 0 | 18 | 18 |
| 递归 | kda_decode/core | [16, 96, 1] | 20 | 2 | 0 | 3 | 0 | 0 | 0 | 5 | 3 |
| 递归 | gdn_decode/core | [16, 96, 1] | 21 | 2 | 0 | 3 | 1 | 0 | 0 | 6 | 3 |
| 分块 | kda_prefill/core | [4, 0, 128] | 26 | 2 | 0 | 6 | 0 | 0 | 0 | 8 | 6 |
| 分块 | kda_chunk/core | [4, 512, 128] | 29 | 2 | 0 | 7 | 0 | 0 | 0 | 9 | 7 |
| 分块 | gdn_prefill/core | [4, 0, 128] | 24 | 2 | 0 | 4 | 0 | 0 | 0 | 6 | 4 |
| 分块 | gdn_chunk/core | [4, 512, 128] | 24 | 2 | 0 | 4 | 0 | 0 | 0 | 6 | 4 |
| 整层 | kda_decode/module | [16, 96, 1] | 99 | 1 | 0 | 0 | 2 | 0 | 18 | 21 | 21 |
| 整层 | kda_prefill/module | [4, 0, 128] | 111 | 0 | 0 | 6 | 10 | 0 | 13 | 29 | 29 |
| 整层 | kda_chunk/module | [4, 512, 128] | 114 | 0 | 0 | 6 | 13 | 0 | 13 | 32 | 32 |
| 整层 | gdn_decode/module | [16, 96, 1] | 105 | 1 | 0 | 1 | 6 | 0 | 23 | 31 | 31 |
| 整层 | gdn_prefill/module | [4, 0, 128] | 110 | 1 | 0 | 7 | 8 | 0 | 17 | 33 | 33 |
| 整层 | gdn_chunk/module | [4, 512, 128] | 110 | 1 | 0 | 7 | 8 | 0 | 28 | 44 | 44 |
| 推测解码 | kda_speculative/core | [16, 128, 4] | 22 | 3 | 0 | 4 | 1 | 0 | 0 | 8 | 5 |
| 推测解码 | kda_speculative/module | [16, 128, 4] | 107 | 3 | 0 | 8 | 3 | 0 | 18 | 32 | 30 |
| 推测解码 | gdn_speculative/core | [16, 128, 4] | 22 | 3 | 0 | 4 | 1 | 0 | 0 | 8 | 5 |
| 推测解码 | gdn_speculative/module | [16, 128, 4] | 104 | 3 | 0 | 6 | 2 | 0 | 23 | 34 | 33 |
| MLA FP8 展开 | prefill/core | [4, 127, 0] | 43 | 0 | 0 | 0 | 10 | 2 | 0 | 12 | 4 |
| MLA FP8 展开 | prefill/forward_mha | [4, 127, 0] | 43 | 0 | 0 | 0 | 10 | 2 | 0 | 12 | 12 |
| MLA FP8 展开 | chunk/core | [4, 157, 2624] | 50 | 0 | 0 | 0 | 16 | 4 | 0 | 20 | 10 |
| MLA FP8 展开 | chunk/forward_mha | [4, 157, 2624] | 50 | 0 | 0 | 0 | 16 | 4 | 0 | 20 | 20 |
