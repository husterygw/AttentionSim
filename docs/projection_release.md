# B200 发布模型的耗时与参数

实测来自本机 vLLM 0.32.0 和固定 kernel。每个形状先取重复测量的中位数，再计算绝对百分比误差。合并显示的组取各子组最差的 P50 和 P90。不同计时边界有重叠，样本数不能相加为独立形状数。

总耗时按 P50 < 15%、P90 < 30% 验收。分项诊断、干预方向及未开放路径见[验收范围](resource_closure.md)。

| 路径 | 调用数 | P50 | P90 |
|---|---:|---:|---:|
| Dense / decode | 24 | 7.97% | 12.44% |
| Dense / prefill | 24 | 7.58% | 12.95% |
| v4 / additional | 48 | 12.97% | 21.79% |
| v4 / primary | 48 | 13.01% | 18.99% |
| mla / decode | 144 | 12.00% | 22.28% |
| mla / expanded | 96 | 7.50% | 18.05% |
| mla / isolated | 360 | 14.42% | 25.04% |
| mla / regression | 360 | 10.51% | 22.28% |
| mla / worker | 360 | 12.24% | 24.38% |
| dsa / decode | 44 | 2.84% | 11.54% |
| dsa / dense_mha | 9 | 2.08% | 2.38% |
| dsa / masked_mha | 2 | 0.92% | 1.47% |
| dsa / sparse_mqa | 56 | 3.91% | 8.37% |
| dsa_additional / dense_mha | 24 | 2.09% | 3.23% |
| dsa_additional / masked_mha | 2 | 0.92% | 1.44% |
| MLA FP8 展开 / prefill | 48 | 8.02% | 16.74% |
| MLA FP8 展开 / chunk | 48 | 5.24% | 12.20% |
| V4.1 Replay / primary | 74 | 7.13% | 12.34% |
| V4.1 Replay / fresh | 56 | 5.05% | 12.36% |
| Delta / 整层 | 856 | 8.96% | 15.75% |
| Delta / 补测 | 48 | 10.36% | 16.15% |
| Delta / 投机验证 | 240 | 7.04% | 9.34% |
| DSA / module/observed_ids | 44 | 4.14% | 10.15% |
| DSA 显式 Decode / fresh | 50 | 3.52% | 10.39% |
| DSA 显式 Decode / sparse | 73 | 2.91% | 10.22% |
| DSA 显式 Decode / sparse_capacity | 35 | 3.77% | 17.52% |

## MLA 与 DSA 整层

对每个读取的非零校准值增加 0.01%，观测阶段和总耗时。共享字段只计一次。下表按调用给出生效项数的最小值、中位数和最大值。并集按同一组所有调用去重。包含 GemmSim 投影与辅助操作。

| 路径 | 调用数 | 生效项数 | 字段并集 |
|---|---:|---:|---:|
| decode/generation/bf16/bf16/bf16 | 24 | 9 / 11 / 11 | 14 |
| decode/generation/bf16/bf16/fp8_block | 24 | 14 / 16 / 16 | 19 |
| decode/generation/bf16/bf16/nvfp4 | 24 | 10 / 12 / 12 | 15 |
| decode/generation/bf16/fp8/bf16 | 24 | 9 / 11 / 11 | 14 |
| decode/generation/bf16/fp8/fp8_block | 24 | 14 / 16 / 16 | 19 |
| decode/generation/bf16/fp8/nvfp4 | 24 | 10 / 12 / 12 | 15 |
| dsa/decode | 44 | 11 / 13 / 15 | 21 |
| dsa/dense_mha | 9 | 14 / 15 / 15 | 15 |
| dsa/masked_mha | 2 | 13 / 13.5 / 14 | 16 |
| dsa/sparse_mqa | 56 | 15 / 15 / 16 | 19 |
| extra/dense_mha | 24 | 14 / 15 / 15 | 15 |
| extra/masked_mha | 2 | 13 / 13.5 / 14 | 16 |
| isolated/context/bf16/bf16/bf16 | 24 | 10 / 12 / 15 | 25 |
| isolated/context/bf16/bf16/fp8_block | 24 | 12 / 15 / 17 | 28 |
| isolated/context/bf16/bf16/nvfp4 | 24 | 10 / 13.5 / 15 | 27 |
| isolated/context/bf16/fp8/bf16 | 24 | 10 / 12 / 15 | 25 |
| isolated/context/bf16/fp8/fp8_block | 24 | 12 / 15 / 17 | 28 |
| isolated/context/bf16/fp8/nvfp4 | 24 | 10 / 13.5 / 15 | 27 |
| isolated/context/fp8/fp8/bf16 | 24 | 14 / 15 / 16 | 23 |
| isolated/context/fp8/fp8/fp8_block | 24 | 16 / 17.5 / 18 | 26 |
| isolated/context/fp8/fp8/nvfp4 | 24 | 14 / 16 / 17 | 25 |
| isolated/generation/bf16/bf16/bf16 | 24 | 11 / 12 / 13 | 28 |
| isolated/generation/bf16/bf16/fp8_block | 24 | 14 / 16 / 17 | 32 |
| isolated/generation/bf16/bf16/nvfp4 | 24 | 11 / 12 / 14 | 29 |
| isolated/generation/bf16/fp8/bf16 | 24 | 11 / 12 / 13 | 28 |
| isolated/generation/bf16/fp8/fp8_block | 24 | 14 / 16 / 17 | 32 |
| isolated/generation/bf16/fp8/nvfp4 | 24 | 11 / 12 / 14 | 29 |
| regression/context/bf16/bf16/bf16 | 24 | 11 / 12 / 15 | 20 |
| regression/context/bf16/bf16/fp8_block | 24 | 13 / 14.5 / 17 | 23 |
| regression/context/bf16/bf16/nvfp4 | 24 | 11 / 12.5 / 16 | 22 |
| regression/context/bf16/fp8/bf16 | 24 | 11 / 12 / 15 | 20 |
| regression/context/bf16/fp8/fp8_block | 24 | 13 / 14.5 / 17 | 23 |
| regression/context/bf16/fp8/nvfp4 | 24 | 11 / 12.5 / 16 | 22 |
| regression/context/fp8/fp8/bf16 | 24 | 14 / 15 / 16 | 23 |
| regression/context/fp8/fp8/fp8_block | 24 | 16 / 17 / 18 | 26 |
| regression/context/fp8/fp8/nvfp4 | 24 | 14 / 15 / 17 | 25 |
| regression/generation/bf16/bf16/bf16 | 24 | 11 / 12 / 13 | 29 |
| regression/generation/bf16/bf16/fp8_block | 24 | 15 / 15.5 / 17 | 33 |
| regression/generation/bf16/bf16/nvfp4 | 24 | 11 / 12 / 14 | 30 |
| regression/generation/bf16/fp8/bf16 | 24 | 11 / 12 / 12 | 28 |
| regression/generation/bf16/fp8/fp8_block | 24 | 15 / 15.5 / 16 | 32 |
| regression/generation/bf16/fp8/nvfp4 | 24 | 11 / 12 / 13 | 29 |
| worker/context/bf16/bf16/bf16 | 24 | 10 / 11 / 13 | 18 |
| worker/context/bf16/bf16/fp8_block | 24 | 10 / 12 / 14 | 19 |
| worker/context/bf16/bf16/nvfp4 | 24 | 10 / 12 / 14 | 19 |
| worker/context/bf16/fp8/bf16 | 24 | 10 / 11 / 13 | 18 |
| worker/context/bf16/fp8/fp8_block | 24 | 10 / 12 / 14 | 19 |
| worker/context/bf16/fp8/nvfp4 | 24 | 10 / 12 / 14 | 19 |
| worker/context/fp8/fp8/bf16 | 24 | 13 / 14 / 14 | 21 |
| worker/context/fp8/fp8/fp8_block | 24 | 13 / 15 / 15 | 22 |
| worker/context/fp8/fp8/nvfp4 | 24 | 13 / 15 / 15 | 22 |
| worker/generation/bf16/bf16/bf16 | 24 | 9 / 11 / 11 | 14 |
| worker/generation/bf16/bf16/fp8_block | 24 | 14 / 16 / 16 | 19 |
| worker/generation/bf16/bf16/nvfp4 | 24 | 10 / 12 / 12 | 15 |
| worker/generation/bf16/fp8/bf16 | 24 | 9 / 11 / 11 | 14 |
| worker/generation/bf16/fp8/fp8_block | 24 | 14 / 16 / 16 | 19 |
| worker/generation/bf16/fp8/nvfp4 | 24 | 10 / 12 / 12 | 15 |

## 资源入口

[代表调用与字段分类](resource_parameters.md) · [DSA 详细说明](dsa_services.md)

| 路径 | 调用数 | 生效项数 |
|---|---:|---:|
| rm21/gdn_chunk/module | 190 | 12 / 14 / 21 |
| rm21/gdn_decode/module | 72 | 8 / 8 / 9 |
| rm21/gdn_prefill/module | 190 | 11 / 13 / 16 |
| rm21/kda_chunk/module | 190 | 11 / 15 / 18 |
| rm21/kda_decode/module | 72 | 6 / 6 / 7 |
| rm21/kda_prefill/module | 190 | 11 / 12 / 15 |
| speculative/gdn_speculative/core | 120 | 6 / 6 / 8 |
| speculative/gdn_speculative/module | 120 | 13 / 13 / 16 |
| speculative/kda_speculative/core | 120 | 6 / 8 / 8 |
| speculative/kda_speculative/module | 120 | 14 / 16 / 16 |
| v41_compressor/c1 | 24 | 11 / 12 / 12 |
| v41_compressor/c2_publish | 32 | 13 / 14 / 14 |
| v41_compressor/c2_state | 32 | 8 / 9 / 9 |
| v41_decode/c1_cold | 20 | 8 / 9 / 9 |
| v41_decode/c1_hot | 52 | 3 / 3 / 3 |
| v41_decode/c2_cold | 20 | 8 / 9 / 9 |
| v41_decode/c2_hot | 52 | 3 / 3 / 3 |
| v41_decode/swa_cold | 8 | 6 / 7 / 7 |
| v41_decode/swa_hot | 40 | 2 / 2 / 3 |
| v41_indexer/c1_full | 40 | 5 / 7 / 9 |
| v41_indexer/c1_reindex | 40 | 5 / 7 / 9 |
| v41_indexer/c2_full | 40 | 3 / 5 / 6 |
| v41_module/c1_full | 24 | 14 / 14 / 15 |
| v41_module/c1_reindex | 24 | 13 / 13 / 14 |
| v41_module/c1_reuse | 24 | 10 / 10 / 10 |
| v41_module/c2_full_publish | 24 | 13 / 14 / 15 |
| v41_module/c2_full_state | 24 | 13 / 14 / 15 |
| v41_module/c2_reuse | 48 | 10 / 10 / 10 |
| v41_module/swa | 24 | 7 / 8 / 8 |
| v41_replay/split | 45 | 16 / 16 / 16 |
| v41_replay/whole | 29 | 13 / 13 / 13 |
| v4_compressor/csa_index | 16 | 4 / 5 / 6 |
| v4_compressor/csa_main | 16 | 4 / 5.5 / 8 |
| v4_compressor/hca_main | 16 | 5 / 8 / 11 |
| v4_csa/below_topk | 16 | 4 / 5.5 / 6 |
| v4_csa/csa | 32 | 5 / 6 / 9 |
| v4_csa/full_topk | 16 | 5 / 5.5 / 6 |
| v4_csa_indexer/cooperative | 42 | 3 / 8 / 11 |
| v4_csa_indexer/persistent | 24 | 3 / 8 / 13 |
| v4_decode/hca | 26 | 4 / 7.5 / 14 |
| v4_decode/hca_direct | 12 | 4 / 5 / 5 |
| v4_decode/hca_split | 12 | 7 / 9.5 / 11 |
| v4_decode/swa | 20 | 3 / 5 / 8 |
| v4_worker_module/csa | 48 | 14 / 17.5 / 19 |
| v4_worker_module/swa | 48 | 10 / 11 / 11 |
