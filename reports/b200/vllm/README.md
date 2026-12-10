# B200 vLLM 验证

以准备好的 BF16 Q/K/V 为输入，使用本机 B200、vLLM 0.32.0 与 FlashInfer 0.7.0.post1 的热图重放实测。FP8 KV 使用 E4M3 存储，输出为 BF16。下面两组 BF16 core 误差按当前发布时的适用条件组合分组归并、同页读取和长 KV 页流水。

| 验证集 | 数量 | P50 APE | P90 APE |
|---|---:|---:|---:|
| 通用 prefill 和 decode | 128 | 7.66% | 18.13% |
| 长 KV 分页流水留出集 | 48 | 11.66% | 22.46% |

长 KV 专项将独立 shape 分为耗时留出集与改变 split 的干预集。24 对 2→4 split 的收益方向全部判对，收益幅度误差 P90 为 3.78 µs。更换组数或 split 可能走另一条读取路径，发布配置及各组误差可在评分文件中核对。[发布组合、长 KV 分组与干预评分](page_pipeline_score.json) · [对应预测锁](page_pipeline_frozen.json)

BF16/FP8 配对实验记录相同输入的 Q 量化、KV 更新、core 和含更新耗时，在 128 个通用 shape 上核对两种精度。分组 DSM 归并另有 48 个专项 shape。各机制的冻结评分对应各自采集时的预测边界，查看最终 BF16 组合请使用上表。[两种精度的配对评分](fp8_score.json) · [分组归并评分](grouped_score.json) · [同页 split 评分](paired_split_score.json) · [wave 与启动评分](vllm_waves_frozen_score.json)

`*_frozen.json` 为实测前冻结的预测和指纹。`decode_io_frozen.json` 绑定最终回放复用的独立计时样本。`vllm_wave_split_frozen.json` 绑定预算干预的原始观测。[原始测量目录](../../../data/raw/b200) · [复现方法](../../../docs/reproduce.md)
