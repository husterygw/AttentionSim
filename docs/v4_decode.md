# B200 上的 DeepSeek V4.0 SWA 与 HCA decode core

从每个请求本步的 64 头 BF16 Q、已写好的分页 KV、有效索引和已准备好的调度信息开始，预测单 token decode 到 BF16 attention 输出的设备耗时。采用 V4-Flash 配置、单卡 TP=1、热缓存和同一层类型复用调度信息的场景。模型可直接在 CPU 上运行。输入投影、当前 token 写入、压缩器更新与提交、metadata 构建、输出投影及主机提交属于此边界之外的工作。

```bash
attention-sim predict --backend vllm --problem configs/cases/v4_decode.json
```

算例有两个请求，过去长度分别为 127、131071。设 `variant="hca"`，两者分别读取 128、128 条窗口记录，加上 1、1024 条已提交的压缩记录。内核分成 3、18 个分片，预测 core 为 18.23 µs，其中归并 8.76 µs。改为 `"swa"` 即可只走窗口路径。[可运行算例](../configs/cases/v4_decode.json)

## 访问集合怎样变成时间

1. **先数可见条目。** 已有 P 个 token，本步完成追加后可见总长为 P+1。SWA 保留最后 min(P+1, 128) 个原始 token，HCA 还读取 floor((P+1)/128) 个压缩条目。位置 127 首次看到压缩条目，位置 128 开始滑窗淘汰。窗口与压缩池使用不同表示，即使覆盖了相同历史也都参加同一个 softmax。每头有一个零 value 的 sink，只在分母出现一次。
2. **从条目算工作量。** 每个条目是共享的 K=V，含 448 个 E4M3 值、64 个 BF16 RoPE 值和 8 字节 scale 区（7 个 UE8M0、1 个填充字节），逻辑存储为 584 B。QK 和 PV 各执行一次。64 个头访问 N 条时，有效 FLOPs 为 4×512×64×N。私有 SWA 页有 64 条，HCA 的 256-token 逻辑块容纳 2 条压缩记录；页首按 576 B 对齐。输出分别给出有效索引、逻辑 KV 字节和所触页的存储量。实际 DRAM 与 L2 传输取决于缓存及 kernel 读写，可用下文计数器核对。
3. **还原实际分派。** 本机 vLLM 0.32 默认选择 `DeepseekV4FlashMLAAttention._forward_decode → flash_mla_with_kvcache`，backend 为 `FLASHMLA_SPARSE_DSV4`。对 head64，每个计算 tile 覆盖 64 条记录，各池独立向上取整。原始索引宽 128，HCA 的压缩索引容量至少 128，再按 2 的幂增长。两者相加超过 640 时启用 split-KV，按整批 tile 数、148 个 SM 和原生每段 5 个 tile 的调度权重分配分片，另调 combine 合并。以单请求为例，P=65662 时已有 512 条压缩记录，仍走直接路径；P=65663 时变成 513 条，触发分片。所有 134 次对照均逐请求核对了原生分片数和 GPU trace。[CPU 模型](../attention_sim/paths/v4_decode.py) · [本机调用与参考计算](../benchmarks/vllm/v4_decode.py)
4. **用微基准估计各段耗时。** 8 个独立 gather 探针读取两种实际页格式，在 4 个工作集大小上得到有效读速率。48 个受控算例独立改变有效窗口、压缩条数、索引容量和并发，分别记录主 kernel 与 combine 的时间，每个算例取 3 条时间线。主 kernel 由启动、最长分区的 tile 数、全卡平均 tile 数、两池读取需求和 batch 解释；combine 由最大分片数、需要归并的分片总数和 batch 解释。仅用这些分项时间做非负拟合，再冻结参数预测整段。tile 系数包含融合的解包、QK、softmax 与 PV，不能由单个系数证明计算或访存瓶颈。该模型的验收范围是 B200。[原始探针](../data/raw/b200/v4/decode_primitives.json) · [固定参数](../data/profiles/b200/v4_decode.json)

## 本地 B200 验证

从 ops_simu 指向的 1,959 行 HCA 归档中只读 shape 与路由字段。TP=1、64 头、单 token 共 207 行；在 batch≤128 及采集工作量上限内选 56 组，另加 8 组边界和 3 组混合长度，两种路径使用相同请求。batch 为 1–128，可见长度为 1–1,048,576；覆盖的是抽取的组合。先冻结逐例预测，再在 GPU 2 上用 Torch 2.13.0+cu130、vLLM 0.32.0 测量。每次用事件包住重放 8 个 forward 的热 CUDA Graph，七组取中位数。每组形状另采 kernel trace，并抽查首、中、末请求和三个 head 的全部 512 个输出通道，FP64 参考最大绝对差为 0.00233 以内。[形状与归档摘要](../configs/suites/v4/decode.json) · [冻结预测](../reports/b200/v4/decode_frozen.json) · [原始实测与 kernel](../data/raw/b200/v4/decode_holdout.json)

| 路径 | 个数 | P50 绝对百分比误差 | P90 | 最大 |
|---|---:|---:|---:|---:|
| SWA | 67 | 4.67% | 6.71% | 8.36% |
| HCA 全部 | 67 | 3.66% | 7.46% | 31.95% |
| 其中 HCA 直接执行 | 61 | 3.63% | 7.04% | 8.36% |
| 其中 HCA split-KV | 6 | 7.77% | 21.56% | 31.95% |

两条路径达到固定 schedule core 的 P50≤15%、P90≤30% 初始目标。SWA 的 batch=1、P=0 与单有效条目探针具有相同工作量，剔除它后 66 例 P50/P90 为 4.61%/6.67%。HCA 长尾出现在 batch=1、P=1,048,575，130 个分片全部判对，预测 62.30 µs，实测 47.22 µs；单独的 trace 显示 combine 用 39.23 µs，模型给 51.70 µs。该点表明大量分片归并的耗时仍可能高估。[逐例评分](../reports/b200/v4/decode_score.json)

固定 batch=16 增长历史时，窗口饱和后 SWA 的实测变化很小，HCA 则随压缩池增长出现台阶。

| 过去 token | SWA 预测 / 实测（µs） | HCA 预测 / 实测（µs） |
|---:|---:|---:|
| 128 | 9.3 / 9.6 | 10.9 / 11.3 |
| 10240 | 9.3 / 9.6 | 12.6 / 12.8 |
| 32768 | 9.3 / 9.6 | 15.8 / 16.4 |

另在 4 个算例上用 vLLM 原生 SWA metadata kernel 核对每个物理索引和有效长度，再连续预热 8 次采 Nsight Compute。batch=8、P=8192 的 SWA 和 HCA 样本中，DRAM 读取计数均为 0，L2 读请求分别为 50,841 和 45,424 个 32 B sector。P=131072 的 HCA 中，主 kernel 读取 DRAM 1,799,424 B，combine 产生 365,841 个 L2 读 sector。这些是单次计数，覆盖 kernel 中的 Q、KV、索引及适用的中间状态；缓存初态与并发改变时，读数也可能改变。[原始访存计数器](../data/raw/b200/v4/decode_traffic.csv)

## 复现

在源码根目录运行。工程的 `harness.reproduce profiles` 和 `scores` 分别在 CPU 上重建参数和评分。下面列出单独复核和 GPU 重采命令；新采集使用空输出位置，冻结命令使用当前发布的参数与 suite。要验证重新校准的模型，在工作副本先更新对应的固定参数，再冻结。

```bash
python -m harness.validation.v4_decode profile outputs/v4_profile.json
python -m harness.validation.v4_decode freeze outputs/v4_frozen.json
python -m harness.validation.v4_decode score outputs/v4_score.json
CUDA_VISIBLE_DEVICES=2 python -m microbench.v4_decode outputs/v4_primitives.json
CUDA_VISIBLE_DEVICES=2 python -m harness.collect.v4_decode --lock outputs/v4_frozen.json outputs/v4_holdout.json
python -m harness.validation.v4_decode score outputs/v4_rescore.json --lock outputs/v4_frozen.json --observations outputs/v4_holdout.json
CUDA_VISIBLE_DEVICES=2 ncu --csv --page raw --print-units base --clock-control none --cache-control none --metrics dram__bytes_read.sum,lts__t_sectors_op_read.sum --nvtx --print-nvtx-rename kernel --nvtx-include 'regex:v4_.*/' python -m harness.collect.v4_decode --traffic
```
