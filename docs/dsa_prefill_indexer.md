# DeepSeek-V3.2 首次 prefill 的 indexer

在 B200 上，给定已准备好的 FP8 index Q、每头权重和已写好的分页 index cache，预测本步所有 query 完成候选打分和 Top-K 的 GPU 时间。每个请求填入整段 prompt，已有历史长度为零。预测结果同时给出 vLLM 选择的主 attention 路径，主 attention 耗时属于后续 core 边界。[CPU 预测器](../attention_sim/paths/dsa_prefill_indexer.py) · [原生入口](../benchmarks/vllm/dsa_prefill_indexer.py)

```bash
attention-sim predict --backend vllm --problem configs/cases/dsa_prefill_indexer.json
```

## 主 attention 和索引怎样分派

固定本机 vLLM 0.32.0、单卡、128 个主头、64 个 index 头、128 维 E4M3 index K/Q、BF16 主 cache、私有 64-token 页、Top-K 容量 2048。测试中给实际层和 index cache 各自构造原生 metadata，在 `DeepseekV32Attention.forward` 上逐例抓 GPU kernel。下表适用于同一 batch 内等长的首次 prompt、每步总 token 数 ≤8192、B≤128。

| 每请求 prompt 长度 | 主 attention | eager 的 indexer | FULL CUDA Graph 的 indexer |
|---|---|---|---|
| 2–1024 | sparse MQA | 执行 | 执行 |
| 1025–2048 | dense MHA | 跳过 | 执行 |
| 2049–4095 | sparse MQA | 执行 | 执行 |
| 4096 | masked MHA | 执行 | 执行 |
| 4097–8192 | sparse MQA | 执行 | 执行 |

长度 ≤1024 时，主后端把这批短请求分到 sparse MQA，索引后端按 prefill 行计算。1025–2048 时 dense MHA 允许 eager 的索引函数提前返回；融合准备操作仍写 cache 并处理索引缓冲区。FULL 表示在 FULL 上下文实际捕获并重放对应的 CUDA Graph；服务端的调度器会使用哪一种模式，需调用方传入。4096 的时间线上可见 Top-K、从索引构造掩码的 kernel 和 dense attention kernel。

## 候选、分块与三个原语

第 t 行可以看到本请求前 t 个 token，保留其中 min(t, 2048) 个。长度 N 的请求扫描 N(N+1)/2 个有效候选对；例如 N=4096 时有 8,390,656 个。输出缓冲区形状为 [总 query 数, 2048]，有效 ID 是请求内的 token 编号，无效槽值为 -1。跳过时 `selected_pairs` 表示数学上可保留的对数，`executed_score_pairs` 为零。

1. **Gather。** 原生 kernel 经页表收集物理页，解出 E4M3 index K 和每个 token 的 FP32 scale，写入连续工作区。
2. **Scan。** DeepGEMM 按每行因果起止位置计算 Q 与候选 K 的点积，对各 index 头做 ReLU 和加权求和，物化 logits。
3. **Top-K。** 原生 prefill 选择 kernel 在各行的有效区间选取 ID。候选少于 2048 的行仍可能启动这个 kernel，是否启动由上表的运行路径决定。

`logits_workspace_mib` 默认 512，对应本机 vLLM 的 logits 预算。一个含 D 个等长请求的工作块占用至多 4(DN)² 个 logits 字节，按原生 builder 的请求顺序装入。各块服务时间相加。调小预算可让同一输入分成多块；如果单个请求本身就需要沿 query 轴再次切分，当前接口返回 `unsupported`。

在 106 个独立 (B,N) 配置上抽出真实操作数、stride 和原语调用。先单测三个原语，再用同一批输入顺序执行 gather → scan → Top-K，把刚得到的 logits 直接交给选择 kernel。两种提交模式分别校准这段组合，模型沿长度和 batch 插值。返回的 `service_us` 是三个独立原语的估计，`composition_us` 是连续执行与这些独立估计之和的差值，`latency_us` 为连续执行的时间。CPU 预测使用固定参数。[校准原始样本](../data/raw/b200/dsa/prefill_index_primitives.json) · [固定参数](../data/profiles/b200/dsa_prefill_indexer.json)

## B200 实测结果

58 个不同的 (batch, prompt 长度) 来自 ops_simu B200 context 目录。另加阈值相邻整数、工作区限制和首次组合实验中未使用的 42 个形状。共 107 个不同形状，216 个形状、模式和工作区组合，均在本机实测。所有验证形状与 106 个微基准形状互不重叠。

| 验证集 | 实际执行 / 跳过 | Indexer 耗时误差 P50 / P90 |
|---|---:|---:|
| 全部 | 200 / 16 | 1.56% / 5.64% |
| eager | 92 / 16 | 1.67% / 7.29% |
| FULL CUDA Graph | 108 / 0 | 1.46% / 4.95% |
| 新增的 42 个形状 | 76 / 8 | 1.42% / 4.07% |
| 长度 ≤2048 | 168 / 16 | 1.65% / 5.86% |
| 长度 >2048 | 32 / 0 | 1.46% / 3.98% |

216 次主路径、索引路径和已执行工作块划分均与原生执行一致。耗时分位数只包含实际执行案例，绝对耗时误差 P50/P90 为 0.51/2.14 µs。独立 gather、scan、Top-K 原语的 P50/P90 依次为 2.36%/6.10%、2.04%/7.26%、1.69%/7.59%。最差案例是 B=4、N=1024、eager、logits 工作区限为 4 MiB。拆成四块后的预测为 86.40 µs，实测 71.68 µs，高估 20.54%。[逐例评分](../reports/b200/dsa/prefill_index_score.json)

随包 4096-token 算例中，eager 预测 125.98 µs，实测 124.86 µs；FULL 预测 112.07 µs，实测 110.47 µs。真实选区示例另外保留了 B=1、N=3072 的全部 3072 行 ID 与页表，可直接用 NumPy 读取 `ids` 和 `page_table`。在采集记录中以相同形状、eager、512 MiB 的 `ids_sha256` 校验解压后转为小端 int32 的行优先字节。[预测输入](../configs/cases/dsa_prefill_indexer.json) · [真实选区示例](../data/raw/b200/dsa/prefill_index_selection.npz)

## 验证与复现

先冻结预测，再计时原生 indexer。从完整层保留其生成的 Q、权重和 index cache，并沿用同一次执行的页表和工作区元数据。eager 以同一 CUDA 流的事件夹住一次真实调用，起始事件前排入设备延迟以减少 CPU 提交间隙。FULL 用预热 CUDA Graph 重放。跳过案例核对输出缓冲区未被修改以及无索引 kernel，计为零 GPU 工作。计时结束后单独抓完整层时间线。[预测锁](../reports/b200/dsa/prefill_index_frozen.json) · [B200 原始采样](../data/raw/b200/dsa/prefill_index_holdout.json)

每个实际执行的 query 行都检查有效 ID 数量、唯一性、边界和 sentinel。总 token 数 ≤128 时逐行穷举；较大形状抽查首尾请求的首行、中间行、末行及第 2048/2049 行。参考计算从物理 index cache 解码 K 和 scale，在 FP64 中重算候选分数并校验所选集合，允许切分点并列。全量检查合计 564,214 行，另对 2,902 行的有效 logits 和集合做参考对照，最大分数绝对偏差为 4.29×10⁻⁷ 以内。

从发布材料重建参数和评分可在 CPU 上执行。B200 重新采集时使用新工作副本，为每步准备尚未创建的输出文件。传入 `--ids-dir` 会给每个实际执行的案例导出全部 query 的逻辑 ID 和物理页表，便于下游 sparse core 复用。

```bash
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores

export OPENBLAS_NUM_THREADS=1
python -m microbench.dsa_prefill_indexer data/raw/b200/dsa/prefill_index_primitives.json
python -m harness.validation.dsa_prefill_indexer profile data/profiles/b200/dsa_prefill_indexer.json
python -m harness.validation.dsa_prefill_indexer freeze reports/b200/dsa/prefill_index_frozen.json
python -m harness.collect.dsa_prefill_indexer reports/b200/dsa/prefill_index_frozen.json data/raw/b200/dsa/prefill_index_holdout.json outputs/prefill-index-checkpoints --ids-dir outputs/prefill-ids
python -m harness.validation.dsa_prefill_indexer score reports/b200/dsa/prefill_index_score.json
```
