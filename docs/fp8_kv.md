# B200 的 BF16 输入与 E4M3 KV cache

`attention_sim.runtime.predict(spec)` 和 `attention-sim predict --backend vllm` 都使用冻结参数，CPU 可以直接运行。输入沿用 `dtype: bf16`。`kv_dtype` 默认为 `bf16`，`fp8_e4m3` 与 `fp8` 均选择 E4M3FN。本轮验证 B200、D=128、64-token 私有页、均匀请求、热 CUDA Graph、BF16 输出和 vLLM 默认静态 per-tensor scale。Q/K/V 由同一随机种子生成，无模型权重。两条路径都没有上游投影与 Q 量化融合。

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/fp8_kv_decode.json
```

`core_us` 从就绪的 BF16 Q 到 BF16 O，含 Q 转换、workspace 清零和 FMHA。`update_us` 估计本步新 K/V 量化并写入 cache 的时间。`combined_us` 是二者的和。实测 core 和 combined 各自独立捕获 graph。后端由一个 vLLM Attention 层的 metadata builder 选择，计时时调用层自身的 query quantizer、cache writer 和 `impl.forward`。历史 K/V 的预填充在计时外完成。

## 参数怎么得到

- **Q 与 writer。** 分别直接运行该层的静态 Q 量化和实际 FP8 cache 写入 op。前者按 head 向量总数插值，后者按新 token 数、KV head 数插值。两者都从 BF16 读入。
- **KV 读。** 使用带随机页表、按有效长度截断的读取探针。主 kernel 内每个 key 或 value 分量占一字节，Q/O 分别占一、两字节。根据 FP8 工作集重新判断 L2 容量，用独立页读服务和设备带宽约束 decode 访存。输入 Q 的转换已经单独计费。
- **FMHA 流水。** 在同一卡、相同 CTA 数、相同 Q/KV tile 下，分别测 BF16/E4M3 的 CUTLASS QK+统计与 QK+PV 两条不完整流水，输出类型均为 BF16。每种精度取两条流水时间的较大值，然后用两种精度的比值调整既有 BF16 流水服务。以两块 KV 的服务比近似启动和后续波次，以有效 KV 块数插值主体服务。此处的 CUTLASS 流水是生产 cubin 的代理，尤其 decode 的代理 Q tile 宽 128，生产宽度随 head 分组变化。split 归并沿用之前的 FP32 partial 模型。每种精度的内存读写时间、workspace 和转换在求解时分别处理。
- **验证。** 每对实验复用完全相同的 BF16 Q/K/V，并断言物理页 ID 逐项相等。抽查首、中、末请求和 query 的所有 head，核对缓存内容和输出。FP8 参考独立将 Q/K/V 按 scale 舍入到 E4M3，再用 FP32 计算 attention，要求有限输出且相对 L2 ≤6%；BF16 使用既有 allclose 阈值。这里度量 kernel 的数值一致性，尚未测量模型任务质量。两种精度的 graph 按 AB/BA 顺序交错，各采七组、每组 30 次。加速比定义为 BF16/FP8，逐对 replay 比值的 P10–P90 跨过 1 时记为噪声内。

## 重现实验

从工程根目录运行。GPU 环境使用 vLLM 0.32.0、FlashInfer 0.7.0.post1、PyTorch 2.13.0+cu130，固定 kernel 依赖 CUTLASS example 77。新建输出目录可保留之前的锁和原始数据。

```bash
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
build_dir=/tmp/attention-stat-build
cmake -S . -B "$build_dir" -DCUTLASS_ROOT=/home/ygw/torch_work/cutlass-4.8.0
cmake --build "$build_dir" --target prefill_pipe prefill_stats decode_wide_pipe decode_wide_stats prefill_fp8_pipe prefill_fp8_stats decode_fp8_pipe decode_fp8_stats
python -m harness.suites.fp8_suite "$out/suite.json"
python -m harness.collect.fp8_measure "$out/suite.json" diagnostic "$out/diagnostic.json"
python -m microbench.fp8_primitives "$out/fp8_primitives.json"
python -m harness.collect.fp8_tiles "$build_dir" "$out/fp8_tiles.json"
python -m harness.validation.fp8_validation build "$out" "$out/profile.json"
python -m harness.validation.fp8_validation freeze "$out/suite.json" "$out/lock.json" "$out/profile.json"
python -m harness.collect.fp8_measure "$out/suite.json" holdout "$out/raw.json" --lock "$out/lock.json"
python -m harness.validation.fp8_validation score "$out/suite.json" "$out/lock.json" "$out/raw.json" "$out/score.json" "$out/profile.json"
```

## 重新校准 cluster 归并增量

公共 CPU 接口在已发布的 BF16/FP8 基础求解结果上应用 grouped DSM 校准。评分时复核冻结的服务参数和预测值。以下命令在工程根目录、与上文相同的 GPU 环境执行，`out` 为新目录。校准器从诊断元数据读出线程数与动态共享内存类，拟合只读取独立探针的成对计时。

```bash
cmake --build "$build_dir" --target grouped_cluster
python -m harness.collect.fp8_measure configs/suites/cluster/resources.json diagnostic "$out/resources.json"
python -m harness.calibration.grouped_cluster_profile collect "$build_dir/grouped_cluster" "$out/resources.json" "$out/paired.csv.gz"
python -m harness.calibration.grouped_cluster_profile build "$out/paired.csv.gz" "$out/merge.json"
python -m harness.suites.grouped_cluster_suite "$out/suite.json"
python -m harness.validation.grouped_cluster_eval freeze "$out/suite.json" "$out/lock.json" "$out/merge.json"
python -m harness.collect.fp8_measure "$out/suite.json" diagnostic "$out/original.json"
python -m harness.collect.fp8_measure "$out/suite.json" holdout "$out/holdout.json" --lock "$out/lock.json"
python -m harness.validation.grouped_cluster_eval split "$out/lock.json" "$out/splits.json"
python -m harness.validation.grouped_cluster_eval score "$out/suite.json" "$out/lock.json" "$out/holdout.json" "$out/original.json" "$out/splits.json" "$out/score.json" "$out/merge.json"
```
