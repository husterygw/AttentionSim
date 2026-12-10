# 复现本机 B200 vLLM 验证

在工程根目录运行。已发布的 CPU 预测和评分只需要 Python、NumPy 与工程内文件。下列评分会核对冻结文件、候选 shape、profile 和 solver 的指纹，逐个重算预测并读取原先冻结的数值评分。不同 Python 版本的浮点求和只允许舍入量级的差异。

```bash
python -m attention_sim.cli predict --backend vllm --problem configs/cases/gqa_decode.json
python -m harness.reproduce scores outputs/scores
python -m harness.calibration.vllm_profile build data/raw/b200 /tmp/vllm-profile.json
cmp /tmp/vllm-profile.json data/profiles/b200/vllm.json
```

## 重新采集

GPU 端依赖 B200、PyTorch 2.13.0+cu130、vLLM 0.32.0、FlashInfer 0.7.0.post1、Triton，以及 [固定 kernel 的 CUTLASS 编译环境](reproduce.md)。FlashInfer 会按需加载与本机版本匹配的 cubin，第一次加载允许下载或使用已填充的缓存。运行时生成只含结构参数的本地配置；Q/K/V 与页表在 GPU 上创建。模型权重不在执行链内。

下面以新目录保存数据；`build_dir` 应包含 `decode`、`prefill_common`、`decode_common` 和 `vllm_admission` 等 CMake 目标。实验报告中的校准与干预位于本机 GPU2，默认 vLLM 诊断和留出验证位于同机 GPU1。两个数据集各自保持单卡，未锁频。

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1
out=$(mktemp -d)
build_dir=/tmp/attention-b200-build
cutlass=/home/ygw/torch_work/cutlass-4.8.0
python -m harness.collect.short_decode "$build_dir" "$cutlass" "$out/native"
python -m harness.collect.vllm_measure --partition diagnostic --native "$out/native" --out "$out/vllm_diagnostic.json"
python -m microbench.vllm_probes "$out/vllm_primitives.json"
python -m harness.collect.vllm_launch_probes launch "$build_dir" "$out/vllm_launch.json"
python -m harness.collect.vllm_launch_probes admission "$build_dir/vllm_admission" "$out/vllm_diagnostic.json" "$out/vllm_admission.csv"
python -m harness.calibration.vllm_profile build "$out" "$out/launch.json"
```

`harness.collect.vllm_measure` 每个 case 后写入数据，可恢复中断并保留失败原因。使用同一个输出文件续跑时应保持相同环境、代码、suite 和冻结文件。`harness.suites.vllm_suite` 可用先前导入 ops_simu 所用的可选 PyArrow 依赖，自 B200 的 context/generation 原始表重建 shape 清单；仅读取几何、精度和标记的后端。计时只涵盖已准备状态下的 GPU 服务。实际层配置、源码、cubins、页面布局和图重放协议均可能影响结果。

## 同卡 CTA、KV tile 和 split 实验

本轮使用同机 GPU2。新 suite 从相同归档仅读几何、精度和后端，保留此前的内存与验证工作量上限，排除已有几何，再按实际滑窗截断、head 分组、并发、长度选 64+64 个。控制组将 decode launcher 预算设为 1，以保持单 split。SM 数和设备时钟由硬件决定。

下面的命令在工程根目录运行，`out` 为新建目录。GPU 采集和 CPU 评分均使用安装了 NumPy 的 Python。重建归档清单还需要 PyArrow。

```bash
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
build_dir=/tmp/attention-stat-build
cmake -S . -B "$build_dir" -DCUTLASS_ROOT=/home/ygw/torch_work/cutlass-4.8.0
cmake --build "$build_dir" --target prefill_common prefill_pipe prefill_stats decode_wide_pipe decode_wide_stats decode_wide_common cluster_merge
python -m harness.suites.vllm_wave_suite ../ops_simu/data/attention/calibration/b200_sxm/vllm/0.24.0 "$out/suite.json"
python -m harness.collect.vllm_measure --suite "$out/suite.json" --partition diagnostic --out "$out/controls.json" --fail-fast
python -m harness.collect.vllm_wave_probes "$build_dir" "$out/wave_primitives.json"
python -m harness.collect.vllm_native_tiles "$build_dir" "$out/wave_native.json"
python -m microbench.vllm_kv_read "$out/wave_kv_read.json"
"$build_dir/cluster_merge" > "$out/wave_cluster.csv"
python -m harness.calibration.vllm_wave_profile build "$out" "$out/profile.json"
python -m harness.calibration.vllm_wave_profile validate "$out" "$out/profile.json" "$out/probe-score.json"
python -m harness.calibration.vllm_profile freeze "$out/suite.json" "$out/frozen.json" "$out/profile.json"
python -m harness.collect.vllm_interventions freeze "$out/splits.json" --expanded --profile "$out/profile.json"
python -m harness.collect.vllm_measure --suite "$out/suite.json" --partition holdout --frozen "$out/frozen.json" --out "$out/raw.json" --fail-fast
python -m harness.collect.vllm_interventions measure "$out/splits.json" "$out/split-raw.json" --profile "$out/profile.json"
python -m harness.validation.vllm_score "$out/suite.json" "$out/frozen.json" "$out/raw.json" "$out/score.json" "$out/profile.json"
```

prefill 以 CUTLASS 原语估计每个 Q tile 的 QK/PV 和在线更新。额外 CTA 的启动成本取单有效 key 的实测曲线增量，扣除已经计入的首 tile 服务。尾 Q tile 按有效行比例在空 CTA 接纳与完整流水启动之间插值。decode 使用 KV tile=256 的 BF16 SM100 子流水，分别移除 PV 或行统计。原语 Q tile 宽 128，生产路径的 Q tile 由 head 分组决定。估算时保留串行交接时间，超出部分按发射行宽缩放。独立的随机页读取探针约束数据服务时间。行宽缩放与重叠是结构假设，子流水和生产 cubin 的指令序列仍有差异。

split 归并分别测量 DSM cluster 归并、写出 partial 后的 release 原子操作、全局 partial 归并。cluster 容量探针使用 Q8 cubin 对应的线程数和共享内存；对其它 Q tile 的容量判断属于近似。干预在相同输入和页表上捕获两个预算的 graph，交替顺序重放。用实际 grid 判定资格，用实际符号区分 kernel 家族。发布的 profile 仅包含预测所需的训练曲线，完整探针数据另存。发布评分同时核对采集时的预测锁和当前求解器的数值输出。


## 长 KV 分页与归并探针

在具备 B200 与上述后端环境的机器上，先按复现说明配置 CMake，并将 `build_dir` 指向其输出。两个探针按实测线程数、共享内存和 split 重放分页访问；冻结的页读取参数从成对的局部服务时间获得。CPU 重建和留出评分可直接用工程内的原始样本。

```bash
out=$(mktemp -d)
cmake --build "$build_dir" --target paired_split grouped_cluster page_pipeline
python -m harness.calibration.paired_split_probe collect "$build_dir/paired_split" "$build_dir/grouped_cluster" "$out/paired.csv.gz"
python -m harness.calibration.paired_split_probe build "$out/paired.csv.gz" "$out/paired.json"
python -m harness.calibration.page_pipeline_probe evidence "$out/issue.json"
python -m harness.calibration.page_pipeline_probe collect "$build_dir/page_pipeline" "$out/ring.csv.gz"
python -m harness.calibration.page_pipeline_probe build "$out/ring.csv.gz" "$out/issue.json" "$out/page.json"
```
