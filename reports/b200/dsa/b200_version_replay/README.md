# B200 上 DeepSeek-V3.2 首次 prefill 的归档复测

同一张 B200 上，直接运行 vLLM 0.24.0 和归档采集器，128 token 得到 1.051 ms，归档为 1.131 ms。3072 和 8192 token 仍分别比归档快 20.7% 和 20.0%。短输入的主要差异来自 eager 的 CPU 提交，长输入的历史差距尚未定位到某个 kernel。本实验测量一次完整 DSA attention 层，从 hidden states 到输出投影。所有结果均为实测，模型校准和预测未参与计算。

## 同一形状换计时方法和软件栈

batch=1，TP=1，128 个主 attention 头，零前缀，GEMM、主 KV 和 attention 计算为 BF16，后端为 FLASHMLA_SPARSE。每个数字的单位为 ms/forward。「原采集器」是原 helper 一组 6 次 forward 的平均；其余本地计时列是 7 组中位数。最后一列为（历史归档 − 原采集器）/ 历史归档。

| Prompt token | 历史 B200 | 0.32 本地单次预排队 | 0.32 本地连续 eager | 0.32 对齐输入后连续 eager | 0.24 原 forward 连续 eager | 0.24 原采集器 | 较归档低 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.1312 | 0.1702 | 0.7400 | 0.8937 | 1.0207 | 1.0513 | 7.1% |
| 512 | 1.1486 | 0.3389 | 0.8924 | 1.0170 | 0.9357 | 0.9254 | 19.4% |
| 3072 | 2.8246 | 2.3583 | 2.3016 | 2.0656 | 2.2395 | 2.2391 | 20.7% |
| 8192 | 7.7928 | 7.2171 | 6.9372 | 5.9264 | 6.2346 | 6.2328 | 20.0% |

原采集器给出的四行保留了原始后端和计时字段。7 组采样另列设备和主机提交的中位数及 MAD（与中位数之差的绝对值的中位数）。0.24 连续 eager 的设备计时 MAD 依次为 0.0026、0.0047、0.0051、0.0007 ms，衡量同一进程内的波动。[原采集器输出](archive024/dsa_context_module_perf.txt) · [全部计时与 MAD](measurements.csv)

## 差距出在哪一步

从本地 0.32 单次预排队开始，逐步改为连续 eager，切换输入等运行条件，再换为 0.24 原采集器的 forward，最后对照归档。下表是相邻两列中位数的有符号差，单位 ms。四项之和等于「历史归档 − 本地 0.32 单次预排队」。后两项分别包括多项软件差异和历史环境差异，不能再拆成独立因素的因果贡献。

| Token | 换计时 | 换输入、页表、工作区、梯度模式 | 换软件栈与层实现 | 历史残差 |
|---:|---:|---:|---:|---:|
| 128 | +0.570 | +0.154 | +0.127 | +0.111 |
| 512 | +0.554 | +0.125 | −0.081 | +0.213 |
| 3072 | −0.057 | −0.236 | +0.174 | +0.585 |
| 8192 | −0.280 | −1.011 | +0.308 | +1.558 |

**短输入受 CPU 提交限制。** 128 token 时，0.24 每次连续 forward 的主机提交时间是 1.013 ms，设备事件窗口是 1.021 ms；同一个 forward 提前排队后设备只用 0.208 ms。512 token 对应为 0.921、0.936、0.382 ms。普通 eager 下 GPU 需要等主机逐个提交 kernel，CUDA Event 起止之间也包含这段等待。预排队让 CPU 提前提交，计时更接近设备执行时间。512 token 从对齐的 0.32 换回 0.24 后设备活动更多，连续 eager 的整层时间反而更短，主机提交从 1.004 降至 0.921 ms。

**长输入主要由设备执行决定。** 0.24 在 3072 和 8192 token 的主机提交分别为 1.122 和 0.907 ms，设备预排队耗时为 2.209 和 6.254 ms，均接近连续 eager 的整层时间。常数权重和输入、顺序页表以及运行上下文一起改变时，0.32 的 8192 token 连续耗时下降 1.011 ms。这个对照同时改变了多个条件，各自贡献需要逐项消融。

**两个本地实现的差别可以定位。** 对齐输入后，3072 和 8192 token 的旧版各执行 29 个 GPU 活动，新版各执行 15 个。按无 module hook 的 trace 归组，括号内为「旧版 − 新版」设备活动时长。

| Token | 所有 GPU 活动的时间并集，旧 / 新 | 归一化、RoPE、量化、缓存及拼接，旧 / 新 | 索引重映射，旧 / 新 | 稀疏 attention kernel，旧 / 新 |
|---:|---:|---:|---:|---:|
| 3072 | 2211 / 2057 µs（+154） | 377 / 276 µs（+101） | 38 / 20 µs（+18） | 875 / 851 µs（+24） |
| 8192 | 6287 / 5944 µs（+343） | 932 / 709 µs（+223） | 90 / 47 µs（+43） | 2702 / 2629 µs（+73） |

旧版显式发射 RMSNorm、Rotary、转换、拼接和逐元素操作，新版时间线上可见 fused norm/RoPE 和 CuTeDSL fused Q。额外的带标注采样中，这组准备工作在两个长度上的旧版增量分别为 101 和 216 µs，方向一致。各组取活动时间并集，跨组并行使分项之和可略高于整层忙碌时间。profiler 会拉长 CPU 提交间隙，因此判断 CPU 限制采用单独采集的无 profiler 计时。[各阶段两次 trace 的时长](stages.csv) · [逐 kernel 时刻、stream 和 CPU scope](kernel_timeline.json.gz)

## 历史残差与 B300 迁移

归档只有整层延迟，配套元数据标为 legacy，记录了 vLLM 版本，缺少当时的 Python/Torch/FlashInfer 构建、驱动、运行时频率、功耗和各 kernel 时间线。本机的两次长输入残差约占归档的五分之一，即使换回原版 forward 也存在。现有证据无法进一步分给 CPU、具体 kernel 或硬件频率。B300 迁移应分别报告同一归档协议下的 B200→B300 相对变化，以及预测对 B300 整层归档的绝对误差。把该残差作为芯片校准参数会混入测试环境影响。[B200 归档](../../../../../aiconfigurator/aic-core/src/aiconfigurator_core/systems/data/b200_sxm/sparse_attention/vllm/0.24.0/dsa_context_module_perf.parquet) · [采集元数据](../../../../../aiconfigurator/aic-core/src/aiconfigurator_core/systems/data/b200_sxm/sparse_attention/vllm/0.24.0/collection_meta.yaml)

## 复现

采集器来自 aiconfigurator 提交 `6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39`。使用本地缓存的 DeepSeek-V3.2 config 和合成权重。两套软件环境串行运行在物理 GPU 2，UUID 为 `6c73cf23-7823-89b2-6935-606cdcacd19a`，驱动 595.71.05。记录的时钟是各形状结束后的采样。0.24 使用 Python 3.12.13、Torch 2.11.0+cu130、FlashInfer 0.6.12、Triton 3.6.0、cuBLAS 13.1.0.3；0.32 使用 Python 3.13.18、Torch 2.13.0+cu130、FlashInfer 0.7.0.post1、Triton 3.7.1、cuBLAS 13.1.1.3。

- `local032` 使用工程原有随机权重、随机 hidden states 和乱序物理页，启用 inference mode。
- `aligned032` 使用同一新版层，按采集器规则初始化权重与 hidden states，改用顺序页表、131072 行 Top-K 缓冲和 8192 页 KV cache。执行时关闭 inference mode 并启用 grad，与旧版原采集器相同。两个版本各自构造 metadata。
- `archive024` 运行原采集脚本及其原生 benchmark helper，保存原生 latency，再取同一个 forward 做配对测量。原采集器对 DSA context 显式选择 eager，以避免多形状连续采集时 CUDA Graph 私有内存池过度占用。[采集器](../../../../../aiconfigurator/collector/vllm/collect_mla_module.py)

每个形状先预热；正式对照做 7 组，每组用固定随机种子打乱两种计时顺序。单次预排队在起始事件前排入 GPU 延迟，连续 eager 用事件包住 6 次 forward 后除以 6。CPU 同时记录 forward 返回之前的用时。随后另跑一次普通 CPU/CUDA trace 和一次带模块标注的 trace，按 kernel 名、stream 和同名出现序号匹配作用域。原始采样和 Chrome trace 存放在三个对应子目录。

在 attention-sim 根目录运行。设置 `PY032` 和 `PY024` 分别指向两个已安装对应软件栈的 Python。旧版使用发布的 vLLM 0.24.0 wheel、同版 FlashInfer cubin 和自带 DeepGEMM。

```bash
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 COLLECTOR_MEASURE_POWER=0
export PYTHONPATH="$PWD:$PWD/../aiconfigurator:$PWD/../gemm-sim"
run_dir=$(mktemp -d)
"$PY032" -m harness.collect.dsa_version_replay local032 "$run_dir/local032"
"$PY032" -m harness.collect.dsa_version_replay aligned032 "$run_dir/aligned032"
"$PY024" -m harness.collect.dsa_version_replay archive024 "$run_dir/archive024"
python3 -m harness.validation.dsa_version_replay "$run_dir" "$run_dir/score"
```

已有原始采样可直接在 CPU 上重算。下面的输出路径应为空目录。

```bash
python3 -m harness.validation.dsa_version_replay reports/b200/dsa/b200_version_replay outputs/dsa_version_replay
```
