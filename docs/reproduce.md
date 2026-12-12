# 重建冻结参数和复核实测结果

## 资源入口的离线回归

从源码根目录执行。使用包含 NumPy、pytest 的环境，保留同级 GemmSim 以重放带投影的整层，完整审计还核对同级 ops_simu 中的归档摘要。

```bash
export PYTHONPATH="$PWD:$PWD/../gemm-sim${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m harness.validation.closure --check
python -m harness.validation.resource_audit --check
```

`closure` 核对[当前评分](resource_closure.md)，`resource_audit` 还核对冻结基线、参数敏感性和迁移证据。去掉 `--check` 会重新生成报告。两条检查均在 CPU 上执行。部分较大的归档使用 gzip 无损压缩。验证器优先读取原名 JSON，缺失时查找同名 `.json.gz`，解压后校验内容标识。自行读取可使用 `gzip -dc`。

DSA 默认使用归档的物理索引重放值。若有独立保存的 32 份原始矩阵，将其解压到同一目录，追加 `--dsa-fixtures <目录>` 即可从页表和索引重新求解。下方独立采集命令无需在离线回归时执行。

## 可选的 B200 worker 采集

以下入口需要本机 vLLM 0.32.0 与 CUDA 环境。选定空闲设备后在新目录收集实测，避免覆盖已有证据。递归采集可将 `kda` 换成 `gdn`，Decode 可将 `swa` 换成 `hca`。压缩器可追加 `--metadata` 收集元数据。

```bash
run=$(mktemp -d)
python -m microbench.recurrent_worker kda "$run/kda.json" --confirm
python -m microbench.v4_compressor_worker "$run/compressor.json" "$run/compressor-traces"
python -m microbench.v4_csa_indexer_worker "$run/indexer.json" "$run/indexer-traces"
python -m microbench.v4_decode_worker swa "$run/swa.json" "$run/swa-traces"
```

## 冻结实验与当前实现

离线评分保留原实验的输入、预测和测量摘要。目录调整会改变源码哈希。[重放清单](../configs/resource/replay.json)将指定的预测内容摘要绑定到当前源码摘要或完整重算结果的摘要。只有评分时允许这些组合。新采集和发布仍要求源码与本次冻结记录一致。

分页 GQA 与 MLA 的[逐例回归](../tests/regression/test_worker_replay.py)核对冻结预测中的计算结果。对照列直接取自归档。Delta 的预测记录把引擎标签计入摘要，离线核对时沿用采集时的标签。

## 独立路径与历史实验的重建和评分

从源码目录运行，安装 Python、NumPy 和同目录的 gemm-sim 后可重建 B200 参数并复核发布评分。每条命令使用一个新的输出目录。日常预测直接从安装包读取冻结参数。

```bash
python -m pip install -e ../gemm-sim
python -m harness.reproduce profiles outputs/rebuild
python -m harness.reproduce scores outputs/scores
python -m pytest -q
```

`profiles` 从探针数据重建 64 份参数并逐字节核对。其余 24 份由各家族独立冻结，命令校验内容摘要后原样复制到输出目录。日志用 `rebuilt` 和 `frozen` 区分两类来源。评分回放从冻结预测、原始样本和 suite 重算，覆盖固定 kernel、dense、MLA、DSA、DeepSeek V4、KDA/GDN 和双 rank 通信。新实验记录预测锁和采集文件的关联。评分器也重放中途未达标的候选，用最终分项表查询当前发布路径。日常预测只读取固定参数。[新增路径与测量命令](design_acceptance.md)

B300 回放另需 PyArrow、PyYAML 和 ops_simu 原始归档。可在另一台 CPU 主机上显式传入归档根目录。规格与目标容量已固化到工程，来源文件的摘要随配置保存。

```bash
python -m pip install '.[shape-import]'
python -m harness.transfer_validation outputs/b300 --archive-root ../ops_simu/data/attention --jobs 6
```

[固定 kernel 结果](../reports/b200/fixed/README.md) · [B200 vLLM 结果](../reports/b200/vllm/README.md) · [B300 配对口径](../reports/migration/b200_to_b300/dense/README.md)

B200 的预测锁和本机验收位于 `reports/b200/<family>/`。跨芯片归档和规格情景位于 `reports/migration/`，项目总表位于 `reports/design_acceptance.json`。重新生成的 wheel、构建目录、临时 trace 和回放输出可放在工程外。

## 从源代码重采（B200）

需要 CUDA 13、支持 sm_100a 的 CUTLASS 源码、CMake 和 C++ 工具链。分页实测需要带 CUDA 的 PyTorch、Triton，库级对照还需要 FlashInfer。测试环境采用 CUDA 13.0.88、CUTLASS 提交 `098de2a652cf8f00fd70b2df54051c7eccbb855a`，当时本机 CUTLASS checkout 有本地差异，diff 摘要保存在 inventory。复现时保留新生成的环境和二进制指纹。命令中的 GPU 序号是本机示例，可按可用设备指定。

```bash
export CUDA_VISIBLE_DEVICES=1
cutlass=/home/ygw/torch_work/cutlass-4.8.0
gemm=/home/ygw/sim/gemm-sim
build_dir=/tmp/attention-b200-build
run_dir=$(mktemp -d)
cmake -S . -B "$build_dir" -DCUTLASS_ROOT="$cutlass" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build "$build_dir" -j2
python -m attention_sim.cli microbench run --suite configs/suites/b200.json --paged-suite configs/suites/paged.json --raw "$run_dir/raw" --build "$build_dir" --cutlass "$cutlass" --gemm "$gemm"
python -m attention_sim.cli profile build --suite configs/suites/b200.json --raw "$run_dir/raw" --out "$run_dir/profile.json"
python -m harness.freeze configs/suites/final.json "$run_dir/frozen.json" "$run_dir/profile.json"
python -m attention_sim.cli benchmark --backend cutlass --suite configs/suites/final.json --build "$build_dir" --raw "$run_dir/raw"
python -m attention_sim.cli benchmark --backend flashinfer --suite configs/suites/b200.json --raw "$run_dir/raw"
python -m attention_sim.cli validate --suite configs/suites/final.json --raw "$run_dir/raw" --profile "$run_dir/profile.json" --frozen "$run_dir/frozen.json" --out "$run_dir/score.json"
```

GEMM-Sim 提供已测的通用 BF16 矩阵发射和缓存/内存带宽，以及硬件容量数据。重采命令只读这些文件。CUTLASS 实例在 build 目录生成。本机归档的各项探针有不同的 build 和 GPU UUID，归属见各 raw 文件。计时保留七组 samples。确认实际执行路径用 cuobjdump 的矩阵、TMA/异步拷贝、EX2 指令及 kernel 符号。SMEM 是实例化后的实际 CTA 需求，每个 SM 的 512 列 TMEM 均由该实例占用。

## 哪些量可以独立校准

| 设计项 | 本次实现与辨识范围 | 证据 |
|---|---|---|
| AB01/02，QK 和 PV | 通用 BF16 Tensor Core 曲线提供独立服务估计；固定模板还带上真实 operand、同步、TMEM 和传输。单独 QK 与 PV 在重叠流水中的耗时仍用等 issued FLOP 分摊 | `tensor_bf16.json`、`inventory*.json`、三个复合探针 |
| AB03–06，归约与在线 softmax | 独立合成 score 扫描 EX2、FMA、行统计与 BF16 转换。online 曲线参与时间求解；FMA 近似只用来观察标量服务。全精度输出由独立数学参考和完整 kernel 检查 | `scalar.csv`、`benchmarks/reference` |
| AB07/08，混合流水与片上交接 | 共享基础路径 C，含 PV 的 A，含统计的 B；B−C 估计归约带来的增量。按并发 CTA、合法 query 行、KV 长度与 head 打包做插值。SMEM/TMEM 的独立带宽尚未逐段拆出 | `primitive.json`、`stats.json`、`common.json`、`head_pack.json`、`query_rows.json` |
| AB09–12，KV 数据路径 | 连续读和分块热/流式读，分页读、写入、BF16 转换探针；计时边界内只对当前 BF16 路径计费。E4M3 路径另见 [FP8 KV](fp8_kv.md) | `memory.json`、`stream.csv`、`scalar.csv` |
| AB13，分片合并 | 实际 Triton 单独计时 partial 的 score 段、归约/value 段及 merge kernel；split=1/2/4。包含显式工作区和 merge launch | `paged_primitives.json`、`paged_holdout.json`、`split.json` |
| AB26，固定启动 | 提供空启动探针和实际 CUDA Graph 设备时间边界。完整库的 CPU plan/dispatch 属于后续阶段 | `scalar.csv`、`backend.json` |

`profile.json` 按 `routes`、`tensor`、`paged`、`hbm`、`l2_bw`、`kv_service` 等组织。每个输入文件的 SHA-256 列在 `sources`，对 profile 内容再取摘要作为 ID。时间曲线使用 µs，带宽使用 bytes/µs，矩阵服务使用 FLOP/µs。

DSA decode 的原语采集、预测冻结、原生 vLLM 对照与局部性计数器命令见[索引路径](dsa_indexer.md)、[BF16 稀疏 core](dsa_sparse_core.md) 和[完整 DSA decode](dsa_module.md)。

首次 prefill 的原生分派、workspace 分块、eager 与 FULL 计时和 per-query ID 导出见[DSA prefill indexer](dsa_prefill_indexer.md)。三种首次 prefill 主 attention 路径的校准、真实选区输入和冻结验证见[DSA prefill core](dsa_prefill_core.md)。从 hidden states 到输出投影的两种执行模式见[DSA 首次 prefill 整层复现](dsa_prefill_module.md)。
