# Attention-Sim

Attention-Sim 在 CPU 上估算大模型推理中单次 attention 调用的 GPU 耗时。选择模型实际调用的计算边界，输入每个请求的新 token 数和历史长度，即可查看延迟、工作量、访存或执行时间线。B200 预测使用随包提供的固定校准参数，无需在预测时启动 GPU 或重新校准。

[建模原理与架构](docs/architecture.md) · [当前校准参数](docs/resource_parameters.md) · [整层投影与回归](docs/projection_release.md) · [DSA 整层与显式索引](docs/dsa_services.md) · [B200 实测与限制](docs/resource_closure.md) · [复现与回归](docs/reproduce.md)

## 安装与首次预测

在工程根目录运行 `python -m pip install .`。Python 版本需要 3.10 或以上。涉及外部 GEMM 投影的整层预测需要带有 `predict_projection` 的同级工程，安装命令为 `python -m pip install ../gemm-sim`。基础资源预测只依赖 NumPy。

下面模拟 B200 上的分页 GQA Decode。每个请求追加一个 token，历史长度为 4096。模型按本机 vLLM 的 FlashInfer TRTLLM-gen 分派估算 attention core。准备好的 KV 已含新 token，计时不包含上游写入。

```python
from attention_sim import Options, predict

spec = dict(
    family="dense", execution="vllm_worker", boundary="core",
    q_heads=32, kv_heads=8, head_dim=128, kv_dtype="bf16",
    requests=[dict(id=str(i), query_tokens=1, past_tokens=4096) for i in range(4)],
)
options = Options(trace=True)
for target in ("b200", "b300", "dv100p", "dv105"):
    y = predict(dict(spec, target_spec=target), options=options)
    print(target, y["status"], y.get("latency_us"), y.get("reason"))
```

这个例子的 B200 预测约为 **19.44 µs**。其他三款芯片按同架构假设推演，结果中的 `policies_us` 可查看两种显存带宽假设。硬件规格和推演误差的证据范围见[跨芯片说明](docs/resource_closure.md#同架构推演)。

## 选择预测边界

| 需求 | 资源入口及适用范围 | 详细说明 |
|---|---|---|
| 固定 CUTLASS BF16 | 连续布局，MHA/GQA/MQA，Prefill 或 Decode | [Dense](docs/resource_dense.md) |
| 分页 GQA | 单 token，BF16 或 E4M3 KV，HND16，32/8 头，B 为 1、4、8、16 | [Worker](docs/operators.md#dense) |
| MLA | BF16 吸收式 Decode，BF16 或 FP8 存储的展开式 Prefill 与 Chunk | [Decode 与 Chunk](docs/operators.md#mla) |
| DSA | 分开预测索引选择与准备好索引后的稀疏 Prefill | [Indexer](docs/operators.md#dsa) · [Sparse core](docs/resource_dsa.md) |
| DeepSeek V4.0 / V4.1 | SWA、压缩、索引及特定整层，受状态和发布条件限制 | [执行边界](docs/operators.md#deepseek) · [V4.1 单层 Decode](docs/v41_worker_module.md) |
| KDA / GDN | 递归、分块、整层和推测解码 | [递归与分块](docs/operators.md#delta) · [整层](docs/operators.md#整层投影与辅助工作) · [推测解码](docs/operators.md#推测解码) |

`predict(spec)` 默认使用资源模型。结果中的 `engine` 为 `resource`。调用方先检查 `status` 与 `validation_scope`，再使用 `latency_us`。遇到 `invalid` 或 `unsupported` 时查看 `reason`，不要将缺失耗时当成零。吸收式 FP8 MLA 和 V4.0 HCA FULL 整层仍有限制。耗时精度与瓶颈判断分别验收。

## 如何选择入口

- `predict` 和 CLI 的 `--backend resource` 只运行资源模型。传入目标芯片可做同架构推演。
- `runtime.predict`、`PredictionSession` 和 `--backend vllm` 在计时前[选择执行路径](attention_sim/routing.py)。匹配的输入直接走资源模型。若该模型拒绝输入，返回原因，不会再试另一套耗时公式。
- CLI 默认的 `fixed` 使用连续 BF16 资源模型。分页 SIMT、异长请求和显式指定硬件档案的输入使用专用求解器。固定 CUTLASS 与 vLLM worker 的 kernel 和计时边界不同。

| 范围 | 资源模型覆盖范围 | 保留的独立路径举例 |
|---|---|---|
| Dense / MLA | 固定连续 BF16、已覆盖的分页 GQA、MLA worker Decode 与展开式 Prefill / Chunk | 其他 batch、MQA、不同页布局、MLA 投影与整层 |
| DSA | 单步 Decode Indexer、默认 worker Prefill Indexer、准备好索引的稀疏 MQA | 稠密和掩码分支、整层、显式 portable 迁移与自定义档案 |
| DeepSeek | 已覆盖的 V4.0 Decode core、压缩和 CSA Indexer，V4.1 Top-K 512 Decode core 和单层 module | 其他 Top-K、长上下文、Prefill、Chunk 与不同执行协议 |
| KDA / GDN | 匹配的原生递归、分块和 worker 路径 | 独立投影模块、其他状态布局或计时边界 |
| 多卡 | 通过独立路径支持 | CP、DCP、PCP |

通过 `boundary` 确认计时边界，用 `latency_us` 读取主耗时。V4 分片类型见 `dispatch`。`service_us` 中各阶段可能重叠，不能直接加总。推测解码通过 `from attention_sim import commit_speculative` 导入状态提交函数，见[推测解码](docs/operators.md#delta)。

在源码根目录运行以下示例。

```bash
attention-sim predict --problem configs/cases/gqa_decode.json
attention-sim predict --backend resource --problem configs/cases/dsa_indexer.json
attention-sim predict --backend vllm --problem configs/cases/fp8_kv_decode.json
```

## 工程导航

| 目录 | 内容 |
|---|---|
| [api.py](attention_sim/api.py) · [routing.py](attention_sim/routing.py) | 资源预测入口与推理场景的路径选择 |
| [paths](attention_sim/paths/) | Dense、MLA、DSA、DeepSeek V4 与 V4.1、Delta 和多卡执行模型 |
| [semantics](attention_sim/semantics/) · [geometry](attention_sim/geometry/) · [schedules](attention_sim/schedules/) | 输入语义、工作量、分块和调度 |
| [ir](attention_sim/ir/) · [solvers](attention_sim/solvers/) | 物理操作、依赖、资源竞争和事件求解 |
| [microarch](attention_sim/microarch/) · [memory](attention_sim/memory/) · [state](attention_sim/state/) | 微架构原语、缓存和推理状态 |
| [hardware](attention_sim/hardware/) · [migration](attention_sim/hardware/migration/) | 加载校准参数，按目标芯片规格推演 |
| [diagnostics](attention_sim/diagnostics/) | 性能瓶颈与敏感性分析 |
| [microbench](microbench/) · [benchmarks](benchmarks/) | 独立探针、固定 CUDA kernel、数学参考和 vLLM 实测 |
| [harness](harness/) | 数据采集、校准、验证与审计 |
| [configs](configs/) | 输入示例、形状目录、设备和迁移配置 |
| [data/profiles](data/profiles/) · [data/raw](data/raw/) | 随包参数与源码工程中的原始证据 |
| [reports](reports/) · [tests](tests/) | 校准与验证证据、同架构推演和回归测试 |

各家族按执行边界组织代码，架构专用实现位于 `paths/sm100/` 等目录。设备按架构和 SKU 分开管理。B200 使用 SM100。SM80 和 SM90 已为 A800 和 H200 [预留目录](configs/hardware/README.md)，尚无本项目验证过的预测档案。

## 检查发布结果

在源码根目录使用装有 pytest、NumPy 和匹配 GemmSim 的环境。原始实测与报告由源码工程维护，wheel 仅含预测代码、命令行入口和预测所需的冻结参数。采集、校准、验证和微基准命令在源码目录运行。

```bash
export PYTHONPATH="$PWD:$PWD/../gemm-sim${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m harness.reproduce profiles outputs/profiles
python -m harness.reproduce scores outputs/scores
```

两个输出目录须为空或尚未创建。日常预测无需执行这些检查。更多说明见[复现指南](docs/reproduce.md)和[第三方依赖说明](THIRD_PARTY_NOTICES.md)。
