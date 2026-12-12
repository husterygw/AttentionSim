# B200 固定 BF16 Attention 资源模型

`attention_sim.predict` 接受连续布局的 BF16 prepared core。用 `Options(model="resource", trace=True)` 可查看资源时间线、L2 K/V 请求字节和 HBM fill 字节。B200 的冻结参数由独立 CUDA 探针生成。

prefill 用 TMA 和三个 KV slot，decode 用 `cp.async` 和八个 KV slot。CUDA inventory 和固定 kernel 的 SASS 确认搬运指令，动态共享内存用量将这两条路径限制在每 SM 一个 CTA。模拟按实际 K/V 发射顺序生成搬运、Tensor Core 和 online update 操作。对同一保守驻留组，计算时序使用其中最长的 CTA，L2/HBM 流量使用全组实际可见 K/V tile。缓存以物理 K/V region 做近似 LRU，热状态先回放一次访问顺序。 [设备和指令证据](../data/raw/b200/resource/inventory.json)

阶段探针在脱离完整 kernel 验收的 CUDA 二进制中读取 SM100 阶段时钟。QK/PV 的隔离测量使用额外完成 barrier，空 barrier 测量用于扣除控制开销。Online 到 P 的服务包含 mask、归约、指数、转换和 TMEM 写入，保持复合计费。脱离的 pipe、stats、common 对照保留无法单独辨识的流水间隔下界。纯搬运 ring 测量持续服务率，单在途 packet 测量首个冷 K 相对热 K 的就绪延迟。两条时间约束共同决定首个 QK 和后续流水何时开始。冷热配对及 Nsight Compute 计数器用于检验访存干预。 [阶段留出集](../reports/b200/resource/probes.json) · [搬运留出集](../reports/b200/resource/transport_probes.json)

## B200 留出验证

| 固定 CUTLASS core | 原留出集重放 P50 / P90 | 新热图 P50 / P90 |
|---|---:|---:|
| Prefill | 8.49% / 13.90% | 8.83% / 13.35% |
| Decode | 7.69% / 13.35% | 7.97% / 12.44% |

每格 24 个形状，误差为预测相对实测的绝对百分比。原留出集用于检查回归，原先 Prefill P90 为 30.52%。新热图使用独立形状，按多个节点摊薄提交成本。[当前结果](resource_closure.md) · [原始留出实测](../data/raw/b200/resource/holdout_ready.json) · [旧评分](../reports/b200/resource/score_ready.json)

Prefill 尾波按所需 SM 数等待前一波相应数量的 CTA 完成。长 Decode 在 Hq/Hkv=32、至多 8 个 CTA 时，超过 32 步的部分使用独立探针测得的 [0.11004 µs/步](../data/profiles/b200/dense_steady.json) 在线统计暴露耗时。其他几何沿用原公式。L2 和 HBM 各 18 个持续搬运点的 P90 分别为 8.33%、11.70%。

单次冷热干预与稳态热图分开验收。图内单次计时的 Decode 冷热方向为 0/2，KV 等待误差 P50 为 11.97%，还不足以可靠判断缓存优化的收益。详见[干预和分项的失败证据](resource_closure.md#干预和分项的失败证据)。

## 同一物理工作量下的 exact_fast

固定 dense 资源路径支持 `Options(model="resource", solver="exact_fast")`。每个 batch 仍按原有顺序推进物理缓存状态。只有资源档案、调度、每一 tile 的 L2/HBM 字节、CTA 数、几何和首批属性完全一致时，才在本次预测中重复使用该批的事件求解结果。trace 保留原阶段顺序和全局时间偏移。

48 个留出 shape 各验证冷、热两种状态，96 项的耗时、分项、流量、工作量和完整 trace 与参考求解器逐值一致。变化服务倍率后也通过等价检查。6 项单核 CPU 测量中，单批约 1.00×；重复 decode 达到 1.14–1.32×；重复 prefill 达到 1.88–2.18×。用 `python -m harness.validation.resource_dense_fast <输出JSON>` 重测。 [等价与主机成本数据](../reports/b200/resource/dense_exact_fast.json)

## 复现采集

从源码目录运行。先生成 probe 和冻结 profile，再生成预测，最后采完整 kernel。命令使用新的输出目录。

```bash
run=$(mktemp -d)
build="$run/build"
export CUDA_VISIBLE_DEVICES=2
cmake -S . -B "$build" -DCUTLASS_ROOT=/home/ygw/torch_work/cutlass-4.8.0 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build "$build" --target prefill decode prefill_pipe decode_pipe \
  prefill_stats decode_stats prefill_common decode_common \
  prefill_resource_pipe decode_resource_pipe prefill_resource_stats decode_resource_stats \
  prefill_resource_counters decode_resource_counters stream primitives attention_kv_bandwidth -j 8
python -m harness.resource_campaign inventory --build "$build" --out "$run/inventory.json"
python -m harness.resource_campaign probes --build "$build" --out "$run/probes.json"
"$build/attention_kv_bandwidth" > "$run/kv_bandwidth.csv"
"$build/attention_kv_bandwidth" --latency > "$run/kv_ready.csv"
"$build/attention_kv_bandwidth" --holdout > "$run/kv_bandwidth_holdout.csv"
"$build/attention_kv_bandwidth" --latency --holdout > "$run/kv_ready_holdout.csv"
python -m harness.resource_profile --raw "$run/probes.json" --inventory "$run/inventory.json" \
  --bulk "$run/kv_bandwidth.csv" --ready "$run/kv_ready.csv" \
  --bulk-holdout "$run/kv_bandwidth_holdout.csv" --ready-holdout "$run/kv_ready_holdout.csv" \
  --profile "$run/profile.json" --score "$run/probe_score.json"
python -m harness.resource_campaign freeze --suite readiness \
  --profile "$run/profile.json" --out "$run/predictions.json"
python -m harness.resource_campaign holdout --build "$build" \
  --predictions "$run/predictions.json" --out "$run/holdout.json"
python -m harness.resource_campaign counters --build "$build" \
  --predictions "$run/predictions.json" --out "$run/counters.json"
python -m harness.resource_campaign score --predictions "$run/predictions.json" \
  --actual "$run/holdout.json" --counters "$run/counters.json" --out "$run/score.json"
```
