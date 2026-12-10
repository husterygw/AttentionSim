# 从 token 数到 kernel 时间

下面两例都用随工程冻结的 B200 profile。示例实测来自开发集 `data/raw/b200/fixed.json`，正式留出验收使用另一批形状。

## GQA prefill：512 个 token

输入是 [gqa_prefill.json](../configs/cases/gqa_prefill.json)。32 个 Q head 对应 8 个 KV head，每组 4 个 head 共享 K/V，QK 与 V 的 head dimension 均为 128。

1. causal 的第一行看一个 key，末行看 512 个。全体 head 合计 32 × 512 × 513 / 2 = 4,202,496 个有效配对。每个配对的 QK 点积和 PV 加权累积各需 256 FLOP，总有效工作 2,151,677,952 FLOP。
2. 固定 prefill 模板一次负责一个 Q head 的 256 行，每次取 128 个 key，故有 32 × 2 = 64 个 CTA。前 256 行只需访问前 2 个 KV tile，后 256 行需访问 4 个。tile 内仍有被 mask 的位置，按物理矩阵指令计算得到 3,221,225,472 FLOP。
3. 512 个 token 的 K 和 V 各有 8 个 head，全序列仅有 2 MiB 的 KV。按每个 CTA 的可见 tile 分开累计会请求 12 MiB。两项反映数据共享机会；缓存和片上复用决定请求中有多少真正抵达 HBM。
4. 64 个 CTA 在 B200 的 148 个 SM 上可同时接纳。代表 CTA 的启动服务到 8.33 µs，第一个 QK 交接结束于 8.92 µs，第一轮在线归约结束于 9.72 µs。下一块的 QK 可以和上一块 softmax 重叠。模拟完成于 **21.08 µs**，同一固定 kernel 实测中位数 **22.30 µs**。

## GQA decode：一个新 token，4095 个历史 token

输入是 [gqa_decode.json](../configs/cases/gqa_decode.json)。数学计算仍是同一套 attention。执行策略改为把同组 4 个 Q head 打包，由同一个 CTA 读取一个 KV head。

1. 每个 head 的唯一 query 都能看到 4096 个 key，共 131,072 个有效配对，67,108,864 个有效 FLOP。
2. 8 个 KV head 生成 8 个 CTA，每个遍历 4096 / 64 = 64 个 KV tile。固定矩阵 tile 是 128 × 64，实际有效 query 行很少，物理计算量达 2,147,483,648 FLOP。单次只有 8 个活跃 CTA，不能直接用整卡峰值 TFLOP/s 换算时间。
3. 该步共读 16 MiB 唯一 KV，Q 和 O 分别为 8192 字节。每个 KV head 在此 schedule 只走一遍，CTA 请求量也是 16 MiB。当前比较使用热图重放，冻结模型允许这批 KV 驻留在 L2。
4. 代入 8 CTA 和 4 个 head 一组的微基准曲线，启动约 5.54 µs，经 64 个依赖步骤得到 **77.07 µs**，实测 **81.58 µs**。单独缩短联合搬运/MMA/交接服务 10%，模型预计省 **5.21 µs**；单独缩短在线归约服务 10%，预计省 **1.95 µs**。要进一步区分矩阵发射与数据读取，需保持 shape 不变并分别改变这两种资源的有效服务。

```bash
attention-sim predict --problem configs/cases/gqa_prefill.json --out /tmp/prefill.json --trace /tmp/prefill-trace.json
attention-sim diagnose --result /tmp/prefill.json --sensitivity
```

对每个 KV tile，softmax 保留三个局部状态：最大分数 m、以 m 为基准的指数和 l、以相同权重累积的向量 u。新 tile 或另一 split 带来更大最大值时，旧的 l、u 同乘 exp(m旧−m新)，再加入新贡献。最终输出 u/l。这样可以边读取 KV 边产生结果，完整 score 矩阵无需写回 HBM。分页 fallback 把各 split 的 m/l/u 存到工作区，再由 merge kernel 进行同一合并。空 split 贡献为零。
