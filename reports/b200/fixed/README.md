# B200 固定 kernel 验证

34 个独立留出配置包含 20 个 prefill 和 14 个 decode。输入、输出和 KV 均为 BF16，D=128，采用热 CUDA Graph replay，每个 shape 等权统计绝对百分比误差。总体 P50/P90 为 **6.85%/23.62%**，prefill 为 **7.57%/25.80%**，decode 为 **6.85%/18.29%**。最大偏差出现在单请求、32 个 Q head 共享一个 KV head、总 KV 长度 32768 的 decode。预测 810.91 µs，实测 610.90 µs。

[冻结预测](final_predictions.json) · [逐例评分、分页对照及干预结果](final.json) · [原始实测](../../../data/raw/b200/final.json) · [编译资源和设备指纹](../../../data/raw/b200/inventory.json) · [ops_simu shape 来源](ops_shapes.json)
